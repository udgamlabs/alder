"""rl1 on-box driver: Alder's RL with checkable answers (posttrain/rl/grpo.py, staged as rl/) on one GPU, under the kit.

    python run_rl.py                          # on the kit machine (job.json cmd)
    RL_LOCAL=1 RL_LOCAL_INPUTS=DIR ... python run_rl.py   # tests: inputs copied from DIR, a stand-in kit on PATH

Order (CONFIG.md): every input of inputs.json fetched and SHA-256 checked in full (the start checkpoint's weights and
meta; the task files of tasks/, which travel with the job folder; the optional SFT validation rows for the forgetting
probe); the frozen FA3 kernel checked; the trainer started as a child process with NO storage or Hugging Face keys in
its environment; its saves uploaded with `kit save --final` as they appear (training goes on meanwhile), each followed
by a ready.json; evidence uploaded as it goes; a STOP file STOP_MARGIN before the deadline (the trainer saves, runs its
final evaluation and ends); the verdict (verdict.py) written to RESULT.md; `kit done`.

NO MODEL-WRITTEN TEXT IS EXECUTED. The rewards read the model's replies as text and JSON only (rl/rewards.py); code
tasks are not part of RL v1 (CONFIG.md "Code execution").

A valid negative result (FAIL, GUARD_STOP) still ends with `kit done` in a real run: the money stops and the evidence and
every checkpoint are kept. In preflight only PREFLIGHT_PASS calls `kit done`.
"""
import hashlib
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verdict  # noqa: E402

E = dict(os.environ)
LOCAL = E.get("RL_LOCAL") == "1"
PRE = E.get("KIT_PREFLIGHT") == "1"
RUN, ATT = E.get("KIT_RUN", "local"), int(E.get("KIT_ATTEMPT", "1"))
JOB = json.loads((HERE / "job.json").read_text())
CFG = JOB.get("env", {})
WORK = Path(E.get("RL_WORK", HERE / "work")).resolve()
OUT = WORK / "out"
DEADLINE = float(E.get("KIT_DEADLINE", "inf"))
SECRET = re.compile(r"^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGINGFACE_HUB_TOKEN|KIT_R2_|AWS_|KIT_NTFY|KIT_.*_URL)")
STEP = re.compile(r"^STEP (\d+)/(\d+) reward (\S+) .* mem ([0-9.]+)GB")
SAVED = re.compile(r"^SAVED (\S+)")
EVENT = re.compile(r"^\[rl \d\d:\d\d:\d\d\] (EVAL|VERDICT|loaded|tasks|reload)")


def setting(k, default):
    return E.get(k, CFG.get(k, default))


STOP_MARGIN = 60 * float(setting("RL_STOP_MARGIN_MIN", "30"))
KILL_MARGIN = 60 * float(setting("RL_KILL_MARGIN_MIN", "4"))


def say(msg):
    print(f"[rl1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def kit(*args, timeout=120, strict=False):
    """kit subcommand. Telemetry and partial saves never end the run; strict calls raise."""
    try:
        r = subprocess.run(["kit", *map(str, args)], timeout=timeout)
        if strict and r.returncode:
            raise RuntimeError(f"kit {args[0]} failed ({r.returncode})")
        return r.returncode == 0
    except (subprocess.TimeoutExpired, OSError) as exc:
        if strict:
            raise
        print(f"kit {args[0]}: {type(exc).__name__} (ignored)", flush=True)
        return False


class Beat:
    """Watchdog steps: the RL step while it trains, then one more for every finished piece (always rising)."""
    step = 0
    lock = threading.Lock()

    @classmethod
    def to(cls, n):
        with cls.lock:
            if n <= cls.step:
                return
            cls.step = n
        kit("beat", n, timeout=30)

    @classmethod
    def tick(cls):
        cls.to(cls.step + 1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


# ------------------------------------------------------------------ inputs
def storage():
    import transfers
    sys.path.insert(0, str(Path(E.get("KIT_HOME", "/kit")) / "onbox"))
    return transfers.client()


def fetch(inputs):
    """Weights (and the probe rows) into WORK, the task files checked where they are; full SHA-256 of everything."""
    s3 = None if LOCAL else storage()
    prefix = f"launchkit/runs/{RUN}/inputs"
    w = inputs["weights"]
    items = [(f"weights/{w['generation']}/{n}", WORK / "ckpt" / w["generation"] / n, size, sha)
             for n, (size, sha) in sorted(w["files"].items())]
    if inputs.get("probe"):
        p = inputs["probe"]
        items.append((f"probe/{p['name']}", WORK / "probe" / p["name"], p["bytes"], p["sha256"]))
    t0, total = time.time(), 0
    for rel, path, size, sha in items:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not (path.exists() and path.stat().st_size == size):
            if LOCAL:
                shutil.copyfile(Path(E["RL_LOCAL_INPUTS"]) / rel, path)
            else:
                import transfers
                transfers.download_verified(s3, E["KIT_R2_BUCKET"], f"{prefix}/{rel}", size, sha, path, lambda n: None,
                                            int(setting("RL_PICKUP_STREAMS", "16")))
        if path.stat().st_size != size or sha256(path) != sha:
            raise SystemExit(f"INPUT: {rel} is missing or differs from its recorded size and SHA-256")
        total += size
        say(f"input {rel}: {size:,} bytes, sha256 checked ({time.time() - t0:.0f} s)")
    for name, (size, sha) in sorted(inputs["tasks"].items()):
        p = HERE / "tasks" / name
        if not p.exists() or p.stat().st_size != size or sha256(p) != sha:
            raise SystemExit(f"INPUT: tasks/{name} differs from inputs.json")
        say(f"tasks/{name}: {size:,} bytes, sha256 checked")
    probe = None
    if inputs.get("probe"):
        src = WORK / "probe" / inputs["probe"]["name"]
        probe = WORK / "probe" / "probe.jsonl"
        if src.suffix == ".zst":
            zstd = Path(E.get("KIT_HOME", "/kit")) / "onbox/zstd" if not LOCAL else Path(E.get("RL_ZSTD", "zstd"))
            with open(probe, "wb") as f:
                subprocess.run([str(zstd), "-d", "-c", str(src)], stdout=f, check=True, timeout=600)
        else:
            shutil.copyfile(src, probe)
    return dict(files=len(items), bytes=total, seconds=round(time.time() - t0, 1)), probe


def fa3_dir():
    """The frozen FA3 kernel on a Hopper card (the kernel the base was trained with), else None (SDPA)."""
    if LOCAL:
        return None
    st = Path(E.get("KIT_HOME", "/kit")) / "state"
    rec = st / "fa3.json"
    if not rec.exists():
        raise SystemExit("FA3: the env pack did not record a kernel (state/fa3.json missing)")
    fa3 = json.loads(rec.read_text())
    want = ("kernels-community/flash-attn3", setting("RL_FA3_REVISION", ""), setting("RL_FA3_VARIANT", ""))
    if (fa3.get("repo"), fa3.get("revision"), fa3.get("variant")) != want:
        raise SystemExit(f"FA3: runtime kernel {fa3} differs from the frozen one {want}")
    return str(st / "fa3-variant")


# ------------------------------------------------------------------ the trainer
SETTINGS = {   # RLConfig field: (job.json env key, type)
    "steps": ("RL_STEPS", int), "prompts_per_step": ("RL_PROMPTS", int), "samples_per_prompt": ("RL_SAMPLES", int),
    "lr": ("RL_LR", float), "kl_coef": ("RL_KL", float), "eval_every": ("RL_EVAL_EVERY", int),
    "save_every": ("RL_SAVE_EVERY", int), "max_prompt": ("RL_MAX_PROMPT", int),
    "max_new_think": ("RL_MAX_NEW_THINK", int), "eval_max_new_think": ("RL_MAX_NEW_THINK", int),
    "max_new_no_think": ("RL_MAX_NEW_NO_THINK", int), "sample_rows": ("RL_SAMPLE_ROWS", int),
    "micro_tokens": ("RL_MICRO_TOKENS", int), "minibatches": ("RL_MINIBATCHES", int), "seed": ("RL_SEED", int),
    "temperature": ("RL_TEMPERATURE", float), "guard_after": ("RL_GUARD_AFTER", int), "cache_attn": ("RL_CACHE_ATTN", str),
}


def trainer_config():
    cfg = {"_doc": f"written by run_rl.py for {RUN} a{ATT}"}
    for field, (key, typ) in SETTINGS.items():
        if setting(key, None) is not None:
            cfg[field] = typ(setting(key, None))
    if setting("RL_FAMILY_WEIGHTS", None):
        cfg["family_weights"] = json.loads(setting("RL_FAMILY_WEIGHTS", "{}"))
    cfg["stop_margin_s"] = STOP_MARGIN if not PRE else 300.0
    if LOCAL and E.get("RL_TEST_OVERRIDES"):
        cfg.update(json.loads(E["RL_TEST_OVERRIDES"]))
    if PRE:      # CONFIG.md "Preflight": the real batch shape for 2 steps, a tiny evaluation, one save, the reload check
        cfg.update(steps=int(E.get("KIT_MAX_STEPS", "2")), eval_every=10**6, save_every=10**6, guard_after=10**6)
    return cfg


def child_env(fa3):
    env = {k: v for k, v in E.items() if not SECRET.match(k)}          # the trainer gets no storage or HF keys
    env.update(PYTHONPATH=os.pathsep.join([str(HERE), str(HERE / "shim"), str(HERE / "trainer"), str(HERE / "common")]),
               NANOCHAT_TOKENIZER="gpt2-ctl16", TIKTOKEN_CACHE_DIR=str(HERE / "tiktoken"), PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled", NANOCHAT_BASE_DIR=str(WORK), HF_HUB_OFFLINE="1",
               RL_DEADLINE=str(DEADLINE), RL_COMMON_DIR=str(HERE / "common"), RL_TRAINER_DIR=str(HERE / "trainer"))
    if fa3:
        env["NANOCHAT_FA3_DIR"] = fa3
    return env


# ------------------------------------------------------------------ saving
class Uploader:
    """One thread: the trainer's finished saves (folders with saved.json) go up with `kit save --final`, model and meta,
    then a ready.json (run, attempt, step, sizes and SHA-256, start checkpoint), also --final; evidence files of OUT go
    up every few minutes (not final) and at the end (final). After a verified upload a save's local weights file is
    removed when more than RL_KEEP_LOCAL saves are on the disk (the copies in both stores are verified first)."""

    def __init__(self, start):
        self.q, self.done, self.failed, self.seen = queue.Queue(), [], [], {}
        self.start = start
        self.lock = threading.Lock()
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()

    def loop(self):
        while True:
            d = self.q.get()
            if d is None:
                return
            try:
                self.upload_save(Path(d))
            except Exception as exc:      # noqa: BLE001 - recorded; kit done then refuses if a final save is missing
                self.failed.append((str(d), f"{type(exc).__name__}: {exc}"))
                say(f"upload of {d} failed: {exc}")

    def upload_save(self, d):
        rec = json.loads((d / "saved.json").read_text())
        step = rec["step"]
        rel = f"a{ATT}/ckpt/step_{step:06d}"
        t0 = time.time()
        for name, (size, sha) in sorted(rec["files"].items()):
            p = d / name
            if p.stat().st_size != size or sha256(p) != sha:
                raise RuntimeError(f"{p} changed after it was saved")
            if PRE and name.endswith(".pt"):
                continue
            if not kit("save", p, "--final", "--as", f"{rel}/{name}", timeout=3600):
                raise RuntimeError(f"kit save {rel}/{name} failed")
        ready = dict(run=RUN, attempt=ATT, step=step, files=rec["files"], preflight=PRE, t=time.time(),
                     base=f"{self.start['run']} a{self.start['attempt']} step {self.start['step']}", stage="rl1")
        write_json(d / "ready.json", ready)
        if not kit("save", d / "ready.json", "--final", "--as", f"{rel}/ready.json", timeout=600):
            raise RuntimeError(f"kit save {rel}/ready.json failed")
        self.done.append(dict(step=step, rel=rel, seconds=round(time.time() - t0, 1), dir=str(d)))
        say(f"save step {step}: weights, meta and ready.json verified in both stores ({time.time() - t0:.0f} s)")
        kit("metric", "last_verified_save", step)
        Beat.tick()
        keep = int(setting("RL_KEEP_LOCAL", "2"))
        for old in self.done[:-keep] if keep > 0 else []:
            mp = Path(old["dir"]) / f"model_{old['step']:06d}.pt"
            if mp.exists():
                mp.unlink()                    # verified in HF and R2 above; frees the rented disk only

    def evidence(self, final=False):
        with self.lock:
            for p in sorted(x for x in OUT.rglob("*") if x.is_file() and "ckpt" not in x.relative_to(OUT).parts
                            and not x.name.endswith((".tmp", ".snap"))):
                st = p.stat()
                key = (st.st_mtime_ns, st.st_size)
                if self.seen.get(p) == key and not final:
                    continue
                rel = f"a{ATT}/out/{p.relative_to(OUT)}"
                if final:
                    ok = kit("save", p, "--final", "--as", rel, timeout=600)
                else:
                    snap = p.with_name(p.name + ".snap")
                    shutil.copyfile(p, snap)
                    ok = kit("save", snap, "--as", rel, timeout=600)
                    snap.unlink(missing_ok=True)
                if ok:
                    self.seen[p] = key

    def finish(self, budget):
        self.q.put(None)
        self.t.join(timeout=max(60, budget))
        return not self.t.is_alive()


# ------------------------------------------------------------------ main
def run_trainer(inputs, probe, fa3, up):
    cfgp = WORK / "rl_config.json"
    write_json(cfgp, trainer_config())
    w = inputs["weights"]
    cmd = [sys.executable, "-u", "-m", "rl.grpo", "--ckpt", str(WORK / "ckpt" / w["generation"]), "--step", str(w["step"]),
           "--tasks", str(HERE / "tasks/train.jsonl.gz"), "--heldout", str(HERE / "tasks/heldout.jsonl.gz"),
           "--heldout-n", str(2 if PRE else int(setting("RL_HELDOUT_N", "60"))), "--out", str(OUT), "--config", str(cfgp),
           "--stop-file", str(OUT / "STOP"), "--device", "cpu" if LOCAL else "cuda"]
    if probe:
        cmd += ["--probe", str(probe), "--probe-n", str(8 if PRE else int(setting("RL_PROBE_N", "64")))]
    if PRE:
        cmd.append("--preflight")
    log = (OUT / "trainer.log").open("a")
    proc = subprocess.Popen(cmd, cwd=HERE, env=child_env(fa3), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True, text=True, errors="replace")
    stop_sent, stop_at = [], DEADLINE - STOP_MARGIN

    def watch():
        last_evidence = time.time()
        while proc.poll() is None:
            if time.time() > stop_at and not stop_sent:
                stop_sent.append(True)
                (OUT / "STOP").write_text("deadline\n")
                say(f"{(DEADLINE - time.time()) / 60:.1f} min to the deadline: STOP requested (the trainer saves and ends)")
            if time.time() > DEADLINE - KILL_MARGIN:
                say(f"{KILL_MARGIN / 60:.1f} min to the deadline and the trainer is still running: stopping it")
                os.killpg(proc.pid, signal.SIGTERM)
                return
            if time.time() - last_evidence > 300:
                last_evidence = time.time()
                up.evidence()
            time.sleep(0.5 if LOCAL else 5)
    threading.Thread(target=watch, daemon=True).start()
    for line in proc.stdout:
        log.write(line)
        log.flush()
        sys.stdout.write(line)
        sys.stdout.flush()
        m = STEP.match(line)
        if m:
            Beat.to(int(m.group(1)))
            if int(m.group(1)) == 1:
                kit("phase", "train", "--stall-min", setting("RL_TRAIN_STALL_MIN", "20"))
            if int(m.group(1)) in (1, 2):
                kit("metric", "peak_mem_gb", m.group(4), timeout=30)
            continue
        s = SAVED.match(line)
        if s:
            d = Path(s.group(1))
            if (d / "saved.json").exists():
                up.q.put(str(d))
            continue
        ev = EVENT.match(line)
        if ev:
            Beat.tick()
            threading.Thread(target=up.evidence, daemon=True).start()
    rc = proc.wait()
    log.close()
    return rc


def main():
    if LOCAL and E.get("KIT_HOME"):
        raise SystemExit("RL_LOCAL=1 is not for a kit machine")
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"run {RUN} a{ATT} preflight={PRE} local={LOCAL} deadline in "
        f"{(DEADLINE - time.time()) / 60 if math.isfinite(DEADLINE) else float('inf'):.0f} min")
    inputs = json.loads((HERE / "inputs.json").read_text())
    if inputs.get("run") not in (None, JOB["run"]):
        raise SystemExit("inputs.json was written for another run name")
    if not inputs.get("weights"):
        raise SystemExit("inputs.json names no start checkpoint: run mirror.py when the SFT save exists")
    kit("phase", "fetch", "--stall-min", setting("RL_FETCH_STALL_MIN", "25"))
    up = Uploader(inputs["weights"])
    fetched, probe = fetch(inputs)
    fa3 = fa3_dir()
    write_json(OUT / "driver.json", dict(run=RUN, attempt=ATT, preflight=PRE, fetched=fetched, fa3=fa3,
                                         start=inputs["weights"], config=trainer_config()))
    kit("phase", "prepare", "--stall-min", setting("RL_PREPARE_STALL_MIN", "30"))   # load, the start evaluation
    rc = run_trainer(inputs, probe, fa3, up)
    kit("phase", "upload", "--stall-min", 45)
    left = DEADLINE - time.time()
    uploads_done = up.finish(left - 180 if math.isfinite(left) else 7200)
    res_path = OUT / "rl_result.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else None
    v = verdict.assess(res, OUT, preflight=PRE, saves_verified=[d["step"] for d in up.done], upload_failures=up.failed,
                       trainer_rc=rc, uploads_finished=uploads_done, gap_max=float(setting("RL_PF_GAP_MAX", "0.05")),
                       planned_steps=trainer_config().get("steps"))
    if PRE and v.get("step_seconds"):
        per = sum(v["step_seconds"]) / len(v["step_seconds"])
        steps = int(setting("RL_STEPS", "500"))
        v["projection"] = {"seconds_per_step": round(per, 1), "steps": steps, "train_minutes": round(per * steps / 60, 1)}
    (OUT / "RESULT.md").write_text(verdict.report(v, res))
    write_json(OUT / "verdict.json", v)
    say(f"VERDICT {v['verdict']}: {v['why']}")
    kit("metric", "verdict", v["verdict"])
    up.evidence(final=True)
    Beat.tick()
    if rc != 0 or res is None:
        raise SystemExit(f"the trainer exited {rc} without a result: evidence saved, no kit done")
    if PRE and v["verdict"] != "PREFLIGHT_PASS":
        say("preflight did not pass: no kit done")
        return 1
    if not uploads_done or up.failed:
        say("a save did not finish uploading: no kit done (the machine holds for rescue)")
        return 1
    kit("done", strict=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
