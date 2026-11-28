"""sft1 on-box driver: Alder's first SFT run (posttrain/sft/sft_train.py) on one GPU, under the launch kit.

    python run_sft.py                         # on the kit machine (job.json cmd)
    SFT_LOCAL=1 SFT_LOCAL_INPUTS=DIR ... python run_sft.py   # tests: inputs copied from DIR, a stand-in kit on PATH

Order (CONFIG.md): every input of inputs.json fetched and SHA-256 checked in full (weights of update 12,100, the SFT data
files, the data manifest); the frozen FA3 kernel checked; the trainer started as a child process (no storage or HF keys
in its environment) with a config written here; its saves uploaded through `kit save --final` as they appear (training
goes on meanwhile), each followed by a ready.json; evidence uploaded as it goes; a STOP file STOP_MARGIN before the
deadline; the verdict (verdict.py) written to RESULT.md; `kit done`.

A valid negative result (gate miss, unstable, a failed success test) still ends with `kit done` in a real run: the money
stops and the evidence is kept. In preflight only a COMPLETE run with the gate passed calls `kit done`, so a broken
preflight never PASSes. Setup errors (a hash, the kernel, a crashed trainer) fail the job after saving the evidence.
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
LOCAL = E.get("SFT_LOCAL") == "1"
PRE = E.get("KIT_PREFLIGHT") == "1"
RUN, ATT = E.get("KIT_RUN", "local"), int(E.get("KIT_ATTEMPT", "1"))
JOB = json.loads((HERE / "job.json").read_text())
CFG = JOB.get("env", {})
WORK = Path(E.get("SFT_WORK", HERE / "work")).resolve()
OUT = WORK / "out"
DEADLINE = float(E.get("KIT_DEADLINE", "inf"))
SECRET = re.compile(r"^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGINGFACE_HUB_TOKEN|KIT_R2_|AWS_|KIT_NTFY|KIT_.*_URL)")
STEP = re.compile(r"^step (\d+)/(\d+) \| loss (\S+) .*\| mem ([0-9.]+)GB")
EVENT = re.compile(r"^\[sft \d\d:\d\d:\d\d\] (\w+)")


def setting(k, default):
    return E.get(k, CFG.get(k, default))


STOP_MARGIN = 60 * float(setting("SFT_STOP_MARGIN_MIN", "20"))
INPUTS = Path(E["SFT_INPUTS"]) if LOCAL and E.get("SFT_INPUTS") else HERE / "inputs.json"     # tests only
GATE = Path(E["SFT_GATE"]) if LOCAL and E.get("SFT_GATE") else HERE / "gate.json"


def say(msg):
    print(f"[sft1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    """Watchdog steps: the trainer's update number while it trains, then one more for every finished piece after it
    (always rising, and at least KIT_MAX_STEPS at the end of a preflight)."""
    step = 0
    lock = threading.Lock()

    @classmethod
    def to(cls, n, loss=None):
        with cls.lock:
            if n <= cls.step:
                return
            cls.step = n
        kit("beat", n, *(["--loss", f"{loss:.4f}"] if loss is not None and math.isfinite(loss) else []), timeout=30)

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
    """Every file of inputs.json into WORK, size and SHA-256 checked in full on disk before anything is used."""
    s3 = None if LOCAL else storage()
    prefix = f"launchkit/runs/{RUN}/inputs"
    w = inputs["weights"]
    items = [(f"weights/{w['generation']}/{n}", WORK / "ckpt" / w["generation"] / n, size, sha)
             for n, (size, sha) in sorted(w["files"].items())]
    d = inputs["data"]
    items.append(("data/manifest.json", WORK / "data" / "manifest.json", d["manifest"][0], d["manifest"][1]))
    items += [(f"data/{f['name']}", WORK / "data" / f["name"], f["bytes"], f["sha256"]) for f in d["files"]]
    t0, total = time.time(), 0
    for rel, path, size, sha in items:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not (path.exists() and path.stat().st_size == size):
            if LOCAL:
                shutil.copyfile(Path(E["SFT_LOCAL_INPUTS"]) / rel, path)
            else:
                import transfers
                transfers.download_verified(s3, E["KIT_R2_BUCKET"], f"{prefix}/{rel}", size, sha, path, lambda n: None,
                                            int(setting("SFT_PICKUP_STREAMS", "16")))
        if path.stat().st_size != size or sha256(path) != sha:
            raise SystemExit(f"INPUT: {rel} is missing or differs from its recorded size and SHA-256")
        total += size
        say(f"input {rel}: {size:,} bytes, sha256 checked ({time.time() - t0:.0f} s)")
    m = json.loads((WORK / "data" / "manifest.json").read_text())
    names = {f["name"] for f in d["files"]}
    listed = {n for n, *_ in _manifest_files(m)}
    if names != listed:
        raise SystemExit(f"INPUT: inputs.json data files differ from the manifest: {sorted(names ^ listed)[:5]}")
    say(f"inputs: {len(items)} files, {total / 1e9:.2f} GB in {time.time() - t0:.0f} s")
    return dict(files=len(items), bytes=total, seconds=round(time.time() - t0, 1))


def _manifest_files(m):
    sys.path.insert(0, str(HERE / "posttrain/sft"))
    import manifest
    return manifest.manifest_files(m)


def fa3_dir():
    """The frozen FA3 kernel on a Hopper card (the kernel the base was trained and checked with), else None (SDPA)."""
    if LOCAL:
        return None
    st = Path(E.get("KIT_HOME", "/kit")) / "state"
    rec = st / "fa3.json"
    if not rec.exists():
        raise SystemExit("FA3: the env pack did not record a kernel (state/fa3.json missing)")
    fa3 = json.loads(rec.read_text())
    want = ("kernels-community/flash-attn3", setting("SFT_FA3_REVISION", ""), setting("SFT_FA3_VARIANT", ""))
    if (fa3.get("repo"), fa3.get("revision"), fa3.get("variant")) != want:
        raise SystemExit(f"FA3: runtime kernel {fa3} differs from the frozen one {want}")
    return str(st / "fa3-variant")


# ------------------------------------------------------------------ the trainer
def trainer_config(inputs):
    w, d = inputs["weights"], inputs["data"]
    gate = json.loads(GATE.read_text())
    data_dir = WORK / "data"
    cfg = dict(
        out=str(OUT), base_dir=str(WORK / "ckpt" / w["generation"]), base_step=int(w["step"]),
        train_files=[str(data_dir / f["name"]) for f in d["files"] if f["split"] == "train"],
        val_files=[str(data_dir / f["name"]) for f in d["files"] if f["split"] == "val"],
        panel_dir=str(HERE / "panel"), gate=dict(gate[str(w["step"])], tol=gate["tol"]),
        samples=str(HERE / "posttrain/sft/samples.json"), device="cuda", compile=True, require_fa3=not LOCAL,
        seq=2048, device_batch=int(setting("SFT_DEVICE_BATCH", "8")), batch_tokens=int(setting("SFT_BATCH_TOKENS", "524288")),
        peak=float(setting("SFT_PEAK", "0.3")), warmup_frac=float(setting("SFT_WARMUP_FRAC", "0.05")),
        warmdown_frac=float(setting("SFT_WARMDOWN_FRAC", "0.5")), epochs=int(setting("SFT_EPOCHS", "1")),
        max_steps=int(setting("SFT_MAX_STEPS", "0")) or None, evals=int(setting("SFT_EVALS", "6")),
        leak_pairs=int(setting("SFT_LEAK_PAIRS", "48")),
        val_rows=int(setting("SFT_VAL_ROWS", "256")), milestones=json.loads(setting("SFT_MILESTONES", "[0.5]")),
        seed=int(setting("SFT_SEED", "1")), workers=max(1, min(16, int(E.get("KIT_CPUS", "4")) - 1)),
        stop_file=str(OUT / "STOP"), mem_fraction=float(E.get("KIT_MEM_FRACTION") or 0),
        deadline=(DEADLINE - STOP_MARGIN) if math.isfinite(DEADLINE) else None,
        data_id=dict(manifest_sha256=d["manifest"][1], prefix=d["source_prefix"]), job=f"{RUN} a{ATT}",
        expected_rows={s: (sum(f["rows"] for f in d["files"] if f["split"] == s)            # the reader must see every row
                           if all(isinstance(f.get("rows"), int) for f in d["files"]) else None) for s in ("train", "val")})
    if PRE:      # CONFIG.md "Preflight": 2 updates on the real weights and data, the token-row report, a sample, a save
        cfg.update(steps=int(E.get("KIT_MAX_STEPS", "2")), evals=1, sample_limit=None, max_new=48, milestones=[],
                   val_rows=32, panel_end=False, deadline=None, leak_pairs=8,      # every prompt path once, short
                   max_new_final_think=64)                                         # the final evaluation's longer path
    if LOCAL and E.get("SFT_TEST_OVERRIDES"):
        cfg.update(json.loads(E["SFT_TEST_OVERRIDES"]))
    return cfg


def child_env(fa3):
    env = {k: v for k, v in E.items() if not SECRET.match(k)}          # the trainer gets no storage or HF keys
    env.update(PYTHONPATH=os.pathsep.join([str(HERE / "shim"), str(HERE / "trainer"), str(HERE / "posttrain/common"),
                                           str(HERE / "posttrain/sft")]),
               NANOCHAT_TOKENIZER="gpt2-ctl16", TIKTOKEN_CACHE_DIR=str(HERE / "tiktoken"), PYTHONUNBUFFERED="1",
               TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled", NANOCHAT_BASE_DIR=str(WORK), HF_HUB_OFFLINE="1",
               SFT_ZSTD=str(Path(E.get("KIT_HOME", "/kit")) / "onbox/zstd") if not LOCAL else E.get("SFT_ZSTD", ""))
    if fa3:
        env["NANOCHAT_FA3_DIR"] = fa3
    return env


# ------------------------------------------------------------------ saving
class Uploader:
    """One thread: the trainer's finished saves (folders with saved.json) go up with `kit save --final`, model and meta,
    then a ready.json (run, attempt, step, sizes and SHA-256) also --final; evidence files of OUT go up (not final)
    every few minutes and at the end (final)."""

    def __init__(self):
        self.q, self.done, self.failed, self.seen = queue.Queue(), [], [], {}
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
            if not kit("save", p, "--final", "--as", f"{rel}/{name}", timeout=3600):
                raise RuntimeError(f"kit save {rel}/{name} failed")
        ready = dict(run=RUN, attempt=ATT, step=step, files=rec["files"], base="main-branch-a update 12100",
                     preflight=PRE, t=time.time())
        write_json(d / "ready.json", ready)
        if not kit("save", d / "ready.json", "--final", "--as", f"{rel}/ready.json", timeout=600):
            raise RuntimeError(f"kit save {rel}/ready.json failed")
        self.done.append(dict(step=step, rel=rel, seconds=round(time.time() - t0, 1)))
        say(f"save step {step}: weights, meta and ready.json verified in both stores ({time.time() - t0:.0f} s)")
        kit("metric", "last_verified_save", step)
        Beat.tick()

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
def run_trainer(cfg, fa3, up):
    write_json(WORK / "sft_config.json", cfg)
    log = (OUT / "trainer.log").open("a")
    proc = subprocess.Popen([sys.executable, "-u", str(HERE / "posttrain/sft/sft_train.py"), "--config", str(WORK / "sft_config.json")],
                            cwd=HERE, env=child_env(fa3), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True, text=True, errors="replace")
    stop_sent, stop_at = [], DEADLINE - STOP_MARGIN

    def watch():
        last_evidence = time.time()
        while proc.poll() is None:
            if time.time() > stop_at and not stop_sent:
                stop_sent.append(True)
                (OUT / "STOP").write_text("deadline\n")
                say(f"{(DEADLINE - time.time()) / 60:.1f} min to the deadline: STOP requested (the trainer saves and ends)")
            if time.time() > DEADLINE - 4 * 60:
                say("4 min to the deadline and the trainer is still running: stopping it")
                os.killpg(proc.pid, signal.SIGTERM)
                return
            if time.time() - last_evidence > 300:
                last_evidence = time.time()
                up.evidence()
            time.sleep(0.5 if LOCAL else 5)
    threading.Thread(target=watch, daemon=True).start()
    queued = set()
    for line in proc.stdout:
        log.write(line)
        log.flush()
        sys.stdout.write(line)
        sys.stdout.flush()
        m = STEP.match(line)
        if m:
            Beat.to(int(m.group(1)), float(m.group(3)))
            if int(m.group(1)) == 1:
                kit("phase", "train", "--stall-min", setting("SFT_TRAIN_STALL_MIN", "20"))
            kit("metric", "peak_mem_gb", m.group(4), timeout=30) if int(m.group(1)) in (1, 2) else None
            continue
        ev = EVENT.match(line)
        if ev and ev.group(1) == "save":
            for d in sorted((OUT / "ckpt").glob("step_*")):
                if (d / "saved.json").exists() and d.name not in queued:
                    queued.add(d.name)
                    up.q.put(str(d))
        elif ev and ev.group(1) in ("eval", "panel_gate", "token_rows", "data"):
            threading.Thread(target=up.evidence, daemon=True).start()
    rc = proc.wait()
    log.close()
    return rc


def main():
    if LOCAL and E.get("KIT_HOME"):
        raise SystemExit("SFT_LOCAL=1 is not for a kit machine")
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"run {RUN} a{ATT} preflight={PRE} local={LOCAL} deadline in "
        f"{(DEADLINE - time.time()) / 60 if math.isfinite(DEADLINE) else float('inf'):.0f} min")
    inputs = json.loads(INPUTS.read_text())
    if inputs.get("run") not in (None, JOB["run"]):
        raise SystemExit("inputs.json was written for another run name")
    kit("phase", "fetch", "--stall-min", setting("SFT_FETCH_STALL_MIN", "25"))
    up = Uploader()
    fetched = fetch(inputs)
    fa3 = fa3_dir()
    cfg = trainer_config(inputs)
    write_json(OUT / "driver.json", dict(run=RUN, attempt=ATT, preflight=PRE, fetched=fetched, fa3=fa3,
                                         config={k: v for k, v in cfg.items() if k != "gate"}))
    kit("phase", "prepare", "--stall-min", setting("SFT_PREPARE_STALL_MIN", "30"))   # render, load, panel, samples, compile
    rc = run_trainer(cfg, fa3, up)
    kit("phase", "upload", "--stall-min", 45)
    left = DEADLINE - time.time()
    uploads_done = up.finish(left - 180 if math.isfinite(left) else 7200)
    res_path = OUT / "result.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else None
    v = verdict.assess(res, preflight=PRE, saves_verified=[d["step"] for d in up.done], upload_failures=up.failed,
                       trainer_rc=rc, uploads_finished=uploads_done)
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
