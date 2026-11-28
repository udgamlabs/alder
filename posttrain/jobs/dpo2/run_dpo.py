"""dpo2 on-box driver: Alder Step 7 two-stage (Stage A pure-NLL micro-SFT -> Stage B light DPO) + RL retention gate."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verdict  # noqa: E402

E = dict(os.environ)
PRE = E.get("KIT_PREFLIGHT") == "1"
RUN, ATT = E.get("KIT_RUN", "dpo2"), int(E.get("KIT_ATTEMPT", "1"))
JOB = json.loads((HERE / "job.json").read_text())
CFG = JOB.get("env", {})
WORK = Path(E.get("DPO_WORK", HERE / "work")).resolve()
OUT = WORK / "out"
SECRET = re.compile(r"^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGINGFACE_HUB_TOKEN|KIT_R2_|AWS_|KIT_NTFY|KIT_.*_URL)")
STEP_RE = re.compile(r"^(?:SFT_)?STEP (\d+)/(\d+) .* mem ([0-9.]+)GB")
SAVED_RE = re.compile(r"^SAVED (\S+)")


def setting(k, default):
    return E.get(k, CFG.get(k, default))


def say(msg):
    print(f"[dpo2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def kit(*args, timeout=180, strict=False):
    try:
        r = subprocess.run(["kit", *map(str, args)], timeout=timeout)
        if strict and r.returncode:
            raise RuntimeError(f"kit {args[0]} failed ({r.returncode})")
        return r.returncode == 0
    except (subprocess.TimeoutExpired, OSError) as exc:
        if strict:
            raise
        say(f"kit {args[0]}: {type(exc).__name__} (ignored)")
        return False


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def fetch(inputs):
    sys.path.insert(0, str(Path(E.get("KIT_HOME", "/kit")) / "onbox"))
    import transfers
    s3 = transfers.client()
    prefix = f"launchkit/runs/{RUN}/inputs"
    w = inputs["weights"]
    t0 = time.time()
    for name, (size, sha) in sorted(w["files"].items()):
        rel = f"weights/{w['generation']}/{name}"
        path = WORK / "ckpt" / w["generation"] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not (path.exists() and path.stat().st_size == size):
            for attempt in range(1, 5):
                try:
                    transfers.download_verified(s3, E["KIT_R2_BUCKET"], f"{prefix}/{rel}", size, sha, path, lambda n: None,
                                                int(setting("DPO_PICKUP_STREAMS", "16")))
                    break
                except Exception as exc:  # noqa: BLE001
                    if attempt == 4:
                        raise
                    say(f"download retry {attempt}/4 for {rel}: {exc}")
                    time.sleep(5 * attempt)
        if path.stat().st_size != size or sha256(path) != sha:
            raise SystemExit(f"INPUT mismatch: {rel}")
        say(f"input {rel}: {size:,} bytes, sha256 checked ({time.time() - t0:.0f} s)")
    for name, (size, sha) in sorted(inputs["data"].items()):
        p = HERE / "data" / name
        if not p.exists() or p.stat().st_size != size or sha256(p) != sha:
            raise SystemExit(f"INPUT mismatch: data/{name}")
        say(f"data/{name}: {size:,} bytes, sha256 checked")


def fa3_dir():
    st = Path(E.get("KIT_HOME", "/kit")) / "state"
    rec = st / "fa3.json"
    if not rec.exists():
        raise SystemExit("FA3: state/fa3.json missing")
    fa3 = json.loads(rec.read_text())
    want = ("kernels-community/flash-attn3", setting("DPO_FA3_REVISION", ""), setting("DPO_FA3_VARIANT", ""))
    if (fa3.get("repo"), fa3.get("revision"), fa3.get("variant")) != want:
        raise SystemExit(f"FA3 mismatch: {fa3} vs {want}")
    return str(st / "fa3-variant")


def child_env(fa3):
    env = {k: v for k, v in E.items() if not SECRET.match(k)}
    env.update(
        PYTHONPATH=os.pathsep.join([str(HERE), str(HERE / "shim"), str(HERE / "trainer"), str(HERE / "common")]),
        NANOCHAT_TOKENIZER="gpt2-ctl16",
        TIKTOKEN_CACHE_DIR=str(HERE / "tiktoken"),
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="disabled",
        NANOCHAT_BASE_DIR=str(WORK),
        HF_HUB_OFFLINE="1",
        DPO_COMMON_DIR=str(HERE / "common"),
        DPO_TRAINER_DIR=str(HERE / "trainer"),
    )
    if fa3:
        env["NANOCHAT_FA3_DIR"] = fa3
    return env


def save_r2_dual_fast(path, rel, rel_bak, size, sha):
    """Upload Copy #1 with full re-download SHA-256 verification, then create Copy #2 via server-side R2 copy (~30s)."""
    sys.path.insert(0, str(Path(E.get("KIT_HOME", "/kit")) / "onbox"))
    import kitbox
    ok, how, attempts = kitbox.save_r2(str(path), rel, sha, final=True)
    if not ok:
        raise RuntimeError(f"R2 verified save failed for {rel}: {how} (attempts={attempts})")
    say(f"R2 copy #1 verified {rel}: {how} (attempts={attempts})")
    s3 = kitbox.s3()
    bucket = E["KIT_R2_BUCKET"]
    src_key = f"{kitbox.SAVE_PFX}/{rel}"
    dst_key = f"{kitbox.SAVE_PFX}/{rel_bak}"
    t0 = time.time()
    s3.copy({"Bucket": bucket, "Key": src_key}, bucket, dst_key)
    hd = s3.head_object(Bucket=bucket, Key=dst_key)
    if hd["ContentLength"] != size:
        raise RuntimeError(f"R2 server-side backup size mismatch for {rel_bak}")
    say(f"R2 copy #2 server-side verified {rel_bak} in {time.time() - t0:.1f}s")


def upload_save(d, start):
    rec = json.loads((d / "saved.json").read_text())
    step = rec["step"]
    rel = f"a{ATT}/ckpt/step_{step:06d}"
    rel_bak = f"a{ATT}/ckpt_backup/step_{step:06d}"
    for name, (size, sha) in sorted(rec["files"].items()):
        p = d / name
        if p.stat().st_size != size or sha256(p) != sha:
            raise RuntimeError(f"{p} changed after save")
        if PRE and name.endswith(".pt"):
            continue
        if name.endswith(".pt"):
            save_r2_dual_fast(p, f"{rel}/{name}", f"{rel_bak}/{name}", size, sha)
        else:
            if not kit("save", p, "--final", "--as", f"{rel}/{name}", timeout=3600):
                raise RuntimeError(f"kit save {rel}/{name} failed")
    ready = dict(run=RUN, attempt=ATT, step=step, files=rec["files"], preflight=PRE, t=time.time(),
                 base=f"{start['run']} a{start['attempt']} step {start['step']}", stage="dpo2",
                 storage="r2-dual-fast", backup_rel=rel_bak if not PRE else None)
    write_json(d / "ready.json", ready)
    if not kit("save", d / "ready.json", "--final", "--as", f"{rel}/ready.json", timeout=600):
        raise RuntimeError(f"kit save {rel}/ready.json failed")
    return step


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((HERE / "inputs.json").read_text())
    kit("phase", "fetch", "--stall-min", 20)
    fetch(inputs)
    fa3 = fa3_dir()

    pf_steps = int(E.get("KIT_MAX_STEPS", "2"))
    cfg = {
        "sft_epochs": int(setting("DPO_SFT_EPOCHS", "2")),
        "sft_max_steps": pf_steps if PRE else 0,
        "sft_lr": float(setting("DPO_SFT_LR", "1.5e-5")),
        "sft_replay_oasst2": int(setting("DPO_SFT_REPLAY_OASST2", "500")),
        "epochs": int(setting("DPO_EPOCHS", "1")),
        "max_steps": pf_steps if PRE else 0,
        "batch_size": int(setting("DPO_BATCH_SIZE", "32")),
        "lr": float(setting("DPO_LR", "1e-6")),
        "beta": float(setting("DPO_BETA", "0.1")),
        "nll_coef": float(setting("DPO_NLL_COEF", "0.15")),
        "max_tokens": int(setting("DPO_MAX_TOKENS", "1536")),
        "eval_every": 10**6 if PRE else int(setting("DPO_EVAL_EVERY", "25")),
        "guard_kl": float(setting("DPO_GUARD_KL", "0.35")),
        "rl_heldout_per_family": 2 if PRE else int(setting("DPO_RL_HELDOUT_PER_FAMILY", "20")),
        "seed": int(setting("DPO_SEED", "20261128")),
        "run_identity_eval": True,
    }
    cfgp = WORK / "dpo_config.json"
    write_json(cfgp, cfg)

    w = inputs["weights"]
    cmd = [
        sys.executable, "-u", "-m", "dpo.dpo_train",
        "--ckpt", str(WORK / "ckpt" / w["generation"]),
        "--step", str(w["step"]),
        "--train", str(HERE / "data/train.jsonl.gz"),
        "--val", str(HERE / "data/val.jsonl.gz"),
        "--rl-heldout", str(HERE / "data/rl_heldout.jsonl.gz"),
        "--out", str(OUT),
        "--config", str(cfgp),
        "--device", "cuda",
    ]
    kit("phase", "train", "--stall-min", 20)
    saved_dirs = []
    beat_n = 0
    log = (OUT / "trainer.log").open("a")
    proc = subprocess.Popen(cmd, cwd=HERE, env=child_env(fa3), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace")
    for line in proc.stdout:
        log.write(line)
        log.flush()
        sys.stdout.write(line)
        sys.stdout.flush()
        m = STEP_RE.match(line)
        if m:
            beat_n += 1
            kit("beat", beat_n, timeout=30)
            kit("metric", "peak_mem_gb", m.group(3), timeout=30)
        s = SAVED_RE.match(line)
        if s:
            saved_dirs.append(Path(s.group(1)))
    rc = proc.wait()
    log.close()

    kit("phase", "upload", "--stall-min", 30)
    saves_verified, upload_failures = [], []
    for d in saved_dirs:
        try:
            saves_verified.append(upload_save(d, w))
        except Exception as exc:  # noqa: BLE001
            upload_failures.append((str(d), str(exc)))

    res_path = OUT / "dpo_result.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else None
    v = verdict.assess(res, preflight=PRE, saves_verified=saves_verified, upload_failures=upload_failures, trainer_rc=rc)
    write_json(OUT / "verdict.json", v)
    say(f"VERDICT {v['verdict']}: {v['why']}")
    kit("metric", "verdict", v["verdict"])

    for p in sorted(x for x in OUT.rglob("*") if x.is_file() and "ckpt" not in x.relative_to(OUT).parts):
        rel = f"a{ATT}/out/{p.relative_to(OUT)}"
        kit("save", p, "--final", "--as", rel, timeout=600)

    if rc != 0 or res is None or upload_failures or (PRE and v["verdict"] != "PREFLIGHT_PASS"):
        return 1
    kit("done", strict=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
