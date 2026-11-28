"""aldereval3 on-box driver: downloads base + dpo2 weights from R2, runs eval_bench.py (online HF datasets only for public benchmarks), saves report + CHAT.md."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = dict(os.environ)
PRE = E.get("KIT_PREFLIGHT") == "1"
RUN, ATT = E.get("KIT_RUN", "aldereval3"), int(E.get("KIT_ATTEMPT", "1"))
JOB = json.loads((HERE / "job.json").read_text())
CFG = JOB.get("env", {})
WORK = Path(E.get("EVAL_WORK", HERE / "work")).resolve()
OUT = WORK / "out"
SECRET = re.compile(r"^(KIT_R2_|AWS_|KIT_NTFY|KIT_.*_URL)")


def setting(k, default):
    return E.get(k, CFG.get(k, default))


def say(msg):
    print(f"[aldereval3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


def fetch_ckpt(s3, prefix, tag, info):
    t0 = time.time()
    d = WORK / "ckpt" / tag
    d.mkdir(parents=True, exist_ok=True)
    for name, (size, sha) in sorted(info["files"].items()):
        rel = f"weights/{tag}/{name}"
        path = d / name
        if not (path.exists() and path.stat().st_size == size):
            import transfers
            for attempt in range(1, 5):
                try:
                    transfers.download_verified(s3, E["KIT_R2_BUCKET"], f"{prefix}/{rel}", size, sha, path, lambda n: None,
                                                int(setting("EVAL_PICKUP_STREAMS", "16")))
                    break
                except Exception as exc:  # noqa: BLE001
                    if attempt == 4:
                        raise
                    say(f"retry {attempt}/4 {rel}: {exc}")
                    time.sleep(5 * attempt)
        if path.stat().st_size != size or sha256(path) != sha:
            raise SystemExit(f"INPUT mismatch: {rel}")
        say(f"input {rel}: {size:,} bytes, sha256 checked ({time.time() - t0:.0f}s)")
    return d


def fa3_dir():
    st = Path(E.get("KIT_HOME", "/kit")) / "state"
    rec = st / "fa3.json"
    if not rec.exists():
        raise SystemExit("FA3: state/fa3.json missing")
    fa3 = json.loads(rec.read_text())
    want = ("kernels-community/flash-attn3", setting("EVAL_FA3_REVISION", ""), setting("EVAL_FA3_VARIANT", ""))
    if (fa3.get("repo"), fa3.get("revision"), fa3.get("variant")) != want:
        raise SystemExit(f"FA3 mismatch: {fa3} vs {want}")
    return str(st / "fa3-variant")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = json.loads((HERE / "inputs.json").read_text())
    kit("phase", "fetch", "--stall-min", 25)
    sys.path.insert(0, str(Path(E.get("KIT_HOME", "/kit")) / "onbox"))
    import transfers
    s3 = transfers.client()
    pfx = f"launchkit/runs/{RUN}/inputs"
    base_dir = fetch_ckpt(s3, pfx, "base", inputs["base"])
    fin_dir = fetch_ckpt(s3, pfx, "final", inputs["final"])
    fa3 = fa3_dir()

    env = {k: v for k, v in E.items() if not SECRET.match(k)}
    env.update(
        PYTHONPATH=os.pathsep.join([str(HERE), str(HERE / "shim"), str(HERE / "trainer"), str(HERE / "common")]),
        NANOCHAT_TOKENIZER="gpt2-ctl16",
        TIKTOKEN_CACHE_DIR=str(HERE / "tiktoken"),
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="disabled",
        NANOCHAT_BASE_DIR=str(WORK),
        NANOCHAT_FA3_DIR=fa3,
        HF_HOME=str(WORK / "hf_cache"),
    )
    cmd = [
        sys.executable, "-u", str(HERE / "eval_bench.py"),
        "--base-ckpt", str(base_dir), "--base-step", str(inputs["base"]["step"]),
        "--final-ckpt", str(fin_dir), "--final-step", str(inputs["final"]["step"]),
        "--rl-heldout", str(HERE / "data/rl_heldout.jsonl.gz"),
        "--chat-prompts", str(HERE / "data/chat_prompts.json"),
        "--out", str(OUT),
    ]
    if PRE:
        cmd.append("--preflight")

    kit("phase", "eval", "--stall-min", 25)
    beat_n = 0
    proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    log = (OUT / "eval.log").open("a")
    for line in proc.stdout:
        log.write(line)
        log.flush()
        sys.stdout.write(line)
        sys.stdout.flush()
        if any(k in line for k in ("BASE ", "FINAL ", "ALL BENCHMARKS")):
            beat_n += 1
            kit("beat", beat_n, timeout=30)
    rc = proc.wait()
    log.close()

    kit("phase", "upload", "--stall-min", 15)
    for p in sorted(x for x in OUT.rglob("*") if x.is_file()):
        rel = f"a{ATT}/out/{p.relative_to(OUT)}"
        kit("save", p, "--final", "--as", rel, timeout=600)
    if rc != 0 or not (OUT / "benchmark_report.json").exists():
        return 1
    kit("done", strict=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
