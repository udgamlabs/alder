"""sft2 on-box 8-GPU driver: Alder 32K Long-Context Instruction & Reasoning SFT under launchkit."""
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = dict(os.environ)
PRE = E.get("KIT_PREFLIGHT") == "1"
RUN = E.get("KIT_RUN", "sft2")
ATT = int(E.get("KIT_ATTEMPT", "1"))
JOB = json.loads((HERE / "job.json").read_text())
CFG = JOB.get("env", {})
WORK = Path(E.get("SFT2_WORK", HERE / "work")).resolve()
OUT = WORK / "out"
DEADLINE = float(E.get("KIT_DEADLINE", "inf"))
SECRET = re.compile(r"^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGINGFACE_HUB_TOKEN|KIT_R2_|AWS_|KIT_NTFY|KIT_.*_URL)")


def setting(k, default):
    return E.get(k, CFG.get(k, default))


def say(msg):
    print(f"[sft2 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def kit(*args, timeout=600, strict=False):
    r = subprocess.run(["kit", *map(str, args)], timeout=timeout)
    if strict and r.returncode:
        raise RuntimeError(f"kit {args[0]} failed ({r.returncode})")
    return r.returncode == 0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_inputs(inputs):
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(Path(E.get("KIT_HOME", "/kit")) / "onbox"))
    import transfers
    s3 = transfers.client()
    bucket = E["KIT_R2_BUCKET"]
    prefix = f"launchkit/runs/{RUN}/inputs"
    streams = int(setting("SFT2_PICKUP_STREAMS", "16"))

    items = []
    w = inputs["weights"]
    for name, (sz, sha) in sorted(w["files"].items()):
        items.append((f"weights/{name}", WORK / "ckpt" / name, sz, sha))
    for f in inputs["data_files"]:
        items.append((f"data/{f['name']}", WORK / "data" / f["name"], f["bytes"], f["sha256"]))
    if inputs.get("val_long"):
        vl = inputs["val_long"]
        items.append(("val_long.parquet", WORK / "val_long.parquet", vl["bytes"], None))

    t0, total = time.time(), 0
    for rel, path, size, sha in items:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not (path.exists() and path.stat().st_size == size):
            for dl_try in range(4):
                try:
                    if sha:
                        transfers.download_verified(s3, bucket, f"{prefix}/{rel}", size, sha, path, lambda n: None, streams)
                    else:
                        s3.download_file(bucket, f"{prefix}/{rel}", str(path))
                    break
                except Exception as exc:
                    if dl_try == 3:
                        raise
                    say(f"retry {dl_try + 1}/3 for {rel}: {exc}")
                    time.sleep(2.0 * (dl_try + 1))
        if path.stat().st_size != size or (sha and sha256(path) != sha):
            raise SystemExit(f"INPUT mismatch: {rel}")
        total += size
        say(f"fetched {rel} ({size / 1e6:.1f} MB)")
    say(f"all {len(items)} inputs verified ({total / 1e9:.2f} GB in {time.time() - t0:.0f}s)")


def fa3_dir():
    st = Path(E.get("KIT_HOME", "/kit")) / "state"
    if not (st / "fa3.json").exists():
        raise SystemExit("FA3: state/fa3.json missing in env pack")
    return str(st / "fa3-variant")


def child_env(fa3):
    env = {k: v for k, v in E.items() if not SECRET.match(k)}
    env.update(
        PYTHONPATH=os.pathsep.join([
            str(HERE / "shim"), str(HERE / "trainer"),
            str(HERE / "posttrain/common"), str(HERE / "posttrain/sft"), str(HERE / "posttrain/longctx"),
        ]),
        NANOCHAT_TOKENIZER="gpt2-ctl16",
        TIKTOKEN_CACHE_DIR=str(HERE / "tiktoken"),
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="disabled",
        NANOCHAT_BASE_DIR=str(WORK),
        HF_HUB_OFFLINE="1",
        NANOCHAT_FA3_DIR=fa3,
        SFT_ZSTD=str(Path(E.get("KIT_HOME", "/kit")) / "onbox/zstd"),
    )
    return env


def main():
    if not os.getenv("KIT_RUN") or not shutil.which("kit"):
        raise SystemExit("requires a launch-kit machine")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs_file = HERE / ("inputs_pf.json" if PRE else "inputs.json")
    inputs = json.loads(inputs_file.read_text())

    kit("beat", "0")
    fetch_inputs(inputs)
    fa3 = fa3_dir()
    env = child_env(fa3)
    n_gpus = int(JOB.get("gpu_count", 8))

    train_files = [str(WORK / "data" / f["name"]) for f in inputs["data_files"] if f["split"] == "train"]
    val_files = [str(WORK / "data" / f["name"]) for f in inputs["data_files"] if f["split"] == "val"]
    val_long = str(WORK / "val_long.parquet") if inputs.get("val_long") else None

    cfg = dict(
        ckpt_dir=str(WORK / "ckpt"),
        ckpt_step=int(inputs["weights"]["step"]),
        out=str(OUT),
        train_files=train_files,
        val_files=val_files,
        seq=int(setting("SFT2_SEQ", "32768")),
        device_batch=int(setting("SFT2_DEVICE_BATCH", "1")),
        batch_tokens=int(setting("SFT2_BATCH_TOKENS", "524288")),
        peak=float(setting("SFT2_PEAK", "0.12")),
        epochs=int(setting("SFT2_EPOCHS", "1")),
        seed=int(setting("SFT2_SEED", "20261127")),
        workers=max(1, min(16, int(E.get("KIT_CPUS", "8")) - 1)),
        grad_checkpoint=True,
        fused_ce="liger",
        doc_mask=True,
        compile=False,
        require_fa3=True,
        ctl_init="gauss_mean",
        panel_dir=str(HERE / "panel"),
        panel_batch=8,
        samples=str(HERE / "posttrain/sft/samples.json"),
        val_long=val_long,
        stop_file=str(OUT / "STOP"),
        save_final=True,
    )
    if PRE:
        cfg.update(
            steps=int(E.get("KIT_MAX_STEPS", "2")),
            val_rows=8,
            sample_limit=4,
            max_new=48,
            max_new_final_think=64,
            leak_pairs=8,
            eval_lengths=[8192, 32768, 65536],
            eval_bpb_lengths=[32768],
            eval_trials_per_depth=1,
            eval_multi_trials=2,
            eval_max_docs=2,
        )

    cfg_path = WORK / "sft2_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=1))

    stop_ev = threading.Event()
    if not PRE and math.isfinite(DEADLINE):
        def _watch():
            while not stop_ev.wait(15):
                if time.time() >= DEADLINE - 10 * 60:
                    (OUT / "STOP").write_text("deadline\n")
                    say("deadline guard touched STOP")
                    return
        threading.Thread(target=_watch, daemon=True).start()

    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nproc_per_node", str(n_gpus),
        str(HERE / "posttrain/longctx/sft2_train.py"), "--config", str(cfg_path),
    ]
    say(f"launching sft2 ({'PREFLIGHT' if PRE else 'RUN'}): seq={cfg['seq']} peak={cfg['peak']} train_files={len(train_files)}")
    step_re = re.compile(r"^step (\d+)/(\d+) \| loss (\S+) .*\| mem ([0-9.]+)GB")
    peak_mem = 0.0
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        with (OUT / "trainer.log").open("w") as lf:
            for line in p.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
                m = step_re.match(line.strip())
                if m:
                    st, loss_s, mem_s = int(m.group(1)), m.group(3), float(m.group(4))
                    peak_mem = max(peak_mem, mem_s)
                    try:
                        kit("beat", str(st), "--loss", f"{float(loss_s):.4f}", timeout=30)
                    except ValueError:
                        kit("beat", str(st), timeout=30)
                    kit("metric", "peak_mem_gb", f"{peak_mem:.1f}", timeout=30)
        rc = p.wait()
    finally:
        stop_ev.set()

    if rc != 0:
        raise SystemExit(f"sft2_train exited rc={rc}")
    res = json.loads((OUT / "result.json").read_text())
    if res["status"] not in ("COMPLETE", "STOPPED"):
        raise SystemExit(f"sft2 status={res['status']}: {res.get('why')}")

    # Dual-save final checkpoint + evidence (in preflight, verify saved.json locally and upload meta+ready only to save 6.4 GB HF + 7m)
    kit("phase", "save", "--stall-min", "30")
    if res.get("saves"):
        sv = res["saves"][-1]
        sdir = Path(sv["dir"])
        saved = json.loads((sdir / "saved.json").read_text())
        target = f"a{ATT}/ckpt/step_{sv['step']:06d}"
        for fname in saved["files"]:
            if PRE and fname.endswith(".pt"):
                assert (sdir / fname).stat().st_size > 1_000_000_000, f"bad preflight ckpt size: {fname}"
                continue
            kit("save", str(sdir / fname), "--final", "--as", f"{target}/{fname}", strict=True)
        ready = dict(run=RUN, attempt=ATT, step=sv["step"], files=saved["files"], preflight=PRE, t=time.time())
        rp = sdir / "ready.json"
        rp.write_text(json.dumps(ready, indent=1))
        kit("save", str(rp), "--final", "--as", f"{target}/ready.json", strict=True)
        say(f"dual-saved {target}{' (preflight: skipped .pt upload)' if PRE else ''}")

    for p_ev in sorted(OUT.rglob("*")):
        if p_ev.is_file() and "ckpt" not in p_ev.relative_to(OUT).parts and "_packed" not in p_ev.relative_to(OUT).parts:
            kit("save", str(p_ev), "--final", "--as", f"a{ATT}/out/{p_ev.relative_to(OUT)}")
    kit("metric", "peak_mem_gb", f"{peak_mem:.1f}")
    if PRE:
        print("PREFLIGHT PASS", flush=True)
    kit("done", strict=True)


if __name__ == "__main__":
    main()
