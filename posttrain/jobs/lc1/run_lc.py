"""lc1 on-box 8-GPU driver: staged 8K -> 32K -> 64K long-context mid-training for Alder 1.59B.

Preflight (KIT_PREFLIGHT=1):
  - Fetches & verifies weights (step 12,100), lcdata1-pf shards, and 2 S3 replay shards
  - Runs 2 steps @ 8K (with base 12-file 2K panel gate 0.6720 +/- 0.001), 2 steps @ 32K, and 2 steps @ 64K
  - Runs a 1-trial 64K eval smoke + saves and dual-verifies 1 checkpoint in R2 & HF
  - Records exact [MEASURED] tok/s and peak VRAM at 8K, 32K, and 64K for sizing the full run!

Run mode (KIT_PREFLIGHT != 1):
  - Sequentially runs LC-1 (8K) -> LC-2 (32K) -> LC-3 (64K) on the same 8-GPU node
  - After each stage: evaluates 2K panel (forgetting check) + 32K/64K NIAH/multi-needle/var-track + dual-saves weights
  - Stops early if 2K panel degrades > +0.035 bpb so money is never wasted on a degraded branch
"""
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = dict(os.environ)
PRE = E.get("KIT_PREFLIGHT") == "1"
RUN = E.get("KIT_RUN", "lc1")
ATT = int(E.get("KIT_ATTEMPT", "1"))
JOB = json.loads((HERE / "job.json").read_text())
CFG = JOB.get("env", {})
WORK = Path(E.get("LC_WORK", HERE / "work")).resolve()
OUT = WORK / "out"
DEADLINE = float(E.get("KIT_DEADLINE", "inf"))
SECRET = re.compile(r"^(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGINGFACE_HUB_TOKEN|KIT_R2_|AWS_|KIT_NTFY|KIT_.*_URL)")


def setting(k, default):
    return E.get(k, CFG.get(k, default))


def say(msg):
    print(f"[lc1 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    streams = int(setting("LC_PICKUP_STREAMS", "16"))

    items = []
    w = inputs["weights"]
    for name, (sz, sha) in sorted(w["files"].items()):
        items.append((f"weights/{w['generation']}/{name}", WORK / "ckpt" / w["generation"] / name, sz, sha))
    d = inputs["lcdata"]
    items.append(("lcdata/manifest.json", WORK / "lcdata" / "manifest.json", d["manifest"][0], d["manifest"][1]))
    for f in d["files"]:
        items.append((f"lcdata/{f['name']}", WORK / "lcdata" / f["name"], f["bytes"], f["sha256"]))
    for f in inputs["replay"]["files"]:
        items.append((f"replay/{f['name']}", WORK / "replay" / f["name"], f["bytes"], f.get("sha256")))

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
    rec = st / "fa3.json"
    if not rec.exists():
        raise SystemExit("FA3: state/fa3.json missing in env pack")
    return str(st / "fa3-variant")


def child_env(fa3):
    env = {k: v for k, v in E.items() if not SECRET.match(k)}
    env.update(
        PYTHONPATH=os.pathsep.join([
            str(HERE / "shim"), str(HERE / "trainer"),
            str(HERE / "posttrain/common"), str(HERE / "posttrain/longctx"),
        ]),
        NANOCHAT_TOKENIZER="gpt2-ctl16",
        TIKTOKEN_CACHE_DIR=str(HERE / "tiktoken"),
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="disabled",
        NANOCHAT_BASE_DIR=str(WORK),
        HF_HUB_OFFLINE="1",
        NANOCHAT_FA3_DIR=fa3,
    )
    return env


def run_stage(stage_cfg, n_gpus, env, beat_offset):
    s_out = Path(stage_cfg["out"])
    s_out.mkdir(parents=True, exist_ok=True)
    cfg_path = s_out / "config.json"
    cfg_path.write_text(json.dumps(stage_cfg, indent=1))

    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nproc_per_node", str(n_gpus),
        str(HERE / "posttrain/longctx/lc_train.py"), "--config", str(cfg_path),
    ]
    say(f"launching stage {stage_cfg['stage_name']}: seq={stage_cfg['seq']} rope={stage_cfg['rope_base']} steps={stage_cfg['steps']}")
    step_re = re.compile(r"^step (\d+)/(\d+) \| loss (\S+) .*\| mem ([0-9.]+)GB")
    peak_mem = 0.0
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    log_path = s_out / "trainer.log"
    with log_path.open("w") as lf:
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            m = step_re.match(line.strip())
            if m:
                st, loss_s, mem_s = int(m.group(1)), m.group(3), float(m.group(4))
                peak_mem = max(peak_mem, mem_s)
                try:
                    lv = float(loss_s)
                    kit("beat", str(beat_offset + st), "--loss", f"{lv:.4f}", timeout=30)
                except ValueError:
                    kit("beat", str(beat_offset + st), timeout=30)
                kit("metric", "peak_mem_gb", f"{peak_mem:.1f}", timeout=30)
    rc = p.wait()
    if rc != 0:
        raise SystemExit(f"stage {stage_cfg['stage_name']} exited rc={rc}")
    res = json.loads((s_out / "result.json").read_text())
    return res, peak_mem


def upload_stage_ckpt(stage_name, ckpt_dir, step):
    kit("phase", f"save-{stage_name}", "--stall-min", "30")
    ckpt_dir = Path(ckpt_dir)
    saved = json.loads((ckpt_dir / "saved.json").read_text())
    target = f"a{ATT}/ckpt/{stage_name}"
    for fname in saved["files"]:
        kit("save", str(ckpt_dir / fname), "--final", "--as", f"{target}/{fname}", strict=True)
    ready = {
        "run": RUN, "attempt": ATT, "stage": stage_name, "step": step,
        "files": saved["files"], "t": time.time(),
    }
    rp = ckpt_dir / "ready.json"
    rp.write_text(json.dumps(ready, indent=1))
    kit("save", str(rp), "--final", "--as", f"{target}/ready.json", strict=True)
    say(f"dual-saved {target} (step {step})")


def main():
    if not os.getenv("KIT_RUN") or not shutil.which("kit"):
        raise SystemExit("requires a launch-kit machine")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs_file = HERE / ("inputs_pf.json" if PRE else "inputs.json")
    inputs = json.loads(inputs_file.read_text())
    gate_doc = json.loads((HERE / "gate.json").read_text())

    kit("beat", "0")
    fetch_inputs(inputs)
    fa3 = fa3_dir()
    env = child_env(fa3)
    n_gpus = int(JOB.get("gpu_count", 8))

    long_files = [str(WORK / "lcdata" / f["name"]) for f in inputs["lcdata"]["files"] if f["split"] == "train"]
    val_long_files = [str(WORK / "lcdata" / f["name"]) for f in inputs["lcdata"]["files"] if f["split"] == "val_long"]
    val_long = val_long_files[0] if val_long_files else None
    replay_files = [str(WORK / "replay" / f["name"]) for f in inputs["replay"]["files"]]
    base_dir = str(WORK / "ckpt" / inputs["weights"]["generation"])
    base_step = int(inputs["weights"]["step"])

    if PRE:
        # Preflight: prove 8K (with panel gate), 32K, AND 64K + 64K eval smoke + 1 real dual-save!
        stages = [
            dict(
                stage_name="pf_8k", ckpt_dir=base_dir, ckpt_step=base_step,
                seq=8192, rope_base=500000.0, device_batch=4, batch_tokens=524288,
                steps=2, warmup_steps=1, peak=0.15, long_share=0.60, preferred_buckets=["8k"],
                panel_dir=str(HERE / "panel"), gate=dict(gate_doc[str(base_step)], tol=gate_doc["tol"]),
                val_long=None, save_final=True,
            ),
            dict(
                stage_name="pf_32k", seq=32768, rope_base=2000000.0, device_batch=1, batch_tokens=524288,
                steps=2, warmup_steps=1, peak=0.12, long_share=0.60, preferred_buckets=["32k"],
                panel_dir=None, gate=None, val_long=None, save_final=True,
            ),
            dict(
                stage_name="pf_64k", seq=65536, rope_base=2000000.0, device_batch=1, batch_tokens=524288,
                steps=2, warmup_steps=1, peak=0.10, long_share=0.65, preferred_buckets=["64k"],
                panel_dir=None, gate=None, val_long=val_long,
                eval_lengths=[8192, 32768, 65536], eval_bpb_lengths=[32768, 65536],
                eval_trials_per_depth=1, eval_multi_trials=2, eval_max_docs=2,
                save_final=True,
            ),
        ]
    else:
        # Full run stages configured via job.json env LC_STAGES (tuned from preflight measured tok/s!)
        stages = json.loads(setting("LC_STAGES", "[]"))
        if not stages:
            raise SystemExit("LC_STAGES missing from job.json env")

    summary = {"run": RUN, "attempt": ATT, "preflight": PRE, "stages": []}
    cur_dir, cur_step = base_dir, base_step
    beat_offset = 0
    max_mem = 0.0

    for i, st in enumerate(stages):
        st = dict(st)
        st["ckpt_dir"] = cur_dir
        st["ckpt_step"] = cur_step
        st["out"] = str(OUT / st["stage_name"])
        st["stop_file"] = str(OUT / st["stage_name"] / "STOP")
        st["long_files"] = long_files
        st["replay_files"] = replay_files
        st.setdefault("grad_checkpoint", True)
        st.setdefault("fused_ce", "liger")
        st.setdefault("doc_mask", True)
        st.setdefault("require_fa3", True)
        st.setdefault("compile", False)
        if not PRE:
            st["panel_dir"] = str(HERE / "panel")
            st["gate"] = dict(gate_doc[str(base_step)], tol=gate_doc["tol"]) if i == 0 else None
            st["val_long"] = val_long

        # Background deadline guard: touch STOP 20 min before KIT_DEADLINE so stage saves & uploads cleanly
        stop_ev = __import__("threading").Event()
        if not PRE and math.isfinite(DEADLINE):
            def _watch_deadline(sf=Path(st["stop_file"]), ev=stop_ev):
                while not ev.wait(15):
                    if time.time() >= DEADLINE - 12 * 60:
                        sf.parent.mkdir(parents=True, exist_ok=True)
                        sf.write_text("deadline\n")
                        say(f"deadline guard touched {sf}")
                        return
            __import__("threading").Thread(target=_watch_deadline, daemon=True).start()

        try:
            res, pmem = run_stage(st, n_gpus, env, beat_offset)
        finally:
            stop_ev.set()
        beat_offset += res.get("updates_done", 0)
        max_mem = max(max_mem, pmem)
        summary["stages"].append({
            "stage": st["stage_name"], "seq": st["seq"], "rope_base": st["rope_base"],
            "status": res["status"], "updates_done": res.get("updates_done"),
            "tok_per_s_median": res.get("tok_per_s_median"), "peak_mem_gb": res.get("peak_mem_gb"),
            "panel": res.get("panel"), "long_eval": res.get("long_eval"),
        })
        if res["status"] not in ("COMPLETE", "STOPPED"):
            raise SystemExit(f"stage {st['stage_name']} status={res['status']}: {res.get('why')}")

        saved = res["saves"][-1]
        cur_dir, cur_step = saved["dir"], saved["step"]

        # Upload checkpoint: in preflight only final pf_64k save; in run mode upload stages with upload_ckpt != False
        if (PRE and i == len(stages) - 1) or ((not PRE) and st.get("upload_ckpt", True)):
            upload_stage_ckpt(st["stage_name"], cur_dir, cur_step)
        if res["status"] == "STOPPED":
            summary["stopped_early"] = f"deadline stop at {st['stage_name']} step {cur_step}"
            break

        # Hard forgetting guard between stages in run mode
        if not PRE and res.get("panel", {}).get("end"):
            base_bpb = gate_doc[str(base_step)]["mean"]
            end_bpb = res["panel"]["end"]["mean_bpb"]
            delta = end_bpb - base_bpb
            say(f"stage {st['stage_name']} panel end={end_bpb:.5f} (delta={delta:+.5f} vs base {base_bpb:.4f})")
            if delta > 0.035:
                summary["stopped_early"] = f"forgetting guard triggered at {st['stage_name']}: delta={delta:+.5f}"
                break

    summary["peak_mem_gb"] = round(max_mem, 2)
    sum_path = OUT / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=1))
    kit("save", str(sum_path), "--final", "--as", f"a{ATT}/out/summary.json", strict=True)
    for st in stages:
        p_res = OUT / st["stage_name"] / "result.json"
        if p_res.exists():
            kit("save", str(p_res), "--final", "--as", f"a{ATT}/out/{st['stage_name']}_result.json")
    kit("metric", "peak_mem_gb", f"{max_mem:.1f}")
    if PRE:
        print("PREFLIGHT PASS", flush=True)
    kit("done", strict=True)


if __name__ == "__main__":
    main()
