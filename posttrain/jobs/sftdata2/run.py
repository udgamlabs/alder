"""sftdata2 on-box driver: build ~130M new 32K long-CoT + long-context retrieval/decline SFT shards."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def kit(*args):
    subprocess.run(["kit", *args], check=True)


def check_inputs():
    pins = (HERE / "INPUTS.sha256").read_text().splitlines()
    for line in pins:
        digest, name = line.split("  ", 1)
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"staged input differs from INPUTS.sha256: {name}")
    print(f"verified {len(pins)} staged inputs", flush=True)


def gates(m, target, pre):
    problems = []
    tot = m["train_tokens"] + m["val_tokens"]
    if m["train_tokens"] < 0.85 * target:
        problems.append(f"train_tokens {m['train_tokens']:,} < 85% of {target:,}")
    by_tag = m.get("tokens_by_tag") or {}
    if by_tag.get("long_cot", 0) < 0.45 * max(1, tot):
        problems.append(f"long_cot starved: {by_tag.get('long_cot', 0):,}")
    if by_tag.get("long_decline", 0) < 0.05 * max(1, tot):
        problems.append(f"long_decline starved: {by_tag.get('long_decline', 0):,}")
    return problems


def main():
    if not os.getenv("KIT_RUN") or not shutil.which("kit"):
        raise SystemExit("requires a launch-kit machine")
    check_inputs()
    pre = os.environ.get("KIT_PREFLIGHT") == "1"
    target = int(os.environ["SFT2_PREFLIGHT_TOKENS" if pre else "SFT2_TARGET_TOKENS"])
    kh = Path(os.environ.get("KIT_HOME", "/kit"))
    work = kh / "work" / "sftdata2"
    out = work / ("out-preflight" if pre else "out")
    cpus = int(os.environ.get("KIT_CPUS", "4"))

    sys.path.insert(0, str(HERE / "code"))
    import build_sftdata2

    argv = [
        "--out", str(out),
        "--work", str(work / "w"),
        "--target-tokens", str(target),
        "--workers", str(min(4, max(1, cpus - 1))),
        "--decontam-dir", str(HERE / "lab"),
        "--shared-dir", str(HERE / "code" / "_shared"),
        "--hfio-dir", str(HERE / "code"),
        "--tiktoken-dir", str(HERE / "code" / "tiktoken_cache"),
        "--index", str(HERE / "lab" / "index_13gram_v3.npz"),
        "--index", str(HERE / "rc" / "data" / "_cache" / "decontam_extra.npz"),
        "--index", str(HERE / "rc" / "data" / "_cache" / "panel_13gram_v2.npz"),
    ]
    if pre:
        argv.append("--sample")

    kit("beat", "0")
    m = build_sftdata2.main(argv, on_progress=lambda step: kit("beat", str(step)))
    problems = gates(m, target, pre)
    m["gates"] = {"ok": not problems, "problems": problems}
    (out / "manifest.json").write_text(json.dumps(m, indent=1))

    kit("phase", "save", "--stall-min", "25")
    kit("save", str(out), "--final", "--as", f"a{os.environ.get('KIT_ATTEMPT', '1')}/{out.name}")
    kit("metric", "peak_mem_gb", "0")
    kit("beat", "99")
    if problems:
        raise SystemExit("saved, but sftdata2 gates failed: " + "; ".join(problems))
    if pre:
        print("PREFLIGHT PASS", flush=True)
    kit("done")


if __name__ == "__main__":
    main()
