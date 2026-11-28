"""lcdata1 on-box driver: build Alder's 3.6B long-context pool + >=66K val_long.parquet, verify gates, kit save."""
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
    tot = m["train_tokens"]
    if tot < 0.85 * target:
        problems.append(f"train_tokens {tot:,} < 85% of {target:,}")
    if m["val_long_docs"] < (3 if pre else 30):
        problems.append(f"val_long_docs {m['val_long_docs']} too small")
    by_src = m.get("tokens_by_source") or {}
    for req in ("finepdfs_edu", "stackv2_repos", "arxiv", "synth_long"):
        if by_src.get(req, 0) < 0.03 * max(1, tot):
            problems.append(f"source {req} starved: {by_src.get(req, 0):,}")
    by_bkt = m.get("tokens_by_bucket") or {}
    if by_bkt.get("64k", 0) < 0.05 * max(1, tot):
        problems.append(f"64k bucket starved: {by_bkt.get('64k', 0):,}")
    if by_bkt.get("32k", 0) < 0.10 * max(1, tot):
        problems.append(f"32k bucket starved: {by_bkt.get('32k', 0):,}")
    return problems


def main():
    if not os.getenv("KIT_RUN") or not shutil.which("kit"):
        raise SystemExit("requires a launch-kit machine")
    check_inputs()
    pre = os.environ.get("KIT_PREFLIGHT") == "1"
    target = int(os.environ["LC_PREFLIGHT_TOKENS" if pre else "LC_TARGET_TOKENS"])
    val_docs = int(os.environ["LC_PREFLIGHT_VAL_DOCS" if pre else "LC_VAL_DOCS"])
    kh = Path(os.environ.get("KIT_HOME", "/kit"))
    work = kh / "work" / "lcdata1"
    out = work / ("out-preflight" if pre else "out")
    cpus = int(os.environ.get("KIT_CPUS", "6"))

    sys.path.insert(0, str(HERE / "code"))
    import build_lcdata

    argv = [
        "--out", str(out),
        "--work", str(work / "w"),
        "--target-tokens", str(target),
        "--val-docs", str(val_docs),
        "--workers", str(min(6, max(1, cpus - 1))),
        "--decontam-dir", str(HERE / "lab"),
        "--hfio-dir", str(HERE / "code"),
        "--tiktoken-dir", str(HERE / "code" / "tiktoken_cache"),
        "--index", str(HERE / "lab" / "index_13gram_v3.npz"),
        "--index", str(HERE / "rc" / "data" / "_cache" / "decontam_extra.npz"),
        "--index", str(HERE / "rc" / "data" / "_cache" / "panel_13gram_v2.npz"),
        "--exclude-ids", str(HERE / "rc" / "data" / "panel_v2" / "EXCLUDE_IDS.tsv"),
    ]
    if pre:
        argv.append("--sample")

    kit("beat", "0")
    m = build_lcdata.main(argv, on_progress=lambda step: kit("beat", str(step)))
    problems = gates(m, target, pre)
    m["gates"] = {"ok": not problems, "problems": problems}
    (out / "manifest.json").write_text(json.dumps(m, indent=1))

    kit("phase", "save", "--stall-min", "40")
    kit("save", str(out), "--final", "--as", f"a{os.environ.get('KIT_ATTEMPT', '1')}/{out.name}")
    kit("metric", "peak_mem_gb", "0")
    kit("beat", "99")
    if problems:
        raise SystemExit("saved, but lcdata1 gates failed: " + "; ".join(problems))
    if pre:
        print("PREFLIGHT PASS", flush=True)
    kit("done")


if __name__ == "__main__":
    main()
