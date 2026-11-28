"""sftdata1 on a launch-kit machine: build Alder's SFT data v1 in full, check it, save it through the kit.

Preflight (KIT_PREFLIGHT=1): the same code at SFT_PREFLIGHT_TOKENS (3M) with full-size readers (whole files
downloaded), saved under a<N>/out-preflight/. Run: SFT_TARGET_TOKENS (150M), saved under a<N>/out/.
Public datasets are fetched with plain anonymous HTTPS (code/hfio.py): the machine's HF token is never sent for
downloads; it is used only by `kit save` (private repo).
"""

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
    """Beyond the row checks: the shares the mixture promises (MIX.md)."""
    rows = m["rows"]
    tag = m["by_tag"]
    decline_rows = tag.get("decline", {}).get("rows", 0)
    tool_tokens = tag.get("tools", {}).get("tokens", 0)
    total_tokens = m["train_tokens"] + m["val_tokens"]
    problems = []
    if not m["check"]["ok"]:
        problems.append(f"row check: {m['check']}")
    if decline_rows < 0.05 * rows:
        problems.append(f"declines {decline_rows}/{rows} rows < 5%")
    if tool_tokens < 0.20 * total_tokens:
        problems.append(f"tool-call tokens {tool_tokens}/{total_tokens} < 20%")
    think = m["by_mode"].get("think", {}).get("tokens", 0)
    if not 0.25 * total_tokens <= think <= 0.55 * total_tokens:
        problems.append(f"think tokens {think}/{total_tokens} outside 25-55%")
    if not pre and m["train_tokens"] < 0.9 * target:
        problems.append(f"train tokens {m['train_tokens']} < 90% of {target}")
    # Every practice family and every twin family must be represented (never truncated to 0%).
    pf = m.get("mixture", {}).get("taken_practice_families") or {}
    practice_tok = sum(pf.values())
    if practice_tok > 0:
        from adapters import practice as P
        for fam, share in P.FAMILY_SHARES.items():
            got = pf.get(fam, 0)
            if got < 0.25 * share * practice_tok:
                problems.append(f"practice family {fam} starved: {got:,} tok ({got / practice_tok:.1%}, expected ~{share:.0%})")
    tf = m.get("mixture", {}).get("taken_twin_families") or {}
    twin_tok = sum(tf.values())
    if twin_tok > 0:
        from adapters import practice as P
        for fam in P.TWINS:
            got = tf.get(fam, 0)
            if got < 0.25 * (1.0 / len(P.TWINS)) * twin_tok:
                problems.append(f"decline twin family {fam} starved: {got:,} tok ({got / twin_tok:.1%})")
    return problems


def main():
    if not os.getenv("KIT_RUN") or not shutil.which("kit"):
        raise SystemExit("requires a launch-kit machine")
    check_inputs()
    pre = os.environ.get("KIT_PREFLIGHT") == "1"
    target = int(os.environ["SFT_PREFLIGHT_TOKENS" if pre else "SFT_TARGET_TOKENS"])
    if not pre and not 100e6 <= target <= 200e6:
        raise ValueError("target outside the planned 100-200M tokens")
    kh = Path(os.environ.get("KIT_HOME", "/kit"))
    work = kh / "work" / "sftdata1"
    out = work / ("out-preflight" if pre else "out")
    cpus = int(os.environ.get("KIT_CPUS", "4"))
    os.environ["SFTDATA_COMMIT"] = (HERE / "code" / "COMMIT").read_text().strip()
    sys.path.insert(0, str(HERE / "code"))
    import build

    m = build.main(["--scale", "full", "--out", str(out), "--work", str(work / "w"), "--target-tokens", str(target),
                    "--workers", str(max(1, cpus - 1)), "--rc", str(HERE / "rc"),
                    "--panel-dir", str(HERE / "rc/jobs/main-trunk/panel"), "--decontam-dir", str(HERE / "lab"),
                    "--bench-index", str(HERE / "lab/index_13gram_v3.npz"),
                    "--bench-index", str(HERE / "rc/data/_cache/decontam_extra.npz")])
    problems = gates(m, target, pre)
    m["gates"] = {"ok": not problems, "problems": problems}
    (out / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    kit("phase", "save", "--stall-min", "30")
    kit("save", str(out), "--final", "--as", f"a{os.environ.get('KIT_ATTEMPT', '1')}/{out.name}")
    kit("metric", "peak_mem_gb", "0")
    kit("beat", str(len(m["units"]) + 1))
    if problems:
        raise SystemExit("saved, but the mixture gates failed: " + "; ".join(problems))
    if pre:
        print("PREFLIGHT PASS", flush=True)
    kit("done")


if __name__ == "__main__":
    main()
