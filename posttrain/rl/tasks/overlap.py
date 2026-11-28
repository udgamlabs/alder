"""Keep the RL tasks apart from the SFT rows: report (and list for dropping) every RL item whose prompt the SFT data
already holds.

    python -m rl.tasks.overlap --sft DIR_OR_FILES... [--out drop_ids.txt]      (from posttrain/)
    python -m rl.tasks.build --gsm8k ... --drop-ids drop_ids.txt                 (rebuild without them)

SFT rows (contract section 2: JSONL, zstd-compressed .jsonl.zst read through the `zstd` command) are read for their
user messages. An RL item overlaps when one of its user messages equals an SFT user message after normalising
(lower case, words only), or when its user text shares 2 or more 13-word spans with the SFT user texts (the lab's
short-document rule). The SFT data helper draws practice items with seed 26112601 (and +1 for its twins), RL with 1127,
so overlaps can only come from chance collisions or a shared public source (GSM8K problems inside a public SFT set).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from rl.grpo import read_jsonl  # noqa: E402
from rl.tasks.decontam import ngram_hashes, norm  # noqa: E402


def sft_rows(paths):
    for p in paths:
        p = Path(p)
        files = sorted(p.rglob("*.jsonl*")) if p.is_dir() else [p]
        for f in files:
            if f.suffix == ".zst":
                text = subprocess.run(["zstd", "-d", "-c", str(f)], capture_output=True, check=True).stdout.decode()
            elif f.suffix == ".gz":
                import gzip
                text = gzip.decompress(f.read_bytes()).decode()
            else:
                text = f.read_text()
            for line in text.split("\n"):
                if line.strip():
                    yield json.loads(line)


def users(messages):
    return [m.get("content", "") for m in messages if m.get("role") == "user"]


def check(rl_items, rows):
    exact, grams = set(), []
    n = 0
    for r in rows:
        n += 1
        for u in users(r.get("messages", [])):
            exact.add(norm(u))
            g = ngram_hashes(u)
            if g.size:
                grams.append(np.unique(g))
    keys = np.unique(np.concatenate(grams)) if grams else np.empty(0, dtype=np.uint64)
    hits = []
    for it in rl_items:
        us = users(it["messages"])
        why = None
        if any(norm(u) in exact for u in us):
            why = "same user text"
        else:
            g = np.unique(ngram_hashes(" \n".join(us)))
            if g.size and keys.size:
                pos = np.searchsorted(keys, g)
                pos[pos >= keys.size] = 0
                k = int((keys[pos] == g).sum())
                if k >= 2:
                    why = f"{k} shared 13-grams"
        if why:
            hits.append((it["id"], it["family"], why))
    return n, hits


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", default=[str(HERE / "out/train.jsonl.gz"), str(HERE / "out/heldout.jsonl.gz")])
    ap.add_argument("--out", help="write the overlapping RL item ids here, one per line")
    a = ap.parse_args(argv)
    items = [x for t in a.tasks for x in read_jsonl(t)]
    n, hits = check(items, sft_rows(a.sft))
    from collections import Counter
    print(f"SFT rows read: {n:,}; RL items: {len(items):,}; overlapping: {len(hits)} "
          f"{dict(Counter(f for _, f, _ in hits))}")
    for h in hits[:20]:
        print("  ", *h)
    if a.out:
        Path(a.out).write_text("".join(f"{i}\n" for i, _, _ in hits))
    return hits


if __name__ == "__main__":
    main()
