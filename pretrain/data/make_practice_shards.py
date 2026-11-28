"""Practice conversations for diet v0, as parquet files for `udgamlabs/rc-diet-v0` (`data/practice_v0_*.parquet`).

  python3 ~/HQ/tools/local_job.py -- .venv/bin/python -m data.make_practice_shards --n 500000 --out DIR

Rows are a pure function of (family, seed, index, pools): `practice.generate.many` with the accepted pools
(`practice/POOLS_ACCEPTED.md`). Family counts follow `practice/config.py` (shares by rows, a first guess). Columns:
`text` (FORMAT v0, with its leading <|bos|>; the B1 job strips it) and `family`. The B1 job resamples these to 8% of
training bytes and spreads them over the training shards (`jobs/rc-b1/CONFIG.md`), so nothing is shuffled here beyond
a fixed-seed row shuffle that mixes the families within each file. Every row passes `fmtcheck`; the pools must be
usable for training or the script stops. Written by thread 12, 14 Nov 2026.
"""
import argparse, collections, hashlib, json, os, random, sys, time

import pyarrow as pa
import pyarrow.parquet as pq

from practice import fmtcheck
from practice.config import split
from practice.generate import many
from practice.pools import Pools

SEED = 20261114
ROWS_PER_FILE = 100_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--pools", default=os.path.join(os.path.dirname(__file__), "..", "practice", "pools"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    counts = split(a.n)
    rows, stats, t0 = [], collections.OrderedDict(), time.time()
    for fam, n in counts.items():
        P = Pools(a.pools, fam)
        if not getattr(P, "usable_for_training", False):
            sys.exit(f"{fam}: pools are not usable for training; stop")
        nb = 0
        for i, text, meta in many(fam, n, SEED, P):
            errs = fmtcheck.check(text)
            if errs:
                sys.exit(f"{fam} row {i}: fmtcheck {errs[:1]}")
            rows.append((text, fam))
            nb += len(text.encode())
        stats[fam] = {"rows": n, "bytes": nb}
        print(f"{fam:16} {n:>8} rows {nb / 1e6:8.1f} MB  {time.time() - t0:5.0f} s", flush=True)
    random.Random(SEED).shuffle(rows)
    files = []
    for k in range(0, len(rows), ROWS_PER_FILE):
        part = rows[k:k + ROWS_PER_FILE]
        fn = os.path.join(a.out, f"practice_v0_{k // ROWS_PER_FILE:05d}.parquet")
        pq.write_table(pa.table({"text": [r[0] for r in part], "family": [r[1] for r in part]}), fn,
                       compression="zstd", row_group_size=1000)
        files.append({"file": os.path.basename(fn), "rows": len(part), "size": os.path.getsize(fn),
                      "sha256": hashlib.sha256(open(fn, "rb").read()).hexdigest()})
        print("wrote", files[-1], flush=True)
    total = sum(s["bytes"] for s in stats.values())
    pool_hash = {f: hashlib.sha256(open(os.path.join(a.pools, f), "rb").read()).hexdigest()[:16]
                 for f in sorted(os.listdir(a.pools)) if f.endswith(".json") and ".prev" not in f and "partial" not in f}
    meta = {"seed": SEED, "rows": len(rows), "text_bytes": total, "families": stats, "files": files, "pools": pool_hash,
            "shares_by_bytes": {f: round(s["bytes"] / total, 4) for f, s in stats.items()}}
    json.dump(meta, open(os.path.join(a.out, "practice_v0_meta.json"), "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("rows", "text_bytes", "shares_by_bytes")}))


if __name__ == "__main__":
    main()
