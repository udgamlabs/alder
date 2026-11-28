"""Offline full-size census and quota replay against verified local files.

After mirroring the pinned files under MIRROR/SOURCE, use prepare MIRROR WORK
--source cosmopedia to render its units, then census with the same arguments.
Install its counts in measured_supply.json before collecting. Run collect
MIRROR WORK --source SOURCE for each of the five sources, then replay MIRROR
WORK for joint assembly and the per-source full-size acceptance bounds.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import tape_index
from assemble import assemble, open_index, quota_violation
from collect import fill_shortfalls
from count_supply import OfflineFiles, offline_listing
from run_full import check_inputs, sha
from sources import (
    DEFAULT_OPTIONS,
    DOC_SCHEMA,
    FINAL_ALLOWANCE,
    INPUTS,
    UniquePieces,
    lane_reader,
    measured_supply,
    quotas,
    read_lane,
    task_list,
    url_key,
    v,
)

SOURCES = ("cosmopedia", "apps", "code_contests", "opencodereasoning", "toucan_qwen3")
INDEXES = [
    str(INPUTS / p)
    for p in (
        "index_13gram_v3.npz",
        "_cache/decontam_extra.npz",
        "_cache/panel_13gram_v2.npz",
    )
]


def task_for(source, root):
    spec = v.SOURCES[source]
    listing = offline_listing(spec, root / source)
    plan = [(f, {source: q.get(source, 0)}) for f, q in quotas("B_moderate", 44e9)]
    with (
        patch.object(v.bd, "list_files", return_value=listing),
        patch.object(v.bd, "hffs", return_value=OfflineFiles(spec, root / source)),
    ):
        (task,) = task_list(plan, 14)
    return task, listing


def render_unit(item, task, root, work):
    i, unit = item
    source, sub, lane, _, allowance, targets = task
    dest = work / source / str(i)
    spec = v.SOURCES[source]
    listing = dict(v.list_files_cached(spec)) if spec["reader"] == "parquet_v2" else {}
    path = root / source / unit["file"]
    if listing and path.stat().st_size != listing[unit["file"]]:
        raise ValueError("incomplete offline file")
    one = (source, sub, lane, [unit], allowance, targets)
    with patch.object(v.bd, "hffs", return_value=OfflineFiles(spec, root / source)):
        rows, render, stats, _ = lane_reader(one, work, INDEXES, DEFAULT_OPTIONS)
        raw = 0
        with pq.ParquetWriter(dest.with_suffix(".parquet"), DOC_SCHEMA) as w:
            buf = []
            for raw, rec in enumerate(rows, 1):
                for row in render(rec):
                    buf.append(
                        dict(row, url=url_key(rec.get("url")), record=raw, stage=0)
                    )
                if len(buf) >= 256:
                    w.write_table(pa.Table.from_pylist(buf, schema=DOC_SCHEMA))
                    buf.clear()
            if buf:
                w.write_table(pa.Table.from_pylist(buf, schema=DOC_SCHEMA))
    drops = Counter(stats["drops"])
    drops["reader_prefilter"] += stats["prefiltered"]
    drops["tapes"] += stats["decontam"].get("tapes", 0)
    raw += stats["prefiltered"] + drops["panel_id"] + drops["panel_sha256"]
    dest.with_suffix(".json").write_text(
        json.dumps({"unit": unit, "rows": raw, "drops": +drops})
    )


def pieces(work, source, i):
    p = work / source / f"{i}.parquet"
    for batch in pq.ParquetFile(p).iter_batches(batch_size=256, use_threads=False):
        yield from batch.to_pylist()


def census(source, root, work):
    task, listing = task_for(source, root)
    unique = UniquePieces()
    rows = before = 0
    units = []
    losses = Counter()
    for i, unit in enumerate(task[3]):
        meta = json.loads((work / source / f"{i}.json").read_text())
        assert meta["unit"] == unit
        unit_losses = Counter(meta["drops"])
        rows += meta["rows"]
        usable = 0
        for row in pieces(work, source, i):
            before += row["n"]
            reason = unique.reject(row, row["url"], (i, row["record"]))
            if reason:
                unit_losses[reason] += 1
            else:
                usable += row["n"]
        losses.update(unit_losses)
        units.append(
            dict(
                unit, reader_rows=meta["rows"], drops=+unit_losses, usable_tokens=usable
            )
        )
    if v.SOURCES[source]["reader"] == "parquet_v2":
        physical = sum(
            pq.ParquetFile(root / source / p).metadata.num_rows for p, _ in listing
        )
        if rows != physical:
            assert physical > rows and losses["panel_row_groups_skipped"]
            losses["panel_group_rows"] += physical - rows
            rows = physical
    total = sum(u["usable_tokens"] for u in units)
    return {
        "source": source,
        "revision": v.SOURCES[source]["rev"],
        "files": len(listing),
        "bytes": sum(n for _, n in listing),
        "raw_rows": rows,
        "drops": +losses,
        "usable_by_lane": {0: total},
        "usable_by_unit": units,
        "usable_tokens": total,
        "tokens_before_dedup": before,
        "stage_need": task[-1],
    }


def collect_source(source, root, work):
    task, _ = task_for(source, root)
    spec = v.SOURCES[source]
    with patch.object(v.bd, "hffs", return_value=OfflineFiles(spec, root / source)):
        part = read_lane(task, work, INDEXES, DEFAULT_OPTIONS, keep_spill=True)
    if any(n < t for n, t in zip(part[2]["collected"], task[-1], strict=True)):
        raise ValueError(f"{source} exhausted before reaching its stage quota")
    (work / f"{source}.json").write_text(json.dumps(part[2]))


def replay(root, work):
    plan = [
        (f, {s: n for s, n in q.items() if s in SOURCES})
        for f, q in quotas("B_moderate", 44e9)
    ]
    if set(SOURCES) - measured_supply().keys():
        raise ValueError("replay requires all five matching censuses")
    tasks, parts = [], []
    for source in SOURCES:
        task, _ = task_for(source, root)
        tasks.append(task)
        stats = json.loads((work / f"{source}.json").read_text())
        parts.append((work / f"{source}-000.parquet", source, stats))
    parts, _ = fill_shortfalls(tasks, parts, work, INDEXES, DEFAULT_OPTIONS)
    out = work / "replay"
    out.mkdir()
    db = open_index(work / "replay.sqlite")
    try:
        m = assemble(parts, plan, out, db, "B_moderate")
    finally:
        db.close()
    if any(k.endswith("_within") for k in m["duplicate_tokens_by_source"]):
        raise ValueError("assembly removed a within-source duplicate after collection")
    report = []
    remaining = dict(measured_supply())
    collected = {src: stats["collected"] for _, src, stats in parts}
    for i, (_, q) in enumerate(plan, 1):
        totals = Counter()
        for sh in m["shards"]:
            if sh["stage"] == i:
                totals.update(sh["tokens_by_source"])
        for s, target in q.items():
            actual = totals[s]
            cap = remaining[s] * 95 // 100
            if target > cap:
                raise ValueError(
                    f"{s} stage {i} exceeds its remaining unique supply cap"
                )
            draw = collected[s][i - 1]
            remaining[s] -= draw
            report.append(
                {
                    "source": s,
                    "stage": i,
                    "target": target,
                    "actual": actual,
                    "collected": draw,
                    "supply_cap": cap,
                    "above_lower": actual - target * 0.90,
                    "below_upper": target * 1.10 + FINAL_ALLOWANCE - actual,
                }
            )
    violations = [
        miss
        for r in report
        if (miss := quota_violation(r["source"], r["stage"], r["target"], r["actual"]))
    ]
    evidence = {
        "quota_violations": violations,
        "need": 44_000_000_000,
        "inputs_sha256": sha(INPUTS.parent / "INPUTS.sha256"),
        "duplicate_tokens_by_source": m["duplicate_tokens_by_source"],
        "tokens_by_disposition": m["tokens_by_disposition"],
        "rows": report,
    }
    (work / "replay.json").write_text(json.dumps(evidence, indent=2) + "\n")
    if violations:
        raise ValueError("full-size quotas failed, inspect replay.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["prepare", "census", "collect", "replay"])
    cli.add_argument("mirror", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--source", choices=SOURCES)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    check_inputs()
    if args.mode == "replay":
        replay(args.mirror, args.work)
    elif args.mode == "collect":
        collect_source(args.source, args.mirror, args.work)
    elif args.mode == "census":
        counts = census(args.source, args.mirror, args.work)
        (args.work / args.source / "counts.json").write_text(
            json.dumps(counts, indent=2)
        )
    else:
        args.work.mkdir(exist_ok=True)
        if not (args.work / "short.json").exists():
            tape_index.build(args.work)
        (args.work / args.source).mkdir(exist_ok=True)
        task, _ = task_for(args.source, args.mirror)
        with ProcessPoolExecutor(args.workers) as pool:
            list(
                pool.map(
                    partial(render_unit, task=task, root=args.mirror, work=args.work),
                    enumerate(task[3]),
                )
            )
