"""Count one full pinned QA source from an offline mirror, with no stage cutoffs.

Usage: python count_supply.py SOURCE MIRROR WORK
MIRROR contains SOURCE/<pinned relative file path>. WORK is an empty scratch
directory. The caller verifies the downloaded files against their pinned HF hashes.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq

import tape_index
from run_full import check_inputs
from sources import (
    DEFAULT_OPTIONS,
    INPUTS,
    UniquePieces,
    lane_reader,
    quotas,
    task_list,
    url_key,
    v,
)


class OfflineFiles:
    def __init__(self, spec, root):
        self.prefix = v.repo_path(spec, "")
        self.root = root

    def open(self, path, **kwargs):
        if not path.startswith(self.prefix):
            raise ValueError("reader requested a different revision")
        return (self.root / path[len(self.prefix) :]).open("rb")


def offline_listing(spec, root):
    if spec["reader"] == "jsonl_v2":
        return [(p, (root / p).stat().st_size) for p in spec["files"]]
    return v.list_files_cached(spec)


def count_source(source, root, work):
    check_inputs()
    spec = v.SOURCES[source]
    work.mkdir(parents=True, exist_ok=False)
    tape_index.build(work)
    indexes = [
        str(INPUTS / p)
        for p in (
            "index_13gram_v3.npz",
            "_cache/decontam_extra.npz",
            "_cache/panel_13gram_v2.npz",
        )
    ]

    plan = [
        (f, {source: q.get(source, 0)})
        for f, q in quotas("B_moderate", 44e9, census={})
    ]
    with patch.object(v.bd, "hffs", return_value=OfflineFiles(spec, root)):
        listing = offline_listing(spec, root)
        for p, expected in listing:
            if (root / p).stat().st_size != expected:
                raise ValueError("pinned file size mismatch")
        with patch.object(v.bd, "list_files", return_value=listing):
            tasks = task_list(plan, 14)
        raw = 0
        tokens_before_dedup = 0
        losses = Counter()
        lanes = {}
        unique = UniquePieces()
        for task in sorted(tasks, key=lambda t: t[2]):
            lane = task[2]
            rows, render, stats, _ = lane_reader(task, work, indexes, DEFAULT_OPTIONS)
            usable = 0
            for record, rec in enumerate(rows):
                raw += 1
                url = url_key(rec.get("url"))
                for row in render(rec):
                    tokens_before_dedup += row["n"]
                    reason = unique.reject(row, url, (lane, record))
                    if reason:
                        losses[reason] += 1
                        continue
                    usable += row["n"]
            lanes[lane] = usable
            losses.update(stats["drops"])
            losses["tapes"] += stats["decontam"].get("tapes", 0)
            losses["reader_prefilter"] += stats["prefiltered"]
            raw += (
                stats["prefiltered"]
                + stats["drops"]["panel_id"]
                + stats["drops"]["panel_sha256"]
            )
        if spec["reader"] == "parquet_v2":
            physical_rows = sum(
                pq.ParquetFile(root / p).metadata.num_rows for p, _ in listing
            )
            skipped = physical_rows - raw
            if skipped < 0 or (skipped and not losses["panel_row_groups_skipped"]):
                raise ValueError("raw row count does not reconcile with file footers")
            losses["panel_group_rows"] += skipped
            raw = physical_rows
    return {
        "source": source,
        "revision": spec["rev"],
        "files": len(listing),
        "bytes": sum(size for _, size in listing),
        "raw_rows": raw,
        "drops": dict(+losses),
        "usable_by_lane": lanes,
        "usable_tokens": sum(lanes.values()),
        "tokens_before_dedup": tokens_before_dedup,
        "stage_need": [q[source] for _, q in plan],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", choices=["apps", "code_contests", "opencodereasoning", "toucan_qwen3"]
    )
    parser.add_argument("mirror", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    result = count_source(args.source, args.mirror / args.source, args.work)
    (args.work / "counts.json").write_text(json.dumps(result, indent=2) + "\n")
