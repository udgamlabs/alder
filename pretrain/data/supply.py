"""Measure screened tokens in separated windows of the same pinned readers used for collection."""

import json
import signal
import time
from collections import defaultdict
from contextlib import ExitStack
from itertools import islice
from unittest.mock import patch

import pyarrow.parquet as pq

from sources import lane_reader, v


class SampleLimit(Exception):
    """The reader reached the probe's input limit."""


def probe_lane(task, work, indexes, options, sample=512, deadline=None):
    if deadline is None:
        return _sample(task, work, indexes, options, sample)

    def timeout(*_):
        raise TimeoutError("source probe time budget reached")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        signal.setitimer(signal.ITIMER_REAL, min(180, remaining))
        result = _sample(task, work, indexes, options, sample)
        print(f"probed {task[1]}/{task[2]}", flush=True)
        return result
    except Exception as error:  # noqa: BLE001 - report every failed lane in the projection table
        return {
            "source": task[0],
            "subset": task[1],
            "lane": task[2],
            "need": sum(task[-1]),
            "sampled_tokens": 0,
            "projected": None,
            "error": type(error).__name__,
        }
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def windows(length, budget, regions=3):
    """Disjoint raw-row intervals at the beginning, middle and end."""
    size = min(length, budget)
    count = min(regions, size)
    for i in range(count):
        a, b = size * i // count, size * (i + 1) // count
        offset = (length - size) * i // max(1, count - 1)
        yield offset + a, offset + b


def parquet_regions(meta, unit, skip, budget, regions):
    """Map a frozen unit's eligible raw-row positions to offsets within row groups."""
    k, K = unit["k"], unit["K"]
    groups = range(meta.num_row_groups)
    lo, hi = 0, meta.num_rows
    if unit.get("rows"):
        lo, hi = hi * k // K, hi * (k + 1) // K
    else:
        groups = groups[len(groups) * k // K : len(groups) * (k + 1) // K]
    spans = []
    pos = 0
    for group in groups:
        if group in skip:
            continue
        end = pos + meta.row_group(group).num_rows
        if min(hi, end) > max(lo, pos):
            spans.append((group, max(0, lo - pos), min(hi, end) - pos))
        pos = end
    length = sum(end - start for _, start, end in spans)
    intervals = list(windows(length, budget, regions))
    result = defaultdict(list)
    pos = 0
    for group, start, end in spans:
        for a, b in intervals:
            left, right = max(0, a - pos), min(end - start, b - pos)
            if right > left:
                result[group].append((start + left, start + right))
        pos += end - start
    return result


def _sample_unit(task, unit, budget, regions, work, indexes, options, byte_offset=0):
    source, sub, lane, _, allowance, targets = task
    spec = v.SOURCES[source]
    # Practice rows are generated: the lane has no unit file (unit is None) although its spec names a parquet reader.
    parquet = unit is not None and spec["reader"] == "parquet_v2"
    # The sampler selects original unit rows below. Disable the reader's second slice.
    probe_unit = dict(unit, k=0, K=1, rows=False) if parquet else unit
    selected = [probe_unit] if probe_unit else []
    rows, render, stats, _ = lane_reader(
        (source, sub, lane, selected, allowance, targets), work, indexes, options
    )
    tokens = yielded = raw = scanned = total_rows = 0

    class RegionParquet(pq.ParquetFile):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            nonlocal total_rows
            total_rows = self.metadata.num_rows
            skip = (
                (v._X.get("excl") or {})
                .get("skip", {})
                .get((spec["repo"], unit["file"]), set())
            )
            self.regions = parquet_regions(self.metadata, unit, skip, budget, regions)

        def iter_batches(self, *args, **kwargs):
            nonlocal raw
            intervals = self.regions.get(kwargs["row_groups"][0], [])
            if not intervals:
                return
            pos = 0
            for batch in super().iter_batches(*args, **kwargs):
                for a, b in intervals:
                    left, right = max(0, a - pos), min(batch.num_rows, b - pos)
                    if right > left:
                        raw += right - left
                        yield batch.slice(left, right - left)
                pos += batch.num_rows
                if pos >= intervals[-1][1]:
                    break

    class BoundedStream(v.bd.lab.CountingFile):
        def __init__(self, file):
            super().__init__(file)
            if byte_offset:
                file.seek(byte_offset - 1)
                file.readline()  # discard the partial JSON line before this window

        def read(self, n=-1):
            if self.nbytes >= 16 << 20:
                raise SampleLimit
            return super().read(n)

        def read1(self, n=-1):
            return self.read(n)

    with ExitStack() as scope:
        if parquet:
            scope.enter_context(patch.object(pq, "ParquetFile", RegionParquet))
        elif unit:
            scope.enter_context(patch.object(v.bd.lab, "CountingFile", BoundedStream))
        try:
            if parquet:
                for rec in rows:
                    yielded += 1
                    tokens += sum(row["n"] for row in render(rec))
            else:
                # Compressed JSON needs sequential decoding. Space three windows
                # over five budgets of records while preserving the real JSONL residue.
                pos = 0
                for a, b in windows(
                    budget * (5 if regions > 1 else 1), budget, regions
                ):
                    for _ in islice(rows, a - pos):
                        scanned += 1
                    for rec in islice(rows, b - a):
                        scanned += 1
                        yielded += 1
                        tokens += sum(row["n"] for row in render(rec))
                    pos = b
        except SampleLimit:
            pass
        finally:
            rows.close()
    sample_bytes = stats["bytes_read"]
    if parquet and total_rows and unit.get("unit_bytes"):
        sample_bytes = unit["unit_bytes"] * unit["K"] * raw / total_rows
    elif unit and scanned:
        sample_bytes *= yielded / scanned / unit["K"]
    return tokens, yielded, sample_bytes


def _sample(task, work, indexes, options, sample):
    source, sub, lane, units, _, targets = task
    by_file = {}
    for unit in units:
        by_file.setdefault(unit["file"], unit)
    one_file = len(by_file) == 1
    picks = units if one_file else list(by_file.values())
    if len(picks) > 3:
        picks = [picks[0], picks[len(picks) // 2], picks[-1]]
    picks = picks[:sample] or [None]
    tokens = records = sample_bytes = 0
    regions = 3 if one_file else 1
    locations = [(unit, 0) for unit in picks]
    # A lane owning every JSONL residue owns the whole file (including APPS).
    # Seeking within a partial residue would silently change its line membership.
    if (
        one_file
        and v.SOURCES[source]["reader"] == "jsonl_v2"
        and {u["k"] for u in units} == set(range(picks[0]["K"]))
        and picks[0].get("unit_bytes")
    ):
        count = min(3, sample)
        file_bytes = picks[0]["unit_bytes"] * picks[0]["K"]
        whole = dict(picks[0], k=0, K=1, unit_bytes=file_bytes)
        locations = [(whole, int(i * file_bytes / count)) for i in range(count)]
        regions = 1
    for i, (unit, offset) in enumerate(locations):
        budget = sample * (i + 1) // len(locations) - sample * i // len(locations)
        n, count, size = _sample_unit(
            task,
            unit,
            budget,
            regions,
            work,
            indexes,
            options,
            offset,
        )
        tokens += n
        records += count
        sample_bytes += size
    known = units and all(u["unit_bytes"] for u in units)
    lane_bytes = sum(u["unit_bytes"] for u in units) if known else None
    supply = tokens * lane_bytes / sample_bytes if lane_bytes and sample_bytes else None
    return {
        "source": source,
        "subset": sub,
        "lane": lane,
        "sampled_tokens": tokens,
        "records": records,
        "sample_bytes": sample_bytes,
        "lane_bytes": lane_bytes,
        "projected": supply,
        "need": sum(targets),
    }


# Completed stages and the exhausted Python lane’s final partial stage, from databuild-full/a1/logs/job.log. These are lower
# bounds on pre-dedup supply for the identical frozen inputs and eligibility rules.
A1_INVENTORY = "7080e0395f4b3824265d70c61a24377d02f4c0bdc99672d2d3baa89ce5d4c7ef"
A1_SUPPLY = {
    "cosmopedia": 1221265504,
    "dclm": 12013104451,
    "finemath4": 1748771948,
    "finepdfs_edu_en": 8382606703,
    "fineweb_edu": 8059432533,
    "nemo_agentic": 136858070,
    "synth_pleias": 247105204,
}
A1_SUPPLY.update(
    {"stackv2_edu:python": 4301069391 + 97762808, "stackv2_edu:other": 3007097819}
)


def projection(probes, measured=None, exact=None):
    groups = defaultdict(list)
    for row in probes:
        groups[row["subset"]].append(row)
    table = {}
    short = []
    for sub, lanes in sorted(groups.items()):
        need = sum(r["need"] for r in lanes)
        known = [r["projected"] for r in lanes if r["projected"] is not None]
        estimate = sum(known) if len(known) == len(lanes) else None
        floor = (measured or {}).get(sub, 0)
        census = (exact or {}).get(sub)
        projected = estimate
        if floor:
            projected = max(floor, estimate or 0)
        if census is not None:
            projected = census
        table[sub] = {
            "need": need,
            "sample_estimate": estimate,
            "measured_supply": census,
            "measured_floor": floor,
            "projected": projected,
            "lanes": lanes,
        }
        if (
            any("error" in r for r in lanes)
            or not any(r["sampled_tokens"] for r in lanes)
            or (projected is not None and projected < need)
        ):
            short.append(sub)
    print("source supply projection " + json.dumps(table, sort_keys=True), flush=True)
    if short:
        raise ValueError(
            f"probe short or no usable sample: {', '.join(short)}; supply table {json.dumps(table)}"
        )
    return table
