"""Fill buffered stage targets from deterministic donor continuations within each subset."""

import math
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

from assemble import stage_batches
from sources import DOC_SCHEMA, read_lane


def move_stage_surplus(donors, result, need, have, cap):
    """Recover *already collected* lane rounding excess before declaring exhaustion."""
    # Each lane rounds upward independently. Even after all EOFs another stage
    # may have enough complete surplus pieces to cover the outstanding deficit.
    for (path, source, stats), entry in donors:
        if all(h >= n for h, n in zip(have, need)):
            break
        dest = path.with_suffix(".balanced.parquet")
        changed = False
        with pq.ParquetWriter(dest, DOC_SCHEMA, compression="zstd") as writer:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                rows = batch.to_pylist()
                for row in rows:
                    old = row["stage"] - 1
                    n = row["n"]
                    if old < 0 or have[old] - n < need[old]:
                        continue
                    for i in range(len(need)):
                        if have[i] < need[i] and have[i] + n <= cap[i]:
                            row["stage"] = i + 1
                            have[i] += n
                            have[old] -= n
                            entry["fill"][i] += n
                            entry.setdefault("released", [0] * len(need))[old] += n
                            changed = True
                            break
                writer.write_table(pa.Table.from_pylist(rows, schema=DOC_SCHEMA))
        if changed:
            replacement = dict(stats, owner_file=stats.get("owner_file", path.name))
            result[result.index((path, source, stats))] = (dest, source, replacement)
        else:
            dest.unlink()


def fill_shortfalls(tasks, parts, work, indexes, options):
    groups = defaultdict(list)
    for task, part in zip(tasks, parts, strict=True):
        groups[task[1]].append((task, part))
    result = list(parts)
    audit = {}
    for sub, group in sorted(groups.items()):
        group.sort(key=lambda pair: pair[0][2])
        stages = len(group[0][0][-1])
        targets = [math.fsum(t[-1][s] for t, _ in group) for s in range(stages)]
        # Fractional lane allocations can sum to one ulp above an integer.
        need = [math.ceil(round(t, 5)) for t in targets]
        have = [sum(p[2]["collected"][s] for _, p in group) for s in range(stages)]
        log = audit[sub] = []
        donors = []
        for task, part in group:
            src, _, lane, units, allowance, own = task
            stats = part[2]
            entry = {
                "lane": lane,
                "target": own,
                "collected": stats["collected"],
                "deficit": [max(0, t - n) for t, n in zip(own, stats["collected"])],
                "fill": [0] * stages,
            }
            log.append(entry)
            donors.append((part, entry))
            missing = [max(0, n - h) for n, h in zip(need, have)]
            if not any(missing) or stats["exhausted"]:
                continue
            # Use the subset's remaining upper-bound room even for a tiny deficit.
            upper = [
                1.1 * t + sum(tk[4] for tk, _ in group) - h
                for t, h in zip(targets, have)
            ]
            donor = (src, sub, lane, units, allowance, missing)
            fill = read_lane(
                donor,
                work,
                indexes,
                options,
                resume=stats,
                upper=upper,
                keep_spill=True,
            )
            donors.append((fill, entry))
            result.append(fill)
            entry["fill"] = list(fill[2]["collected"])
            have = [a + b for a, b in zip(have, entry["fill"])]
        # Only a tight source needs these complete pieces discarded at ordinary
        # record boundaries. Keep their original owner for URL deduplication.
        cap = [1.1 * t + sum(tk[4] for tk, _ in group) for t in targets]
        rescued = []
        for (path, source, stats), entry in donors:
            if not stats.get("spill_tokens") or all(h >= n for h, n in zip(have, need)):
                continue
            rescue = path.with_suffix(".spill.parquet")
            with pq.ParquetWriter(rescue, DOC_SCHEMA, compression="zstd") as writer:
                for batch in stage_batches(path, -1):
                    rows = []
                    for row in batch.to_pylist():
                        for i in range(stages):
                            if have[i] < need[i] and have[i] + row["n"] <= cap[i]:
                                rows.append(dict(row, stage=i + 1))
                                have[i] += row["n"]
                                entry["fill"][i] += row["n"]
                                break
                    if rows:
                        writer.write_table(
                            pa.Table.from_pylist(rows, schema=DOC_SCHEMA)
                        )
                    if all(h >= n for h, n in zip(have, need)):
                        break
            result.append(
                (
                    rescue,
                    source,
                    {"owner_file": path.name, "cpu_seconds": 0, "steady_seconds": 0},
                )
            )
            rescued.append((result[-1], entry))
        if sum(have) >= sum(need) and any(h < n for h, n in zip(have, need)):
            move_stage_surplus(donors + rescued, result, need, have, cap)
        for stage, (got, target) in enumerate(zip(have, need), 1):
            if got < target:
                raise ValueError(
                    f"{sub} stage {stage}: usable supply {got}, need {target}"
                )
    return result, audit
