"""Disk-backed exact keys and seeded shard order. Iterate one batch at a time."""

import hashlib
import json
import math
import os
import sqlite3
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sources import DEFAULT_OPTIONS, FINAL_ALLOWANCE, MARGIN, digest, url_key, v


def open_index(path):
    db = sqlite3.connect(path)
    db.executescript("""
        PRAGMA cache_size=-131072;
        PRAGMA temp_store=FILE;
        CREATE TABLE pages (key BLOB PRIMARY KEY, owner TEXT, src INTEGER) WITHOUT ROWID;
        CREATE TABLE rows (h BLOB UNIQUE, stage INTEGER, src INTEGER,
            n INTEGER, text BLOB, mask TEXT);
    """)
    return db


def add(db, row, owner, src):
    # All pieces of the winning record may pass. Later records with the URL may not.
    if row["url"]:
        key = row["url"]
        db.execute("INSERT OR IGNORE INTO pages VALUES (?,?,?)", (key, owner, src))
        first, first_src = db.execute(
            "SELECT owner,src FROM pages WHERE key=?", (key,)
        ).fetchone()
        if first != owner:
            return "url_within" if first_src == src else "url_cross"
    h = digest(row["text"])
    # All pieces and alternative solutions to one question stay on the same side.
    group = row["question"].to_bytes(8, "little") if row["question"] else row["doc"]
    held = (
        int.from_bytes(hashlib.blake2b(group, digest_size=8).digest(), "little") % 500
        == 0
    )
    stage = 0 if held else row["stage"]
    inserted = db.execute(
        "INSERT OR IGNORE INTO rows VALUES (?,?,?,?,?,?)",
        (
            h,
            stage,
            src,
            row["n"],
            zlib.compress(row["text"].encode(), 1),
            json.dumps(row["mask"]),
        ),
    ).rowcount
    if not inserted:
        (first_src,) = db.execute("SELECT src FROM rows WHERE h=?", (h,)).fetchone()
        return "text_within" if first_src == src else "text_cross"
    return "val" if held else "train"


def check_dedup(db):
    row = {
        "stage": 1,
        "text": "first chunk",
        "n": 2,
        "mask": [],
        "question": 0,
        "doc": digest("first document"),
        "url": url_key("https://WWW.EXAMPLE.org/A/#top"),
    }
    for owner, src, updates, expected in [
        ("1", 0, {}, None),
        ("1", 0, {"text": "second chunk"}, None),
        (
            "2",
            1,
            {"stage": 3, "text": "changed", "url": url_key("http://example.org/a")},
            "url_cross",
        ),
        ("3", 1, {"url": None}, "text_cross"),
    ]:
        got = add(db, dict(row, **updates), owner, src)
        allowed = ("train", "val") if expected is None else (expected,)
        if got not in allowed:
            raise AssertionError(f"dedup {expected} vs {got}")


def assemble(parts, plan, out, db, arm, options=DEFAULT_OPTIONS):
    store_masks = arm == "B_moderate" and options.loss_mask == "store"
    source_ids = sorted({s for _, q in plan for s in q})
    counts = Counter()
    drops = Counter()
    held = Counter()
    for si in range(1, len(plan) + 1):
        for path, source, stats in sorted(parts):
            for batch in stage_batches(path, si):
                for row in batch.to_pylist():
                    result = add(
                        db,
                        row,
                        f"{stats.get('owner_file', path.name)}/{row['record']}",
                        source_ids.index(source),
                    )
                    counts[result] += row["n"]
                    if result == "val":
                        held[si] += 1
                    if result not in ("train", "val"):
                        drops[f"{source}/{result}"] += row["n"]
            db.commit()
            print(f"indexed {path.name} for stage {si}", flush=True)
        print(f"indexed stage {si}", flush=True)
    db.execute("CREATE INDEX stage_order ON rows(stage,h)")
    shards, stages = [], []
    (out / "_meta").mkdir()
    for si in [*range(1, len(plan) + 1), 0]:
        rows, tokens = db.execute(
            "SELECT count(*),sum(n) FROM rows WHERE stage=?", (si,)
        ).fetchone()
        nfiles = max(1, math.ceil((tokens or 0) / 100e6)) if si else 1
        cursor = db.execute(
            "SELECT text,mask,src,n FROM rows WHERE stage=? ORDER BY h", (si,)
        )
        first = len(shards)
        for i in range(nfiles):
            size = rows * (i + 1) // nfiles - rows * i // nfiles
            ng = max(64 if si else 8, 8 * math.ceil(size / (256 * 8)))
            if ng > size:
                raise ValueError(
                    f"stage {si} file {i}: {size} rows for {ng} required groups"
                )
            file = f"shard_{len(shards):05}.parquet"
            schema = pa.schema(
                [("text", pa.large_string())]
                + (
                    [("loss_mask", pa.list_(pa.list_(pa.int32())))]
                    if store_masks
                    else []
                )
            )
            sources, totals, masked = [], Counter(), Counter()
            with pq.ParquetWriter(out / file, schema, compression="zstd") as writer:
                for g in range(ng):
                    chunk = cursor.fetchmany(size * (g + 1) // ng - size * g // ng)
                    texts, masks = [], []
                    for payload, spans, src, n in chunk:
                        texts.append(zlib.decompress(payload).decode())
                        masks.append(json.loads(spans))
                        sources.append(src)
                        totals[source_ids[src]] += n
                        masked[source_ids[src]] += store_masks and bool(masks[-1])
                    columns = [texts, masks] if len(schema) == 2 else [texts]
                    writer.write_table(pa.Table.from_arrays(columns, schema=schema))
            np.save(
                out / "_meta" / file.replace(".parquet", ".src.npy"),
                np.array(sources, np.uint8),
            )
            shards.append(
                {
                    "file": file,
                    "split": "train" if si else "val",
                    "stage": si,
                    "row_groups": ng,
                    "tokens": sum(totals.values()),
                    "tokens_by_source": totals,
                    "masked_rows": masked,
                }
            )
            print(f"wrote {file}", flush=True)
        if si:
            stages.append(
                {"stage": si, "first_file": first, "last_file": len(shards) - 1}
            )
    return {
        "config": {
            "arm": arm,
            "render": "plain",
            "practice_render": options.render,
            "loss_mask": options.loss_mask,
            "train_loss_mask": "off",
            "tokenizer": "gpt2-ctl16",
        },
        "source_ids": source_ids,
        "stages": stages,
        "shards": shards,
        "shard_order": [s["file"] for s in shards],
        "loss_mask": {"column": "loss_mask" if store_masks else None},
        "tokens_by_disposition": counts,
        "duplicate_tokens_by_source": drops,
        "heldout_rows_by_stage": held,
    }


def stage_batches(path, stage):
    # Parquet predicate pushdown skips unrelated stages.
    import pyarrow.dataset as ds

    return ds.dataset(path).to_batches(
        filter=ds.field("stage") == stage,
        batch_size=256,
        batch_readahead=1,
        fragment_readahead=1,
    )


def margin_check(ranks, need, fraction):
    minimum = math.ceil(need * fraction * MARGIN / 8)
    if len(ranks) != 8 or min(ranks) < minimum:
        raise ValueError(f"rank shortfall: need {minimum} per rank, got {ranks}")


def recount(out, shard, encoding):
    path = out / shard["file"]
    ranks = [0] * 8
    pf = pq.ParquetFile(path)
    for g in range(pf.num_row_groups):
        texts = pf.read_row_group(g, columns=["text"]).column(0).to_pylist()
        ranks[g % 8] += sum(
            len(encoding.encode_to_numpy(t, disallowed_special=())) for t in texts
        )
    shard["recounted_tokens"] = sum(ranks)
    print(f"recounted {path.name}: {sum(ranks)} tokens", flush=True)
    return ranks, pf.num_row_groups


def quota_violation(source, stage, target, actual):
    if 0.90 * target <= actual <= 1.10 * target + FINAL_ALLOWANCE:
        return None
    return {
        "source": source,
        "stage": stage,
        "target": target,
        "actual": actual,
        "ratio": actual / target if target else None,
    }


def verify(out, m, plan, need, encoding):
    started = time.monotonic()
    try:
        check = v.check(str(out), cards=8)
    except Exception as exc:  # noqa: BLE001 - finish independent checks and fail the receipt
        # A damaged shard must not hide quota/rank findings for readable stages.
        check = {
            "ok": False,
            "rows": None,
            "problems": [f"screen failed ({type(exc).__name__})"],
        }
    screened = time.monotonic()
    print(f"screen checked {check['rows']} rows", flush=True)
    problems = check["problems"]
    if not check["ok"] and not problems:
        problems.append("screen verification failed")
    violations = check["quota_violations"] = []
    # Recount every file, including validation, even if an earlier bound failed.
    with ThreadPoolExecutor(min(24, int(os.environ.get("KIT_CPUS", "1")))) as pool:
        futures = [(sh, pool.submit(recount, out, sh, encoding)) for sh in m["shards"]]
        counts = {}
        for sh, future in futures:
            name = sh["file"]
            try:
                ranks, groups = future.result()
            except Exception as exc:  # noqa: BLE001 - finish independent checks and fail the receipt
                problems.append(f"{name}: recount failed ({type(exc).__name__})")
                continue
            counts[name] = ranks
            if groups < (64 if sh["split"] == "train" else 8):
                problems.append(f"{name}: insufficient loader row groups ({groups})")
            if sum(ranks) != sh["tokens"]:
                problems.append(
                    f"{name}: independent token recount {sum(ranks)} != {sh['tokens']}"
                )
    for st, (frac, q) in zip(m["stages"], plan, strict=True):
        stage = st["stage"]
        held = m["heldout_rows_by_stage"]
        if not held.get(stage, held.get(str(stage), 0)):
            problems.append(f"S{stage}: validation missing")
        by_source = Counter()
        mask_rows = Counter()
        files = m["shards"][st["first_file"] : st["last_file"] + 1]
        for sh in files:
            by_source.update(sh["tokens_by_source"])
            mask_rows.update(sh["masked_rows"])
        if all(sh["file"] in counts for sh in files):
            ranks = list(map(sum, zip(*(counts[sh["file"]] for sh in files))))
            st["train_tokens_by_rank"] = ranks
            try:
                margin_check(ranks, need, frac)
            except ValueError as exc:
                problems.append(f"S{stage}: {exc}")
            if sum(ranks) != sum(by_source.values()):
                problems.append(f"S{stage}: trainer tokenizer disagrees with builder")
        for s, target in q.items():
            violation = quota_violation(s, stage, target, by_source[s])
            if violation:
                violations.append(violation)
            if (
                m["loss_mask"]["column"]
                and v.SOURCES[s].get("mask_roles")
                and not mask_rows[s]
            ):
                problems.append(f"S{stage}: missing masks for {s}")
        st["train_tokens_by_source"] = by_source
    check["ok"] = not (problems or violations)
    check["screen_seconds"] = screened - started
    check["recount_and_quota_seconds"] = time.monotonic() - screened
    return check
