"""One reader keeps its place across stages. Workers write bounded batches to disk."""

import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from itertools import cycle, islice
from pathlib import Path
from statistics import median
from typing import NamedTuple

import pyarrow as pa
import pyarrow.parquet as pq

INPUTS = Path(__file__).resolve().parent / "inputs"
sys.path.insert(0, str(INPUTS))
os.environ["TIKTOKEN_CACHE_DIR"] = str(INPUTS / "tiktoken_cache")
import build_v2 as v
from practice.config import split
from practice.generate import many
from practice.pools import Pools

HERE = Path(__file__).resolve().parent
SEED = 20261120
BUFFER = 1.08
MARGIN = 1.03
FINAL_ALLOWANCE = 16384
DOC_SCHEMA = pa.schema(
    [
        ("stage", pa.int8()),
        ("text", pa.large_string()),
        ("n", pa.int32()),
        ("mask", pa.list_(pa.list_(pa.int32()))),
        ("url", pa.binary()),
        ("doc", pa.binary()),
        ("question", pa.uint64()),
        ("record", pa.int64()),
    ]
)


class BuildOptions(NamedTuple):
    render: str = "screened"
    loss_mask: str = "store"

    @classmethod
    def from_env(cls):
        render = os.getenv("DB_RENDER", "screened")
        loss_mask = os.getenv("DB_LOSS_MASK", "store")
        if render not in {"screened", "role_aware"} or loss_mask not in {
            "store",
            "off",
        }:
            raise ValueError(
                "expected DB_RENDER=screened|role_aware and DB_LOSS_MASK=store|off"
            )
        return cls(render, loss_mask)


DEFAULT_OPTIONS = BuildOptions()


def practice_spans(raw, spec, text):
    """Locate whole legacy-rendered turns, even when content quotes a literal role label."""
    parts = v._V0_TURN.split(raw)

    def rendered(part):
        return v._practice_legacy({"text": part}, spec)[0][1]

    cursor = len(rendered(parts[0]))
    spans = []
    for marker, content in zip(parts[1::2], parts[2::2]):
        body = rendered(marker + content)
        start = text.index(body, cursor)
        if text[cursor:start].strip():
            raise ValueError("practice turn alignment differs from screened text")
        cursor = start + len(body)
        if v._V0_ROLE_OF[marker] in spec["mask_roles"]:
            spans.append([start, cursor])
    if text[cursor:].strip():
        raise ValueError("unaccounted practice text")
    return spans


class MeasuredSupply(dict):
    """Unique totals and observed whole-piece draws at pinned quota boundaries."""

    def __init__(self, records):
        super().__init__((s, r["usable_tokens"]) for s, r in records.items())
        self.draws = {
            (s, draw["remaining_before"], draw["target"]): draw["collected"]
            for s, r in records.items()
            for draw in r.get("measured_draws", [])
        }


def measured_supply(options=DEFAULT_OPTIONS):
    """Use the census only for its pinned input inventory and rendering."""
    census = json.loads((HERE / "measured_supply.json").read_text())
    if options.render != census["render"]:
        return {}
    inventory = hashlib.sha256((HERE / "INPUTS.sha256").read_bytes()).hexdigest()
    if inventory != census["inputs_sha256"]:
        raise ValueError("remeasure supply for the changed input inventory")
    for source, record in census["sources"].items():
        if record["revision"] != v.SOURCES[source]["rev"]:
            raise ValueError(f"remeasure supply for {source}")
    return MeasuredSupply(census["sources"])


class StageQuotas(dict):
    """Physical-source totals, with any transfer reserved for the Python subset."""

    python_transfer = 0.0


def quotas(arm, need, scale=1, *, census=None):
    if arm not in {"A_match", "B_moderate"}:
        raise ValueError("unsupported arm")
    plan, _ = v.arm_plan(arm, need * BUFFER)
    # Budget each physical source separately. Leave room for exclusions and row rounding.
    total_tests = sum(q.get("apps", 0) + q.get("code_contests", 0) for _, _, q in plan)
    if total_tests > 47e6:
        for _, _, q in plan:
            human = q.get("apps", 0) + q.get("code_contests", 0)
            if human:
                q["apps"] = human / total_tests * 7e6
                q["code_contests"] = human / total_tests * 40e6
                q["opencodereasoning"] += human - q["apps"] - q["code_contests"]
    census = measured_supply() if census is None else census
    remaining = dict(census)
    draws = getattr(census, "draws", {})
    stages = []
    # Apply the human-code caps first so the worked-answer cap includes their overflow.
    routes = {
        "cosmopedia": "finephrase_faq",
        "apps": "opencodereasoning",
        "code_contests": "opencodereasoning",
        "opencodereasoning": "stackv2_edu",
    }
    for _, frac, q in plan:
        python_transfer = 0
        for source in (*routes, "toucan_qwen3"):
            if source not in remaining or source not in q:
                continue
            limit = remaining[source] * 95 // 100
            if q[source] > limit:
                if source not in routes:
                    raise ValueError(
                        f"no same-stage overflow route specified for {source}"
                    )
                excess = q[source] - limit
                q[source] = limit
                dest = routes[source]
                q[dest] = q.get(dest, 0) + excess
                if dest == "stackv2_edu":
                    python_transfer = excess
            # Collection must fill fractional needs to a whole ordinary token.
            whole = math.ceil(round(q[source], 5))
            remaining[source] -= draws.get((source, remaining[source], whole), whole)
        stage = StageQuotas({s: n * scale for s, n in q.items()})
        stage.python_transfer = python_transfer * scale
        stages.append((frac, stage))
    return stages


def subset_target(q, source, sub, weight):
    transfer = getattr(q, "python_transfer", 0) if source == "stackv2_edu" else 0
    base = (q.get(source, 0) - transfer) * weight
    return base + transfer if sub == "stackv2_edu:python" else base


def digest(value):
    return hashlib.blake2b(value.encode(), digest_size=16).digest()


def url_key(value):
    if not value:
        return None
    normalized = re.sub(r"^(?:[a-z]+://)?(?:www\.)?", "", value.strip().lower())
    normalized = normalized.partition("#")[0].rstrip("/")
    return digest(normalized) if normalized else None


class UniquePieces:
    """Assembly claims the first URL owner before checking the whole rendered piece."""

    def __init__(self):
        self.owners = {}
        self.pieces = set()

    def reject(self, row, url, record):
        if url and self.owners.setdefault(url, record) != record:
            return "url_within"
        key = digest(row["text"])
        if key in self.pieces:
            return "text_within"
        self.pieces.add(key)
        return None


def practice_rows(lane):
    # Exactly the practice_v0 family weights per 100 rows. Separate seeds per lane.
    pools = {f: Pools(str(INPUTS / "practice/pools"), f) for f in split(100)}
    if not all(p.usable_for_training for p in pools.values()):
        raise ValueError("unreviewed practice pool")
    streams = {f: many(f, 10**10, SEED + lane, p) for f, p in pools.items()}
    for family, size in cycle(split(100).items()):
        for _, text, _ in islice(streams[family], size):
            yield {"text": text}


def records(source, units, lane, spec, stats):
    if source == "practice":
        yield from practice_rows(lane)
        return
    for index, unit in enumerate(units):
        stats["unit_index"] = index
        stats["unit_records"] = 0
        for rec in v.bd.READERS[spec["reader"]](unit, spec, stats):
            stats["unit_records"] += 1
            yield rec


def candidates(
    rec, spec, stats, tape_check, options=DEFAULT_OPTIONS, trainer_count=None
):
    bd = v.bd
    if spec["gen"]:
        gen = bd.lab.row_generator(rec, spec["gen"])
        if not gen or not bd.generator_verdict(gen)[0]:
            stats["drops"]["generator"] += 1
            return
    v._SPANS.clear()
    screened_practice = spec["make"] == "practice2" and options.render == "screened"
    maker = v._practice_legacy if screened_practice else bd.MAKERS[spec["make"]]
    try:
        items = maker(rec, spec)
    except Exception as exc:  # noqa: BLE001 - preserve screened parser-drop semantics
        # The screened run_unit treats malformed source records as parser drops.
        stats["drops"][f"parse_error:{type(exc).__name__}"] += 1
        return
    for item in items:
        if item[0] == bd.DROP:
            stats["drops"][item[1]] += 1
            continue
        sub, text, question, _ = item
        if sub != spec["_sub"]:
            continue
        if spec["kind"] == "doc":
            text = text.strip()
            if len(text) < spec["min_chars"]:
                stats["drops"]["short_document"] += 1
                continue
            if bd.bad_literal(text):
                stats["drops"]["reserved_literal"] += 1
                continue
            if bd.lab.mojibake(text):
                stats["drops"]["mojibake"] += 1
                continue
            if "min_ascii" in spec:
                letters = [c for c in text[:5000] if c.isalpha()]
                if not letters or sum(c.isascii() for c in letters) < spec[
                    "min_ascii"
                ] * len(letters):
                    stats["drops"]["min_ascii"] += 1
                    continue
        try:
            text.encode()
        except UnicodeEncodeError:
            stats["drops"]["invalid_utf8"] += 1
            continue
        bad, _, hits = v.contaminated_once(text)
        if bad:
            stats["drops"]["eval_or_panel_13gram"] += 1
            stats["decontam"].update(hits)
            continue
        if tape_check(text):
            stats["decontam"]["tapes"] += 1
            continue
        n = bd.ntokens(text)
        if not n or (spec["kind"] == "qa" and n > 4096):
            stats["drops"]["empty_tokens" if not n else "qa_over_4096"] += 1
            continue
        mask = []
        if options.loss_mask == "store" and spec.get("mask_roles"):
            if screened_practice:
                mask = practice_spans(rec.get("text") or "", spec, text)
            else:
                mask = v._SPANS.get(text, [])
        page = digest(text)
        pieces = [(text, n)] if spec["kind"] == "qa" else v.chunk_unique(text, n, 4096)
        for piece, count in pieces:
            yield {
                "text": piece,
                "n": trainer_count(piece) if trainer_count else count,
                "mask": mask,
                "doc": page,
                "question": question or 0,
            }


def task_list(plan, workers, drill=None, options=DEFAULT_OPTIONS):
    unique = measured_supply(options)
    tasks = []
    for src in sorted({s for _, q in plan for s in q}):
        spec = v.SOURCES[src]
        units = [] if src == "practice" else v.list_units(src, spec, SEED)
        sizes = {}
        if any("file" in u for u in units):
            listing = (
                v.list_files_cached
                if spec["reader"] == "parquet_v2"
                else v.bd.list_files
            )
            sizes = dict(listing(spec))
        for sub, weight in (spec.get("subs") or {src: 1}).items():
            group = [u for u in units if u.get("sub", sub) == sub]
            targets = [subset_target(q, src, sub, weight) for _, q in plan]
            # Small or scarce sources have one continuous reader. Large sources use disjoint files.
            lanes = min(workers, max(1, math.ceil(sum(targets) / 100e6)))
            if drill and drill.rpartition("/")[0] == sub:
                lanes = max(2, lanes)
            if src == "cosmopedia" or src in unique:
                # Census ownership spans the whole source. Cosmopedia also pools
                # its four uneven subsets when using an alternate rendering.
                lanes = 1
            if src != "practice":
                if not group:
                    raise ValueError(f"no units for {sub}")
                lanes = min(lanes, len(group))
            # A unit may be only one of K disjoint slices of a physical file.
            known = [
                sizes[u["file"]] / u.get("K", 1)
                for u in group
                if sizes.get(u.get("file"))
            ]
            fallback = median(known) if known else 1
            group = [
                dict(
                    u, unit_bytes=(sizes.get(u.get("file"), 0) / u.get("K", 1) or None)
                )
                for u in group
            ]
            weights = [
                sum(u["unit_bytes"] or fallback for u in group[i::lanes]) or 1
                for i in range(lanes)
            ]
            for i in range(lanes):
                share = weights[i] / sum(weights)
                tasks.append(
                    (
                        src,
                        sub,
                        i,
                        group[i::lanes],
                        FINAL_ALLOWANCE * weight * share,
                        [n * share for n in targets],
                    )
                )
    return sorted(tasks, key=lambda t: -sum(t[-1]))


def lane_reader(task, work, indexes, options):
    source, sub, lane, units, _allowance, _targets = task
    v.init_worker(
        v.resolve_tokenizer("gpt2")[0], "tokenizer", indexes, 2, "plain", v.PANEL_DIR
    )
    spec = dict(v.SOURCES[source], _sub=sub)
    if source in {"dclm", "fineweb_edu"}:
        spec["cols"] = [*spec["cols"], "url"]
    if source == "finepdfs_edu_en":
        spec["opt_cols"] = ["url"]
    from trainer_tokenizer import get_tiktoken_encoding

    enc = get_tiktoken_encoding("gpt2-ctl16")

    def trainer_count(text):
        return len(enc.encode_to_numpy(text, disallowed_special=()))

    stats = {
        "drops": Counter(),
        "decontam": Counter(),
        "bytes_read": 0,
        "prefiltered": 0,
    }
    import tape_index

    tape = v.decontam.Index(work / "tapes.npz")
    short = set(json.loads((work / "short.json").read_text()))
    rows = records(source, units, lane, spec, stats)
    file = work / f"{sub.replace(':', '-')}-{lane:03}.parquet"

    def render(rec):
        return candidates(
            rec,
            spec,
            stats,
            lambda text: tape_index.matches(text, tape, short),
            options,
            trainer_count,
        )

    return rows, render, stats, file


def read_lane(
    task,
    work,
    indexes,
    options=DEFAULT_OPTIONS,
    *,
    drill=None,
    resume=None,
    upper=None,
    keep_spill=False,
):
    source, sub, lane, units, allowance, targets = task
    unique = UniquePieces() if source in measured_supply(options) else None
    offset = resume["unit_index"] if resume else 0
    reader_task = (source, sub, lane, units[offset:], allowance, targets)
    cpu_start = time.process_time()
    rows, render, stats, file = lane_reader(reader_task, work, indexes, options)
    if resume:
        # Count *yielded* records after the pinned reader's prefilters and panel exclusions.
        # Reopen just the last unit. Earlier units never need to be revisited.
        skip = resume["unit_records"] if units else resume["records"]
        for _ in range(skip):
            next(rows)
        file = file.with_suffix(".fill.parquet")
    rec_id = resume["records"] if resume else 0
    exhausted = False
    totals = []
    first_record = None
    next_report = time.monotonic() + 60
    buffer = []
    spill_tokens = 0
    with pq.ParquetWriter(file, DOC_SCHEMA, compression="zstd") as writer:
        for stage, target in enumerate(targets, 1):
            total = 0
            while total < target:
                rec = (
                    None
                    if drill == f"{sub}/{lane}" and rec_id >= 1
                    else next(rows, None)
                )
                if rec is None:
                    exhausted = True
                    break
                if first_record is None:
                    first_record = time.monotonic()
                rec_id += 1
                if time.monotonic() >= next_report:
                    print(
                        f"{sub}/{lane} stage {stage}, {rec_id} records read", flush=True
                    )
                    next_report = time.monotonic() + 60
                url = url_key(rec.get("url"))
                for row in render(rec):
                    # Character-based chunking can occasionally yield a very large piece.
                    destination = stage
                    if total >= target:
                        destination = -1  # unused tail of the crossing record
                    elif total + row["n"] > (
                        upper[stage - 1] if upper else 1.10 * target + allowance
                    ):
                        stats["drops"]["oversized_boundary_piece"] += 1
                        destination = -1
                    # A census source has a single lane and no donor. Unused boundary
                    # pieces cannot claim keys ahead of a later accepted record.
                    if unique is not None:
                        if destination == -1:
                            continue
                        reason = unique.reject(row, url, rec_id)
                        if reason:
                            stats["drops"][reason] += 1
                            continue
                    if destination == -1:
                        if not keep_spill:
                            continue
                        spill_tokens += row["n"]
                    else:
                        total += row["n"]
                    buffer.append(dict(row, url=url, record=rec_id, stage=destination))
                    if len(buffer) >= 256:
                        writer.write_table(
                            pa.Table.from_pylist(buffer, schema=DOC_SCHEMA)
                        )
                        buffer.clear()
                    if total >= target and not keep_spill:
                        break  # Discard this record's tail. Next stage starts at a fresh record.
            totals.append(total)
            print(f"{sub}/{lane} stage {stage} collected {total}", flush=True)
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=DOC_SCHEMA))
    if hasattr(rows, "close"):
        rows.close()
    stats.update(
        unit_index=offset + stats.get("unit_index", 0),
        unit_records=stats.get("unit_records", 0),
        records=rec_id,
        spill_tokens=spill_tokens,
        collected=totals,
        exhausted=exhausted,
    )
    stats["steady_seconds"] = (
        time.monotonic() - first_record if first_record is not None else 0
    )
    stats["cpu_seconds"] = time.process_time() - cpu_start
    return file, source, stats
