"""Source registry: work units and readers for every adapter, at sample scale (local tests) and full scale.

A unit is one piece of reading work: one parquet file (full) or one row group of it (sample), a byte range of a
JSONL file, the oasst2 file, or a block of practice conversations. Units of each source come in a fixed order
(public files from the END of each list: pretraining read prefixes), so a build is reproducible.
"""

import json
import os
from pathlib import Path

import hfio
from adapters import dolly, nemo_pt, ocr, oasst2, practice, tools_public

SAMPLE_ROWGROUPS = 1


def _parquet_records(repo, rev, path, size, sample, columns=None, work=None, rowgroups=None):
    import pyarrow.parquet as pq

    url = hfio.resolve_url(repo, rev, path)
    if sample:
        f = pq.ParquetFile(hfio.RangeFile(url, size))
        groups = rowgroups or list(range(min(SAMPLE_ROWGROUPS, f.metadata.num_row_groups)))
        for g in groups:
            yield from f.read_row_group(g, columns=columns).to_pylist()
        return
    local = Path(work) / "dl" / path.replace("/", "__")
    local.parent.mkdir(parents=True, exist_ok=True)
    hfio.download(url, str(local))
    try:
        f = pq.ParquetFile(str(local))
        for g in range(f.metadata.num_row_groups):
            yield from f.read_row_group(g, columns=columns).to_pylist()
    finally:
        os.remove(local)  # the rented machine's scratch copy only


def nemo_units(split, sample):
    files = [f for f in hfio.list_files(nemo_pt.REPO, nemo_pt.REV, "data")
             if f[0].split("/")[-1].startswith(split + "-")]
    files = files[::-1]
    if sample:
        files = files[:sample]
    return [{"source": f"nemo_{split}", "split": split, "path": p, "size": s} for p, s in files]


def ocr_units(sample):
    files = hfio.list_files(ocr.REPO, ocr.REV, "split_0")[::-1]
    if sample:
        # each file is a single row group of 240-380 MB; the sample reads the smallest file once
        files = sorted(files, key=lambda f: f[1])[:1]
    return [{"source": "ocr", "path": p, "size": s} for p, s in files]


def dolly_units(sample):
    return [{"source": "dolly"}]


def agentic_units(sample, chunk=256 << 20):
    size = dict(hfio.list_files(tools_public.AGENTIC["repo"], tools_public.AGENTIC["rev"], "data"))[
        tools_public.AGENTIC["path"]]
    if sample:
        return [{"source": "agentic", "start": size - (i + 1) * (3 << 20), "end": size - i * (3 << 20)}
                for i in range(sample)]
    units, end = [], size
    while end > 0:
        start = max(0, end - chunk)
        units.append({"source": "agentic", "start": start, "end": end})
        end = start
    return units


def toucan_units(sample):
    files = hfio.list_files(tools_public.TOUCAN["repo"], tools_public.TOUCAN["rev"], "Qwen3")[::-1]
    if sample:
        files = files[:sample]
    return [{"source": "toucan", "path": p, "size": s} for p, s in files]


def oasst_units(sample):
    return [{"source": "oasst2"}]


# [MEASURED, 26 Nov sample build in contract format] per-family rendered tokens per row / pair, slightly conservative
# so each family generates ~1.35x its exact token quota instead of starving short families (ask_clarify, pushback).
PRACTICE_TOK_PER_ROW = {
    "calc_code": 195, "read_quote": 225, "not_in_passage": 255, "tool_choice": 820,
    "state_turns": 520, "pushback": 95, "planted": 300, "ask_clarify": 75, "notes": 700,
}
TWIN_TOK_PER_PAIR = {
    "calc_code": 340, "not_in_passage": 800, "tool_choice": 1500,
}


def practice_units(sample, token_quota, block=2000):
    """Blocks of practice conversations per family sized to token_quota * share, interleaved across families."""
    per_fam = []
    for fam, share in practice.FAMILY_SHARES.items():
        tpr = PRACTICE_TOK_PER_ROW[fam]
        n = max(1, int(token_quota * share / tpr * 1.35) + 1)
        b = min(block, n)
        per_fam.append([{"source": "practice", "family": fam, "start": start, "n": min(b, n - start)}
                        for start in range(0, n, b)])
    units = []
    while any(per_fam):
        for lst in per_fam:
            if lst:
                units.append(lst.pop(0))
    return units


def twin_units(token_quota, block=1000):
    """Blocks of decline-twin pairs per family sized to equal token quotas, interleaved across families."""
    per_fam = []
    fam_q = token_quota / len(practice.TWINS)
    for fam in practice.TWINS:
        tpp = TWIN_TOK_PER_PAIR[fam]
        n = max(1, int(fam_q / tpp * 1.35) + 1)
        b = min(block, n)
        per_fam.append([{"source": "twins", "family": fam, "start": start, "n": min(b, n - start)}
                        for start in range(0, n, b)])
    units = []
    while any(per_fam):
        for lst in per_fam:
            if lst:
                units.append(lst.pop(0))
    return units


def read_unit(u, sample, work, practice_parent, pools_dir, exclude_ids=None):
    """Yield (candidate rows, drop reasons, dedup key) per input record."""
    s = u["source"]
    ex_map = exclude_ids or {}
    if s.startswith("nemo_"):
        for rec in _parquet_records(nemo_pt.REPO, nemo_pt.REV, u["path"], u["size"], sample, work=work):
            rows, drops = nemo_pt.convert(rec, u["split"])
            yield rows, drops, None
    elif s == "ocr":
        for rec in _parquet_records(ocr.REPO, ocr.REV, u["path"], u["size"], sample, work=work,
                                    columns=["id", "input", "output", "license", "dataset", "split"]):
            rows, drops = ocr.convert(rec)
            yield rows, drops, None
    elif s == "agentic":
        url = hfio.resolve_url(tools_public.AGENTIC["repo"], tools_public.AGENTIC["rev"], tools_public.AGENTIC["path"])
        for line in hfio.iter_jsonl_range(url, u["start"], u["end"]):
            try:
                rec = json.loads(line)
            except Exception:
                yield [], ["bad_json"], None
                continue
            rows, drops = tools_public.convert_agentic(rec)
            yield rows, drops, None
    elif s == "toucan":
        ex = ex_map.get(tools_public.TOUCAN["repo"], ())
        for rec in _parquet_records(tools_public.TOUCAN["repo"], tools_public.TOUCAN["rev"], u["path"], u["size"],
                                    sample, work=work):
            if ex and rec.get("uuid") in ex:
                yield [], ["panel_exclude_id"], None
                continue
            rows, drops = tools_public.convert_toucan(rec)
            yield rows, drops, None
    elif s == "oasst2":
        ex = ex_map.get(oasst2.REPO, ())
        recs = list(_parquet_records(oasst2.REPO, oasst2.REV, oasst2.FILE, None, False, columns=oasst2.COLS,
                                     work=work)) if not sample else _oasst_sample(work)
        for tree_id, k, path in oasst2.threads(recs):
            if ex and (tree_id in ex or any(m["message_id"] in ex for m in path)):
                yield [], ["panel_exclude_id"], "full"
                continue
            rows, drops = oasst2.convert_tree(tree_id, k, path)
            yield rows, drops, "full"
    elif s == "dolly":
        url = hfio.resolve_url(dolly.REPO, dolly.REV, dolly.FILE)
        for i, line in enumerate(hfio._open(url, timeout=120).read().decode("utf-8").splitlines()):
            if line.strip():
                rows, drops = dolly.convert(json.loads(line), i)
                yield rows, drops, None
    elif s == "practice":
        for rows, drops in practice.generate_rows(practice_parent, pools_dir, u["family"], u["start"], u["n"]):
            yield rows, drops, "exact_only"
    elif s == "twins":
        for rows, drops in practice.decline_twins(practice_parent, pools_dir, u["family"], u["start"], u["n"]):
            yield rows, drops, "exact_only"
    else:
        raise ValueError(s)


def _oasst_sample(work):
    """The sample build reads the whole 63 MB oasst2 train file once (trees need every message)."""
    cache = Path(work) / "oasst2_train.parquet"
    if not cache.exists():
        hfio.download(hfio.resolve_url(oasst2.REPO, oasst2.REV, oasst2.FILE), str(cache))
    import pyarrow.parquet as pq
    return pq.read_table(str(cache), columns=oasst2.COLS).to_pylist()
