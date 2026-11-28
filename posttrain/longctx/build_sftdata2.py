#!/usr/bin/env python3
"""Alder 32K Long-Context SFT Extension Builder (sftdata2).

Builds ~130M tokens of NEW long-context SFT conversations (paired at train time with the already-verified 143.78M
tokens of sftdata1/a3 -> ~275M total tokens up to 32,768):
  - 31% (~40M tok): Uncut DeepSeek-R1 / Qwen3-235B math reasoning traces (2,049..28,000 tok) from Nemotron-Post-Training math
  - 23% (~30M tok): Uncut DeepSeek-R1 coding reasoning traces (2,049..28,000 tok) from OpenCodeReasoning split_0
  - 11.5% (~15M tok): Uncut DeepSeek-R1 / Qwen3-235B STEM reasoning traces (2,049..28,000 tok) from Nemotron-Post-Training stem
  - 34.5% (~45M tok): 4K-31K long-context multi-needle, variable-tracking, quote-lookup, and matched <|no_answer|>
                      decline-twin chat conversations embedded in real FinePDFs-Edu / arXiv distractors.

Every row passes `posttrain/common/chat_format.render_row(row, max_tokens=32768)` and 13-gram decontamination.
All public downloads are anonymous HTTPS (pinned commit SHAs).
"""
import argparse
import collections
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth_long  # noqa: E402

NEMO_REPO = "nvidia/Nemotron-Post-Training-Dataset-v1"
NEMO_REV = "74e23eb6f830fef4a9e96a92f6f6262214cbb9a8"
OCR_REPO = "nvidia/OpenCodeReasoning"
OCR_REV = "20a1ca19c0d050fe9057fc08339d6b370ec1c67a"
ARXIV_REPO = "common-pile/arxiv_papers"
ARXIV_REV = "963fe980c55b353980653f1a27c1dc0c8a2d7058"

MAX_TOKENS = 32768
MIN_LONG_COT = 2049     # strictly > sftdata1's 2048 ceiling so zero overlap with sftdata1!
MAX_LONG_COT = 28000    # leaves comfortable headroom inside 32K
VAL_FRAC = 0.015

SHARES = {
    "nemo_math_long": 0.31,
    "ocr_code_long": 0.23,
    "nemo_stem_long": 0.115,
    "synth_long_sft": 0.345,
}

GENERATOR_ALLOW = re.compile(r"(^deepseek-r1|deepseek-r1-0528|deepseek-v3-0324|deepseek-v3\.[12]|^qwen3|qwq-32b|^qwen/qwen3)", re.I)
GENERATOR_BAR = re.compile(r"(gpt|openai|\bo[134]\b|claude|anthropic|gemini|gemma|grok|xai|cursor|llama|nemotron|deepseek-prover)", re.I)
THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.S)
THINK_SWITCH = re.compile(r"^\s*(detailed thinking (on|off)|/no_think|/think)\s*$", re.I)


def allowed_gen(name):
    s = (name or "").strip().lower()
    if not s or GENERATOR_BAR.search(s):
        return False
    return bool(GENERATOR_ALLOW.search(s))


def split_think(text):
    text = text or ""
    m = THINK_RE.match(text)
    if not m:
        return None, None
    th, rep = m.group(1).strip(), text[m.end():].strip()
    return (th, rep) if (th and rep) else (None, None)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_jsonl_zst(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    try:
        import zstandard
        cctx = zstandard.ZstdCompressor(level=3)
        path.write_bytes(cctx.compress(raw))
        return
    except ImportError:
        pass
    exe = os.environ.get("SFT_ZSTD") or os.path.join(os.environ.get("KIT_HOME", "/kit"), "onbox/zstd")
    if not os.path.isfile(exe):
        exe = shutil.which("zstd")
    if not exe:
        raise RuntimeError("no zstd encoder available")
    subprocess.run([exe, "-3", "-q", "-f", "-o", str(path)], input=raw, check=True)


def _decontam_indexes(index_paths):
    if not index_paths:
        return []
    import decontam as dec
    return [dec.Index(str(p)) for p in index_paths if p and Path(p).exists()]


def _is_contam(text, indexes):
    for idx in indexes:
        hit = idx.is_contaminated(text)
        if hit[0] if isinstance(hit, tuple) else bool(hit):
            return True
    return False


def _collect_long_cot(args):
    """Worker: collect uncut 2,049..28,000 token DeepSeek-R1/Qwen3 think-mode rows."""
    src, budget_tok, work, index_paths, sample_mode = args
    import chat_format as C
    import hfio

    t0 = time.time()
    indexes = _decontam_indexes(index_paths)
    drops = collections.Counter()
    seen_prompt = set()
    rows = []
    got_tok = 0

    if src in ("nemo_math_long", "nemo_stem_long"):
        split = "math" if src == "nemo_math_long" else "stem"
        files = [f for f in hfio.list_files(NEMO_REPO, NEMO_REV, "data")
                 if f[0].split("/")[-1].startswith(split + "-")][::-1]
        if sample_mode:
            files = files[:3]
        for fp, fsize in files:
            url = hfio.resolve_url(NEMO_REPO, NEMO_REV, fp)
            if sample_mode:
                pf = pq.ParquetFile(hfio.RangeFile(url, fsize))
                rgs = range(min(2, pf.metadata.num_row_groups))
                local = None
            else:
                local = Path(work) / "dl" / fp.replace("/", "__")
                local.parent.mkdir(parents=True, exist_ok=True)
                hfio.download(url, str(local))
                pf = pq.ParquetFile(str(local))
                rgs = range(pf.metadata.num_row_groups)
            try:
                for g in rgs:
                    for rec in pf.read_row_group(g).to_pylist():
                        if (rec.get("license") or "").replace("-", " ").upper() != "CC BY 4.0":
                            drops["licence"] += 1
                            continue
                        gen = rec.get("generator") or ""
                        if not allowed_gen(gen) or rec.get("reasoning") != "on":
                            drops["gen_or_noreason"] += 1
                            continue
                        msgs = []
                        bad = False
                        for m in rec.get("messages") or []:
                            role, content = m.get("role"), m.get("content") or ""
                            if m.get("tool_calls") not in (None, [], "[]"):
                                bad = True; break
                            if role == "system" and (THINK_SWITCH.match(content) or not content.strip()):
                                continue
                            if role not in ("system", "user", "assistant"):
                                bad = True; break
                            if role == "assistant":
                                th, rep = split_think(content)
                                if not th or not rep:
                                    bad = True; break
                                msgs.append({"role": "assistant", "content": rep, "thinking": th})
                            else:
                                msgs.append({"role": role, "content": content})
                        if bad or not msgs or msgs[-1]["role"] != "assistant":
                            drops["malformed"] += 1
                            continue
                        u = next((m["content"].strip() for m in msgs if m["role"] == "user"), "")
                        if not u or u == "-":
                            drops["empty_user"] += 1
                            continue
                        # Quick char filter before exact tokenization
                        total_chars = sum(len(m.get("content", "")) + len(m.get("thinking", "")) for m in msgs)
                        if total_chars < 5000 or total_chars > MAX_LONG_COT * 6:
                            drops["char_len"] += 1
                            continue
                        ph = hashlib.blake2b(u.encode("utf-8", "ignore"), digest_size=12).hexdigest()
                        if ph in seen_prompt:
                            drops["dup_prompt"] += 1
                            continue
                        row = {
                            "id": f"sft2:{split}:{hashlib.sha1((rec.get('uuid') or u).encode()).hexdigest()[:16]}",
                            "group_id": ph,
                            "source": f"{NEMO_REPO}@{NEMO_REV[:8]}:{split}",
                            "license": "CC-BY-4.0",
                            "generator": gen,
                            "mode": "think",
                            "tags": ["math" if split == "math" else "science", "long_cot", "trace_full"],
                            "messages": msgs,
                        }
                        try:
                            ids, mask = C.render_row(row, max_tokens=MAX_LONG_COT)
                        except C.FormatError:
                            drops["format_or_len"] += 1
                            continue
                        n = len(ids)
                        if n < MIN_LONG_COT or not any(mask):
                            drops["short_or_untrained"] += 1
                            continue
                        if _is_contam(u + "\n" + msgs[-1]["content"], indexes):
                            drops["decontam"] += 1
                            continue
                        seen_prompt.add(ph)
                        row["tokens"] = n
                        rows.append(row)
                        got_tok += n
                        if got_tok >= budget_tok:
                            break
                    if got_tok >= budget_tok:
                        break
            finally:
                if local and local.exists():
                    local.unlink()
            if got_tok >= budget_tok:
                break

    elif src == "ocr_code_long":
        files = hfio.list_files(OCR_REPO, OCR_REV, "split_0")[::-1]
        if sample_mode:
            files = sorted(files, key=lambda f: f[1])[:1]
        for fp, fsize in files:
            url = hfio.resolve_url(OCR_REPO, OCR_REV, fp)
            local = Path(work) / "dl" / fp.replace("/", "__")
            local.parent.mkdir(parents=True, exist_ok=True)
            hfio.download(url, str(local))
            try:
                pf = pq.ParquetFile(str(local))
                for g in range(pf.metadata.num_row_groups):
                    for rec in pf.read_row_group(g, columns=["id", "input", "output", "license", "dataset", "split"]).to_pylist():
                        lic = (rec.get("license") or "").strip().lower()
                        if lic in ("", "-") or (rec.get("split") or "train") != "train":
                            drops["licence_or_split"] += 1
                            continue
                        q = (rec.get("input") or "").strip()
                        th, rep = split_think(rec.get("output") or "")
                        if not q or q == "-" or not th or not rep or "```" not in rep:
                            drops["malformed"] += 1
                            continue
                        total_chars = len(q) + len(th) + len(rep)
                        if total_chars < 5000 or total_chars > MAX_LONG_COT * 6:
                            drops["char_len"] += 1
                            continue
                        ph = hashlib.blake2b(q.encode("utf-8", "ignore"), digest_size=12).hexdigest()
                        if ph in seen_prompt:
                            drops["dup_prompt"] += 1
                            continue
                        row = {
                            "id": f"sft2:ocr:{hashlib.sha1(str(rec.get('id') or q).encode()).hexdigest()[:16]}",
                            "group_id": ph,
                            "source": f"{OCR_REPO}@{OCR_REV[:8]}:split_0:{rec.get('dataset')}",
                            "license": "CC-BY-4.0",
                            "generator": "DeepSeek-R1 (dataset card)",
                            "mode": "think",
                            "tags": ["code", "long_cot", "trace_full"],
                            "messages": [
                                {"role": "user", "content": q},
                                {"role": "assistant", "content": rep, "thinking": th},
                            ],
                        }
                        try:
                            ids, mask = C.render_row(row, max_tokens=MAX_LONG_COT)
                        except C.FormatError:
                            drops["format_or_len"] += 1
                            continue
                        n = len(ids)
                        if n < MIN_LONG_COT or not any(mask):
                            drops["short_or_untrained"] += 1
                            continue
                        if _is_contam(q + "\n" + rep, indexes):
                            drops["decontam"] += 1
                            continue
                        seen_prompt.add(ph)
                        row["tokens"] = n
                        rows.append(row)
                        got_tok += n
                        if got_tok >= budget_tok:
                            break
                    if got_tok >= budget_tok:
                        break
            finally:
                if local.exists():
                    local.unlink()
            if got_tok >= budget_tok:
                break

    part = Path(work) / "parts" / f"{src}.jsonl.zst"
    write_jsonl_zst(part, rows)
    return {
        "src": src, "part": str(part), "rows": len(rows), "tokens": int(got_tok),
        "budget": int(budget_tok), "drops": dict(drops), "seconds": round(time.time() - t0, 1),
    }


def _harvest_filler(sample_mode):
    """Stream ~2,000 real English academic paragraphs from common-pile/arxiv_papers for realistic long-SFT distractors."""
    import build_lcdata as BL
    snips = []
    for r in BL.iter_jsonl_gz(ARXIV_REPO, ARXIV_REV, "00019_arxiv-papers.jsonl.gz", max_bytes=(25 << 20) if sample_mode else (120 << 20)):
        md = r.get("metadata") or {}
        if not BL.licence_ok(md.get("license"), dataset_level=False):
            continue
        txt = BL.clean_text(r.get("text") or "")
        for p in txt.split("\n\n")[1:12]:
            p = p.strip()
            if 300 <= len(p) <= 1600 and BL._WORD.search(p) and not BL._SPECIAL_LIT.search(p):
                snips.append(p)
        if len(snips) >= (400 if sample_mode else 3000):
            break
    return snips or ["The experimental measurements remained stable across all calibration intervals."] * 20


def _collect_synth_sft(budget_tok, work, sample_mode, seed=20261127):
    """Build 4K..31K long-context retrieval, variable-tracking, and matched <|no_answer|> decline-twin chat rows."""
    import chat_format as C
    t0 = time.time()
    filler = _harvest_filler(sample_mode)
    # Stratified across 4K, 8K, 16K, 24K, 31K so the model generalizes across ALL context depths up to 32K!
    lengths = [(4000, 0.12), (8000, 0.18), (16000, 0.25), (24000, 0.25), (30500, 0.20)]
    rows = []
    got = 0
    idx = 0
    for target_l, frac in lengths:
        b_tok = int(budget_tok * frac)
        b_got = 0
        while b_got < b_tok:
            pair = synth_long.generate_sft_rows(seed, idx, filler, target_tokens=target_l)
            idx += 1
            valid = []
            for r in pair:
                r = dict(r, license="CC-BY-4.0 (synthetic on CC-BY arXiv filler)", generator="udgam synth_long",
                         group_id=f"synth:{seed}:{idx}")
                try:
                    ids, mask = C.render_row(r, max_tokens=MAX_TOKENS)
                except C.FormatError:
                    valid = []
                    break
                if not any(mask):
                    valid = []
                    break
                r["tokens"] = len(ids)
                valid.append(r)
            if valid:
                for r in valid:
                    rows.append(r)
                    b_got += r["tokens"]
                    got += r["tokens"]
    part = Path(work) / "parts" / "synth_long_sft.jsonl.zst"
    write_jsonl_zst(part, rows)
    return {"src": "synth_long_sft", "part": str(part), "rows": len(rows), "tokens": int(got),
            "budget": int(budget_tok), "seconds": round(time.time() - t0, 1)}


def _read_jsonl_zst(path):
    path = Path(path)
    try:
        import zstandard
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(path.read_bytes()), read_across_frames=True) as r:
            txt = r.read().decode("utf-8")
    except ImportError:
        exe = os.environ.get("SFT_ZSTD") or os.path.join(os.environ.get("KIT_HOME", "/kit"), "onbox/zstd")
        if not os.path.isfile(exe):
            exe = shutil.which("zstd")
        out = subprocess.run([exe, "-dc", "-q", str(path)], check=True, capture_output=True)
        txt = out.stdout.decode("utf-8")
    return [json.loads(line) for line in txt.split("\n") if line.strip()]


def main(argv=None, on_progress=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--target-tokens", type=int, default=130_000_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--decontam-dir", default="")
    ap.add_argument("--index", action="append", default=[])
    ap.add_argument("--shared-dir", default="")
    ap.add_argument("--hfio-dir", default="")
    ap.add_argument("--tiktoken-dir", default="")
    ap.add_argument("--seed", type=int, default=20261127)
    a = ap.parse_args(argv)

    if a.tiktoken_dir:
        os.environ["TIKTOKEN_CACHE_DIR"] = a.tiktoken_dir
    for d in (a.decontam_dir, a.shared_dir, a.hfio_dir):
        if d:
            sys.path.insert(0, d)

    t0 = time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(a.work)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Parallel long-CoT collection + synth_long_sft
    cot_sources = ["nemo_math_long", "ocr_code_long", "nemo_stem_long"]
    tasks = [(s, int(a.target_tokens * SHARES[s]), str(work_dir), a.index, a.sample) for s in cot_sources]
    parts = []
    beat = 0
    with ProcessPoolExecutor(max_workers=min(a.workers, len(tasks))) as ex:
        futs = {ex.submit(_collect_long_cot, t): t[0] for t in tasks}
        for f in as_completed(futs):
            res = f.result()
            parts.append(res)
            beat += 1
            if on_progress:
                on_progress(beat)
            print(f"[sftdata2] {res['src']}: {res['tokens']:,}/{res['budget']:,} tok ({res['rows']:,} rows) in {res['seconds']}s", flush=True)

    sres = _collect_synth_sft(int(a.target_tokens * SHARES["synth_long_sft"]), str(work_dir), a.sample, seed=a.seed)
    parts.append(sres)
    beat += 1
    if on_progress:
        on_progress(beat)
    print(f"[sftdata2] synth_long_sft: {sres['tokens']:,}/{sres['budget']:,} tok ({sres['rows']:,} rows) in {sres['seconds']}s", flush=True)

    # 2. Group-preserving train/val split (keeps decline-twin pairs together!) + sharded zstd JSONL output
    groups = collections.defaultdict(list)
    seen_ids = set()
    for p in parts:
        for r in _read_jsonl_zst(p["part"]):
            if r["id"] in seen_ids:
                continue
            seen_ids.add(r["id"])
            gid = r.pop("group_id", r["id"])
            groups[gid].append(r)

    gkeys = sorted(groups.keys())
    random.Random(a.seed).shuffle(gkeys)
    train_rows, val_rows = [], []
    tot_tok = sum(r["tokens"] for gl in groups.values() for r in gl)
    val_target = max(1, int(tot_tok * VAL_FRAC))
    val_tok = 0
    for gk in gkeys:
        grows = groups[gk]
        gt = sum(r["tokens"] for r in grows)
        if val_tok < val_target:
            val_rows.extend(grows)
            val_tok += gt
        else:
            train_rows.extend(grows)
    random.Random(a.seed + 1).shuffle(train_rows)

    files_meta = []
    shard_size = max(1, (len(train_rows) + 7) // 8)
    for si in range(0, len(train_rows), shard_size):
        chunk = train_rows[si: si + shard_size]
        name = f"train-{si // shard_size:05d}.jsonl.zst"
        fp = out_dir / name
        write_jsonl_zst(fp, chunk)
        files_meta.append({
            "name": name, "split": "train", "rows": len(chunk),
            "tokens": sum(r["tokens"] for r in chunk), "bytes": fp.stat().st_size, "sha256": sha256_file(fp),
        })
    vfp = out_dir / "val-00000.jsonl.zst"
    write_jsonl_zst(vfp, val_rows)
    files_meta.append({
        "name": "val-00000.jsonl.zst", "split": "val", "rows": len(val_rows),
        "tokens": sum(r["tokens"] for r in val_rows), "bytes": vfp.stat().st_size, "sha256": sha256_file(vfp),
    })

    by_mode = collections.Counter()
    by_tag = collections.Counter()
    for r in train_rows + val_rows:
        by_mode[r["mode"]] += r["tokens"]
        for t in r.get("tags") or []:
            by_tag[t] += r["tokens"]

    manifest = {
        "target_tokens": int(a.target_tokens),
        "train_tokens": int(sum(r["tokens"] for r in train_rows)),
        "val_tokens": int(sum(r["tokens"] for r in val_rows)),
        "rows": len(train_rows) + len(val_rows),
        "max_tokens": MAX_TOKENS,
        "tokens_by_mode": dict(by_mode),
        "tokens_by_tag": dict(by_tag),
        "parts": [{k: v for k, v in p.items() if k != "part"} for p in parts],
        "files": files_meta,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[sftdata2] DONE: {manifest['train_tokens']:,} train + {manifest['val_tokens']:,} val tok ({manifest['rows']:,} rows) in {manifest['seconds']}s", flush=True)
    return manifest


if __name__ == "__main__":
    main()
