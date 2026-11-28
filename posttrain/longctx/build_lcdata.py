#!/usr/bin/env python3
"""Alder 32K/64K Long-Context Mid-Training Corpus Builder (lcdata1).

Builds the 3.6B-token NEW long-context pool (paired at train time with 40% = 2.4B fresh unseen Alder S3 replay
shards already in R2 -> 6.0B tokens total across LC-1 8K, LC-2 32K, LC-3 64K), plus held-out `val_long.parquet`
(full-length documents >= 66,000 tokens for 32K & 64K evaluation).

All downloads use plain anonymous HTTPS (no HF token sent). Every source is pinned to an immutable commit SHA,
licence-checked (public domain / ODC-By / CC-BY / CC-BY-SA / Blue Oak permissive), English-checked, and 13-gram
decontaminated against the 12-file Alder panel, v3 tapes, extra evals, and held-out val_long.

Output layout:
  OUT/train/shard_00000.parquet ...   (columns: text, src, n_tok, bucket in {"8k", "32k", "64k"}, zstd)
  OUT/val_long/val_long.parquet       (columns: text, src, n_tok; full-length docs >= 66,000 tokens)
  OUT/manifest.json                   (files with size & sha256, per-source tokens, length buckets, drops, gates)
"""
import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synth_long  # noqa: E402

# ------------------------------------------------------------------ pinned public sources (immutable commit SHAs)
FINEPDFS_REPO = "HuggingFaceFW/finepdfs-edu"
FINEPDFS_REV = "9cfabe2127faca99b3d5c4dc6d1fcb397399ebde"

FINEWEB_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"

ARXIV_REPO = "common-pile/arxiv_papers"
ARXIV_REV = "963fe980c55b353980653f1a27c1dc0c8a2d7058"

DOAB_REPO = "common-pile/doab"
DOAB_REV = "89e7a35935045f2b268a2229347e38f16fbeb729"

GUTENBERG_REPO = "common-pile/project_gutenberg"
GUTENBERG_REV = "01dc90a5002f8977c7fb03a372c14bca29c65cf1"

STACKV2_REPO = "common-pile/stackv2"
STACKV2_REV = "d0e3266fce12d25de28f2576ffb7272c18b0148f"

# Exact share of the 3.6B long pool (becomes 60% of 6.0B alongside 40% fresh Alder S3 replay)
SHARES = {
    "finepdfs_edu": 0.30,
    "stackv2_repos": 0.24,
    "arxiv": 0.11,
    "doab": 0.07,
    "fineweb_edu_long": 0.10,
    "gutenberg": 0.05,
    "synth_long": 0.13,
}

# Mainstream-language Stack v2 shards (probed non-CSV/non-notebook blocks + additional clean shards)
STACKV2_TRAIN_FILES = [
    f"documents/{i:05d}_stackv2.jsonl.gz"
    for i in (
        303, 500, 553, 217, 246, 522, 330, 268, 126, 360, 402, 367,
        415, 440, 472, 512, 540, 580, 610, 640, 670, 700, 725, 750,
    )
]

PERMISSIVE_CODE = {
    "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense", "cc0-1.0",
    "0bsd", "zlib", "bsl-1.0", "artistic-2.0", "ncsa", "postgresql", "mit-0", "wtfpl",
    "python-2.0", "ruby", "apache 2.0", "bsd 3-clause", "bsd 2-clause",
}
CODE_LANGS = {
    "Python", "JavaScript", "TypeScript", "Java", "C", "C++", "C#", "Go", "Rust", "PHP", "Ruby", "Shell",
    "Kotlin", "Swift", "Scala", "Lua", "Haskell", "R", "Julia", "Perl", "Dart", "Markdown", "SQL", "Cuda",
    "Verilog", "VHDL", "Zig", "Nim", "OCaml", "Elixir", "Clojure", "TeX", "Makefile", "CMake", "Dockerfile",
}
_CODE_BAD_PATH = re.compile(
    r"(^|/)(vendor|vendors|node_modules|third[_-]?party|external|dist|build|\.git|"
    r"data|datasets|fixtures|testdata|test_data)/|\.min\.(js|css)$|\.map$|"
    r"(^|/)(package-lock|yarn\.lock|composer\.lock|Cargo\.lock)", re.I
)
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RULE = re.compile(r"([_\-=.*~])\1{9,}")
_MULTI_NL = re.compile(r"\n{3,}")
_TRAIL_WS = re.compile(r"[ \t]+\n")
_WORD = re.compile(r"[A-Za-z]+")
_SPECIAL_LIT = re.compile(r"<\|(?:endoftext|im_start|im_end|think|think_off|tool_call|tool_response|no_answer|cite|ask|cannot)\|>")
EN_SW = set(
    "the of and to in a is that for it as was with be by on not he i this are or his from at which but have "
    "an they you were her she all their there has been one we its would will had more can if who so what them "
    "other than these may when into also any only some no".split()
)
FOREIGN_SW = set(
    "der die und das nicht ist ein eine zu den von mit sich auf für le la les et est une dans pour qui pas "
    "sur el los las que por una con para del het een van ik niet il che di della per non sono och att".split()
)

_PG_START = re.compile(r"^\*{3}\s*START OF (THE|THIS) PROJECT GUTENBERG.*$", re.I | re.M)
_PG_END = re.compile(r"^\*{3}\s*END OF (THE|THIS) PROJECT GUTENBERG.*$", re.I | re.M)

MAX_PIECE_TOK = 65000
TAIL_MIN_TOK = 4096
MAX_PIECES_PER_DOC = 4
EVAL_MIN_TOK = 66000
SHARD_TARGET_TOK = 180_000_000

SCHEMA_TRAIN = pa.schema([
    ("text", pa.large_string()),
    ("src", pa.string()),
    ("n_tok", pa.int32()),
    ("bucket", pa.string()),
])
SCHEMA_VAL = pa.schema([
    ("text", pa.large_string()),
    ("src", pa.string()),
    ("n_tok", pa.int32()),
])


# ------------------------------------------------------------------ tokenizer & text helpers
_ENC = None


def enc():
    global _ENC
    if _ENC is None:
        import tiktoken
        _ENC = tiktoken.get_encoding("gpt2")
    return _ENC


def tok_len(text):
    return len(enc().encode_ordinary(text))


def clean_text(t):
    t = t.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    t = _CTRL.sub("", t)
    t = _RULE.sub(lambda m: m.group(1) * 3, t)
    t = _TRAIL_WS.sub("\n", t)
    t = _MULTI_NL.sub("\n\n", t)
    return t.strip()


def strip_gutenberg(t):
    m = _PG_START.search(t, 0, max(20000, len(t) // 4))
    if m:
        t = t[m.end():]
    m = _PG_END.search(t, len(t) * 3 // 4)
    if m:
        t = t[:m.start()]
    return clean_text(t)


def english_ok(text, min_ratio=0.14):
    s = text[:20000] + " " + text[len(text) // 2: len(text) // 2 + 20000]
    w = _WORD.findall(s.lower())
    if len(w) < 150:
        return False
    en = sum(x in EN_SW for x in w)
    fo = sum(x in FOREIGN_SW for x in w)
    return (en / len(w)) >= min_ratio and (fo / max(1, en)) <= 0.35


def licence_ok(lic, dataset_level=False):
    if not lic:
        return True if dataset_level else False
    s = str(lic).lower()
    if re.search(r"non-?commercial|no-?deriv|\bnc\b|\bnd\b|-nc|-nd", s):
        return False
    if any(k in s for k in ("public domain", "cc0", "creative commons zero", "cc-by", "cc by", "creative commons - attribution")):
        return True
    return False


def chunk_to_pieces(text, max_tok=MAX_PIECE_TOK, min_tok=TAIL_MIN_TOK, max_pieces=MAX_PIECES_PER_DOC, rng=None):
    """Split a long document at paragraph boundaries into <= max_tok pieces (returns [(piece_text, n_tok)])."""
    n = tok_len(text)
    if n < min_tok:
        return []
    if n <= max_tok:
        return [(text, n)]
    paras = text.split("\n\n")
    pieces, cur, cur_tok = [], [], 0
    for p in paras:
        pt = tok_len(p) + 1
        if pt > max_tok:
            # Split oversized single paragraph by lines
            for ln in p.split("\n"):
                lt = tok_len(ln) + 1
                if cur and cur_tok + lt > max_tok:
                    joined = "\n\n".join(cur)
                    jn = tok_len(joined)
                    if jn >= min_tok:
                        pieces.append((joined, jn))
                    cur, cur_tok = [], 0
                if lt <= max_tok:
                    cur.append(ln)
                    cur_tok += lt
            continue
        if cur and cur_tok + pt > max_tok:
            joined = "\n\n".join(cur)
            jn = tok_len(joined)
            if jn >= min_tok:
                pieces.append((joined, jn))
            cur, cur_tok = [p], pt
        else:
            cur.append(p)
            cur_tok += pt
    if cur:
        joined = "\n\n".join(cur)
        jn = tok_len(joined)
        if jn >= min_tok:
            pieces.append((joined, jn))
    if len(pieces) > max_pieces:
        start = (rng.randint(0, len(pieces) - max_pieces)) if rng else 0
        pieces = pieces[start: start + max_pieces]
    return pieces


def length_bucket(n_tok):
    if n_tok <= 12000:
        return "8k"
    if n_tok <= 36000:
        return "32k"
    return "64k"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ anonymous HTTPS streaming
def resolve_url(repo, rev, path):
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"


def iter_jsonl_gz(repo, rev, path, max_bytes=0, retries=8):
    """Stream .jsonl.gz anonymously over HTTPS with Range resume; gunzip on the fly."""
    url = resolve_url(repo, rev, path)
    pos, d, buf, attempt = 0, zlib.decompressobj(31), b"", 0
    while True:
        headers = {"User-Agent": "alder-lcdata/1"}
        if pos:
            headers["Range"] = f"bytes={pos}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    pos += len(chunk)
                    attempt = 0
                    data = d.decompress(chunk)
                    if data:
                        buf += data
                        while True:
                            nl = buf.find(b"\n")
                            if nl < 0:
                                break
                            line = buf[:nl]
                            buf = buf[nl + 1:]
                            if line.strip():
                                yield json.loads(line)
                    if max_bytes and pos >= max_bytes:
                        return
                break
        except Exception:
            attempt += 1
            if attempt > retries:
                raise
            time.sleep(min(30, 2 ** attempt))
    if buf.strip():
        try:
            yield json.loads(buf)
        except Exception:
            pass


def download_file(url, dst, retries=6):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    pos = tmp.stat().st_size if tmp.exists() else 0
    for attempt in range(retries):
        headers = {"User-Agent": "alder-lcdata/1"}
        if pos:
            headers["Range"] = f"bytes={pos}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "ab" if pos else "wb") as f:
                while True:
                    b = r.read(4 << 20)
                    if not b:
                        break
                    f.write(b)
                    pos += len(b)
            os.replace(tmp, dst)
            return dst
        except Exception:
            if attempt + 1 >= retries:
                raise
            time.sleep(min(30, 2 ** attempt))


# ------------------------------------------------------------------ decontamination
class DecontamChecker:
    """Fast 13-gram checker combining panel + v3 benchmark + extra indexes + val_long 10-grams."""

    def __init__(self, index_paths, exclude_ids=None, val_10grams=None):
        self.indexes = []
        if index_paths:
            import decontam as dec
            for p in index_paths:
                if p and Path(p).exists():
                    self.indexes.append(dec.Index(str(p)))
        self.exclude_ids = exclude_ids or set()
        self.val_10grams = val_10grams or set()

    def is_contaminated(self, text, doc_id=None):
        if doc_id and doc_id in self.exclude_ids:
            return "exclude_id"
        for idx in self.indexes:
            hit = idx.is_contaminated(text)
            if (hit[0] if isinstance(hit, tuple) else bool(hit)):
                return "decontam_13gram"
        if self.val_10grams:
            ws = re.findall(r"[a-z0-9]+", text[:25000].lower())
            if len(ws) >= 10:
                step = max(1, (len(ws) - 10) // 40)
                for i in range(0, len(ws) - 9, step):
                    if " ".join(ws[i: i + 10]) in self.val_10grams:
                        return "val_long_overlap"
        return None


def extract_10grams(texts, per_doc=30):
    grams = set()
    for t in texts:
        ws = re.findall(r"[a-z0-9]+", t[:40000].lower())
        if len(ws) < 10:
            continue
        step = max(1, (len(ws) - 10) // per_doc)
        for i in range(0, len(ws) - 9, step):
            grams.add(" ".join(ws[i: i + 10]))
    return grams


# ------------------------------------------------------------------ repo-level Stack v2 concatenation
def iter_stackv2_repos(files, max_bytes_per_file, drops):
    """Stream permissive non-vendor code files, group by repo URL, concatenate into 8K-65K multi-file repo docs."""
    for path in files:
        repos = collections.defaultdict(list)
        for r in iter_jsonl_gz(STACKV2_REPO, STACKV2_REV, path, max_bytes=max_bytes_per_file):
            md = r.get("metadata") or {}
            lic = str(md.get("license") or "").lower()
            if lic not in PERMISSIVE_CODE:
                drops["code_licence"] += 1
                continue
            det = md.get("detected_licenses") or []
            if any(str(x).lower() not in PERMISSIVE_CODE for x in det):
                drops["code_licence_det"] += 1
                continue
            if md.get("language") not in CODE_LANGS:
                drops["code_lang"] += 1
                continue
            if md.get("is_vendor") or md.get("is_generated"):
                drops["code_vendor"] += 1
                continue
            fpath = md.get("path") or md.get("file_path") or ""
            if _CODE_BAD_PATH.search(fpath):
                drops["code_path"] += 1
                continue
            txt = r.get("text") or ""
            if not (150 <= len(txt) <= 120_000) or _SPECIAL_LIT.search(txt):
                drops["code_len_or_spec"] += 1
                continue
            repo = md.get("repo_name") or md.get("repository_name") or (md.get("url") or "").split("/blob/")[0]
            if not repo:
                drops["code_no_repo"] += 1
                continue
            repos[repo].append((fpath, txt))
        # Emit concatenated repos with >= 2 files and >= 8K tokens
        for repo, flist in repos.items():
            if len(flist) < 2:
                continue
            flist.sort(key=lambda x: (0 if "readme" in x[0].lower() else 1, x[0]))
            parts = []
            chars = 0
            for fp, txt in flist:
                hdr = f"==> {fp} <==\n" if fp else ""
                parts.append(hdr + clean_text(txt))
                chars += len(txt)
                if chars >= 320_000:
                    break
            doc = "\n\n".join(parts)
            if len(doc) >= 24_000:
                yield repo, doc


# ------------------------------------------------------------------ workers
def _collect_val_long(args):
    """Collect held-out >= 66K token docs from dedicated held-out files NEVER used in training."""
    work, index_paths, exclude_ids, target_docs, sample_mode = args
    checker = DecontamChecker(index_paths, exclude_ids=exclude_ids)
    docs = []
    # Dedicated held-out files: arxiv 21, doab 12, gutenberg 29, finepdfs 000_00099
    plan = [
        ("arxiv", ARXIV_REPO, ARXIV_REV, "00021_arxiv-papers.jsonl.gz", 15, False, 0.12),
        ("doab", DOAB_REPO, DOAB_REV, "00012_doab.json.gz", 20, False, 0.20),
        ("gutenberg", GUTENBERG_REPO, GUTENBERG_REV, "v0/documents/00029_pg.jsonl.gz", 25, True, 0.20),
    ]
    if sample_mode:
        plan = [(s, r, rv, f, max(2, cap // 6), dl, er) for s, r, rv, f, cap, dl, er in plan]
    for src, repo, rev, fpath, cap, ds_lic, min_en in plan:
        got = 0
        stream = iter_jsonl_gz(repo, rev, fpath, max_bytes=(40 << 20) if sample_mode else 0)
        if src == "doab":
            # Group consecutive sections by book_id
            grouped = []
            cur_id, secs = None, []
            for r in stream:
                b = (r.get("metadata") or {}).get("book_id")
                if b != cur_id and secs:
                    grouped.append((secs[0], "\n\n".join((x.get("text") or "").strip() for x in secs)))
                    secs = []
                    if len(grouped) >= cap * 4:
                        break
                cur_id = b
                secs.append(r)
            if secs:
                grouped.append((secs[0], "\n\n".join((x.get("text") or "").strip() for x in secs)))
            it = ((r0, txt) for r0, txt in grouped)
        else:
            it = ((r, r.get("text") or "") for r in stream)
        for r, text in it:
            md = r.get("metadata") or {}
            if not licence_ok(md.get("license"), dataset_level=ds_lic):
                continue
            if len(text) < EVAL_MIN_TOK * 2.5:
                continue
            text = strip_gutenberg(text) if src == "gutenberg" else clean_text(text)
            if _SPECIAL_LIT.search(text) or not english_ok(text, min_en):
                continue
            n = tok_len(text)
            if n < EVAL_MIN_TOK:
                continue
            if checker.is_contaminated(text, str(r.get("id") or "")):
                continue
            docs.append((text, src, n))
            got += 1
            if got >= cap or len(docs) >= target_docs:
                break
        if len(docs) >= target_docs:
            break
    # Also grab long modern PDFs from finepdfs-edu file 000_00099 (dedicated eval file!)
    if len(docs) < target_docs and not sample_mode:
        local = download_file(resolve_url(FINEPDFS_REPO, FINEPDFS_REV, "data/eng_Latn/train/000_00099.parquet"),
                              Path(work) / "dl" / "finepdfs_val.parquet")
        try:
            pf = pq.ParquetFile(str(local))
            got_pdf = 0
            for g in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(g, columns=["text", "id"])
                for txt, did in zip(tbl["text"].to_pylist(), tbl["id"].to_pylist()):
                    if not txt or len(txt) < EVAL_MIN_TOK * 2.8:
                        continue
                    txt = clean_text(txt)
                    if _SPECIAL_LIT.search(txt) or not english_ok(txt, 0.16):
                        continue
                    n = tok_len(txt)
                    if n < EVAL_MIN_TOK or checker.is_contaminated(txt, str(did)):
                        continue
                    docs.append((txt, "finepdfs_edu", n))
                    got_pdf += 1
                    if got_pdf >= 25 or len(docs) >= target_docs:
                        break
                if got_pdf >= 25 or len(docs) >= target_docs:
                    break
        finally:
            if local.exists():
                local.unlink()
    return docs


def _iter_parquet_rg(repo, rev, fp, work, sample_mode, size=None, max_rg_sample=3, columns=("text", "id")):
    """Yield (row_group_idx, table) using HTTP Range in sample_mode (fast!) or full download in run mode."""
    url = resolve_url(repo, rev, fp)
    if sample_mode:
        import hfio
        if size is None:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "alder-lcdata/1"})
            with urllib.request.urlopen(req, timeout=60) as r:
                size = int(r.headers["Content-Length"])
        pf = pq.ParquetFile(hfio.RangeFile(url, size))
        for g in range(min(max_rg_sample, pf.metadata.num_row_groups)):
            yield g, pf.read_row_group(g, columns=list(columns))
        return
    local = download_file(url, Path(work) / "dl" / fp.replace("/", "__"))
    try:
        pf = pq.ParquetFile(str(local))
        for g in range(pf.metadata.num_row_groups):
            yield g, pf.read_row_group(g, columns=list(columns))
    finally:
        if local.exists():
            local.unlink()


def _collect_source(args):
    """Worker: collect one source up to its token budget, writing a local part parquet + filler snippets."""
    src, budget_tok, work, index_paths, exclude_ids, val_10grams, seed, sample_mode = args
    t0 = time.time()
    rng = random.Random(seed)
    checker = DecontamChecker(index_paths, exclude_ids=exclude_ids, val_10grams=val_10grams)
    drops = collections.Counter()
    seen_head = set()
    rows_text, rows_src, rows_ntok, rows_bkt = [], [], [], []
    filler_snips = []
    collected = 0
    files_used = []

    def accept_doc(text, doc_id, min_tok):
        nonlocal collected
        if _SPECIAL_LIT.search(text):
            drops["special_lit"] += 1
            return False
        hh = hashlib.blake2b(text[:4000].encode("utf-8", "ignore"), digest_size=8).digest()
        if hh in seen_head:
            drops["dup_head"] += 1
            return False
        reason = checker.is_contaminated(text, doc_id)
        if reason:
            drops[reason] += 1
            return False
        pieces = chunk_to_pieces(text, max_tok=MAX_PIECE_TOK, min_tok=min_tok, max_pieces=MAX_PIECES_PER_DOC, rng=rng)
        if not pieces:
            drops["too_short"] += 1
            return False
        seen_head.add(hh)
        for ptxt, n in pieces:
            rows_text.append(ptxt)
            rows_src.append(src)
            rows_ntok.append(n)
            rows_bkt.append(length_bucket(n))
            collected += n
            # Harvest clean 600-1400 char filler paragraphs for synth_long distractors
            if len(filler_snips) < 2500 and src in ("finepdfs_edu", "arxiv", "fineweb_edu_long", "stackv2_repos"):
                for para in ptxt.split("\n\n")[1:6]:
                    p2 = para.strip()
                    if 300 <= len(p2) <= 1500:
                        filler_snips.append(p2)
            if collected >= budget_tok:
                return True
        return collected >= budget_tok

    if src == "finepdfs_edu":
        # Read backwards from 000_00098 down (000_00099 reserved for val_long; pretraining read from 000_00000 up!)
        import hfio
        all_fp = [f for f in hfio.list_files(FINEPDFS_REPO, FINEPDFS_REV, "data/eng_Latn/train")
                  if f[0].endswith(".parquet") and not f[0].endswith("000_00099.parquet")][::-1]
        for fp, fsize in all_fp[:60]:
            files_used.append(fp)
            for _, tbl in _iter_parquet_rg(FINEPDFS_REPO, FINEPDFS_REV, fp, work, sample_mode, size=fsize, max_rg_sample=4):
                for txt, did in zip(tbl["text"].to_pylist(), tbl["id"].to_pylist()):
                    if not txt or len(txt) < 26_000:
                        drops["len_chars"] += 1
                        continue
                    txt = clean_text(txt)
                    if not english_ok(txt, 0.16):
                        drops["not_en"] += 1
                        continue
                    if accept_doc(txt, str(did), min_tok=8192):
                        break
                if collected >= budget_tok:
                    break
            if collected >= budget_tok:
                break

    elif src == "fineweb_edu_long":
        # Read backwards from the end of 350BT (pretraining read from the start!)
        import hfio
        all_fw = [f for f in hfio.list_files(FINEWEB_REPO, FINEWEB_REV, "sample/350BT") if f[0].endswith(".parquet")][::-1]
        for fp, fsize in all_fw[:60]:
            files_used.append(fp)
            for _, tbl in _iter_parquet_rg(FINEWEB_REPO, FINEWEB_REV, fp, work, sample_mode, size=fsize, max_rg_sample=4):
                for txt, did in zip(tbl["text"].to_pylist(), tbl["id"].to_pylist()):
                    if not txt or len(txt) < 20_000:
                        drops["len_chars"] += 1
                        continue
                    txt = clean_text(txt)
                    if not english_ok(txt, 0.18):
                        drops["not_en"] += 1
                        continue
                    if accept_doc(txt, str(did), min_tok=6144):
                        break
                if collected >= budget_tok:
                    break
            if collected >= budget_tok:
                break

    elif src == "arxiv":
        files = [f"{i:05d}_arxiv-papers.jsonl.gz" for i in range(20, -1, -1)]
        for fp in files:
            files_used.append(fp)
            for r in iter_jsonl_gz(ARXIV_REPO, ARXIV_REV, fp, max_bytes=(30 << 20) if sample_mode else 0):
                md = r.get("metadata") or {}
                if not licence_ok(md.get("license"), dataset_level=False):
                    drops["licence"] += 1
                    continue
                txt = r.get("text") or ""
                if len(txt) < 28_000:
                    drops["len_chars"] += 1
                    continue
                txt = clean_text(txt)
                if not english_ok(txt, 0.12):
                    drops["not_en"] += 1
                    continue
                if accept_doc(txt, str(r.get("id") or ""), min_tok=10240):
                    break
            if collected >= budget_tok:
                break

    elif src == "doab":
        files = [f"{i:05d}_doab.json.gz" for i in range(11, -1, -1)]
        for fp in files:
            files_used.append(fp)
            cur_id, secs = None, []
            for r in iter_jsonl_gz(DOAB_REPO, DOAB_REV, fp, max_bytes=(30 << 20) if sample_mode else 0):
                b = (r.get("metadata") or {}).get("book_id")
                if b != cur_id and secs:
                    md = secs[0].get("metadata") or {}
                    if licence_ok(md.get("license"), dataset_level=False):
                        txt = clean_text("\n\n".join((x.get("text") or "").strip() for x in secs))
                        if len(txt) >= 34_000 and english_ok(txt, 0.20):
                            if accept_doc(txt, str(cur_id or ""), min_tok=12288):
                                secs = []
                                break
                    secs = []
                cur_id = b
                secs.append(r)
            if collected >= budget_tok:
                break

    elif src == "gutenberg":
        files = [f"v0/documents/{i:05d}_pg.jsonl.gz" for i in range(28, -1, -1)]
        for fp in files:
            files_used.append(fp)
            for r in iter_jsonl_gz(GUTENBERG_REPO, GUTENBERG_REV, fp, max_bytes=(25 << 20) if sample_mode else 0):
                md = r.get("metadata") or {}
                if not licence_ok(md.get("license"), dataset_level=True):
                    drops["licence"] += 1
                    continue
                txt = r.get("text") or ""
                if len(txt) < 48_000:
                    drops["len_chars"] += 1
                    continue
                txt = strip_gutenberg(txt)
                if not english_ok(txt, 0.20):
                    drops["not_en"] += 1
                    continue
                if accept_doc(txt, str(r.get("id") or ""), min_tok=16384):
                    break
            if collected >= budget_tok:
                break

    elif src == "stackv2_repos":
        max_b = (40 << 20) if sample_mode else (500 << 20)
        for fp in STACKV2_TRAIN_FILES:
            files_used.append(fp)
            for repo_name, doc in iter_stackv2_repos([fp], max_b, drops):
                if accept_doc(doc, repo_name, min_tok=8192):
                    break
            if collected >= budget_tok:
                break

    part_path = Path(work) / "parts" / f"{src}.parquet"
    part_path.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.table({"text": rows_text, "src": rows_src, "n_tok": rows_ntok, "bucket": rows_bkt}, schema=SCHEMA_TRAIN)
    pq.write_table(tbl, str(part_path), compression="zstd", row_group_size=256)
    filler_path = Path(work) / "parts" / f"{src}_filler.json"
    filler_path.write_text(json.dumps(filler_snips))
    return {
        "src": src, "part": str(part_path), "filler": str(filler_path),
        "rows": len(rows_text), "tokens": int(collected), "budget": int(budget_tok),
        "drops": dict(drops), "files": files_used, "seconds": round(time.time() - t0, 1),
    }


def _generate_synth_part(budget_tok, filler_chunks, work, seed=20261127, on_progress=None, beat_start=8):
    """Build synthetic long-range retrieval/var-tracking episodes stratified across 8K (25%), 32K (35%), 64K (40%)."""
    t0 = time.time()
    # Target episode lengths with ~15% margin below cap so even dense code/LaTeX filler (~3.0 chars/tok) accepts on
    # the first draw (prevents rejection-spin when filler_chunks mixes code + arXiv with prose!).
    targets = [
        ("8k", 6800, 8100, int(budget_tok * 0.25)),
        ("32k", 27500, 32600, int(budget_tok * 0.35)),
        ("64k", 55000, 65300, int(budget_tok * 0.40)),
    ]
    rows_text, rows_src, rows_ntok, rows_bkt = [], [], [], []
    idx = 0
    total = 0
    next_beat_tok = 50_000_000
    beat_n = beat_start
    for bkt, t_tok, cap, b_budget in targets:
        got = 0
        cur_t = t_tok
        rejects = 0
        while got < b_budget:
            txt = synth_long.generate_midtrain_text(seed, idx, filler_chunks, target_tokens=cur_t)
            n = tok_len(txt)
            if n <= cap:
                rows_text.append(txt)
                rows_src.append("synth_long")
                rows_ntok.append(n)
                rows_bkt.append(bkt)
                got += n
                total += n
                rejects = 0
                if on_progress and total >= next_beat_tok:
                    on_progress(beat_n)
                    beat_n += 1
                    next_beat_tok += 50_000_000
            else:
                rejects += 1
                if rejects >= 3:
                    cur_t = max(1024, int(cur_t * (cap * 0.90) / max(n, cap + 1)))
                    rejects = 0
            idx += 1
    part_path = Path(work) / "parts" / "synth_long.parquet"
    part_path.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.table({"text": rows_text, "src": rows_src, "n_tok": rows_ntok, "bucket": rows_bkt}, schema=SCHEMA_TRAIN)
    pq.write_table(tbl, str(part_path), compression="zstd", row_group_size=128)
    return {
        "src": "synth_long", "part": str(part_path), "rows": len(rows_text),
        "tokens": int(total), "budget": int(budget_tok), "seconds": round(time.time() - t0, 1),
    }


def assemble_shards(parts, out_dir, seed=20261127):
    """Shuffle globally across sources and write zstd parquet shards of ~SHARD_TARGET_TOK tokens each."""
    train_dir = Path(out_dir) / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    by_src = collections.Counter()
    by_bkt = collections.Counter()
    for p in parts:
        tbl = pq.read_table(p["part"])
        for t, s, n, b in zip(tbl["text"].to_pylist(), tbl["src"].to_pylist(), tbl["n_tok"].to_pylist(), tbl["bucket"].to_pylist()):
            all_rows.append((t, s, n, b))
            by_src[s] += int(n)
            by_bkt[b] += int(n)
    rng = random.Random(seed)
    rng.shuffle(all_rows)

    files_meta = []
    cur_t, cur_s, cur_n, cur_b = [], [], [], []
    cur_tok = 0
    shard_i = 0

    def flush():
        nonlocal shard_i, cur_tok
        if not cur_t:
            return
        name = f"train/shard_{shard_i:05d}.parquet"
        fp = Path(out_dir) / name
        tbl = pa.table({"text": cur_t, "src": cur_s, "n_tok": cur_n, "bucket": cur_b}, schema=SCHEMA_TRAIN)
        pq.write_table(tbl, str(fp), compression="zstd", row_group_size=256)
        files_meta.append({
            "name": name, "split": "train", "rows": len(cur_t), "tokens": int(cur_tok),
            "bytes": fp.stat().st_size, "sha256": sha256_file(fp),
        })
        cur_t.clear(); cur_s.clear(); cur_n.clear(); cur_b.clear()
        cur_tok = 0
        shard_i += 1

    for t, s, n, b in all_rows:
        cur_t.append(t); cur_s.append(s); cur_n.append(n); cur_b.append(b)
        cur_tok += n
        if cur_tok >= SHARD_TARGET_TOK:
            flush()
    flush()
    return files_meta, dict(by_src), dict(by_bkt), len(all_rows)


def main(argv=None, on_progress=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--target-tokens", type=int, default=3_600_000_000)
    ap.add_argument("--val-docs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--decontam-dir", default="")
    ap.add_argument("--index", action="append", default=[])
    ap.add_argument("--exclude-ids", default="")
    ap.add_argument("--hfio-dir", default="")
    ap.add_argument("--tiktoken-dir", default="")
    ap.add_argument("--seed", type=int, default=20261127)
    a = ap.parse_args(argv)

    if a.tiktoken_dir:
        os.environ["TIKTOKEN_CACHE_DIR"] = a.tiktoken_dir
    if a.decontam_dir:
        sys.path.insert(0, a.decontam_dir)
    if a.hfio_dir:
        sys.path.insert(0, a.hfio_dir)

    t0 = time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(a.work)
    work_dir.mkdir(parents=True, exist_ok=True)

    exclude_ids = set()
    if a.exclude_ids and Path(a.exclude_ids).exists():
        for line in Path(a.exclude_ids).read_text().splitlines():
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                exclude_ids.add(parts[1])

    # 1. Held-out val_long (>= 66K tokens per doc)
    print(f"[lcdata1] collecting val_long (target={a.val_docs} docs >= {EVAL_MIN_TOK} tok)...", flush=True)
    val_docs = _collect_val_long((str(work_dir), a.index, exclude_ids, a.val_docs, a.sample))
    val_10grams = extract_10grams([d[0] for d in val_docs])
    val_dir = out_dir / "val_long"
    val_dir.mkdir(parents=True, exist_ok=True)
    val_fp = val_dir / "val_long.parquet"
    pq.write_table(
        pa.table({"text": [d[0] for d in val_docs], "src": [d[1] for d in val_docs], "n_tok": [d[2] for d in val_docs]},
                 schema=SCHEMA_VAL),
        str(val_fp), compression="zstd", row_group_size=16,
    )
    print(f"[lcdata1] val_long: {len(val_docs)} docs, {sum(d[2] for d in val_docs):,} tokens", flush=True)
    beat_n = 1
    if on_progress:
        on_progress(beat_n)

    # 2. Parallel collection of the 6 natural long-doc sources
    nat_sources = [k for k in SHARES if k != "synth_long"]
    tasks = [
        (src, int(a.target_tokens * SHARES[src]), str(work_dir), a.index, exclude_ids, val_10grams, a.seed + i * 97, a.sample)
        for i, src in enumerate(nat_sources)
    ]
    parts = []
    filler_pool = []
    with ProcessPoolExecutor(max_workers=min(a.workers, len(tasks))) as ex:
        futs = {ex.submit(_collect_source, t): t[0] for t in tasks}
        for f in as_completed(futs):
            res = f.result()
            parts.append(res)
            beat_n += 1
            if on_progress:
                on_progress(beat_n)
            print(f"[lcdata1] {res['src']}: {res['tokens']:,}/{res['budget']:,} tok ({res['rows']:,} rows) in {res['seconds']}s", flush=True)
            filler_pool.extend(json.loads(Path(res["filler"]).read_text()))

    if not filler_pool:
        filler_pool = ["The experimental measurements remained stable across all calibration intervals."] * 20

    # 3. Synthetic long-range retrieval & variable tracking (8K / 32K / 64K)
    synth_res = _generate_synth_part(
        int(a.target_tokens * SHARES["synth_long"]), filler_pool, str(work_dir),
        seed=a.seed, on_progress=on_progress, beat_start=beat_n + 1,
    )
    parts.append(synth_res)
    beat_n += 10
    if on_progress:
        on_progress(beat_n)
    print(f"[lcdata1] synth_long: {synth_res['tokens']:,}/{synth_res['budget']:,} tok ({synth_res['rows']:,} rows) in {synth_res['seconds']}s", flush=True)

    # 4. Assemble globally shuffled train shards
    files_meta, by_src, by_bkt, n_rows = assemble_shards(parts, out_dir, seed=a.seed)
    files_meta.append({
        "name": "val_long/val_long.parquet", "split": "val_long",
        "rows": len(val_docs), "tokens": int(sum(d[2] for d in val_docs)),
        "bytes": val_fp.stat().st_size, "sha256": sha256_file(val_fp),
    })

    train_tokens = sum(by_src.values())
    manifest = {
        "target_tokens": int(a.target_tokens),
        "train_tokens": int(train_tokens),
        "train_rows": int(n_rows),
        "val_long_docs": len(val_docs),
        "val_long_tokens": int(sum(d[2] for d in val_docs)),
        "tokens_by_source": by_src,
        "tokens_by_bucket": by_bkt,
        "parts": [{k: v for k, v in p.items() if k not in ("part", "filler")} for p in parts],
        "files": files_meta,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[lcdata1] DONE: {train_tokens:,} train tok ({n_rows:,} rows, {len(files_meta)-1} shards) + {len(val_docs)} val_long docs in {manifest['seconds']}s", flush=True)
    return manifest


if __name__ == "__main__":
    main()
