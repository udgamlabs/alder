#!/usr/bin/env python
"""Diet v0 builder (thread 12, reasoning-core): DIET_V0.md -> nanochat parquet shards + held-out sets + manifest.

    python build_diet.py --dry-run                                   # access check + plan, no bulk download
    python build_diet.py --out DIR --scale 0.0003 --workers 4        # tiny local test
    python build_diet.py --out DIR --scale 1.0 --workers 30          # full build (~2.0B tokens)
    python build_diet.py build-decontam [--limit N]                  # extra 13-gram index: MATH, DROP, BoolQ, MBPP, HumanEval
    python build_diet.py --only openr1_math --scale 0.0002 ...       # one source, for debugging
  --practice-dir DIR: our practice rows (JSONL, `usable_for_training` must be true, else the share falls back)
  --stop-at EPOCH: wall-clock budget; work stops in time to assemble what exists (manifest "partial": true)

reasoning-gym is not in v0 (DROPPED_SOURCES: it cannot run on the rented machine's env pack); its 6% went to
Reasoning Core's procedural-pile on 13 Nov 2026. A source that fails is skipped and its share redistributed
(manifest "skipped_sources"), never fatal.

Output (DIR):
  shard_00000.parquet .. shard_{n-1}   training rows ('text' column), shuffled across sources
  shard_{n}.parquet                    validation (nanochat takes the LAST parquet in DIR as val)
  heldout/{web,code,worked}.parquet    neutral bits-per-byte sets (~20 MB of text each at scale 1); never trained on.
                                       A sub-folder, so nanochat's `*.parquet` listing of DIR does not see them.
  manifest.json                        per source: HF path, pinned revision, licence, generator, filters, rows read,
                                       rows dropped and why, tokens; shards; held-out; config
  _meta/shard_XXXXX.src.npy            uint8 source id per row (index into manifest["source_ids"]), for audits

Rendering (FORMAT.md v0, DIET_V0 "Rendering"): the trainer's dataloader prepends the tokenizer's BOS to every row, and
that BOS plays the role of `<|bos|>`. So rows are stored WITHOUT a leading `<|bos|>` unless --bos-literal is given:
  plain documents:  text
  question/answer:  <|user|>question<|end|>\n<|assistant|>working and answer<|end|>
Private thinking (`<think>...</think>`, or a trace that ends in `</think>` without an opening tag) is removed; the
worked solution after it is kept; if nothing is left, the source's short final answer is used (direct answer).

What is reused from the lab builder (../udgam/build_mix.py, imported, not copied): GENERATOR_RULES (with this
project's three extra bars put in front), the FinePhrase maker, the DCLM-Edu edu>=3 prefilter, the special-token and
mojibake checks, the exact-dup hash, the byte-counting HF file wrapper; ../udgam/decontam.py for 13-gram
decontamination (the lab's v3 index plus our extra index from `build-decontam`). Rewritten here (the lab's versions
are tied to its two-phase mix, Gemma chat template and tokenizer_v0): source table, unit scheduler, QA rendering,
held-out sets, assembly and manifest.
Token counts (quotas only): the lab's tokenizer_v1 (../artifacts/tokenizer_v1/tokenizer.json) through `tokenizers`;
--count bytes4 uses len(utf-8 bytes)/4 instead.
"""
import argparse, collections, gzip, hashlib, io, json, math, os, random, re, shutil, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
RC_DIR = os.path.dirname(HERE)
TRAINING = os.path.dirname(RC_DIR)
# The lab modules: next to this file in a staged job folder, else in the training repo.
for _p in (os.path.join(TRAINING, "udgam"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import decontam                       # noqa: E402
import build_mix as lab               # noqa: E402

FULL_TOKENS = 2.0e9
ROWS_PER_GROUP = 1024
UNIT_BYTES = 384 << 20               # one parquet unit ~ this many compressed bytes (a contiguous run of row groups)
TOKENS_PER_UNIT = 25e6               # spread a quota over >= quota / this many units (diversity)
READ_BLOCK = 32 << 20                # HF read size per request (fewer round trips; results unchanged)
READ_BATCH = 1024                    # parquet rows per decoded batch
HELDOUT_UNITS = 3                    # reserved units per held-out source, read in turn until the byte target
DEFAULT_TOKENIZER = next((p for p in (os.path.join(HERE, "tokenizer_v1", "tokenizer.json"),
                                      os.path.join(TRAINING, "artifacts", "tokenizer_v1", "tokenizer.json"))
                          if os.path.exists(p)), "")
LAB_INDEX = next((p for p in (os.path.join(HERE, "index_13gram_v3.npz"),
                              os.path.join(TRAINING, "data", "decontam", "index_13gram_v3.npz")) if os.path.exists(p)),
                 os.path.join(TRAINING, "data", "decontam", "index_13gram_v3.npz"))
EXTRA_INDEX = os.path.join(HERE, "decontam_extra.npz")
PRACTICE_DIR = os.path.join(HERE, "practice_rows")     # hook: our own practice rows (JSONL, "text" + "usable_for_training")
RESERVED = ["<|bos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|call|>", "<|result|>", "<|quote|>",
            "<|cannot|>", "<|ask|>", "<|end|>"]
_RESERVED_RX = re.compile("|".join(re.escape(r) for r in RESERVED) + r"|<\|r\d{1,2}\|>")

# ------------------------------------------------------------------------------------------- generator rules
# DATA_LEDGER.md: the lab's table (first match wins, no match = not allowed) with three bars in front.
BARS = [
    (r"gpt|chatgpt|openai|davinci|^o[1-9](-|$)", "BAR (thread 12): OpenAI model or API output, incl. gpt-oss", False),
    (r"claude|anthropic", "BAR (thread 12): Anthropic model or API output", False),
    (r"gemma|gemini", "BAR (thread 12): Gemma / Gemini", False),
]
RULES = BARS + list(lab.GENERATOR_RULES)
_GEN = {}


def generator_verdict(name):
    """(allowed, licence) for a generator string; 'A+B' / 'A, B' multi-model names must all be allowed."""
    key = (name or "").strip()
    if key not in _GEN:
        parts = [p.strip().lower() for p in re.split(r"[+,;]", key) if p.strip()]
        vs = [next(((lic, ok) for rx, lic, ok in RULES if re.search(rx, p)), ("unknown / undisclosed", False))
              for p in parts or [""]]
        _GEN[key] = (all(ok for _, ok in vs), "; ".join(l for l, _ in vs))
    return _GEN[key]


# ------------------------------------------------------------------------------------------- sources
def _S(**kw):
    kw.setdefault("gen", None)
    kw.setdefault("min_chars", 1)
    kw.setdefault("subs", None)
    return kw


SOURCES = {
    # ---- web 22%
    "dclm_edu": _S(bucket="web", share=.11, kind="doc", reader="parquet", repo="HuggingFaceTB/dclm-edu",
                   rev="dbad8ad71224482740cd9c9d353591adbf62fe04", files=["data/*.parquet"], cols=["text", "edu_int_score"],
                   prefilter="edu3", make="text", min_chars=200, licence="CC-BY-4.0 (DCLM-baseline, Common Crawl)",
                   split_files=False,   # every file is ONE row group (up to 2.9 GB): one file = one unit
                   generator="none (human-written web pages; classifier selection only)", group="text",
                   filters=["edu_int_score >= 3", "len >= 200 chars", "mojibake / special-token literal drops"],
                   heldout="web"),
    "fineweb_edu": _S(bucket="web", share=.11, kind="doc", reader="parquet", repo="HuggingFaceFW/fineweb-edu",
                      rev="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", files=["sample/100BT/*.parquet"], cols=["text"],
                      make="text", min_chars=200, licence="ODC-By 1.0 (Common Crawl)", group="text",
                      generator="none (human-written web pages; classifier selection only)",
                      filters=["sample/100BT (edu score >= 3 already)", "len >= 200 chars", "mojibake / special-token literal drops"]),
    # ---- long documents 3%, encyclopedia 3%
    "finepdfs_edu": _S(bucket="long documents", share=.03, kind="doc", reader="parquet", repo="HuggingFaceFW/finepdfs-edu",
                       rev="9cfabe2127faca99b3d5c4dc6d1fcb397399ebde", files=["data/eng_Latn/train/*.parquet"], cols=["text"],
                       make="text", min_chars=500, licence="ODC-By 1.0", group="text", min_ascii=0.85,
                       generator="none (text extracted from PDFs; classifier selection only)",
                       filters=["eng_Latn", "len >= 500 chars", ">= 85% of the letters in the first 5,000 chars are ASCII "
                                "(the eng_Latn split holds mixed-language manuals and forms)", "long docs cut into <= --max-doc-tokens pieces at paragraph breaks"]),
    "finewiki": _S(bucket="encyclopedia", share=.03, kind="doc", reader="parquet", repo="HuggingFaceFW/finewiki",
                   rev="8bd13e72e6a002407649b3e898535f42ceb1aeb9", files=["data/enwiki/*.parquet"], cols=["text"],
                   opt_cols=["title"], make="wiki", min_chars=500, licence="CC-BY-SA-4.0 / GFDL (attribute Wikipedia)",
                   generator="none (Wikipedia editors)", group="text",
                   filters=["English Wikipedia", "len >= 500 chars", "title prepended if not already the first line"]),
    # ---- code 7%
    "stackv2_edu": _S(bucket="code", share=.07, kind="doc", reader="jsonl_gz", repo="common-pile/stackv2_edu_filtered",
                      rev="c354dbe88469a1153e97c6a63ac50591849654de", files=["stack-edu-*.json.gz"], make="code",
                      min_chars=100, subs={"stackv2_edu:python": .6, "stackv2_edu:other": .4},
                      licence="per document, openly licensed (Blue Oak list); permissive only kept here", group="code",
                      generator="none (people-written code)",
                      filters=["metadata.license: permissive only (MIT, Apache, BSD, ISC, CC0, Unlicense, 0BSD, Zlib, PSF, "
                               "BSL-1.0, WTFPL); any copyleft or unknown -> drop", "len 100..20000 chars",
                               "Python first: 60% of the code tokens from Python files, 40% other languages"],
                      heldout="code"),
    # ---- explanations as questions and answers 10%
    **{f"finephrase_{k}": _S(bucket="explanations", share=.05, kind="doc", reader="parquet", repo="HuggingFaceFW/finephrase",
                             rev="78cf4a5ed0099214979c094c963e699c19163838", files=[f"{k}/*.parquet"], cols=["rollout_results"],
                             make="finephrase", min_chars=300, licence="ODC-By 1.0", group="phrase",
                             generator="SmolLM2-1.7B-Instruct", gen=dict(default="SmolLM2-1.7B-Instruct"),
                             filters=["finish_reason == 'stop'", "len >= 300", "not startswith 'No '/'Document'",
                                      "chat preambles stripped (lab mk_finephrase)"])
       for k in ("faq", "tutorial")},
    # ---- maths, worked 14%
    "openmathreasoning": _S(bucket="maths, worked", share=.10, kind="qa", reader="parquet", repo="nvidia/OpenMathReasoning",
                            rev="d3d08664755704f422af97d43a7ff0ded4bd95df", files=["data/cot-*.parquet"],
                            cols=["problem", "generated_solution", "generation_model", "expected_answer", "inference_mode"],
                            make="omr", licence="CC-BY-4.0", group="worked",
                            generator="DeepSeek-R1 / QwQ-32B (row column generation_model)",
                            gen=dict(fields=["generation_model"]),
                            filters=["cot split only (data/cot-*)", "generation_model through the rule table",
                                     "<think> removed; solution after it kept"], heldout="worked"),
    "openr1_math": _S(bucket="maths, worked", share=.04, kind="qa", reader="parquet", repo="open-r1/OpenR1-Math-220k",
                      rev="e4e141ec9dea9f8326f4d347be56105859b2bd68", files=["data/*.parquet"],
                      cols=["problem", "generations", "correctness_math_verify", "answer"], make="openr1",
                      licence="Apache-2.0", generator="DeepSeek-R1 (card)", gen=dict(default="DeepSeek-R1"), group="worked",
                      filters=["default config (data/)", "first generation with correctness_math_verify == true; rows "
                               "with no Math-Verify pass dropped (the Llama judge's verdicts are never used)",
                               "<think> removed"], heldout="worked"),
    # ---- reasoning, worked 14%
    "openthoughts3": _S(bucket="reasoning, worked", share=.08, kind="qa", reader="parquet", repo="open-thoughts/OpenThoughts3-1.2M",
                        rev="61bcf9d4eb38b30295efc2021227a63cc5bb34c8", files=["data/*.parquet"], cols=["conversations", "domain"],
                        make="ot3", licence="Apache-2.0", generator="QwQ-32B (card)", gen=dict(default="QwQ-32B"),
                        group="worked", filters=["two-turn human/gpt rows", "<think> removed"], heldout="worked"),
    "synthetic2": _S(bucket="reasoning, worked", share=.06, kind="qa", reader="parquet", repo="PrimeIntellect/SYNTHETIC-2-SFT-verified",
                     rev="fce247fe48af8ff9624fb51d1de63aa1b2332cef", files=["data/*.parquet"], cols=["messages", "task_type", "reward"],
                     make="syn2", licence="Apache-2.0 (parent SYNTHETIC-2 card; this split's card has no licence tag)",
                     generator="DeepSeek-R1-0528 (card: verified SFT split)", gen=dict(default="DeepSeek-R1-0528"),
                     group="worked", filters=["verified split (reward 1 / > 0.7)", "system turn kept as <|system|>",
                                              "<think> removed"], heldout="worked"),
    # ---- science, worked 5%
    "openscience2": _S(bucket="science, worked", share=.05, kind="qa", reader="parquet", repo="nvidia/OpenScienceReasoning-2",
                       rev="174b02c9cdf231f220765b2a1d5ece4550921894", files=["train/*.parquet"], max_k=9,
                       cols=["input", "output", "expected_answer"], make="osr2", licence="CC-BY-4.0",
                       generator="DeepSeek-R1-0528 (card)", gen=dict(default="DeepSeek-R1-0528"), group="worked",
                       filters=["<think> removed"], heldout="worked"),
    # ---- code problems 2%
    "apps": _S(bucket="code problems", share=.02, kind="qa", reader="jsonl", repo="codeparrot/apps",
               rev="21e74ddf8de1a21436da12e3e653065c5213e9d1", files=["train.jsonl"], json_units=4, make="apps",
               licence="MIT", generator="none (people-written problems and solutions)", group="worked",
               filters=["train split only", "up to 4 distinct solutions per problem, each its own row",
                        "solution in a ```python block; starter code appended to the question"]),
    # ---- program-written 10% (reasoning-gym's 6% moved here on 13 Nov 2026, see DROPPED_SOURCES)
    "reasoning_core": _S(bucket="program-written", share=.10, kind="qa", reader="parquet", repo="reasoning-core/procedural-pile",
                         rev="0e3216537b0cb7df8709c6cae34bfceae6450068", files=["data/train-*.parquet"],
                         cols=["task", "prompt", "answer", "mode", "level"], make="rc",
                         licence="CC-BY-4.0 (data); MIT (code)", generator="programs (Reasoning Core generators and solvers)",
                         group="program", filters=["train split", "prompt -> question, answer -> answer as given"]),
    # ---- our own practice programs 8% (+2% for the model's voice, folded into Reasoning Core until a voice set
    # exists). Rows only count when usable_for_training is true; otherwise the whole 10% goes to Reasoning Core.
    "practice": _S(bucket="our own practice programs", share=.08, kind="doc", reader="practice", repo="local:practice",
                   rev="-", files=["*.jsonl"], make="practice", licence="ours", generator="our programs", group="practice",
                   filters=["rows are full FORMAT v0 conversations in a 'text' field; a leading <|bos|> is removed",
                            "rows whose usable_for_training is not true are refused (test pools, missing or old pools)"]),
}
VOICE_FOLD = {"reasoning_core": .02}            # the 2% voice share while no voice set exists
PRACTICE_FALLBACK = {"reasoning_core": .10}     # practice 8% + voice 2% when no usable practice rows exist
DROPPED_SOURCES = {
    "reasoning_gym": dict(
        planned_share=.06, moved_to="reasoning_core", date="2026-11-13",
        reason="cannot run on the rented machine: the env pack (posttrain-v1) has no reasoning-gym, pip is blocked on kit "
               "machines, and the package cannot be vendored with the pack alone: `import reasoning_gym` imports every "
               "family eagerly, and those need matplotlib (via cellpylib) and drawsvg (via arckit), which the pack lacks, "
               "plus pycosat, a compiled extension (only a macOS build exists in our venv). The pre-generated "
               "reasoning-core/reasoning-gym set on HF has no licence on its card."),
}
HELDOUT_KINDS = ["web", "code", "worked"]
PERMISSIVE = re.compile(r"^(mit|mit-0|apache-2\.0|bsd-[234]-clause.*|0bsd|isc|cc0-1\.0|unlicense|zlib|psf-2\.0|"
                        r"python-2\.0|bsl-1\.0|wtfpl|x11|ncsa|upl-1\.0|blueoak-1\.0\.0|postgresql|artistic-2\.0)$")


# ------------------------------------------------------------------------------------------- text helpers
def strip_private(text):
    """Remove private thinking. '<think>..</think>' blocks, or a trace ending in '</think>' with no opening tag
    (QwQ / R1 style): keep what follows the last '</think>'. An unterminated '<think>': keep what came before it."""
    t = text or ""
    if "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    elif "<think>" in t:
        t = t.split("<think>", 1)[0]
    return t.strip()


def bad_literal(s):
    return bool(_RESERVED_RX.search(s)) or lab.has_special(s)


def render_qa(q, a, system=None):
    s = f"<|system|>{system.strip()}<|end|>\n" if system and system.strip() else ""
    return f"{s}<|user|>{q.strip()}<|end|>\n<|assistant|>{a.strip()}<|end|>"


def qhash(q):
    return int.from_bytes(hashlib.blake2b(" ".join((q or "").lower().split()).encode("utf-8", "surrogatepass"),
                                          digest_size=8).digest(), "little") or 1


DROP = "drop"


def _qa(src, q, a, direct=None, system=None):
    """One QA item; a = worked answer (private thinking already removed), direct = short final answer."""
    q = (q or "").strip()
    if not q:
        return [(DROP, "empty_question")]
    a = (a or "").strip()
    used_direct = False
    if not a:
        a = (direct or "").strip()
        used_direct = True
        if not a:
            return [(DROP, "empty_answer")]
    if bad_literal(q) or bad_literal(a) or (system and bad_literal(system)):
        return [(DROP, "reserved_or_special_literal")]
    return [(src["_sub"], render_qa(q, a, system), qhash(q), used_direct)]


# ------------------------------------------------------------------------------------------- makers
def mk_text(rec, src):
    return [(src["_sub"], rec.get("text") or "", 0, False)]


def mk_wiki(rec, src):
    t = (rec.get("text") or "").strip()
    title = (rec.get("title") or "").strip()
    if title and not t.startswith(title):
        t = f"{title}\n\n{t}"
    return [(src["_sub"], t, 0, False)]


def mk_finephrase(rec, src):
    out = []
    for it in lab.mk_finephrase(rec, None, None, {"subs": [src["_sub"]]}):
        out.append((DROP, it[1]) if it[0] == lab.DROP else (it[0], it[1], 0, False))
    return out


def _license_ok(lic):
    if lic is None:
        return False
    parts = lic if isinstance(lic, list) else re.split(r"\s+(?:AND|OR|and|or)\s+|[,;]", str(lic))
    parts = [p.strip().strip("()").lower() for p in parts if p and p.strip()]
    return bool(parts) and all(PERMISSIVE.match(p) for p in parts)


def mk_code(rec, src):
    meta = rec.get("metadata") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    lic = meta.get("license") or meta.get("detected_licenses") or rec.get("license")
    if meta.get("license_type") not in (None, "permissive") or not _license_ok(lic):
        return [(DROP, "code_licence_not_permissive")]
    t = rec.get("text") or rec.get("content") or ""
    if len(t) > 20000:
        return [(DROP, "code_too_long")]
    lang = str(meta.get("language") or meta.get("lang") or rec.get("language") or "").lower()
    path = str(meta.get("path") or meta.get("file_path") or rec.get("path") or "")
    py = lang == "python" or path.endswith(".py")
    return [("stackv2_edu:python" if py else "stackv2_edu:other", t, 0, False)]


def mk_omr(rec, src):
    if (rec.get("inference_mode") or "cot") != "cot":
        return [(DROP, "not_cot")]
    sol = rec.get("generated_solution")
    if not sol or sol == "n/a":
        return [(DROP, "no_solution")]
    return _qa(src, rec.get("problem"), strip_private(sol), rec.get("expected_answer"))


def mk_openr1(rec, src):
    gens, ok = rec.get("generations") or [], rec.get("correctness_math_verify") or []
    i = next((j for j, v in enumerate(ok) if v and j < len(gens)), None)
    if i is None:
        return [(DROP, "no_math_verify_pass")]
    return _qa(src, rec.get("problem"), strip_private(gens[i]), rec.get("answer"))


def mk_ot3(rec, src):
    conv = rec.get("conversations") or []
    if len(conv) != 2 or conv[0].get("from") != "human" or conv[1].get("from") != "gpt":
        return [(DROP, "not_two_turn")]
    return _qa(src, conv[0].get("value"), strip_private(conv[1].get("value")))


def mk_syn2(rec, src):
    msgs = rec.get("messages") or []
    sys_ = "\n".join(m.get("content") or "" for m in msgs if m.get("role") == "system")
    rest = [m for m in msgs if m.get("role") != "system"]
    if len(rest) != 2 or rest[0].get("role") != "user" or rest[1].get("role") != "assistant":
        return [(DROP, "not_two_turn")]
    return _qa(src, rest[0].get("content"), strip_private(rest[1].get("content")), system=sys_ or None)


def mk_osr2(rec, src):
    return _qa(src, rec.get("input"), strip_private(rec.get("output")), rec.get("expected_answer"))


def mk_apps(rec, src):
    try:
        sols = json.loads(rec.get("solutions") or "[]")
    except Exception:
        return [(DROP, "solutions_unparsable")]
    q = (rec.get("question") or "").strip()
    starter = (rec.get("starter_code") or "").strip()
    if starter:
        q = f"{q}\n\nStarter code:\n```python\n{starter}\n```"
    out, seen = [], set()
    for s in sols:
        s = (s or "").strip()
        key = " ".join(s.split())
        if not s or key in seen:
            continue
        seen.add(key)
        out += _qa(src, q, f"```python\n{s}\n```")
        if len(seen) >= 4:
            break
    return out or [(DROP, "no_solution")]


def mk_rc(rec, src):
    return _qa(src, rec.get("prompt"), str(rec.get("answer") if rec.get("answer") is not None else ""))


def mk_practice(rec, src):
    if rec.get("usable_for_training") is not True:
        return [(DROP, "practice_not_usable_for_training")]
    t = rec.get("text") or ""
    if t.startswith("<|bos|>"):
        t = t[len("<|bos|>"):]
    return [(src["_sub"], t, 0, False)]


MAKERS = dict(text=mk_text, wiki=mk_wiki, finephrase=mk_finephrase, code=mk_code, omr=mk_omr, openr1=mk_openr1,
              ot3=mk_ot3, syn2=mk_syn2, osr2=mk_osr2, apps=mk_apps, rc=mk_rc, practice=mk_practice)


# ------------------------------------------------------------------------------------------- readers
def hffs():
    return lab.hffs()


def repo_path(spec, rel):
    return f"datasets/{spec['repo']}@{spec['rev']}/{rel}"


def list_files(spec, detail=True):
    fs = hffs()
    out = {}
    for pat in spec["files"]:
        out.update(fs.glob(repo_path(spec, pat), detail=True))
    pre = f"datasets/{spec['repo']}@{spec['rev']}/"
    return sorted((p.split(pre, 1)[1] if pre in p else p.split("/", 3)[-1], (i or {}).get("size") or 0) for p, i in out.items())


def iter_parquet(u, spec, st):
    f = lab.CountingFile(hffs().open(repo_path(spec, u["file"]), block_size=READ_BLOCK))
    try:
        pf = pq.ParquetFile(f, buffer_size=8 << 20, pre_buffer=False)
        have = set(pf.schema_arrow.names)
        cols = [c for c in spec["cols"] if c in have] + [c for c in spec.get("opt_cols", []) if c in have]
        missing = [c for c in spec["cols"] if c not in have]
        if missing:
            raise KeyError(f"columns missing in {u['file']}: {missing}")
        n_rg = pf.metadata.num_row_groups
        # unit k of K = a CONTIGUOUS run of row groups (strided reads made the 32 MB read-ahead fetch mostly
        # row groups of other units)
        rgs = list(range(n_rg * u["k"] // u["K"], n_rg * (u["k"] + 1) // u["K"]))
        if not rgs:
            raise ValueError(f"empty unit: {u['file']} has {pf.metadata.num_row_groups} row group(s), unit k={u['k']} of K={u['K']}")
        pre = PREFILTERS.get(spec.get("prefilter"))
        for gi in rgs:
            for b in pf.iter_batches(batch_size=READ_BATCH, row_groups=[gi], columns=cols, use_threads=False):
                if pre is not None:
                    n = b.num_rows
                    b = pre(b, None)
                    st["prefiltered"] += n - b.num_rows
                for r in b.to_pylist():
                    yield r
    finally:
        st["bytes_read"] += f.nbytes
        f.f.close()


def _iter_lines(fobj):
    for line in io.TextIOWrapper(fobj, encoding="utf-8", errors="replace"):
        if line.strip():
            yield json.loads(line)


def iter_jsonl_gz(u, spec, st):
    f = lab.CountingFile(hffs().open(repo_path(spec, u["file"]), block_size=READ_BLOCK))
    try:
        yield from _iter_lines(gzip.GzipFile(fileobj=f))
    finally:
        st["bytes_read"] += f.nbytes
        f.f.close()


def iter_jsonl(u, spec, st):
    """Every K-th line (k-th residue) of a JSONL file, streamed."""
    f = lab.CountingFile(hffs().open(repo_path(spec, u["file"]), block_size=READ_BLOCK))
    try:
        for i, line in enumerate(io.TextIOWrapper(f, encoding="utf-8", errors="replace")):
            if i % u["K"] == u["k"] and line.strip():
                yield json.loads(line)
    finally:
        st["bytes_read"] += f.nbytes
        f.f.close()


def iter_practice(u, spec, st):
    with open(u["file"], encoding="utf-8") as f:
        st["bytes_read"] += os.path.getsize(u["file"])
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError:                 # e.g. the last line of a file whose writer was stopped
                    st["drops"]["practice_unparsable_line"] += 1


READERS = dict(parquet=iter_parquet, jsonl_gz=iter_jsonl_gz, jsonl=iter_jsonl, practice=iter_practice)
PREFILTERS = {"edu3": lab.edu3_prefilter}


def parquet_row_groups(spec, files):
    """{file: row groups} from the parquet footers of the files that size alone would split (cached per revision)."""
    cache = os.path.join(HERE, "_cache", f"rowgroups_{spec['repo'].replace('/', '_')}_{spec['rev'][:12]}.json")
    have = json.load(open(cache)) if os.path.exists(cache) else {}
    need = [p for p in files if p not in have]
    if need:
        from concurrent.futures import ThreadPoolExecutor

        def footer(p):
            with hffs().open(repo_path(spec, p), block_size=256 << 10) as f:
                return p, pq.ParquetFile(f).metadata.num_row_groups
        with ThreadPoolExecutor(32) as ex:
            have.update(dict(ex.map(footer, need)))
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump(have, open(cache, "w"), indent=0)
    return have


def stack_file_langs(spec):
    """{file: language of its first row}, cached per revision (one small read per file)."""
    cache = os.path.join(HERE, "_cache", f"stack_langs_{spec['rev'][:12]}.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    from concurrent.futures import ThreadPoolExecutor

    def first(p):
        with hffs().open(repo_path(spec, p), block_size=256 << 10) as f:
            r = json.loads(io.TextIOWrapper(gzip.GzipFile(fileobj=f), encoding="utf-8").readline())
        return p, (r.get("metadata") or {}).get("language")
    with ThreadPoolExecutor(16) as ex:
        out = dict(ex.map(first, [p for p, _ in list_files(spec)]))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(out, open(cache, "w"), indent=0)
    return out


def list_units(name, spec, args):
    """Units in a fixed (seeded) order. Held-out sources reserve their LAST unit in sorted order for the held-out set."""
    r = spec["reader"]
    if r == "parquet":
        files = list_files(spec)
        want_k = {p: max(1, min(spec.get("max_k", 64), round(size / UNIT_BYTES))) if spec.get("split_files", True) else 1
                  for p, size in files}
        rg = parquet_row_groups(spec, [p for p, k in want_k.items() if k > 1])
        units = []
        for path, _ in files:
            K = max(1, min(want_k[path], rg.get(path, 1)))      # never more slices than row groups: no empty unit
            units += [dict(file=path, k=k, K=K) for k in range(K)]
    elif r == "jsonl_gz":
        # Stack-Edu files are sorted by language (0000-0017 Markdown, ..., Python around 0073-0083): label each file
        # by the language of its first row, so the Python quota reads Python files only. A gzip file cannot be split,
        # so one file = one unit.
        langs = stack_file_langs(spec)
        units = [dict(file=p, k=0, K=1, sub="stackv2_edu:python" if langs.get(p) == "Python" else "stackv2_edu:other",
                      lang=langs.get(p)) for p, _ in list_files(spec)]
        if spec.get("heldout"):
            py = [u for u in units if u["sub"] == "stackv2_edu:python"]
            reserved = (py or units)[-HELDOUT_UNITS:][::-1]   # held-out code = the last Python files
            units = [u for u in units if not any(u is x for x in reserved)]
            random.Random(f"{args.seed}-{name}").shuffle(units)
            return units, reserved
    elif r == "jsonl":
        K = spec.get("json_units", 4)
        units = [dict(file=p, k=k, K=K) for p, _ in list_files(spec) for k in range(K)]
    elif r == "practice":
        units = [dict(file=os.path.join(args.practice_dir, f), k=0, K=1) for f in practice_status(args)["files"]]
    else:
        raise ValueError(r)
    reserved = None
    if spec.get("heldout") and len(units) > 1:
        n_res = min(HELDOUT_UNITS, len(units) - 1)
        reserved = units[-n_res:][::-1]                    # the last units in sorted order: held-out only
        units = units[:-n_res]
    random.Random(f"{args.seed}-{name}").shuffle(units)
    return units, reserved


# ------------------------------------------------------------------------------------------- worker
_W = {}


def _init(tok_path, count, index_paths, short_min_hits):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    decontam.SHORT_DOC_MIN_HITS = short_min_hits
    _W["tok"] = None
    if count == "tokenizer" and tok_path:
        from tokenizers import Tokenizer
        _W["tok"] = Tokenizer.from_file(tok_path)
    _W["ix"] = [decontam.Index(p) for p in index_paths if p and os.path.exists(p)]


def ntokens(text):
    t = _W.get("tok")
    return len(t.encode(text, add_special_tokens=False).ids) if t is not None else max(1, len(text.encode("utf-8")) // 4)


def contaminated(text):
    hits, evals = 0, []
    for ix in _W["ix"]:
        bad, h, ev = ix.is_contaminated(text)
        if bad:
            return True, h, ev
        hits += h
    return False, hits, evals


def chunk(text, n, max_tokens):
    """Cut a long document into pieces of about <= max_tokens at paragraph / line / sentence breaks."""
    if n <= max_tokens:
        return [(text, n)]
    per = max(200, int(len(text) * max_tokens / n * 0.95))
    out, i = [], 0
    while i < len(text):
        j = min(len(text), i + per)
        if j < len(text):
            for sep in ("\n\n", "\n", ". ", " "):
                c = text.rfind(sep, i + per // 2, j)
                if c > i:
                    j = c + len(sep)
                    break
        piece = text[i:j].strip()
        if len(piece) >= 200:
            out.append((piece, ntokens(piece)))
        i = j
    return out


def run_unit(task):
    t0, c0 = time.time(), time.process_time()
    t_first = None
    spec = dict(SOURCES[task["source"]])
    u, budgets = task["unit"], task["budgets"]
    by_bytes = task.get("by_bytes", False)
    produced = {s: 0 for s in budgets}
    st = dict(records=0, bytes_read=0, prefiltered=0, drops=collections.Counter(), decontam=collections.Counter(),
              decon_examples=[], gen_rows=collections.Counter(), docs=collections.Counter(), over_quota=0,
              local_dups=0, single_hit_kept=0, chunked=0, direct_answers=0, out_tokens=collections.Counter(),
              out_bytes=collections.Counter())
    maker = MAKERS[spec["make"]]
    default_sub = next(iter(spec["subs"])) if spec.get("subs") else task["source"]
    spec["_sub"] = default_sub
    cols = {k: [] for k in ("text", "ntok", "h", "qh", "sub")}
    seen = set()
    exhausted = True
    it = READERS[spec["reader"]](u, spec, st)
    try:
        for rec in it:
            if t_first is None:
                t_first = time.time() - t0
            st["records"] += 1
            if spec.get("gen"):
                g = lab.row_generator(rec, spec["gen"])
                ok = g is not None and generator_verdict(g)[0]
                st["gen_rows"][("" if ok else "excluded: ") + str(g)] += 1
                if not ok:
                    st["drops"]["generator_excluded" if g else "generator_unknown"] += 1
                    continue
            try:
                items = maker(rec, spec)
            except Exception as e:
                items = [(DROP, f"parse_error:{type(e).__name__}")]
            for item in items:
                if item[0] == DROP:
                    st["drops"][item[1]] += 1
                    continue
                sub, text, qh, direct = item
                if sub not in budgets or produced[sub] >= budgets[sub]:
                    st["over_quota"] += 1
                    continue
                if spec["kind"] == "doc" and spec["reader"] != "practice":
                    text = text.strip()
                    if len(text) < spec["min_chars"]:
                        st["drops"]["too_short"] += 1
                        continue
                    if bad_literal(text):
                        st["drops"]["reserved_or_special_literal"] += 1
                        continue
                    if lab.mojibake(text):
                        st["drops"]["mojibake"] += 1
                        continue
                    if spec.get("min_ascii"):
                        letters = [c for c in text[:5000] if c.isalpha()]
                        if not letters or sum(c.isascii() for c in letters) < spec["min_ascii"] * len(letters):
                            st["drops"]["not_mostly_ascii_letters"] += 1
                            continue
                try:
                    text.encode("utf-8")
                except UnicodeEncodeError:
                    st["drops"]["invalid_unicode"] += 1
                    continue
                h = lab.text_hash(text, 1)
                if h in seen:
                    st["local_dups"] += 1
                    continue
                seen.add(h)
                bad, hits, evals = contaminated(text)
                if hits and not bad:
                    st["single_hit_kept"] += 1
                if bad:
                    st["drops"]["decontam"] += 1
                    for e in evals:
                        st["decontam"][e] += 1
                    if len(st["decon_examples"]) < 3:
                        st["decon_examples"].append({"evals": evals, "hits": hits, "snippet": text[:200]})
                    continue
                n = ntokens(text)
                if spec["kind"] == "qa":
                    if n > task["max_qa_tokens"]:
                        st["drops"]["qa_over_max_tokens"] += 1
                        continue
                    pieces = [(text, n)]
                else:
                    pieces = chunk(text, n, task["max_doc_tokens"])
                    st["chunked"] += len(pieces) > 1
                st["direct_answers"] += bool(direct)
                for k, (piece, m) in enumerate(pieces):
                    if produced[sub] >= budgets[sub]:          # a long document's later pieces stop at the quota
                        st["over_quota"] += 1
                        break
                    nb = len(piece.encode("utf-8"))
                    produced[sub] += nb if by_bytes else m
                    st["docs"][sub] += 1
                    st["out_tokens"][sub] += m
                    st["out_bytes"][sub] += nb
                    cols["text"].append(piece); cols["ntok"].append(m); cols["sub"].append(sub)
                    cols["h"].append(h if k == 0 else lab.text_hash(piece, 1)); cols["qh"].append(qh)
            if all(produced[s] >= budgets[s] for s in budgets):
                exhausted = False
                break
            if task.get("deadline") and time.time() > task["deadline"]:
                exhausted = False
                st["drops"]["_unit_stopped_by_wall_clock"] += 1
                break
            if task.get("time_limit") and time.time() - t0 > task["time_limit"]:
                exhausted = False
                st["drops"]["_unit_time_limit_hit"] += 1
                break
    finally:
        if hasattr(it, "close"):
            it.close()
    os.makedirs(os.path.dirname(task["out"]), exist_ok=True)
    pq.write_table(pa.table({"text": pa.array(cols["text"], pa.large_string()), "ntok": pa.array(cols["ntok"], pa.int32()),
                             "h": pa.array(cols["h"], pa.uint64()), "qh": pa.array(cols["qh"], pa.uint64()),
                             "sub": pa.array(cols["sub"], pa.string())}), task["out"], compression="zstd")
    return dict(uid=task["uid"], source=task["source"], out=task["out"], unit={k: v for k, v in u.items() if k != "seed"},
                budgets=budgets, produced=produced, exhausted=exhausted, seconds=round(time.time() - t0, 2),
                cpu_seconds=round(time.process_time() - c0, 2), first_record_s=round(t_first or 0, 2),
                records=st["records"], bytes_read=st["bytes_read"], prefiltered=st["prefiltered"], drops=dict(st["drops"]),
                decontam=dict(st["decontam"]), decon_examples=st["decon_examples"], gen_rows=dict(st["gen_rows"]),
                docs=dict(st["docs"]), out_tokens=dict(st["out_tokens"]), out_bytes=dict(st["out_bytes"]),
                over_quota=st["over_quota"], local_dups=st["local_dups"], single_hit_kept=st["single_hit_kept"],
                chunked=st["chunked"], direct_answers=st["direct_answers"])


def run_unit_safe(task):
    try:
        return run_unit(task)
    except Exception as e:
        return dict(uid=task["uid"], source=task["source"], error=f"{type(e).__name__}: {str(e)[:300]}",
                    tb=traceback.format_exc()[-1500:], budgets=task["budgets"], produced={}, exhausted=True)


# ------------------------------------------------------------------------------------------- planning
def practice_status(args):
    """{"files": [...usable files...], "usable": bool, "reason": str}. A file counts only if every row of its first
    200 says usable_for_training == true (the maker still refuses any later row that does not)."""
    d = args.practice_dir
    if not d or not os.path.isdir(d):
        return dict(files=[], usable=False, reason=f"no practice directory {d}")
    files = sorted(f for f in os.listdir(d) if f.endswith(".jsonl"))
    if not files:
        return dict(files=[], usable=False, reason=f"no .jsonl files in {d}")
    good, bad = [], {}
    for f in files:
        try:
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                rows = [json.loads(l) for _, l in zip(range(200), fh) if l.strip()]
            if rows and all(r.get("usable_for_training") is True for r in rows):
                good.append(f)
            else:
                bad[f] = "empty" if not rows else "usable_for_training is not true (test-only, missing or out-of-date pools)"
        except Exception as e:
            bad[f] = f"{type(e).__name__}: {e}"
    return dict(files=good, usable=bool(good), refused=bad,
                reason="ok" if good else "every practice file refused: " + "; ".join(f"{k}: {v}" for k, v in bad.items()))


def redistribute(sh, failed, groups):
    """Move the share of each failed source to the other sources of its group (by share); if none is left in the
    group, to every remaining source (by share). Returns (new shares, {from->to: amount})."""
    sh = dict(sh)
    moves = {}
    for n in [f for f in failed if f in sh]:
        v = sh.pop(n)
        mates = [m for m in sh if groups.get(m) == groups.get(n)] or list(sh)
        tot = sum(sh[m] for m in mates)
        for m in mates:
            add = v * (sh[m] / tot if tot > 0 else 1 / len(mates))
            sh[m] += add
            moves[f"{n}->{m}"] = round(add, 6)
    return sh, moves


def shares(args, failed=()):
    """Final share per source (sums to 1, before any --only). Practice 8% + voice 2% -> Reasoning Core without usable
    practice rows; failed sources are redistributed (redistribute())."""
    sh = {n: s["share"] for n, s in SOURCES.items()}
    if practice_status(args)["usable"]:
        for n, v in VOICE_FOLD.items():
            sh[n] += v
    else:
        sh.pop("practice")
        for n, v in PRACTICE_FALLBACK.items():
            sh[n] += v
    sh, _ = redistribute(sh, failed, {n: SOURCES[n]["group"] for n in SOURCES})
    if args.only:
        keep = set(args.only.split(","))
        sh = {n: v for n, v in sh.items() if n in keep}
    return sh


def sub_weights(name):
    s = SOURCES[name]
    return s["subs"] if s.get("subs") else {name: 1.0}


def plan_quotas(args, failed=()):
    total = FULL_TOKENS * args.scale
    return {n: total * v for n, v in shares(args, failed).items()}


def n_units_for(quota, per_unit=TOKENS_PER_UNIT):
    n = math.ceil(quota / per_unit)
    return max(1, n) if quota < 50e6 else max(8, n)


# ------------------------------------------------------------------------------------------- dry run
def dry_run(args):
    from huggingface_hub import HfApi
    api = HfApi()
    quotas = plan_quotas(args)
    rows, ok_all = [], True
    print(f"Diet v0 plan: scale {args.scale} -> {FULL_TOKENS * args.scale / 1e6:,.1f}M tokens "
          f"(counted with {'tokenizer_v1' if args.count == 'tokenizer' else 'bytes/4'}); seed {args.seed}")
    ps = practice_status(args)
    print(f"practice rows: {len(ps['files'])} usable files in {args.practice_dir} -> "
          f"{'used (8%; voice 2% -> reasoning_core)' if ps['usable'] else 'fallback: 10% -> reasoning_core (' + ps['reason'] + ')'}")
    for n, d in DROPPED_SOURCES.items():
        print(f"dropped: {n} (planned {d['planned_share']:.0%} -> {d['moved_to']}): {d['reason']}")
    for name, spec in SOURCES.items():
        q = quotas.get(name, 0.0)
        info = {"source": name, "quota_M": round(q / 1e6, 3), "share": round(q / max(1, FULL_TOKENS * args.scale), 4)}
        try:
            if spec["reader"] == "practice":
                info["status"] = f"{len(ps['files'])} usable files (hook)" if ps["usable"] else f"fallback: {ps['reason']}"
            else:
                di = api.dataset_info(spec["repo"], revision=spec["rev"])
                head = api.dataset_info(spec["repo"])
                files = list_files(spec)
                info.update(revision=spec["rev"][:12], pinned_is_main=(head.sha == spec["rev"]), gated=di.gated,
                            card_licence=(di.card_data or {}).get("license") if di.card_data else None,
                            files=len(files), gb=round(sum(s for _, s in files) / 1e9, 2))
                if not files:
                    raise FileNotFoundError("no files match " + str(spec["files"]))
                p = repo_path(spec, files[0][0])
                if spec["reader"] == "parquet":
                    with hffs().open(p, block_size=1 << 20) as f:
                        pf = pq.ParquetFile(f)
                        names = pf.schema_arrow.names
                        info["first_file_rows"] = pf.metadata.num_rows
                        info["row_groups"] = pf.metadata.num_row_groups
                    miss = [c for c in spec["cols"] if c not in names]
                    info["columns"] = names
                else:
                    with hffs().open(p, block_size=1 << 20) as f:
                        stream = gzip.GzipFile(fileobj=f) if spec["reader"] == "jsonl_gz" else f
                        first = json.loads(io.TextIOWrapper(stream, encoding="utf-8").readline())
                    names = list(first.keys())
                    info["columns"] = names + ([f"metadata.{k}" for k in first["metadata"]] if isinstance(first.get("metadata"), dict) else [])
                    miss = []
                info["status"] = "ok" if not miss else f"MISSING COLUMNS {miss}"
                ok_all &= not miss
                units, reserved = list_units(name, spec, args) if q > 0 or spec.get("heldout") else ([], None)
                info["units"] = len(units)
                info["units_planned"] = min(len(units), n_units_for(q, spec.get("unit_tokens", TOKENS_PER_UNIT))) if q > 0 else 0
                info["heldout_unit"] = [f"{x['file']} k={x['k']}/{x['K']}" for x in reserved] if reserved else None
        except Exception as e:
            info["status"] = f"ERROR {type(e).__name__}: {str(e).splitlines()[0][:200]}"
            ok_all = False
        rows.append(info)
        cols = info.get("columns")
        print(f"\n[{name}] {spec['repo']}@{str(spec['rev'])[:12]}  {spec['bucket']}  quota {info['quota_M']:,.2f}M tokens "
              f"({info['share']:.1%})  -> {info['status']}")
        for k in ("pinned_is_main", "gated", "card_licence", "files", "gb", "first_file_rows", "row_groups", "units",
                  "units_planned", "heldout_unit"):
            if k in info:
                print(f"    {k}: {info[k]}")
        if cols:
            print(f"    columns: {cols}")
        print(f"    generator: {spec['generator']}  -> rule: "
              + (generator_verdict(spec['gen'].get('default') or spec['generator'].split(' ')[0])[1] if spec.get('gen') else "no generator filter (human or program text)"))
    for p in args.index:
        print(f"\ndecontam index {p}: {'ok' if os.path.exists(p) else 'MISSING'}")
        ok_all &= os.path.exists(p)
    print(f"tokenizer: {args.tokenizer or 'none'} ({'ok' if args.tokenizer and os.path.exists(args.tokenizer) else 'bytes/4 fallback'})")
    hb = args.heldout_mb
    print(f"held-out: {hb} MB each of {', '.join(HELDOUT_KINDS)} (web = DCLM-Edu reserved unit, code = Stack-Edu reserved "
          f"file, worked = reserved units of OpenMathReasoning, OpenR1, OpenThoughts3, SYNTHETIC-2, OpenScience-2)")
    tot = sum(r["quota_M"] for r in rows)
    print(f"\nTOTAL quota {tot:,.1f}M tokens; shares sum {sum(shares(args).values()):.3f}; access {'OK' if ok_all else 'PROBLEMS'}")
    return rows, ok_all


# ------------------------------------------------------------------------------------------- build
_POOL = {}


def pool(args):
    """One worker pool for the whole build (spawned once: each worker loads the tokenizer and indexes once)."""
    if "ex" not in _POOL:
        import multiprocessing as mp
        _POOL["ex"] = ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=_init,
                                          initargs=(args.tokenizer, args.count, args.index, args.short_min_hits))
    return _POOL["ex"]


def close_pool():
    if "ex" in _POOL:
        _POOL.pop("ex").shutdown(wait=True)


def run_tasks(tasks, args, log=print, label=""):
    """Run units in a process pool; results come back in TASK order (deterministic output). A progress line is
    logged at least every 30 s, so the job's watchdog sees the log grow."""
    if not tasks:
        return []
    if args.workers <= 1:
        _init(args.tokenizer, args.count, args.index, args.short_min_hits)
        out = []
        for i, t in enumerate(tasks):
            out.append(run_unit_safe(t))
            log(f"  {label} {i + 1}/{len(tasks)} units done")
        return out
    from concurrent.futures import wait, FIRST_COMPLETED
    ex = pool(args)
    if True:
        futs = {ex.submit(run_unit_safe, t): i for i, t in enumerate(tasks)}
        res = [None] * len(tasks)
        pending = set(futs)
        t0 = time.time()
        while pending:
            done, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for f in done:
                i = futs[f]
                try:
                    res[i] = f.result()
                except Exception as e:                   # a dead worker process: report the unit, keep going
                    _POOL.pop("ex", None)
                    res[i] = dict(uid=tasks[i]["uid"], source=tasks[i]["source"], error=f"worker died: {type(e).__name__}: {e}",
                                  budgets=tasks[i]["budgets"], produced={}, exhausted=True)
            log(f"  {label} {len(tasks) - len(pending)}/{len(tasks)} units done ({time.time() - t0:.0f}s)")
        return res


def build_source_rounds(work, quotas, units, args, log, stop_at=None):
    """A stream = one source, or one (source, sub) when the source's units are labelled by sub (Stack-Edu Python /
    other). Round 1 spreads each stream's want over its planned units; later rounds put shortfalls (units that ran
    out of rows) on fresh units. A stream with no units left, or whose every unit failed with nothing produced, gives
    its shortfall to the other sources of its group (else to all others). No new round starts after `stop_at`
    (epoch s); running units stop at it. Results are collected in task order: deterministic for a seed, unless the
    clock stops the build (then the manifest is marked partial)."""
    results = []
    want, pool = {}, {}
    for n, q in quotas.items():
        subs = sub_weights(n)
        labelled = units[n] and all("sub" in u for u in units[n])
        for s_, w in subs.items():
            key = (n, s_) if labelled else (n, None)
            want.setdefault(key, {})[s_] = q * w
            pool[key] = [u for u in units[n] if u.get("sub") == s_] if labelled else units[n]
    produced = {k: collections.Counter() for k in want}
    used = {k: 0 for k in want}
    moved = collections.defaultdict(float)
    failed = {}                                   # source -> reason (every unit errored, nothing produced)
    stopped = None

    def short(k):
        return {x: v - produced[k][x] for x, v in want[k].items() if v - produced[k][x] > max(2000, 0.002 * v)}

    def give_away(key):
        sh = sum(max(0.0, want[key][x] - produced[key][x]) for x in want[key])
        grp = SOURCES[key[0]]["group"]
        live = [m for m in want if m[0] != key[0] and m[0] not in failed and used[m] < len(pool[m])]
        mates = [m for m in live if SOURCES[m[0]]["group"] == grp] or live
        if not mates or sh <= 0:
            return False
        tot = sum(sum(want[m].values()) for m in mates) or 1.0
        for m in mates:
            add = sh * sum(want[m].values()) / tot
            mw = sum(want[m].values()) or 1.0
            for x in want[m]:
                want[m][x] += add * (want[m][x] / mw if mw else 1 / len(want[m]))
            moved[f"{key[0]}->{m[0]}"] += add
        for x in want[key]:
            want[key][x] = produced[key][x]
        return True

    for rnd in range(16):
        if stop_at and time.time() >= stop_at:
            stopped = f"wall-clock budget reached before round {rnd}"
            log("STOP: " + stopped)
            break
        tasks = []
        for key in want:
            sh = short(key)
            left = len(pool[key]) - used[key]
            if not sh or left <= 0 or key[0] in failed:
                continue
            need = sum(sh.values())
            n = key[0]
            per = SOURCES[n].get("unit_tokens", TOKENS_PER_UNIT)
            k = min(left, n_units_for(need, per) if rnd == 0 else max(1, math.ceil(need / per)))
            for i in range(k):
                j = used[key] + i
                tag = f"{n}{'.' + key[1].split(':')[-1] if key[1] else ''}-r{rnd:02d}-u{j:05d}"
                tasks.append(dict(uid=tag, source=n, unit=pool[key][j], budgets={x: v / k for x, v in sh.items()},
                                  max_doc_tokens=args.max_doc_tokens, max_qa_tokens=args.max_qa_tokens,
                                  time_limit=args.unit_time_limit, deadline=stop_at,
                                  out=os.path.join(work, "parts", tag + ".parquet")))
            used[key] += k
        if not tasks:
            gave = False
            for key in want:
                if key[0] in failed or used[key] < len(pool[key]):
                    continue
                if sum(short(key).values()) > max(2000, 0.01 * sum(want[key].values())):
                    gave |= give_away(key)
            if not gave:
                break
            continue
        t0 = time.time()
        res = run_tasks(tasks, args, log, label=f"round {rnd}:")
        per_src = collections.defaultdict(lambda: [0, 0])          # source -> [tasks, errors]
        for t, r in zip(tasks, res):
            results.append(r)
            per_src[t["source"]][0] += 1
            if "error" in r:
                per_src[t["source"]][1] += 1
                log(f"  UNIT ERROR {r['uid']}: {r['error']}")
                continue
            key = next(k for k in want if k[0] == t["source"] and (k[1] is None or k[1] in t["budgets"]))
            for x, v in r["produced"].items():
                produced[key][x] += v
        for src, (nt, ne) in per_src.items():
            total = sum(sum(produced[k].values()) for k in want if k[0] == src)
            if ne == nt and total == 0:                 # the whole source fails: report, skip, redistribute
                errs = [r["error"] for t, r in zip(tasks, res) if t["source"] == src and "error" in r]
                failed[src] = f"all {nt} units of round {rnd} failed: {errs[0][:200]}"
                log(f"SOURCE FAILED {src}: {failed[src]} -> its share goes to the other sources")
                for key in [k for k in want if k[0] == src]:
                    used[key] = len(pool[key])
                    give_away(key)
        log(f"round {rnd}: {len(tasks)} units in {time.time() - t0:.0f}s; "
            + ", ".join(f"{k[0]}{'/' + k[1].split(':')[-1] if k[1] else ''} {sum(produced[k].values()) / 1e6:.3f}/"
                        f"{sum(want[k].values()) / 1e6:.3f}M" for k in want))
    if stop_at and time.time() >= stop_at and not stopped:
        stopped = "wall-clock budget reached during the last round (units stopped early)"
    used_by_src = collections.Counter()
    for k, v in used.items():
        used_by_src[k[0]] += v
    unfilled = {f"{k[0]}{'/' + k[1] if k[1] else ''}": round(sum(short(k).values())) for k in want if short(k)}
    return results, dict(moved={k: round(v) for k, v in moved.items()}, unfilled=unfilled, failed=failed,
                         stopped=stopped), dict(used_by_src)


def build_heldout(work, reserved, args, log):
    """~heldout_mb of rendered text each: web (DCLM-Edu), code (Stack-Edu), worked (the five worked-answer sources).
    Each source reads its reserved units in turn until its byte target is met (or they run out)."""
    target = args.heldout_mb * 1e6
    want, got, plan, results, done_units = {}, collections.Counter(), {}, [], collections.Counter()
    for kind in HELDOUT_KINDS:
        srcs = [n for n, s in SOURCES.items() if s.get("heldout") == kind and reserved.get(n)]
        for n in srcs:
            want[n], plan[n] = target / len(srcs), (kind, list(reserved[n]))
    for step in range(HELDOUT_UNITS):
        tasks = []
        for n, (kind, units) in plan.items():
            left = want[n] - got[n]
            if left <= 0.02 * want[n] or step >= len(units):
                continue
            u = units[step]
            subs = {u["sub"]: 1.0} if u.get("sub") else sub_weights(n)
            tasks.append(dict(uid=f"heldout-{kind}-{n}-{step}", source=n, unit=u, by_bytes=True, kind=kind,
                              budgets={x: left * w for x, w in subs.items()}, max_doc_tokens=args.max_doc_tokens,
                              max_qa_tokens=args.max_qa_tokens, time_limit=args.unit_time_limit,
                              out=os.path.join(work, "heldout_parts", f"{kind}-{n}-{step}.parquet")))
        if not tasks:
            break
        for t, r in zip(tasks, run_tasks(tasks, args, log, label=f"held-out step {step}:")):
            results.append((t, r))
            if "error" not in r:
                got[t["source"]] += sum(r["produced"].values())
                done_units[t["source"]] += 1
    out = {}
    os.makedirs(os.path.join(args.out, "heldout"), exist_ok=True)
    hs, qhs = set(), set()
    empty = pa.table({"text": pa.array([], pa.large_string()), "ntok": pa.array([], pa.int32()), "h": pa.array([], pa.uint64()),
                      "qh": pa.array([], pa.uint64()), "sub": pa.array([], pa.string())})
    for kind in HELDOUT_KINDS:
        parts = [(t, r) for t, r in results if t["kind"] == kind]
        tbls = [pq.read_table(r["out"]) for _, r in parts if "error" not in r and os.path.exists(r["out"])]
        tbl = pa.concat_tables(tbls) if tbls else empty
        hs.update(tbl.column("h").to_pylist())
        qhs.update(x for x in tbl.column("qh").to_pylist() if x)
        pq.write_table(tbl.select(["text", "sub"]), os.path.join(args.out, "heldout", f"{kind}.parquet"),
                       compression="zstd", row_group_size=ROWS_PER_GROUP)
        mb = sum(len(t.encode()) for t in tbl.column("text").to_pylist()) / 1e6
        out[kind] = dict(path=f"heldout/{kind}.parquet", rows=tbl.num_rows, tokens=int(sum(tbl.column("ntok").to_pylist())),
                         mb=round(mb, 3), target_mb=args.heldout_mb, under_half_target=mb < 0.5 * args.heldout_mb,
                         sources={n: dict(units_read=done_units[n], mb=round(got[n] / 1e6, 3),
                                          units=[t["unit"] for t, _ in parts if t["source"] == n],
                                          errors=[r["error"] for t, r in parts if t["source"] == n and "error" in r])
                                  for n in {t["source"] for t, _ in parts}})
        log(f"held-out {kind}: {out[kind]['rows']} rows, {out[kind]['mb']} of {args.heldout_mb} MB, {out[kind]['tokens']:,} tokens"
            + ("  << UNDER HALF TARGET" if out[kind]["under_half_target"] else ""))
    return out, hs, qhs, [r for _, r in results]


def assemble(results, heldout_h, heldout_qh, args, log):
    """Global exact dedup (first occurrence in source/unit order), held-out exclusion, validation pick, shards."""
    order = list(SOURCES)
    parts = sorted((r for r in results if "error" not in r and os.path.exists(r["out"])),
                   key=lambda r: (order.index(r["source"]), r["uid"]))
    src_ids = {n: i for i, n in enumerate(order)}
    seen = set()
    kept = []                       # (part index, row index, ntok, source id)
    stats = collections.defaultdict(lambda: collections.Counter())
    for pi, r in enumerate(parts):
        t = pq.read_table(r["out"], columns=["h", "qh", "ntok"])
        for ri, (h, qh, n) in enumerate(zip(t.column("h").to_pylist(), t.column("qh").to_pylist(), t.column("ntok").to_pylist())):
            s = stats[r["source"]]
            if h in heldout_h or (qh and qh in heldout_qh):
                s["dropped_heldout_overlap"] += 1
                continue
            if h in seen:
                s["dropped_global_dup"] += 1
                continue
            seen.add(h)
            kept.append((pi, ri, n, src_ids[r["source"]]))
            s["kept_rows"] += 1
            s["kept_tokens"] += n
    tot = sum(k[2] for k in kept)
    rng = np.random.default_rng(args.seed)
    n_shards = max(1, math.ceil(tot * (1 - args.val_frac) / args.shard_tokens))
    is_val = rng.random(len(kept)) < args.val_frac
    if len(kept) and not is_val.any():
        is_val[rng.integers(len(kept))] = True
    dest = np.where(is_val, n_shards, rng.integers(0, n_shards, size=len(kept)))
    log(f"assembly: {len(kept):,} rows, {tot / 1e6:,.2f}M tokens -> {n_shards} train shards + 1 validation")
    # pass 2: bucket rows per destination (stream each part once)
    bdir = os.path.join(args.work, "buckets")
    os.makedirs(bdir, exist_ok=True)
    schema = pa.schema([("text", pa.large_string()), ("src", pa.uint8()), ("ntok", pa.int32())])
    writers = {}
    by_part = collections.defaultdict(list)
    for i, (pi, ri, n, sid) in enumerate(kept):
        by_part[pi].append((ri, int(dest[i]), sid, n))
    for pi, r in enumerate(parts):
        if pi not in by_part:
            continue
        texts = pq.read_table(r["out"], columns=["text"]).column("text").to_pylist()
        groups = collections.defaultdict(list)
        for ri, d, sid, n in by_part[pi]:
            groups[d].append((texts[ri], sid, n))
        for d, rows in sorted(groups.items()):
            if d not in writers:
                writers[d] = pq.ParquetWriter(os.path.join(bdir, f"b{d:05d}.parquet"), schema, compression="zstd")
            writers[d].write_table(pa.table({"text": [x[0] for x in rows], "src": [x[1] for x in rows],
                                             "ntok": [x[2] for x in rows]}, schema=schema))
    for w in writers.values():
        w.close()
    # pass 3: shuffle inside each shard, write final shards (row groups of ROWS_PER_GROUP)
    os.makedirs(os.path.join(args.out, "_meta"), exist_ok=True)
    shards = []
    for d in range(n_shards + 1):
        p = os.path.join(bdir, f"b{d:05d}.parquet")
        t = pq.read_table(p) if os.path.exists(p) else pa.table({"text": pa.array([], pa.large_string()),
                                                                  "src": pa.array([], pa.uint8()), "ntok": pa.array([], pa.int32())})
        perm = np.random.default_rng(args.seed * 1000003 + d).permutation(t.num_rows)
        t = t.take(pa.array(perm, pa.int64()))
        name = f"shard_{d:05d}.parquet"
        pq.write_table(t.select(["text"]), os.path.join(args.out, name), row_group_size=ROWS_PER_GROUP, compression="zstd")
        np.save(os.path.join(args.out, "_meta", name.replace(".parquet", ".src.npy")), t.column("src").to_numpy().astype(np.uint8))
        src_tok = collections.Counter()
        for sid, n in zip(t.column("src").to_pylist(), t.column("ntok").to_pylist()):
            src_tok[order[sid]] += n
        shards.append(dict(file=name, split="val" if d == n_shards else "train", rows=t.num_rows,
                           row_groups=math.ceil(t.num_rows / ROWS_PER_GROUP) if t.num_rows else 0,
                           tokens=int(sum(t.column("ntok").to_pylist())), tokens_by_source=dict(src_tok),
                           bytes=os.path.getsize(os.path.join(args.out, name))))
    return shards, {k: dict(v) for k, v in stats.items()}, src_ids


def share_check(planned, per, tol=0.02):
    """Actual kept-token share per source vs plan; ok when every source is within `tol` (2 points)."""
    tot = sum(p.get("kept_tokens", 0) for p in per.values()) or 1
    rows = {n: dict(planned=round(v, 4), actual=round(per.get(n, {}).get("kept_tokens", 0) / tot, 4)) for n, v in planned.items()}
    off = {n: r for n, r in rows.items() if abs(r["actual"] - r["planned"]) > tol}
    return dict(per_source=rows, outside_2_points=off,
                verdict="all within 2 points of plan" if not off else f"{len(off)} source(s) off by more than 2 points: {sorted(off)}")


def summarize(results, quotas, used, stats):
    per = {}
    for n in quotas:
        rs = [r for r in results if r["source"] == n and not r["uid"].startswith("heldout")]
        agg = dict(units_used=used.get(n, 0), units_failed=sum("error" in r for r in rs),
                   errors=[r["error"] for r in rs if "error" in r][:3], records_read=0, bytes_downloaded=0, prefiltered=0,
                   drops=collections.Counter(), decontam=collections.Counter(), decon_examples=[], generators=collections.Counter(),
                   rows_out=0, tokens_out=0, bytes_out=0, over_quota=0, local_dups=0, single_hit_kept=0, chunked_docs=0,
                   direct_answers=0, tokens_by_sub=collections.Counter(), unit_seconds=0.0, cpu_seconds=0.0,
                   first_record_seconds=0.0)
        for r in rs:
            if "error" in r:
                continue
            agg["unit_seconds"] += r.get("seconds", 0)
            agg["cpu_seconds"] += r.get("cpu_seconds", 0)
            agg["first_record_seconds"] += r.get("first_record_s", 0)
            agg["records_read"] += r["records"]; agg["bytes_downloaded"] += r["bytes_read"]; agg["prefiltered"] += r["prefiltered"]
            agg["drops"].update(r["drops"]); agg["decontam"].update(r["decontam"]); agg["generators"].update(r["gen_rows"])
            agg["decon_examples"] += r["decon_examples"][:max(0, 3 - len(agg["decon_examples"]))]
            agg["rows_out"] += sum(r["docs"].values()); agg["tokens_out"] += sum(r["out_tokens"].values())
            agg["bytes_out"] += sum(r["out_bytes"].values()); agg["tokens_by_sub"].update(r["out_tokens"])
            for k in ("over_quota", "local_dups", "single_hit_kept"):
                agg[k] += r[k]
            agg["chunked_docs"] += r["chunked"]; agg["direct_answers"] += r["direct_answers"]
        for k in ("drops", "decontam", "generators", "tokens_by_sub"):
            agg[k] = dict(agg[k])
        agg.update(stats.get(n, {}))
        per[n] = agg
    return per


def build(args):
    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)
    args.work = args.work or os.path.join(args.out, "_work")
    if os.path.exists(os.path.join(args.work, "parts")):
        shutil.rmtree(os.path.join(args.work, "parts"))
    for d in ("parts", "heldout_parts", "buckets"):
        p = os.path.join(args.work, d)
        if os.path.exists(p):
            shutil.rmtree(p)
    logf = open(os.path.join(args.out, "build.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    ps = practice_status(args)
    log(f"diet v0 build: scale {args.scale}, {FULL_TOKENS * args.scale / 1e6:,.2f}M tokens, workers {args.workers}, seed {args.seed}; "
        f"practice: {'used' if ps['usable'] else 'fallback (' + ps['reason'] + ')'}")
    units, reserved, skipped = {}, {}, {}
    want_sources = list(shares(args)) + [n for n, s in SOURCES.items() if s.get("heldout") and n not in shares(args)]
    for n in want_sources:                    # one failing source is reported and skipped, never fatal
        try:
            units[n], reserved[n] = list_units(n, SOURCES[n], args)
            if not units[n] and n in shares(args):
                raise FileNotFoundError("no units (no files matched)")
            log(f"  {n}: {len(units[n])} units" + (f", {len(reserved[n])} held-out units from {reserved[n][0]['file']}" if reserved[n] else ""))
        except Exception as e:
            skipped[n] = f"listing failed: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            units[n], reserved[n] = [], None
            log(f"  SOURCE SKIPPED {n}: {skipped[n]}")
    quotas = plan_quotas(args, failed=list(skipped))
    quotas = {n: q for n, q in quotas.items() if n not in skipped}
    stop_at = (args.stop_at - args.assembly_reserve_s) if args.stop_at else None
    tm = {"listing_s": round(time.time() - t_start, 1)}
    t0 = time.time()
    try:
        heldout, hh, hq, hres = build_heldout(args.work, reserved, args, log) if args.heldout_mb > 0 else ({}, set(), set(), [])
    except Exception as e:
        log(f"HELD-OUT FAILED: {type(e).__name__}: {e}")
        heldout, hh, hq, hres = {"error": f"{type(e).__name__}: {e}"}, set(), set(), []
    tm["heldout_s"] = round(time.time() - t0, 1); t0 = time.time()
    results, moved, used = build_source_rounds(args.work, quotas, {n: units[n] for n in quotas}, args, log, stop_at)
    for n, why in moved["failed"].items():
        skipped[n] = why
    tm["rounds_s"] = round(time.time() - t0, 1); t0 = time.time()
    tm["unit_seconds_total"] = round(sum(r.get("seconds", 0) for r in results), 1)
    tm["units_run"] = len(results)
    shards, stats, src_ids = assemble(results, hh, hq, args, log)
    tm["assembly_s"] = round(time.time() - t0, 1)
    close_pool()
    per = summarize(results, quotas, used, stats)
    train_tok = sum(s["tokens"] for s in shards if s["split"] == "train")
    import importlib.metadata as md

    def ver(p):
        try:
            return md.version(p)
        except Exception:
            return None

    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if p and os.path.exists(p) else None  # noqa: E731
    manifest = dict(
        name="diet v0 (reasoning-core, thread 12)", spec="reasoning-core/data/DIET_V0.md", format="reasoning-core/FORMAT.md v0",
        built=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), minutes=round((time.time() - t_start) / 60, 1),
        config=dict(scale=args.scale, full_tokens=FULL_TOKENS, seed=args.seed, workers=args.workers, count=args.count,
                    tokenizer=os.path.relpath(args.tokenizer, TRAINING) if args.tokenizer else None, tokenizer_sha256=sha(args.tokenizer),
                    decontam_indexes={os.path.basename(p): sha(p) for p in args.index if os.path.exists(p)},
                    short_doc_min_hits=args.short_min_hits, max_doc_tokens=args.max_doc_tokens, max_qa_tokens=args.max_qa_tokens,
                    val_frac=args.val_frac, shard_tokens=args.shard_tokens, heldout_mb=args.heldout_mb, bos_literal=args.bos_literal,
                    only=args.only, stop_at=args.stop_at,
                    versions=dict(python=sys.version.split()[0], pyarrow=pa.__version__, numpy=np.__version__,
                                  huggingface_hub=ver("huggingface_hub"), tokenizers=ver("tokenizers"))),
        partial=bool(moved.get("stopped")), partial_reason=moved.get("stopped"),
        practice=dict(ps, share=shares(args).get("practice", 0.0),
                      note="used" if ps["usable"] else "fallback: practice 8% + voice 2% -> reasoning_core"),
        dropped_sources=DROPPED_SOURCES, skipped_sources=skipped,
        rendering=dict(doc="text (the loader's BOS stands for <|bos|>)", qa="<|user|>question<|end|>\\n<|assistant|>answer<|end|>",
                       thinking="<think>..</think> removed; text after the last </think> kept; empty -> short final answer"),
        generator_rules=[dict(regex=rx, licence=lic, allowed=ok) for rx, lic, ok in RULES],
        source_ids=list(SOURCES), shares_spec={n: SOURCES[n]["share"] for n in SOURCES},
        shares_planned=shares(args, list(skipped)), quota_tokens={n: round(q) for n, q in quotas.items()},
        shortfall_moved=moved,
        sources={n: dict(bucket=SOURCES[n]["bucket"], hf=SOURCES[n]["repo"], revision=SOURCES[n]["rev"], files=SOURCES[n]["files"],
                         licence=SOURCES[n]["licence"], generator=SOURCES[n]["generator"], filters=SOURCES[n]["filters"],
                         generator_filter=SOURCES[n]["gen"], quota_tokens=round(quotas[n]),
                         share_actual=round(per[n].get("kept_tokens", 0) / max(1, sum(p.get("kept_tokens", 0) for p in per.values())), 4),
                         **per[n]) for n in quotas},
        timings=tm, heldout=heldout, shards=shards, train_tokens=train_tok,
        shares_check=share_check(shares(args, list(skipped)), per),
        val_tokens=sum(s["tokens"] for s in shards if s["split"] == "val"))
    if args.bos_literal:
        for s in shards:                    # rewrite rows with a literal <|bos|> in front (only for tokenizers without one)
            p = os.path.join(args.out, s["file"])
            t = pq.read_table(p)
            pq.write_table(pa.table({"text": pa.array(["<|bos|>" + x for x in t.column("text").to_pylist()], pa.large_string())}),
                           p, row_group_size=ROWS_PER_GROUP, compression="zstd")
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1, default=str)
    log(f"shares: {manifest['shares_check']['verdict']}; skipped: {list(skipped) or 'none'}; partial: {manifest['partial']}")
    log(f"done: {len(shards) - 1} train shards, {train_tok / 1e6:,.2f}M train tokens, val {manifest['val_tokens'] / 1e6:,.3f}M; "
        f"manifest.json written ({manifest['minutes']} min)")
    if not args.keep_work:
        shutil.rmtree(args.work, ignore_errors=True)
    return manifest


# ------------------------------------------------------------------------------------------- extra decontam index
EXTRA_EVALS = ["math", "drop", "boolq", "mbpp", "humaneval"]


EXTRA_EVAL_FILES = {   # eval -> HF glob (parquet). Revisions not pinned: the index records row counts and its sha256.
    "math": "EleutherAI/hendrycks_math/*/test-*.parquet",
    "drop": "ucinlp/drop/data/validation-*.parquet",
    "boolq": "google/boolq/data/validation-*.parquet",
    "mbpp": "google-research-datasets/mbpp/full/*.parquet",
    "humaneval": "openai/openai_humaneval/openai_humaneval/test-*.parquet",
}


def _eval_texts(name, r, drop_seen):
    if name == "math":
        return [r["problem"] + "\n" + r["solution"]]
    if name == "drop":
        out = [] if r["passage"] in drop_seen else [r["passage"]]
        drop_seen.add(r["passage"])
        return out + [r["question"]]
    if name == "boolq":
        return [r["passage"] + "\n" + r["question"]]
    if name == "mbpp":
        return [r["text"] + "\n" + r["code"]]
    if name == "humaneval":
        return [r["prompt"] + r["canonical_solution"]]
    raise KeyError(name)


def extra_eval_items(limit=None, errors=None):
    """(eval, item id, text). `limit` = at most this many rows per eval (the preflight's small subset)."""
    fs = hffs()
    i = 0
    for name, pat in EXTRA_EVAL_FILES.items():
        try:
            files = sorted(fs.glob("datasets/" + pat))
            if not files:
                raise FileNotFoundError("no files match " + pat)
            n, seen = 0, set()
            for p in files:
                for r in pq.read_table(fs.open(p, block_size=8 << 20)).to_pylist():
                    if limit and n >= limit:
                        break
                    n += 1; i += 1
                    for t in _eval_texts(name, r, seen):
                        yield name, i, t
        except Exception as e:
            if errors is not None:
                errors[name] = f"{type(e).__name__}: {str(e)[:200]}"


def build_extra_index(out, limit=None):
    """Same hashing and template-gram rule as decontam.build, for the DIET_V0 tapes the lab index lacks.
    Returns True when every eval set was read."""
    keys, srcs, items = [], [], []
    stats = {n: collections.Counter() for n in EXTRA_EVALS}
    errors = {}
    for name, item, text in extra_eval_items(limit, errors):
        stats[name]["texts"] += 1
        g, _ = decontam.ngram_hashes(text)
        if g.size == 0:
            stats[name]["too_short"] += 1
            continue
        g = np.unique(g)
        stats[name]["grams"] += int(g.size)
        keys.append(g); srcs.append(np.full(g.size, EXTRA_EVALS.index(name), np.uint8)); items.append(np.full(g.size, item, np.int64))
    if keys:
        k, sr, it = np.concatenate(keys), np.concatenate(srcs), np.concatenate(items)
    else:
        k, sr, it = np.empty(0, np.uint64), np.empty(0, np.uint8), np.empty(0, np.int64)
    o = np.lexsort((it, k)); k, sr, it = k[o], sr[o], it[o]
    new = np.ones(k.size, bool); new[1:] = (k[1:] != k[:-1]) | (it[1:] != it[:-1])
    kk, ss = k[new], sr[new]
    uk, first, cnt = np.unique(kk, return_index=True, return_counts=True)
    common = cnt >= decontam.COMMON_ITEMS
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, keys=uk[~common], src=ss[first][~common], names=np.array(EXTRA_EVALS))
    meta = dict(n=decontam.N, unique_grams=int((~common).sum()), template_grams_removed=int(common.sum()),
                limit_per_eval=limit, errors=errors, per_eval={n: dict(v) for n, v in stats.items()},
                files=EXTRA_EVAL_FILES,
                sources=dict(math="EleutherAI/hendrycks_math test (all 7 subjects, 5,000)", drop="ucinlp/drop validation (passages + questions)",
                             boolq="google/boolq validation", mbpp="google-research-datasets/mbpp full (all splits)",
                             humaneval="openai/openai_humaneval test"))
    json.dump(meta, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
    print(json.dumps(meta, indent=1))
    return not errors


# ------------------------------------------------------------------------------------------- throughput probe
def probe(args):
    """One unit per source (from the middle of its unit list, never a held-out unit), streamed for --probe-s
    seconds with no quota: kept tokens per wall second and per CPU second, MB downloaded per M kept tokens, and the
    time to the first record (the fixed cost of a unit). These rates scale to the full build; a tiny build's do not
    (its units end within seconds, so fixed costs dominate)."""
    rows = []
    tasks = []
    for n in shares(args):
        try:
            units, _ = list_units(n, SOURCES[n], args)
        except Exception as e:
            rows.append(dict(source=n, error=f"listing: {type(e).__name__}: {e}"))
            continue
        if not units:
            continue
        u = units[len(units) // 2]
        tasks.append(dict(uid=f"probe-{n}", source=n, unit=u, budgets={x: 1e15 for x in sub_weights(n)},
                          max_doc_tokens=args.max_doc_tokens, max_qa_tokens=args.max_qa_tokens, time_limit=args.probe_s,
                          out=os.path.join(args.out, "_probe", f"{n}.parquet")))
    for t, r in zip(tasks, run_tasks(tasks, args, label="probe:")):
        if "error" in r:
            rows.append(dict(source=t["source"], error=r["error"])); continue
        tok, sec, cpu, mb = sum(r["out_tokens"].values()), r["seconds"], r["cpu_seconds"], r["bytes_read"] / 1e6
        steady = max(1e-6, sec - r["first_record_s"])
        rows.append(dict(source=t["source"], unit=t["unit"], seconds=sec, first_record_s=r["first_record_s"], cpu_seconds=cpu,
                         records=r["records"], rows_out=sum(r["docs"].values()), tokens=tok, mb_downloaded=round(mb, 1),
                         keep_rate=round(sum(r["docs"].values()) / max(1, r["records"]), 3),
                         tok_per_s_steady=round(tok / steady), tok_per_cpu_s=round(tok / max(1e-6, cpu)),
                         mb_per_m_tokens=round(mb / max(1e-9, tok / 1e6), 1), mb_per_s=round(mb / max(1e-6, sec), 1),
                         drops=dict(sorted(r["drops"].items(), key=lambda x: -x[1])[:3])))
    close_pool()
    os.makedirs(args.out, exist_ok=True)
    json.dump(rows, open(os.path.join(args.out, "probe.json"), "w"), indent=1, default=str)
    for x in rows:
        print(json.dumps(x, default=str), flush=True)
    return rows


# ------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "build-decontam", "probe"])
    ap.add_argument("--out", default=os.path.join(HERE, "_out"))
    ap.add_argument("--work", default=None, help="scratch dir (default OUT/_work)")
    ap.add_argument("--scale", type=float, default=1.0, help="1.0 = 2.0B tokens")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("KIT_CPUS") or 4))
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of sources (tests)")
    ap.add_argument("--count", choices=["tokenizer", "bytes4"], default="tokenizer")
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--index", nargs="*", default=[LAB_INDEX, EXTRA_INDEX], help="13-gram decontam indexes")
    ap.add_argument("--short-min-hits", type=int, default=decontam.SHORT_DOC_MIN_HITS)
    ap.add_argument("--heldout-mb", type=float, default=20.0)
    ap.add_argument("--val-frac", type=float, default=0.005)
    ap.add_argument("--shard-tokens", type=float, default=50e6)
    ap.add_argument("--max-doc-tokens", type=int, default=4096)
    ap.add_argument("--max-qa-tokens", type=int, default=4096)
    ap.add_argument("--unit-time-limit", type=float, default=0, help="seconds per unit, 0 = none")
    ap.add_argument("--practice-dir", default=PRACTICE_DIR)
    ap.add_argument("--bos-literal", action="store_true", help="also write a literal <|bos|> at the start of each row")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--stop-at", type=float, default=0, help="epoch seconds: no new work after this (minus "
                    "--assembly-reserve-s); what exists is assembled and the manifest is marked partial")
    ap.add_argument("--assembly-reserve-s", type=float, default=None, help="default max(60, 900 x scale)")
    ap.add_argument("--index-out", default=EXTRA_INDEX, help="build-decontam: output .npz")
    ap.add_argument("--limit", type=int, default=None, help="build-decontam: at most this many rows per eval (tests)")
    ap.add_argument("--probe-s", type=float, default=30, help="probe: seconds of streaming per source")
    args = ap.parse_args(argv)
    if args.count == "tokenizer" and not (args.tokenizer and os.path.exists(args.tokenizer)):
        print("tokenizer_v1 not found: counting tokens as bytes/4", flush=True)
        args.count = "bytes4"
    if args.assembly_reserve_s is None:
        args.assembly_reserve_s = max(60.0, 900.0 * args.scale)
    if args.cmd == "probe":
        probe(args)
    elif args.cmd == "build-decontam":
        sys.exit(0 if build_extra_index(args.index_out, args.limit) else 1)
    elif args.dry_run:
        _, ok = dry_run(args)
        sys.exit(0 if ok else 1)
    else:
        build(args)


if __name__ == "__main__":
    main()
