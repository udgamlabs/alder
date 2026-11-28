#!/usr/bin/env python
"""Data plan v2 builder (DATA_PLAN_V2.md, step 1): screen-scale arms -> text parquet shards the trainer reads.

    python build_v2.py arms                                              # print every arm's per-source quotas
    python build_v2.py panel-index [--out FILE]                          # 13-gram index of the held-out panel
    python build_v2.py build --arm A_match --tokens 4e9 --out DIR        # one arm (A_match, B_moderate, climbmix, C_code)
    python build_v2.py build --arm B_moderate --tokens 4e6 --out DIR --rows-per-group 64 --cards 1   # 0.1% smoke
    python build_v2.py check DIR                                         # the trainer's read path + format rules
  --tokenizer gpt2 (default) | PATH/tokenizer.json   counts tokens for quotas and the manifest (shards are text)
  --render plain (default with gpt2) | format_v0     how question/answer, chat and tool rows are written

What it reuses from build_diet.py (imported, not copied, and not changed): the unit scheduler and top-up rounds
(build_source_rounds), the worker (run_unit: filters, generator rules, exact dedup, 13-gram decontamination, token
counting, chunking of long documents), the makers of the diet v0 sources, the generator rule table with its three bars.
What is new here (plan step 1):
  * new sources (DCLM-baseline, FineWeb-Edu 350BT, FineMath 3+/4+, Cosmopedia, PleIAs SYNTH, code_contests,
    OpenCodeReasoning, Nemotron post-training math/stem/chat/tool, Nemotron-Agentic, Toucan, practice_v0, ClimbMix);
  * row-slice units for files with one row group (`row_slices`), and cached file listings;
  * panel exclusion (DATA_PLAN_V2 section 3): skip the panel's named row groups, drop documents whose id is in
    panel_v2/EXCLUDE_IDS.tsv or whose text sha256 is, and a 13-gram index of the panel next to the eval indexes;
  * staged arms: each stage is built separately (disjoint units) and written as its own contiguous range of shard
    files, so the trainer, which reads files in name order, sees S1, then S2, then S3; one validation file last;
  * plain-text rendering of chat and tool rows for tokenizers without FORMAT v0's special tokens (GPT-2);
  * a manifest with the shard order, stages, cumulative tokens, licences and drops; SHARD_FORMAT.md is the contract.
"""
import argparse, ast, collections, glob, hashlib, json, math, os, random, re, shutil, sys, time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import build_diet as bd                    # noqa: E402  (imports ../udgam/decontam.py and build_mix.py as it always did)
import decontam                            # noqa: E402

PLAN_DIR = os.path.join(HERE, "plan_v2")
PANEL_DIR = os.path.join(HERE, "panel_v2")
PANEL_INDEX = os.path.join(HERE, "_cache", "panel_13gram_v2.npz")
CACHE = os.path.join(HERE, "_cache")
GPT2 = dict(repo="openai-community/gpt2", rev="607a30d783dfa663caf39e06633721c8d4cfcd7e")
ASSEMBLY_TOL = 0.02           # a source may lose at most 2% of its collected tokens to exact dedup at assembly.
                              # Genuine duplicates measured (databuild0 a1 and checks, 19 Nov): fineweb_edu 0.56%,
                              # finewiki_en 1.09%, code_contests 0.50-0.91%, climbmix 0.04%; the bug it exists to catch
                              # (identical chunk pieces) lost 35.6%.
ASSEMBLY_TOL_ABS = 5000
STAGE_TOL = 0.005             # a stage may collect at most 0.5% less than its quota (shortfalls nobody could refill)       # ... or 5,000 tokens, whichever is larger (tiny sources in small builds)
FORMAT_VERSION = "shard-format v1 (reasoning-core/data/SHARD_FORMAT.md)"

sys.path.insert(0, PLAN_DIR)
import mixes as plan_mixes                # noqa: E402  (the plan's mix arithmetic: MIXES, GROUP)


# ============================================================================================ sources
def S(**kw):
    """A source spec in build_diet's format, plus: panel_id (column or 'omr'), row_slices, ordered, exclude_files,
    prefilter, logical (the plan's mix key)."""
    kw.setdefault("gen", None)
    kw.setdefault("min_chars", 1)
    kw.setdefault("subs", None)
    kw.setdefault("filters", [])
    return kw


DCLM_GLOB = "filtered/OH_eli5_vs_rw_v2_bigram_200k_train/fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/processed_data/*/*/*.parquet"
NEMO = dict(repo="nvidia/Nemotron-Post-Training-Dataset-v1", rev="74e23eb6f830fef4a9e96a92f6f6262214cbb9a8",
            reader="parquet_v2", cols=["uuid", "generator", "messages", "metadata"], gen=dict(fields=["generator"]),
            licence="CC-BY-4.0 (card: 'ready for commercial/non-commercial use'); prompt sources CHECK",
            generator="DeepSeek-R1-0528 / Qwen3-235B-A22B (row column `generator`)")
SOURCES = {
    # ---------------------------------------------------------------- web, encyclopedia, PDFs
    "dclm": S(kind="doc", reader="parquet_v2", repo="mlfoundations/dclm-baseline-1.0-parquet",
              rev="817d6752765f6a41261085171dd546b104f60626", files=[DCLM_GLOB], cols=["text", "id"], make="text",
              min_chars=200, panel_id="id", licence="CC-BY-4.0 (collection; Common Crawl)", generator="none (human web)",
              filters=["dclm-baseline-1.0 as published", "len >= 200 chars", "one row group per file: a unit reads a prefix "
                       "of one file (27,938 files)"]),
    "fineweb_edu": S(kind="doc", reader="parquet_v2", repo="HuggingFaceFW/fineweb-edu",
                     rev="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", files=["sample/350BT/*.parquet"], cols=["text", "id"],
                     make="text", min_chars=200, panel_id="id", licence="ODC-By 1.0 (collection; Common Crawl ToU)",
                     generator="none (human web)", filters=["sample/350BT", "len >= 200 chars"]),
    "finepdfs_edu_en": S(kind="doc", reader="parquet_v2", repo="HuggingFaceFW/finepdfs-edu",
                         rev="9cfabe2127faca99b3d5c4dc6d1fcb397399ebde", files=["data/eng_Latn/train/*.parquet"],
                         cols=["text", "id"], make="text", min_chars=500, min_ascii=0.85, panel_id="id",
                         licence="ODC-By 1.0 (collection)", generator="none (text extracted from PDFs)",
                         filters=["eng_Latn train only (the card's test split is not read)", "len >= 500",
                                  ">= 85% ASCII letters in the first 5,000 chars", "cut at <= --max-doc-tokens"]),
    "finewiki_en": S(kind="doc", reader="parquet_v2", repo="HuggingFaceFW/finewiki", rev="8bd13e72e6a002407649b3e898535f42ceb1aeb9",
                     files=["data/enwiki/*.parquet"], cols=["text"], opt_cols=["title", "id"], make="wiki", min_chars=500,
                     licence="CC-BY-SA-4.0 / GFDL (Wikipedia; attribution, share-alike)", generator="none (Wikipedia editors)",
                     filters=["English Wikipedia", "len >= 500", "title prepended"]),
    # ---------------------------------------------------------------- B2 additions (19 Nov): Essential-Web STEM / code
    # with reasoning depth >= 3, MegaMath web. Field names read from the files: eai_taxonomy.reasoning_depth.primary.code
    # (string "1".."5"), eai_taxonomy.free_decimal_correspondence.primary.code (Dewey-style topic code).
    "ew_stem": S(kind="doc", reader="parquet_v2", repo="EssentialAI/eai-taxonomy-stem-w-dclm",
                 rev="64c66ca0d184847dcf239bcdfefeafdb2bf11494", files=["data/*.parquet"], cols=["text", "eai_taxonomy"],
                 make="text_fdc", min_chars=200, prefilter="depth3", licence="ODC-By 1.0 (collection; Common Crawl ToU)",
                 generator="none (human web; a classifier only labelled the taxonomy)",
                 filters=["EAI-Taxonomy STEM w/ DCLM (science, engineering, medicine, computer science; DCLM classifier)",
                          "eai_taxonomy.reasoning_depth.primary.code >= 3 (measured: keeps 37.7% of rows, 68.2% of tokens)",
                          "len >= 200 chars"]),
    "ew_code": S(kind="doc", reader="parquet_v2", repo="EssentialAI/eai-taxonomy-code-w-dclm",
                 rev="2e1eb216fbb3c748743d0e51df32965294459752", files=["data/*.parquet"], cols=["text", "eai_taxonomy"],
                 make="text_fdc", min_chars=200, prefilter="depth3", licence="ODC-By 1.0 (collection; Common Crawl ToU)",
                 generator="none (human web; a classifier only labelled the taxonomy)",
                 filters=["EAI-Taxonomy Code w/ DCLM (code-bearing web pages, plus some maths)",
                          "eai_taxonomy.reasoning_depth.primary.code >= 3 (measured: keeps 36.1% of rows, 60.4% of tokens)",
                          "len >= 200 chars"]),
    "megamath_web": S(kind="doc", reader="parquet_v2", repo="LLM360/MegaMath", rev="3cbc64616594d6bc8759abaa0b2a71858f880f0d",
                      files=["megamath-web/*/*.parquet"], cols=["text", "url"], make="text", min_chars=200, panel_id="url",
                      licence="ODC-By 1.0 (collection; Common Crawl ToU)", generator="none (human web, re-extracted)",
                      filters=["megamath-web only (web-pro is LLM-refined, the QA / text-code / translated parts are "
                               "model-written with generators the card does not name: not used)", "len >= 200 chars"]),
    # ---------------------------------------------------------------- code
    "stackv2_edu": S(kind="doc", reader="jsonl_gz_v2", repo="common-pile/stackv2_edu_filtered",
                     rev="c354dbe88469a1153e97c6a63ac50591849654de", files=["stack-edu-*.json.gz"], make="code",
                     min_chars=100, subs={"stackv2_edu:python": .6, "stackv2_edu:other": .4}, panel_id="id",
                     licence="per document (Blue Oak list); only permissive kept here", generator="none (people-written code)",
                     filters=["metadata.license permissive only", "len 100..20000", "60% Python files, 40% other"]),
    "apps": S(kind="qa", reader="jsonl_v2", repo="codeparrot/apps", rev="21e74ddf8de1a21436da12e3e653065c5213e9d1",
              files=["train.jsonl"], json_units=4, make="apps", licence="MIT", generator="none (people-written)",
              filters=["train split only", "<= 4 solutions per problem"]),
    "code_contests": S(kind="qa", reader="parquet_v2", repo="deepmind/code_contests", rev="802411c3010cb00d1b05bad57ca77365a3c699d6",
                       files=["data/train-*.parquet"], cols=["name", "description", "solutions"], make="cc",
                       max_solutions=4, unit_tokens=0.5e6,
                       licence="CC-BY-4.0 (parts MIT / Apache-2.0)", generator="none (people-written solutions)",
                       filters=["train split only (test and valid are benchmarks)", "<= 4 distinct solutions per problem, "
                                "Python 3 first, then C++ (each its own row)", "units of ~0.5M tokens (one file; measured "
                                "databuild0 a1: 16.1M from 32 files with <= 2 solutions)"]),
    "opencodereasoning": S(kind="qa", reader="parquet_v2", repo="nvidia/OpenCodeReasoning",
                           rev="20a1ca19c0d050fe9057fc08339d6b370ec1c67a", files=["split_0/*.parquet"],
                           cols=["input", "output", "solution", "license"], make="ocr", gen=dict(default="DeepSeek-R1"),
                           prefilter="licence_stated",
                           licence="CC-BY-4.0", generator="DeepSeek-R1 (card)", row_slices=True,
                           filters=["split_0 only (split_1 inputs are '-' references)", "rows whose `license` is '-' dropped "
                                    "(19 Nov count of split_0: 38,191 of 567,850 rows, 6.7%, all Codeforces, no licence "
                                    "stated); 0 rows from TACO or HackerRank in split_0", "<think> removed; explanation + code kept"]),
    # ---------------------------------------------------------------- maths
    "finemath4": S(kind="doc", reader="parquet_v2", repo="HuggingFaceTB/finemath", rev="e92b25a616738fe95dc186b64dfb19f9c8525594",
                   files=["finemath-4plus/*.parquet"], cols=["text", "url"], make="text", min_chars=200, panel_id="url",
                   licence="ODC-By 1.0 (collection)", generator="none (human web; Llama-3.1-70B only scored pages)",
                   filters=["finemath-4plus"]),
    "finemath3": S(kind="doc", reader="parquet_v2", repo="HuggingFaceTB/finemath", rev="e92b25a616738fe95dc186b64dfb19f9c8525594",
                   files=["finemath-3plus/*.parquet"], cols=["text", "url", "int_score"], make="text", min_chars=200,
                   panel_id="url", prefilter="int_score_eq3", licence="ODC-By 1.0 (collection)",
                   generator="none (human web)", filters=["finemath-3plus rows with int_score == 3 only (4+ is its own source)"]),
    "openmathreasoning": S(kind="qa", reader="parquet_v2", repo="nvidia/OpenMathReasoning", rev="d3d08664755704f422af97d43a7ff0ded4bd95df",
                           files=["data/cot-*.parquet"], cols=["problem", "generated_solution", "generation_model",
                                                               "expected_answer", "inference_mode"],
                           make="omr", panel_id="omr", gen=dict(fields=["generation_model"]), licence="CC-BY-4.0",
                           generator="DeepSeek-R1 / QwQ-32B (column generation_model)", filters=["cot split", "<think> removed"]),
    "nemo_math": S(kind="qa", files=["data/math-*.parquet"], make="nemo", **NEMO, filters=["math split", "<think> removed"]),
    "nemo_stem": S(kind="qa", files=["data/stem-*.parquet"], make="nemo", **NEMO, filters=["stem split", "<think> removed"]),
    "nemo_chat": S(kind="qa", files=["data/chat-*.parquet"], make="nemo_chat", **NEMO,
                   filters=["chat split", "<think> removed", "rows whose metadata.source is lmsys-chat-1m dropped (that "
                            "set's own licence)", "rows with an empty user turn dropped"]),
    # ---------------------------------------------------------------- textbook-style synthetic
    "cosmopedia": S(kind="doc", reader="parquet_v2", repo="HuggingFaceTB/cosmopedia", rev="0ae6ec63f91742bd2d1eaef4f02232c55d719385",
                    files=["data/stanford/*.parquet", "data/openstax/*.parquet", "data/khanacademy/*.parquet",
                           "data/wikihow/*.parquet"], cols=["text"], make="text", min_chars=200,
                    gen=dict(default="Mixtral-8x7B-Instruct-v0.1"), licence="Apache-2.0",
                    generator="Mixtral-8x7B-Instruct-v0.1 (card)", filters=["stanford, openstax, khanacademy, wikihow"]),
    **{f"finephrase_{k}": S(kind="doc", reader="parquet_v2", repo="HuggingFaceFW/finephrase",
                            rev="78cf4a5ed0099214979c094c963e699c19163838", files=[f"{k}/*.parquet"], cols=["rollout_results"],
                            make="finephrase", min_chars=300, licence="ODC-By 1.0", gen=dict(default="SmolLM2-1.7B-Instruct"),
                            generator="SmolLM2-1.7B-Instruct (card)", filters=["lab mk_finephrase rules"])
       for k in ("faq", "tutorial")},
    "synth_pleias": S(kind="qa", reader="parquet_v2", repo="PleIAs/SYNTH", rev="0d6813a2966662c39f22f0b9af28a0c1c9f7a437",
                      files=["*.parquet"], cols=["synth_id", "language", "model", "query", "synthetic_answer"],
                      make="synth", prefilter="lang_en", gen=dict(fields=["model"]), row_slices=True,
                      licence="CC-BY-4.0 tag (card's licence line blank; seeds CC-BY-SA)",
                      generator="qwen-3-8b fine-tunes (rows); deepseek-prover rows barred by the rule table",
                      filters=["language == en", "model column through the rule table", "query -> answer; the "
                               "synthetic_reasoning column is not used (private reasoning)"]),
    # ---------------------------------------------------------------- tools, dialogue, practice
    "nemo_agentic": S(kind="qa", reader="jsonl_v2", repo="nvidia/Nemotron-Agentic-v1", rev="650d590978ca35c8f1ecea2faf136e5fac421b62",
                      files=["data/tool_calling.jsonl"], json_units=1, make="agentic", mask_roles=("system", "user", "tool"), gen=dict(default="Qwen3-235B-A22B"),
                      licence="CC-BY-4.0", generator="Qwen3-235B-A22B Thinking/Instruct-2507 (card, tool_calling file)",
                      filters=["tool_calling.jsonl only (interactive_agent has gpt-oss rows: BAR)", "reasoning_content dropped",
                               "one 5.3 GB file: units read a prefix"]),
    "toucan_qwen3": S(kind="qa", reader="parquet_v2", repo="Agent-Ark/Toucan-1.5M", rev="0df3cf37f2abefb380370cfb02eabea2a35ae782",
                      files=["Qwen3/*.parquet"], cols=["uuid", "messages"], make="toucan", mask_roles=("system", "user", "tool"), panel_id="uuid",
                      gen=dict(default="Qwen3-32B"), licence="Apache-2.0", generator="Qwen3-32B (Qwen3 config)",
                      filters=["Qwen3 config only (OSS config BAR, Kimi-K2 CHECK)"]),
    "nemo_tool": S(kind="qa", files=["data/tool-*.parquet"], make="nemo_tool", mask_roles=("system", "user", "tool"), **NEMO, filters=["tool split", "<think> removed"]),
    "practice": S(kind="qa", reader="parquet_v2", repo="udgamlabs/rc-diet-v0", rev=None, files=["data/practice_v0_*.parquet"],
                  cols=["text"], make="practice2", mask_roles=("system", "user", "tool"), licence="ours", generator="our practice programs (practice_v0, 14 Nov)",
                  filters=["practice_v0 rows (FORMAT v0); leading <|bos|> removed; plain render maps the markers to "
                           "'User:'/'Assistant:'/'Tool call:'/'Tool result:' lines"]),
    # ---------------------------------------------------------------- ClimbMix: PRIVATE CHECK ONLY, NEVER RELEASE
    "climbmix": S(kind="doc", reader="parquet_v2", repo="karpathy/climbmix-400b-shuffle", rev="915333b4f8b8684f39aeaafea600fea6f43fb703",
                  files=["shard_*.parquet"], exclude_files=["shard_06542.parquet"], cols=["text"], make="text", min_chars=1,
                  ordered=True, unit_tokens=55e6, licence="CC-BY-NC-4.0 (Nemotron-ClimbMix; the repackage's `mit` tag does "
                  "not change it): PRIVATE CHECK ONLY, NEVER RELEASE", generator="none (as published; NVIDIA-selected web)",
                  filters=["shards 00000.. in order (shard_06542 is nanochat's validation shard: never read)",
                           "the same panel, eval and dedup filters as the mixes"]),
}
for _n, _s in SOURCES.items():
    _s.setdefault("bucket", _n)

# The plan's logical mix keys -> concrete sources (weights inside the key). Per arm, because mix A's "textbook" is
# Cosmopedia only (DATA_PLAN_V2 mix A table) while mix B's is textbook-style synthetic from two generators.
LOGICAL_COMMON = {
    "dclm": {"dclm": 1}, "fineweb_edu": {"fineweb_edu": 1}, "finepdfs_edu_en": {"finepdfs_edu_en": 1},
    "finewiki_en": {"finewiki_en": 1}, "stackv2_edu": {"stackv2_edu": 1}, "finemath4": {"finemath4": 1},
    "finemath3": {"finemath3": 1}, "synth_pleias": {"synth_pleias": 1},
    "code_tests_human": {"apps": .3, "code_contests": .7},
    "code_worked": {"opencodereasoning": 1},
    "math_worked": {"openmathreasoning": .7, "nemo_math": .3},
    "science_worked": {"nemo_stem": 1},
    "tools": {"nemo_agentic": .4, "toucan_qwen3": .4, "nemo_tool": .2},
    # chat_qa: Nemotron-PT's chat split is unusable: every row sampled is from lmsys-chat-1m with the user turn blanked
    # (1,000 of 1,000 rows of chat-00003 row group 5; the 0.1% smoke read 746,622 rows and kept none). Its 0.2% goes to
    # PleIAs SYNTH, the other Qwen-written question-answer prose (helper's call, 18 Nov; listed in CONFIG.md).
    "chat_qa": {"synth_pleias": 1},
    "practice": {"practice": 1},
}
LOGICAL = {
    "A_match": dict(LOGICAL_COMMON, textbook_synth={"cosmopedia": 1}),
    "B_moderate": dict(LOGICAL_COMMON, textbook_synth={"cosmopedia": .5, "finephrase_faq": .25, "finephrase_tutorial": .25}),
    "B_aggressive": dict(LOGICAL_COMMON, textbook_synth={"cosmopedia": .5, "finephrase_faq": .25, "finephrase_tutorial": .25}),
    "B2": dict(LOGICAL_COMMON, textbook_synth={"cosmopedia": .5, "finephrase_faq": .25, "finephrase_tutorial": .25},
               ew_stem={"ew_stem": 1}, ew_code={"ew_code": 1}, megamath_web={"megamath_web": 1}),
    "C_code": dict(LOGICAL_COMMON),
    "climbmix": {"climbmix": {"climbmix": 1}},
}
# The fourth arm, on paper (founder's idea, 18 Nov): ~85% code, ~15% plain text and maths, one stage.
C_CODE = [(1.0, {"stackv2_edu": 74, "code_worked": 8, "code_tests_human": 3,
                 "fineweb_edu": 6, "dclm": 4, "finemath4": 3, "math_worked": 2})]
# B2 (19 Nov, audit): B_moderate with Essential-Web STEM/code (reasoning depth >= 3) and MegaMath web added INSIDE
# the same groups, so the group shares per stage are B_moderate's: web (dclm + fineweb_edu -> + ew_stem), code
# (stackv2_edu -> + ew_code), maths web (finemath3/4 -> + megamath_web). Loss masks on (tools, practice).
B2 = [
    (0.50, {"dclm": 24, "fineweb_edu": 16, "ew_stem": 10, "finepdfs_edu_en": 18, "finewiki_en": 2, "stackv2_edu": 12,
            "ew_code": 2, "finemath3": 3, "finemath4": 2, "megamath_web": 2, "textbook_synth": 5, "synth_pleias": 4}),
    (0.32, {"dclm": 17, "fineweb_edu": 12, "ew_stem": 8, "finepdfs_edu_en": 18, "finewiki_en": 2, "stackv2_edu": 16,
            "ew_code": 2, "code_tests_human": 1, "finemath4": 4, "finemath3": 2, "megamath_web": 2, "textbook_synth": 6,
            "synth_pleias": 4, "math_worked": 3, "science_worked": 3}),
    (0.18, {"dclm": 14, "fineweb_edu": 9, "ew_stem": 7, "finepdfs_edu_en": 16, "finewiki_en": 2, "stackv2_edu": 15,
            "ew_code": 2, "code_tests_human": 2, "code_worked": 3, "finemath4": 4, "megamath_web": 2, "math_worked": 4,
            "science_worked": 6, "textbook_synth": 4, "tools": 4, "chat_qa": 1, "synth_pleias": 1, "practice": 4}),
]
ARMS = {
    "A_match": plan_mixes.MIXES["A_match"],
    "B_moderate": plan_mixes.MIXES["B_moderate"],
    "B_aggressive": plan_mixes.MIXES["B_aggressive"],
    "B2": B2,
    "C_code": C_CODE,
    "climbmix": [(1.0, {"climbmix": 100})],
}
GROUP = dict(plan_mixes.GROUP, climbmix="climbmix", ew_stem="web", ew_code="code", megamath_web="maths")
# Loss masks (SHARD_FORMAT.md): on for every arm except B_moderate, which stays as built (B_moderate-4B-r2, 19 Nov,
# before masking existed) so it can be rebuilt byte for byte; B2 is the masked successor.
ARM_LOSS_MASK = {"B_moderate": False}
PRIVATE_ARMS = {"climbmix"}


def arm_plan(arm, total):
    """[(stage index, fraction, {concrete source: tokens})] and {concrete: logical key}."""
    out, logical_of = [], {}
    # supply caps of the plan (mixes.SUPPLY_CAPS_B): not binding for B_moderate / B2 up to ~7.8B tokens per arm
    for si, (frac, shares) in enumerate(plan_mixes.apply_caps(ARMS[arm], total / 1e9)):
        assert abs(sum(shares.values()) - 100) < 1e-9, (arm, si, sum(shares.values()))
        q = collections.Counter()
        for key, pct in shares.items():
            m = LOGICAL[arm][key]
            assert abs(sum(m.values()) - 1) < 1e-9, key
            for src, w in m.items():
                q[src] += total * frac * pct / 100 * w
                logical_of[src] = key
        out.append((si, frac, dict(q)))
    assert abs(sum(f for _, f, _ in out) - 1) < 1e-9
    return out, logical_of


# ============================================================================================ panel exclusion
_X = {}


def load_exclusion(panel_dir=PANEL_DIR):
    """{repo: ids}, {sha256 of panel texts}, {(repo, file): row groups} from the panel's EXCLUDE_IDS.tsv and MANIFEST."""
    ids, shas = collections.defaultdict(set), set()
    with open(os.path.join(panel_dir, "EXCLUDE_IDS.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) == 3:
                ids[p[0]].add(p[1]); shas.add(p[2])
    m = json.load(open(os.path.join(panel_dir, "MANIFEST.json")))
    skip = {}
    for s in m["sources"]:
        skip[(s["repo"], s["file"])] = set(s["row_groups"])
    return dict(ids={k: v for k, v in ids.items()}, shas=shas, skip=skip,
                sha256_tsv=hashlib.sha256(open(os.path.join(panel_dir, "EXCLUDE_IDS.tsv"), "rb").read()).hexdigest(),
                sha256_manifest=hashlib.sha256(open(os.path.join(panel_dir, "MANIFEST.json"), "rb").read()).hexdigest())


def _panel_strip_think(t):            # build_panel.py's rule (first </think>), used only to rebuild the panel's OMR ids
    if "</think>" in t:
        t = t.split("</think>", 1)[1]
    return t.strip()


def panel_doc_id(rec, spec):
    how = spec.get("panel_id")
    if not how:
        return None
    if how == "omr":
        sol = _panel_strip_think(rec.get("generated_solution") or "")
        return hashlib.sha1(((rec.get("problem") or "") + "|" + sol[:200]).encode()).hexdigest() if sol else None
    v = rec.get(how)
    return None if v is None else str(v)


def excluded(rec, spec, st):
    """True (and counted) when a record is a panel document: by id, or by the sha256 of its raw text."""
    x = _X.get("excl")
    if not x:
        return False
    ids = x["ids"].get(spec["repo"])
    if ids:
        d = panel_doc_id(rec, spec)
        if d is not None and d in ids:
            st["drops"]["panel_id"] += 1
            return True
    t = rec.get("text")
    if isinstance(t, str) and x["shas"] and hashlib.sha256(t.encode("utf-8", "surrogatepass")).hexdigest() in x["shas"]:
        st["drops"]["panel_sha256"] += 1
        return True
    return False


# ============================================================================================ readers
def int_score_eq3(batch, _):
    import pyarrow.compute as pc
    return batch.filter(pc.equal(batch.column("int_score"), 3))


def lang_en(batch, _):
    import pyarrow.compute as pc
    return batch.filter(pc.equal(batch.column("language"), "en"))


def depth3(batch, _):
    import pyarrow.compute as pc
    code = batch.column("eai_taxonomy").field("reasoning_depth").field("primary").field("code")
    return batch.filter(pc.fill_null(pc.greater_equal(pc.cast(code, pa.int32()), 3), False))


def licence_stated(batch, _):
    import pyarrow.compute as pc
    lic = batch.column("license")
    return batch.filter(pc.fill_null(pc.and_(pc.not_equal(lic, "-"), pc.not_equal(lic, "")), False))


bd.PREFILTERS.update(int_score_eq3=int_score_eq3, lang_en=lang_en, depth3=depth3, licence_stated=licence_stated)


def repo_path(spec, rel):
    return f"datasets/{spec['repo']}@{spec['rev']}/{rel}" if spec.get("rev") else f"datasets/{spec['repo']}/{rel}"


def iter_parquet_v2(u, spec, st):
    """A unit of a parquet file: row groups [k*n/K, (k+1)*n/K) when the file has >= K row groups, or rows
    [k*N/K, (k+1)*N/K) of a one-row-group file (u['rows']: the rows before the slice are decoded and skipped, so their
    bytes are still downloaded; the scheduler uses whole-file prefix units when there are enough files). Panel row
    groups are skipped; panel documents are dropped by id / sha256."""
    f = bd.lab.CountingFile(bd.hffs().open(repo_path(spec, u["file"]), block_size=bd.READ_BLOCK))
    try:
        pf = pq.ParquetFile(f, buffer_size=8 << 20, pre_buffer=False)
        have = set(pf.schema_arrow.names)
        missing = [c for c in spec["cols"] if c not in have]
        if missing:
            raise KeyError(f"columns missing in {u['file']}: {missing}")
        cols = [c for c in spec["cols"] if c in have] + [c for c in spec.get("opt_cols", []) if c in have and c not in spec["cols"]]
        n_rg = pf.metadata.num_row_groups
        skip = (_X.get("excl") or {}).get("skip", {}).get((spec["repo"], u["file"]), set())
        st["drops"]["panel_row_groups_skipped"] += len(skip)
        pre = bd.PREFILTERS.get(spec.get("prefilter"))
        if u.get("rows"):
            rgs, n_rows = [g for g in range(n_rg) if g not in skip], pf.metadata.num_rows
            lo, hi = n_rows * u["k"] // u["K"], n_rows * (u["k"] + 1) // u["K"]
        else:
            rgs = [g for g in range(n_rg * u["k"] // u["K"], n_rg * (u["k"] + 1) // u["K"]) if g not in skip]
            lo, hi = 0, None
        pos = 0
        skip = u.get("skip", 0)      # continuation: raw rows of this unit already read by an earlier stage
        for gi in rgs:
            for b in pf.iter_batches(batch_size=bd.READ_BATCH, row_groups=[gi], columns=cols, use_threads=False):
                if u.get("rows"):
                    a, z = pos, pos + b.num_rows
                    pos = z
                    if z <= lo:
                        continue
                    if a >= hi:
                        return
                    b = b.slice(max(0, lo - a), min(z, hi) - max(a, lo))
                if skip:
                    if b.num_rows <= skip:
                        skip -= b.num_rows
                        continue
                    b, skip = b.slice(skip), 0
                if pre is not None:
                    n = b.num_rows
                    b = pre(b, None)
                    st["prefiltered"] += n - b.num_rows
                for r in b.to_pylist():
                    if not excluded(r, spec, st):
                        yield r
    finally:
        st["bytes_read"] += f.nbytes
        f.f.close()


def _wrap(reader):
    def it(u, spec, st):
        skip = u.get("skip", 0)      # continuation: records of this unit already read by an earlier stage
        for r in reader(u, dict(spec, rev=spec.get("rev")), st):
            if skip:
                skip -= 1
                continue
            if not excluded(r, spec, st):
                yield r
    return it


def raw_consumed(r):
    """Raw records a finished unit moved past: yielded records + panel drops (+ prefiltered rows: these are counted per
    1,024-row batch, so the figure can run ahead of what was read, never behind; a continuation may skip a few unread
    rows but never re-reads one)."""
    d = r.get("drops") or {}
    return r.get("records", 0) + d.get("panel_id", 0) + d.get("panel_sha256", 0) + r.get("prefiltered", 0)


bd.READERS.update(parquet_v2=iter_parquet_v2, jsonl_gz_v2=_wrap(bd.iter_jsonl_gz), jsonl_v2=_wrap(bd.iter_jsonl))


def list_files_cached(spec):
    """[(path in repo, size)] for the spec's globs at its revision, cached per (repo, rev, globs)."""
    key = hashlib.sha1(json.dumps([spec["repo"], spec.get("rev"), spec["files"]]).encode()).hexdigest()[:12]
    p = os.path.join(CACHE, f"files_{spec['repo'].replace('/', '_')}_{key}.json")
    if os.path.exists(p):
        return [tuple(x) for x in json.load(open(p))]
    fs = bd.hffs()
    out = {}
    for pat in spec["files"]:
        out.update(fs.glob(repo_path(spec, pat), detail=True))
    pre = repo_path(spec, "")
    files = sorted((k.split(pre, 1)[1] if pre in k else k.split("/", 3)[-1], (v or {}).get("size") or 0) for k, v in out.items())
    files = [x for x in files if os.path.basename(x[0]) not in set(spec.get("exclude_files", []))]
    os.makedirs(CACHE, exist_ok=True)
    json.dump(files, open(p, "w"))
    return files


def list_units(name, spec, seed):
    r = spec["reader"]
    if r == "parquet_v2":
        files = list_files_cached(spec)
        ub = spec.get("unit_mb", 0) * (1 << 20) or bd.UNIT_BYTES
        want_k = {p: max(1, round(size / ub)) for p, size in files}
        rg = bd.parquet_row_groups(dict(spec, rev=spec.get("rev") or "main"), [p for p, k in want_k.items() if k > 1]) \
            if any(k > 1 for k in want_k.values()) else {}
        units = []
        for path, _ in files:
            n = rg.get(path, 1)
            if want_k[path] > 1 and n == 1 and spec.get("row_slices"):
                units += [dict(file=path, k=k, K=want_k[path], rows=True) for k in range(want_k[path])]
            else:
                K = max(1, min(want_k[path], n))
                units += [dict(file=path, k=k, K=K) for k in range(K)]
    elif r == "jsonl_gz_v2":
        langs = bd.stack_file_langs(spec)
        units = [dict(file=p, k=0, K=1, sub="stackv2_edu:python" if langs.get(p) == "Python" else "stackv2_edu:other",
                      lang=langs.get(p)) for p, _ in bd.list_files(spec)]
    elif r == "jsonl_v2":
        K = spec.get("json_units", 1)
        units = [dict(file=p, k=k, K=K) for p, _ in bd.list_files(spec) for k in range(K)]
    else:
        raise ValueError(r)
    if not spec.get("ordered"):
        random.Random(f"{seed}-{name}").shuffle(units)
    return units


# ============================================================================================ makers and rendering
RENDER = {"mode": "plain"}
PLAIN_ROLE = {"system": "System", "user": "User", "human": "User", "prompter": "User", "assistant": "Assistant",
              "gpt": "Assistant", "tool": "Tool result", "function": "Tool result", "ipython": "Tool result"}
V0_ROLE = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>", "tool": "<|result|>"}


def render_turns_spans(turns, mask_roles=(), strip=True):
    """turns: [(role, text, calls)] with role in system/user/assistant/tool and calls a list of JSON-able objects.
    plain: 'User: ...' blocks separated by blank lines (the panel's rendering); format_v0: FORMAT.md v0.
    Returns (text, spans): spans = [start, end) character offsets of every turn whose role is in mask_roles, label or
    marker included (the separators between turns are not masked)."""
    out, spans, pos = [], [], 0
    sep = "\n\n" if RENDER["mode"] == "plain" else "\n"
    for role, text, calls in turns:
        text = (text or "").strip() if strip else (text or "")
        if RENDER["mode"] == "plain":
            body = f"{PLAIN_ROLE.get(role, role.title())}: {text}".rstrip()
            for c in calls or []:
                body += ("\n" if text else "") + "Tool call: " + json.dumps(c, ensure_ascii=False)
        else:
            body = V0_ROLE.get(role, "<|user|>") + text
            for c in calls or []:
                body += "<|call|>" + json.dumps(c, ensure_ascii=False)
            body += "<|end|>"
        if out:
            pos += len(sep)
        if role in mask_roles:
            spans.append([pos, pos + len(body)])
        out.append(body)
        pos += len(body)
    return sep.join(out), spans


def render_turns(turns):
    return render_turns_spans(turns)[0]


# Loss masking (DATA_PLAN_V2 item D5; SHARD_FORMAT.md "loss_mask"): the makers register the masked spans of each row
# they render here; run_unit_masked() attaches them to the unit's part file, write_shards() carries them to the shards.
_SPANS = {}
LOSS_MASK = {"on": True}
ASSISTANT_ONLY = ("system", "user", "tool")


def _register(src, text, spans):
    if spans and LOSS_MASK["on"] and src.get("mask_roles"):
        _SPANS[text] = spans


def render_qa_v2(q, a, system=None):
    t = ([("system", system, None)] if system and system.strip() else []) + [("user", q, None), ("assistant", a, None)]
    return render_turns(t)


def _turns_item(src, turns, qkey):
    if not turns or not any(r == "assistant" and (t or c) for r, t, c in turns):
        return [(bd.DROP, "no_assistant_turn")]
    if any(r == "user" and not (t or "").strip() for r, t, c in turns):
        return [(bd.DROP, "empty_user_turn")]
    text, spans = render_turns_spans(turns, src.get("mask_roles") or ())
    if bd.bad_literal(text) and RENDER["mode"] == "plain" or any(bd.bad_literal(t or "") for _, t, _ in turns):
        return [(bd.DROP, "reserved_or_special_literal")]
    _register(src, text, spans)
    return [(src["_sub"], text, bd.qhash(qkey), False)]


def _calls(raw):
    if not raw:
        return []
    if isinstance(raw, str):
        raw = raw.strip()
        if raw in ("", "[]"):
            return []
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = ast.literal_eval(raw)
    out = []
    for c in raw if isinstance(raw, list) else [raw]:
        fn = (c or {}).get("function", c) or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        out.append({"tool": fn.get("name"), "args": args})
    return out


def _msg_turns(msgs, strip=True):
    turns = []
    for m in msgs:
        role = PLAIN_ROLE.get((m.get("role") or m.get("from") or "").lower(), None)
        role = {"System": "system", "User": "user", "Assistant": "assistant", "Tool result": "tool"}.get(role, "user")
        content = m.get("content") if m.get("content") is not None else m.get("value")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        if role == "assistant" and strip:
            content = bd.strip_private(content)
        calls = _calls(m.get("tool_calls")) + _calls(m.get("function_call"))
        if role == "system" and not content.strip():
            continue
        turns.append((role, content, calls))
    return turns


def mk_cc(rec, src):
    sols = rec.get("solutions") or {}
    langs, codes = sols.get("language") or [], sols.get("solution") or []
    cap = src.get("max_solutions", 4)
    py3 = [("python", c) for c in dict.fromkeys(c for l, c in zip(langs, codes) if l == 3 and c and c.strip())]
    cpp = [("cpp", c) for c in dict.fromkeys(c for l, c in zip(langs, codes) if l == 2 and c and c.strip())]
    pick = (py3 + cpp)[:cap]
    if not pick:
        return [(bd.DROP, "no_python3_or_cpp_solution")]
    out = []
    for lang, c in pick:
        out += bd._qa(src, rec.get("description"), f"```{lang}\n{c.strip()}\n```")
    return out


def mk_ocr(rec, src):
    return bd._qa(src, rec.get("input"), bd.strip_private(rec.get("output")), rec.get("solution"))


def mk_synth(rec, src):
    return bd._qa(src, rec.get("query"), rec.get("synthetic_answer"))


def mk_nemo(rec, src):
    msgs = rec.get("messages") or []
    turns = _msg_turns(msgs)
    if any((t or "").strip() == "-" for r, t, _ in turns if r == "user"):
        return [(bd.DROP, "user_turn_is_a_reference")]
    return _turns_item(src, turns, next((t for r, t, _ in turns if r == "user"), ""))


def mk_nemo_chat(rec, src):
    md = rec.get("metadata") or ""
    if "lmsys" in md.lower():
        return [(bd.DROP, "prompt_source_lmsys_chat_1m")]
    return mk_nemo(rec, src)


def mk_agentic(rec, src):
    turns = _msg_turns(rec.get("messages") or [])
    tools = rec.get("tools")
    if tools:
        turns = [("system", "TOOLS: " + json.dumps(tools, ensure_ascii=False), None)] + [t for t in turns if t[0] != "system"]
    return _turns_item(src, turns, next((t for r, t, _ in turns if r == "user"), ""))


def mk_toucan(rec, src):
    try:
        msgs = json.loads(rec.get("messages") or "[]")
    except ValueError:
        return [(bd.DROP, "messages_unparsable")]
    turns = _msg_turns(msgs)
    return _turns_item(src, turns, next((t for r, t, _ in turns if r == "user"), ""))


V0_TO_PLAIN = [("<|bos|>", ""), ("<|system|>", "\n\nSystem: "), ("<|user|>", "\n\nUser: "), ("<|assistant|>", "\n\nAssistant: "),
               ("<|call|>", "\nTool call: "), ("<|result|>", "\n\nTool result: "), ("<|quote|>", "\nQuote: "),
               ("<|cannot|>", ""), ("<|ask|>", ""), ("<|end|>", "")]


_V0_TURN = re.compile(r"(<\|(?:system|user|assistant|result)\|>)")
_V0_ROLE_OF = {"<|system|>": "system", "<|user|>": "user", "<|assistant|>": "assistant", "<|result|>": "tool"}
_V0_INNER_PLAIN = [("<|call|>", "Tool call: "), ("<|quote|>", "Quote: "), ("<|cannot|>", ""), ("<|ask|>", ""), ("<|end|>", "")]


def _practice_legacy(rec, src):
    """The conversion B_moderate-4B-r2 was built with (no loss mask): marker replacement, kept so B_moderate rebuilds
    byte for byte with --loss-mask off."""
    t = rec.get("text") or ""
    if t.startswith("<|bos|>"):
        t = t[len("<|bos|>"):]
    if RENDER["mode"] == "plain":
        for a, b in V0_TO_PLAIN:
            t = t.replace(a, b)
        t = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", t)).strip()
        if re.search(r"<\|[a-z0-9_]+\|>", t):
            return [(bd.DROP, "unmapped_format_marker")]
    return [(src["_sub"], t, 0, False)]


def mk_practice2(rec, src):
    """A practice_v0 row (FORMAT v0) parsed into turns, re-rendered by render_turns_spans in the build's render mode
    (so plain and format_v0 rows mask the same turns). Inside an assistant turn, <|call|> (and <|quote|>) stay part of
    the turn: plain writes 'Tool call: {...}' / 'Quote: ', format_v0 keeps the markers and the text byte for byte
    (checked: re-rendered rows equal the originals)."""
    if not LOSS_MASK["on"]:
        return _practice_legacy(rec, src)
    t = rec.get("text") or ""
    if t.startswith("<|bos|>"):
        t = t[len("<|bos|>"):]
    parts = _V0_TURN.split(t)
    if parts and parts[0].strip():
        return [(bd.DROP, "text_before_first_turn")]
    turns = []
    for marker, content in zip(parts[1::2], parts[2::2]):
        content = content.rstrip("\n")
        if content.endswith("<|end|>"):        # exactly one: the turn's own; a <|quote|>/<|ask|> span keeps its <|end|>
            content = content[: -len("<|end|>")]
        if RENDER["mode"] == "plain":
            for a, b in _V0_INNER_PLAIN:
                content = content.replace(a, b)
            content = content.strip()
        turns.append((_V0_ROLE_OF[marker], content, None))
    if not any(r == "assistant" for r, _, _ in turns):
        return [(bd.DROP, "no_assistant_turn")]
    text, spans = render_turns_spans(turns, src.get("mask_roles") or (), strip=RENDER["mode"] == "plain")
    if RENDER["mode"] == "plain" and re.search(r"<\|[a-z0-9_]+\|>", text):
        return [(bd.DROP, "unmapped_format_marker")]
    _register(src, text, spans)
    return [(src["_sub"], text, 0, False)]


_TOPIC = {}
PACK = {"k": 0}


def mk_text_fdc(rec, src):
    """A plain document whose topic (first 3 digits of its Essential-Web FDC code, e.g. '004' computer science) is
    registered for --pack-groups; keyed by the first 200 characters, so a long document's first piece carries it and
    later pieces fall back to the source name."""
    out = bd.mk_text(rec, src)
    if PACK["k"]:
        try:
            code = (rec["eai_taxonomy"]["free_decimal_correspondence"]["primary"]["code"] or "")[:3]
        except (KeyError, TypeError):
            code = ""
        t = (rec.get("text") or "").strip()
        _TOPIC[t[:200]] = f"fdc:{code or '?'}"
    return out


bd.MAKERS.update(text_fdc=mk_text_fdc, cc=mk_cc, ocr=mk_ocr, synth=mk_synth, nemo=mk_nemo, nemo_chat=mk_nemo_chat, nemo_tool=mk_nemo,
                 agentic=mk_agentic, toucan=mk_toucan, practice2=mk_practice2)


# ============================================================================================ worker setup
def resolve_tokenizer(name):
    if name in (None, "", "gpt2"):
        p = os.path.join(CACHE, f"gpt2-{GPT2['rev'][:8]}", "tokenizer.json")
        if not os.path.exists(p):
            from huggingface_hub import hf_hub_download
            src = hf_hub_download(GPT2["repo"], "tokenizer.json", revision=GPT2["rev"])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            shutil.copy(src, p)
        return p, "gpt2"
    return name, os.path.basename(os.path.dirname(os.path.abspath(name))) or "custom"


def contaminated_once(text):
    """build_diet.contaminated with the 13-gram hashes computed once for all indexes (it hashed once per index; three
    indexes now). Same rule, same result: per index, drop on >= 2 shared grams (<= 1,500 words) or >= 3 (longer)."""
    g, L = decontam.ngram_hashes(text)
    if g.size == 0:
        return False, 0, []
    total = 0
    need = decontam.SHORT_DOC_MIN_HITS if L <= decontam.LONG_DOC_WORDS else decontam.LONG_DOC_MIN_HITS
    for ix in bd._W["ix"]:
        if ix.keys.size == 0:
            continue
        pos = np.searchsorted(ix.keys, g)
        pos[pos >= ix.keys.size] = 0
        m = ix.keys[pos] == g
        if not m.any():
            continue
        mg = np.unique(g[m])
        h = int(mg.size)
        if h >= need:
            return True, h, sorted({ix.names[s] for s in ix.src[np.searchsorted(ix.keys, mg)]})
        total += h
    return False, total, []


def init_worker(tok_path, count, index_paths, short_min_hits, render, excl_dir, loss_mask=True, pack_groups=0,
                legacy=False):
    bd._init(tok_path, count, index_paths, short_min_hits)
    configure(render, excl_dir, loss_mask, pack_groups, legacy)


_ORIG_CHUNK = bd.chunk


def chunk_unique(text, n, max_tokens):
    """build_diet.chunk without repeated pieces. A long document made of one repeated block (databuild0 preflight,
    18 Nov: two FineMath-3+ pages of ',000,000,...' gave 64 and 65 identical ~3,900-token pieces) produced identical
    pieces; the unit's own dedup checks only the whole-document hash, so every copy counted toward the quota and the
    global dedup at assembly then removed all but one (494k of finemath3's 1.39M collected tokens). Keeping the first
    copy of each piece makes the quota count only rows that survive."""
    out, seen = [], set()
    for piece, m in _ORIG_CHUNK(text, n, max_tokens):
        k = bd.lab.text_hash(piece, 1)
        if k not in seen:
            seen.add(k)
            out.append((piece, m))
    return out


_ORIG_RUN_UNIT_SAFE = bd.run_unit_safe


def run_unit_masked(task):
    """build_diet.run_unit_safe, then the unit's part file gains `mask` (the row's loss-mask spans) and `mtok` (tokens
    of the masked spans, counted span by span with the build's tokenizer) for sources that mask."""
    _SPANS.clear(); _TOPIC.clear()
    r = _ORIG_RUN_UNIT_SAFE(task)
    spec = SOURCES.get(task["source"], {})
    masking = bool(spec.get("mask_roles") and LOSS_MASK["on"])
    if "error" in r or not (masking or PACK["k"]) or not os.path.exists(task["out"]):
        _SPANS.clear(); _TOPIC.clear()
        return r
    t = pq.read_table(task["out"])
    texts = t.column("text").to_pylist()
    if masking:
        masks = [_SPANS.get(x, []) for x in texts]
        mtok = [sum(bd.ntokens(x[a:b]) for a, b in m) if m else 0 for x, m in zip(texts, masks)]
        t = t.append_column("mask", pa.array(masks, pa.list_(pa.list_(pa.int32())))).append_column("mtok", pa.array(mtok, pa.int32()))
        r["masked_tokens"] = int(sum(mtok))
        r["rows_with_mask"] = int(sum(1 for m in masks if m))
    if PACK["k"]:
        t = t.append_column("topic", pa.array([_TOPIC.get(x[:200], task["source"]) for x in texts], pa.string()))
    pq.write_table(t, task["out"], compression="zstd")
    _SPANS.clear(); _TOPIC.clear()
    return r


LEGACY_ARMS = {"B_moderate"}   # built before the 19 Nov OpenCodeReasoning licence filter: rebuilt exactly as built


def configure(render, excl_dir, loss_mask=True, pack_groups=0, legacy=False):
    RENDER["mode"] = render
    bd.render_qa = render_qa_v2
    bd.contaminated = contaminated_once
    bd.chunk = chunk_unique
    bd.run_unit_safe = run_unit_masked
    LOSS_MASK["on"] = loss_mask
    PACK["k"] = pack_groups
    SOURCES["opencodereasoning"]["prefilter"] = None if legacy else "licence_stated"
    bd.SOURCES = SOURCES
    if render == "plain":     # GPT-2's one special token must never occur as text in a row
        bd._RESERVED_RX = re.compile(bd._RESERVED_RX.pattern + r"|<\|endoftext\|>")
    _X["excl"] = load_exclusion(excl_dir) if excl_dir else None


def make_pool(args):
    def pool(_args):
        if "ex" not in bd._POOL:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            bd._POOL["ex"] = ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=init_worker,
                                                 initargs=(args.tokenizer, args.count, args.index, args.short_min_hits,
                                                           args.render, args.panel_dir, args.loss_mask == "on",
                                                           args.pack_groups, args.arm in LEGACY_ARMS))
        return bd._POOL["ex"]
    return pool


# ============================================================================================ panel 13-gram index
BACKGROUND = {   # panel file -> (build_v2 source, docs): site-template grams are learnt from that source's other documents
    "web_fineweb_edu": ("fineweb_edu", 10000), "web_dclm": ("dclm", 10000), "pdf_finepdfs_edu": ("finepdfs_edu_en", 10000),
    "math_finemath4": ("finemath4", 10000), "code_stackv2_edu": ("stackv2_edu", 10000),
}


def background_templates(n_docs_by_src):
    """{source: set of 13-gram hashes found in >= 2 of n non-panel documents of that source} (site chrome: headers,
    ads, licence blocks). Fixed files: the middle file of the source's sorted listing, read from its start."""
    out, info = {}, {}
    for src, n in n_docs_by_src.items():
        spec = SOURCES[src]
        files = list_files_cached(spec) if spec["reader"] == "parquet_v2" else bd.list_files(spec)
        path = files[len(files) // 2][0]
        st = dict(drops=collections.Counter(), prefiltered=0, bytes_read=0)
        u = dict(file=path, k=0, K=1)
        reader = iter_parquet_v2 if spec["reader"] == "parquet_v2" else bd.iter_jsonl_gz
        cnt = collections.Counter()
        docs = 0
        for r in reader(u, spec, st):
            t = r.get("text") or ""
            if len(t) < 200:
                continue
            g, _ = decontam.ngram_hashes(t)
            cnt.update(np.unique(g).tolist())
            docs += 1
            if docs >= n:
                break
        out[src] = {k for k, c in cnt.items() if c >= 2}
        info[src] = dict(file=path, docs=docs, template_grams=len(out[src]), mb_read=round(st["bytes_read"] / 1e6, 1))
    return out, info


def build_panel_index(out, panel_dir=PANEL_DIR, background=True):
    """The panel's texts as a 13-gram index (decontam.py's hashing and template rule); names = panel file names.
    With background=True, grams that occur in >= 2 of 3,000 other documents of the panel file's own source are removed
    (measured 18 Nov: without it, site chrome made the index drop 13.2% of a FineMath-4+ row group). Grams made only
    of numbers (page-number runs) are dropped too."""
    _X["excl"] = load_exclusion(panel_dir)            # background documents must not be panel documents
    tmpl, tinfo = background_templates({s: n for s, n in BACKGROUND.values()}) if background else ({}, {})
    m = json.load(open(os.path.join(panel_dir, "MANIFEST.json")))
    names = [s["panel"] for s in m["sources"]]
    keys, srcs, items, stats, item = [], [], [], {}, 0
    for i, n in enumerate(names):
        t = pq.read_table(os.path.join(panel_dir, f"{n}.parquet"), columns=["text"]).column("text").to_pylist()
        st = collections.Counter(docs=len(t))
        for text in t:
            item += 1
            g, _ = decontam.ngram_hashes(text)
            if g.size == 0:
                st["too_short"] += 1
                continue
            num = np.fromiter((w.isdigit() for w in decontam.words(text)), bool)      # page-number runs: not content
            allnum = np.convolve(num.astype(np.int32), np.ones(decontam.N, np.int32), "valid") == decontam.N
            st["numeric_grams"] += int(allnum.sum())
            g = np.unique(g[~allnum])
            bg = tmpl.get(BACKGROUND.get(n, (None,))[0])
            if bg:
                keep = np.fromiter((x not in bg for x in g.tolist()), bool, count=g.size)
                st["background_template_grams"] += int((~keep).sum())
                g = g[keep]
            st["grams"] += int(g.size)
            keys.append(g); srcs.append(np.full(g.size, i, np.uint8)); items.append(np.full(g.size, item, np.int64))
        stats[n] = dict(st)
    k, sr, it = np.concatenate(keys), np.concatenate(srcs), np.concatenate(items)
    o = np.lexsort((it, k)); k, sr, it = k[o], sr[o], it[o]
    new = np.ones(k.size, bool); new[1:] = (k[1:] != k[:-1]) | (it[1:] != it[:-1])
    kk, ss = k[new], sr[new]
    uk, first, cnt = np.unique(kk, return_index=True, return_counts=True)
    common = cnt >= decontam.COMMON_ITEMS
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, keys=uk[~common], src=ss[first][~common], names=np.array(["panel:" + n for n in names]))
    meta = dict(n=decontam.N, unique_grams=int((~common).sum()), template_grams_removed=int(common.sum()), per_panel=stats,
                background=tinfo,
                panel_manifest_sha256=hashlib.sha256(open(os.path.join(panel_dir, "MANIFEST.json"), "rb").read()).hexdigest())
    json.dump(meta, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
    return meta


# ============================================================================================ build one arm
def write_shards(stage_parts, args, log):
    """Global exact dedup in stage order, a validation sample from every stage (val_frac of rows), then each stage's
    rows shuffled into its own contiguous range of shard files; the validation file is the last file."""
    order = list(SOURCES)
    src_ids = {n: i for i, n in enumerate(order)}
    seen, stats = set(), collections.defaultdict(collections.Counter)
    rng = np.random.default_rng(args.seed)
    per_stage = []
    for si, parts in stage_parts:
        parts = sorted((r for r in parts if "error" not in r and os.path.exists(r["out"])),
                       key=lambda r: (order.index(r["source"]), r["uid"]))
        kept = []
        for pi, r in enumerate(parts):
            names = pq.ParquetFile(r["out"]).schema_arrow.names
            t = pq.read_table(r["out"], columns=["h", "ntok"] + (["mtok"] if "mtok" in names else []))
            mt = t.column("mtok").to_pylist() if "mtok" in names else [0] * t.num_rows
            for ri, (h, n) in enumerate(zip(t.column("h").to_pylist(), t.column("ntok").to_pylist())):
                s = stats[r["source"]]
                if h in seen:
                    s["dropped_global_dup"] += 1
                    continue
                seen.add(h)
                kept.append((pi, ri, n, src_ids[r["source"]], mt[ri]))
                s["kept_rows"] += 1; s["kept_tokens"] += n; s["masked_tokens"] += mt[ri]
        per_stage.append((si, parts, kept))
    rpg, min_rg = args.rows_per_group, 8 * args.cards
    shards, files = [], []
    os.makedirs(os.path.join(args.out, "_meta"), exist_ok=True)
    idx, stage_info, routes = 0, [], []          # routes: (stage parts, {part index: [(row, dest, sid, ntok)]})
    val_dest = None
    plans = []
    vals = [rng.random(len(kept)) < args.val_frac for _, _, kept in per_stage]
    if not any(v.any() for v in vals):          # the validation file is never empty (tiny builds)
        for v in vals:
            if len(v):
                v[0] = True
                break
    for (si, parts, kept), is_val in zip(per_stage, vals):
        tok = sum(k[2] for k, v in zip(kept, is_val) if not v)
        n_train = int((~is_val).sum()) if len(kept) else 0
        n_files = max(1, math.ceil(tok / args.shard_tokens))
        n_files = max(1, min(n_files, n_train // (min_rg * rpg) or 1))
        plans.append((si, parts, kept, is_val, n_files, idx))
        stage_info.append(dict(stage=si + 1, first_file=idx, last_file=idx + n_files - 1, files=n_files, tokens=int(tok), rows=n_train))
        files += [(idx + d, si, "train") for d in range(n_files)]
        idx += n_files
    val_dest = idx
    files.append((idx, None, "val"))
    # pass 1: stream every part once, routing its kept rows to bucket files (one per destination shard)
    bdir = os.path.join(args.work, "buckets")
    os.makedirs(bdir, exist_ok=True)
    span_t = pa.list_(pa.list_(pa.int32()))
    schema = pa.schema([("text", pa.large_string()), ("src", pa.uint8()), ("ntok", pa.int32()), ("mask", span_t),
                        ("mtok", pa.int32()), ("topic", pa.string())])
    with_mask = args.loss_mask == "on" and any(SOURCES[r["source"]].get("mask_roles") for _, parts, _ in per_stage for r in parts)
    writers = {}
    for si, parts, kept, is_val, n_files, first in plans:
        dest = np.where(is_val, val_dest, first + rng.integers(0, n_files, size=len(kept))) if len(kept) else np.zeros(0, int)
        by_part = collections.defaultdict(list)
        for (pi, ri, n, sid, mt), d in zip(kept, dest):
            by_part[pi].append((ri, int(d), sid, n, mt))
        for pi, rows in sorted(by_part.items()):
            names = pq.ParquetFile(parts[pi]["out"]).schema_arrow.names
            pt = pq.read_table(parts[pi]["out"], columns=["text"] + [c for c in ("mask", "topic") if c in names])
            tx = pt.column("text").to_pylist()
            mk = pt.column("mask").to_pylist() if "mask" in names else [[]] * len(tx)
            tp = pt.column("topic").to_pylist() if "topic" in names else [parts[pi]["source"]] * len(tx)
            g = collections.defaultdict(list)
            for ri, d, sid, n, mt in rows:
                g[d].append((tx[ri], sid, n, mk[ri] or [], mt, tp[ri]))
            for d, rr in sorted(g.items()):
                if d not in writers:
                    writers[d] = pq.ParquetWriter(os.path.join(bdir, f"b{d:05d}.parquet"), schema, compression="zstd")
                writers[d].write_table(pa.table({"text": [x[0] for x in rr], "src": [x[1] for x in rr],
                                                 "ntok": [x[2] for x in rr], "mask": [x[3] for x in rr],
                                                 "mtok": [x[4] for x in rr], "topic": [x[5] for x in rr]}, schema=schema))
    for w in writers.values():
        w.close()
    # pass 2: shuffle inside each destination and write the final shard (row groups of rows_per_group)
    cum = 0
    for fi, si, split in files:
        p = os.path.join(bdir, f"b{fi:05d}.parquet")
        t = pq.read_table(p) if os.path.exists(p) else schema.empty_table()
        perm = np.random.default_rng(args.seed * 1000003 + fi).permutation(t.num_rows)
        t = t.take(pa.array(perm, pa.int64()))
        groups = None
        if args.pack_groups:     # runs of up to K same-topic rows, adjacent, with one pack_group id; runs shuffled
            by_topic = collections.defaultdict(list)
            for i, tp_ in enumerate(t.column("topic").to_pylist()):
                by_topic[tp_].append(i)
            runs = [ix[j:j + args.pack_groups] for ix in by_topic.values() for j in range(0, len(ix), args.pack_groups)]
            np.random.default_rng(args.seed * 7919 + fi).shuffle(runs)
            order_ = [i for run in runs for i in run]
            groups = [fi * 10**9 + gi for gi, run in enumerate(runs) for _ in run]
            t = t.take(pa.array(order_, pa.int64()))
        col_t = t.column("text"); col_s = t.column("src").to_pylist(); col_n = t.column("ntok").to_pylist()
        col_m = t.column("mtok").to_pylist()
        name = f"shard_{fi:05d}.parquet"
        out_cols = {"text": col_t}
        if with_mask:           # SHARD_FORMAT.md: optional `loss_mask`, present in every file of an arm that masks
            out_cols["loss_mask"] = t.column("mask")
        if groups is not None:  # SHARD_FORMAT.md: optional `pack_group` (off by default; a proposal for the loader)
            out_cols["pack_group"] = pa.array(groups, pa.int64())
        pq.write_table(pa.table(out_cols), os.path.join(args.out, name), row_group_size=rpg, compression="zstd")
        if os.path.exists(p):
            os.remove(p)
        np.save(os.path.join(args.out, "_meta", name.replace(".parquet", ".src.npy")), np.array(col_s, np.uint8))
        tok = int(sum(col_n))
        src_tok, src_mtok = collections.Counter(), collections.Counter()
        for s, n, m in zip(col_s, col_n, col_m):
            src_tok[order[s]] += n
            src_mtok[order[s]] += m
        nrg = pq.ParquetFile(os.path.join(args.out, name)).num_row_groups
        shards.append(dict(file=name, split=split, stage=None if si is None else si + 1, rows=len(col_s), row_groups=nrg,
                           tokens=tok, cum_tokens_before=cum if split == "train" else None,
                           tokens_by_source={k: int(v) for k, v in src_tok.items()},
                           masked_tokens=int(sum(col_m)), masked_tokens_by_source={k: int(v) for k, v in src_mtok.items() if v},
                           bytes=os.path.getsize(os.path.join(args.out, name))))
        if split == "train":
            cum += tok
        log(f"  wrote {name} ({split}, stage {shards[-1]['stage']}): {len(col_s):,} rows, {tok / 1e6:,.2f}M tokens, {nrg} row groups")
    for s in stage_info:
        s["cum_tokens_before"] = shards[s["first_file"]]["cum_tokens_before"]
    return shards, stage_info, {k: dict(v) for k, v in stats.items()}


def build(args):
    t_start = time.time()
    if os.path.exists(args.out) and any(f.endswith(".parquet") for f in os.listdir(args.out)):
        raise SystemExit(f"REFUSE: {args.out} already holds shards; use a new directory")
    os.makedirs(args.out, exist_ok=True)
    args.work = args.work or os.path.join(args.out, "_work")
    shutil.rmtree(args.work, ignore_errors=True)
    logf = open(os.path.join(args.out, "build.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    configure(args.render, args.panel_dir, args.loss_mask == "on", args.pack_groups, args.arm in LEGACY_ARMS)
    bd.pool = make_pool(args)
    plan, logical_of = arm_plan(args.arm, args.tokens)
    needed = sorted({n for _, _, q in plan for n in q})
    if args.only:
        needed = [n for n in needed if n in args.only.split(",")]
    log(f"build_v2 arm {args.arm}: {args.tokens / 1e6:,.2f}M tokens ({'counted with ' + args.tok_name}), render {args.render}, "
        f"{len(plan)} stage(s), workers {args.workers}, seed {args.seed}; sources {needed}")
    units, skipped = {}, {}
    for n in needed:
        try:
            units[n] = list_units(n, SOURCES[n], args.seed)
            if n in args.max_units_map:          # tests only: keep the first N units of each sub-stream
                cnt = collections.Counter()
                units[n] = [u for u in units[n] if cnt.update([u.get("sub")]) or cnt[u.get("sub")] <= args.max_units_map[n]]
            if not units[n]:
                raise FileNotFoundError("no files matched")
            log(f"  {n}: {len(units[n])} units")
        except Exception as e:
            skipped[n] = f"listing failed: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            log(f"  SOURCE SKIPPED {n}: {skipped[n]}")
    stage_parts, stage_meta, results_all, used_all = [], [], [], collections.Counter()
    stop_at = (args.stop_at - args.assembly_reserve_s) if args.stop_at else None
    stage_checks = []
    for si, frac, quotas in plan:
        q = {n: v for n, v in quotas.items() if n in units and n not in skipped and v > 0}
        if skipped:            # a skipped source's share goes to its group mates (else all), as build_diet does
            q, moves = bd.redistribute({**q, **{n: quotas[n] for n in skipped if n in quotas}},
                                       [n for n in skipped if n in quotas], {n: GROUP[logical_of[n]] for n in quotas})
            q = {n: v * 1.0 for n, v in q.items()}
        log(f"stage {si + 1} ({frac:.0%} of the arm): " + ", ".join(f"{n} {v / 1e6:.3f}M" for n, v in q.items()))
        for n in q:
            SOURCES[n]["group"] = GROUP[logical_of[n]]
        t0 = time.time()
        res, moved, used = bd.build_source_rounds(os.path.join(args.work, f"s{si + 1}"), q, {n: units[n] for n in q},
                                                  args, log, stop_at)
        # Later stages never re-read a document: a unit that ran out is dropped; a unit the stage stopped inside (its
        # budget was met) continues in later stages from where this one stopped. (databuild0 a1, 19 Nov: dropping
        # every touched unit left Stack-Edu's 12 Python files, one unit each, all used by S1 and S2, so S3's Python
        # quota of 73M got nothing.)
        nxt = {}
        for r in res:
            if "unit" in r:
                key = (r["source"], r["unit"]["file"], r["unit"]["k"], r["unit"]["K"])
                nxt[key] = None if r.get("exhausted") else dict(r["unit"], skip=r["unit"].get("skip", 0) + raw_consumed(r))
        for n in q:
            units[n] = [x for x in (nxt.get((n, u["file"], u["k"], u["K"]), u) for u in units[n]) if x is not None]
        unfilled = sum((moved.get("unfilled") or {}).values())
        stage_q = sum(q.values()) or 1
        stage_checks.append(dict(stage=si + 1, quota=round(stage_q), unfilled=round(unfilled),
                                 unfilled_frac=round(unfilled / stage_q, 5), ok=unfilled <= STAGE_TOL * stage_q,
                                 unfilled_streams=moved.get("unfilled")))
        if unfilled > STAGE_TOL * stage_q:
            log(f"  STAGE {si + 1} SHORT: {unfilled / 1e6:,.2f}M of {stage_q / 1e6:,.2f}M not collected: {moved.get('unfilled')}")
        for n, k in used.items():
            used_all[n] += k
        for n, why in moved["failed"].items():
            skipped[n] = why
        stage_parts.append((si, res))
        results_all += res
        stage_meta.append(dict(stage=si + 1, fraction=frac, quota_tokens={n: round(v) for n, v in q.items()},
                               shortfall_moved=moved, seconds=round(time.time() - t0, 1)))
    bd.close_pool()
    t0 = time.time()
    shards, stage_info, stats = write_shards(stage_parts, args, log)
    assembly_s = round(time.time() - t0, 1)
    # Assembly check: tokens collected per source (the workers' quota counts) must reach the shards. Exact dedup at
    # assembly is the only step between them; a source may lose at most ASSEMBLY_TOL of its collected tokens (or
    # ASSEMBLY_TOL_ABS tokens, for tiny sources), else the build fails here, loudly.
    collected = collections.Counter()
    for r in results_all:
        if "error" not in r:
            collected[r["source"]] += sum(r["out_tokens"].values())
    assembly_check = {}
    for n, c in sorted(collected.items()):
        kept = stats.get(n, {}).get("kept_tokens", 0)
        lost = c - kept
        ok = lost <= max(ASSEMBLY_TOL * c, ASSEMBLY_TOL_ABS)
        assembly_check[n] = dict(collected=int(c), assembled=int(kept), lost=int(lost), lost_frac=round(lost / max(1, c), 5),
                                 dup_rows=stats.get(n, {}).get("dropped_global_dup", 0), ok=ok)
        if lost:
            log(f"  assembly: {n} collected {c:,} assembled {kept:,} lost {lost:,} ({lost / max(1, c):.3%}) in "
                f"{assembly_check[n]['dup_rows']} duplicate rows" + ("" if ok else "  << OVER TOLERANCE"))
    assembly_failed = sorted(n for n, v in assembly_check.items() if not v["ok"])
    per = bd.summarize(results_all, {n: 1 for n in needed if n in units}, used_all, stats)
    planned_total = collections.Counter()
    for _, _, quotas in plan:
        planned_total.update(quotas)
    train_tok = sum(s["tokens"] for s in shards if s["split"] == "train")
    kept_total = sum(v.get("kept_tokens", 0) for v in per.values()) or 1
    share_rows = {n: dict(logical=logical_of.get(n), planned=round(planned_total[n] / args.tokens, 4),
                          actual=round(per.get(n, {}).get("kept_tokens", 0) / kept_total, 4)) for n in planned_total}
    by_stage_src = []
    for s in stage_info:
        c = collections.Counter()
        for sh in shards[s["first_file"]:s["last_file"] + 1]:
            c.update(sh["tokens_by_source"])
        tot = sum(c.values()) or 1
        by_stage_src.append({n: round(v / tot, 4) for n, v in sorted(c.items(), key=lambda x: -x[1])})
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if p and os.path.exists(p) else None  # noqa: E731
    min_rg = 8 * args.cards
    train_files = [s for s in shards if s["split"] == "train"]
    rg_ok = all(s["row_groups"] >= min_rg for s in train_files)
    manifest = dict(
        name=f"data plan v2 screen arm {args.arm}", format=FORMAT_VERSION, plan="reasoning-core/docs/DATA_PLAN_V2.md",
        private_check_only_never_release=args.arm in PRIVATE_ARMS,
        built=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), minutes=round((time.time() - t_start) / 60, 1),
        config=dict(arm=args.arm, tokens=args.tokens, tokenizer=args.tok_name, tokenizer_sha256=sha(args.tokenizer),
                    render=args.render, seed=args.seed, workers=args.workers, rows_per_group=args.rows_per_group,
                    cards=args.cards, shard_tokens=args.shard_tokens, val_frac=args.val_frac,
                    max_doc_tokens=args.max_doc_tokens, max_qa_tokens=args.max_qa_tokens, short_doc_min_hits=args.short_min_hits,
                    decontam_indexes={os.path.basename(p): sha(p) for p in args.index if os.path.exists(p)},
                    panel=dict(dir=os.path.relpath(args.panel_dir, os.path.dirname(HERE)),
                               **{k: v for k, v in (load_exclusion(args.panel_dir) if args.panel_dir else {}).items()
                                  if k.startswith("sha256")}),
                    only=args.only, stop_at=args.stop_at,
                    versions=dict(python=sys.version.split()[0], pyarrow=pa.__version__, numpy=np.__version__)),
        stages_spec=[dict(stage=si + 1, fraction=f, shares=ARMS[args.arm][si][1]) for si, f, _ in plan],
        logical_to_sources={k: v for k, v in LOGICAL[args.arm].items() if any(s in planned_total for s in v)},
        stages=[dict(s, **m, source_share=b) for s, m, b in zip(stage_info, stage_meta, by_stage_src)],
        pack_groups=dict(k=args.pack_groups, topic="Essential-Web FDC first 3 digits; other rows: source name",
                         column="pack_group" if args.pack_groups else None),
        loss_mask=dict(
            column="loss_mask" if any("masked_tokens" in sh for sh in shards) and args.loss_mask == "on"
            and any(SOURCES[n].get("mask_roles") for n in needed) else None,
            rule="spans [start_char, end_char) where loss is not computed (SHARD_FORMAT.md); sources with mask_roles "
                 "mask whole turns of those roles, label/marker included; tool calls stay in the assistant turn (trained)",
            mask_roles={n: list(SOURCES[n]["mask_roles"]) for n in needed if SOURCES[n].get("mask_roles")} if args.loss_mask == "on" else {},
            masked_tokens=int(sum(sh.get("masked_tokens", 0) for sh in shards)),
            masked_share_of_arm=round(sum(sh.get("masked_tokens", 0) for sh in shards) / max(1, sum(sh["tokens"] for sh in shards)), 5),
            per_source={n: dict(masked_tokens=int(stats.get(n, {}).get("masked_tokens", 0)),
                                tokens=int(stats.get(n, {}).get("kept_tokens", 0)),
                                masked_share=round(stats.get(n, {}).get("masked_tokens", 0) / max(1, stats.get(n, {}).get("kept_tokens", 0)), 4))
                        for n in needed if stats.get(n, {}).get("masked_tokens")},
            per_stage=[dict(stage=st["stage"], masked_tokens=int(sum(sh.get("masked_tokens", 0) for sh in shards[st["first_file"]:st["last_file"] + 1])),
                            masked_share=round(sum(sh.get("masked_tokens", 0) for sh in shards[st["first_file"]:st["last_file"] + 1]) / max(1, st["tokens"]), 5))
                       for st in stage_info]),
        stage_check=dict(tolerance=STAGE_TOL, failed=[c["stage"] for c in stage_checks if not c["ok"]], per_stage=stage_checks),
        assembly_check=dict(tolerance=ASSEMBLY_TOL, tolerance_abs_tokens=ASSEMBLY_TOL_ABS, failed=assembly_failed,
                            per_source=assembly_check),
        shard_order=[s["file"] for s in shards], shards=shards, train_tokens=train_tok,
        val_tokens=sum(s["tokens"] for s in shards if s["split"] == "val"),
        loader_rule=dict(min_row_groups_per_train_file=min_rg, cards=args.cards, ok=rg_ok,
                         smallest=min([s["row_groups"] for s in train_files] or [0])),
        partial=any(m["shortfall_moved"].get("stopped") for m in stage_meta),
        skipped_sources=skipped, shares=share_rows, source_ids=list(SOURCES),
        generator_rules=[dict(regex=rx, licence=lic, allowed=ok) for rx, lic, ok in bd.RULES],
        sources={n: dict(hf=SOURCES[n]["repo"], revision=SOURCES[n].get("rev") or "main (private, ours)",
                         files=SOURCES[n]["files"], licence=SOURCES[n]["licence"], generator=SOURCES[n]["generator"],
                         filters=SOURCES[n]["filters"], logical=logical_of.get(n), **per.get(n, {})) for n in needed},
        timings=dict(assembly_s=assembly_s, total_s=round(time.time() - t_start, 1),
                     unit_seconds_total=round(sum(r.get("seconds", 0) for r in results_all), 1),
                     cpu_seconds_total=round(sum(r.get("cpu_seconds", 0) for r in results_all), 1),
                     bytes_downloaded=int(sum(r.get("bytes_read", 0) for r in results_all if "error" not in r))))
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1, default=str)
    if args.arm in PRIVATE_ARMS:
        open(os.path.join(args.out, "PRIVATE_CHECK_NEVER_RELEASE.txt"), "w").write(
            "ClimbMix (nvidia/Nemotron-ClimbMix, CC BY-NC 4.0) via karpathy/climbmix-400b-shuffle.\n"
            "Private check runs only. Never release these shards, models trained on them, or anything derived from them.\n")
    log(f"done: {len(train_files)} train files + 1 val, {train_tok / 1e6:,.2f}M train tokens; stages "
        + "; ".join(f"S{s['stage']} files {s['first_file']}-{s['last_file']} {s['tokens'] / 1e6:,.2f}M" for s in stage_info)
        + f"; loader rule (>= {min_rg} row groups per train file): {'OK' if rg_ok else 'FAIL'}; skipped {list(skipped) or 'none'}")
    if not args.keep_work:
        shutil.rmtree(args.work, ignore_errors=True)
    stage_failed = [c["stage"] for c in stage_checks if not c["ok"]]
    if stage_failed:
        log(f"STAGE CHECK FAILED: stage(s) {stage_failed} collected less than {1 - STAGE_TOL:.1%} of their quota "
            f"(manifest.stage_check)")
    if assembly_failed:
        log(f"ASSEMBLY CHECK FAILED: {assembly_failed} lost more than {ASSEMBLY_TOL:.1%} of their collected tokens "
            f"(manifest.assembly_check)")
    if assembly_failed or stage_failed:
        sys.exit(3)
    return manifest


# ============================================================================================ checks
def check(out, cards=1, rows_per_group=None, panel_dir=PANEL_DIR):
    """The trainer's read path (nanochat dataset.list_parquet_files + dataloader._document_batches): sorted *.parquet,
    the last file is validation, each row group read with read_row_group(i).column('text'); every rank needs a row group.
    Plus the format rules of SHARD_FORMAT.md, and no row whose sha256 equals a panel text (EXCLUDE_IDS.tsv)."""
    files = sorted(f for f in os.listdir(out) if f.endswith(".parquet") and not f.endswith(".tmp"))
    m = json.load(open(os.path.join(out, "manifest.json")))
    panel_shas = load_exclusion(panel_dir)["shas"] if panel_dir else set()
    panel_hits = 0
    masked_rows = [0]
    probs, rows, rgs = [], 0, {}
    bad_rx = re.compile(r"<\|endoftext\|>")
    v0_rx = re.compile(r"<\|(bos|system|user|assistant|call|result|quote|cannot|ask|end|r\d{1,2})\|>")
    for f in files:
        pf = pq.ParquetFile(os.path.join(out, f))
        cols = pf.schema_arrow.names
        if cols[0] != "text" or any(c not in ("loss_mask", "pack_group") for c in cols[1:]):
            probs.append(f"{f}: columns {cols}: expected text [+ loss_mask] [+ pack_group]")
        if (m.get("loss_mask") or {}).get("column") and "loss_mask" not in cols:
            probs.append(f"{f}: the manifest says loss_mask but the file has no such column")
        rgs[f] = pf.num_row_groups
        for g in range(pf.num_row_groups):
            rg = pf.read_row_group(g)
            t = rg.column("text").to_pylist()
            rows += len(t)
            if "loss_mask" in cols:
                for x, sp in zip(t, rg.column("loss_mask").to_pylist()):
                    last = 0
                    for a_, b_ in sp or []:
                        if not (last <= a_ < b_ <= len(x)):
                            probs.append(f"{f} rg {g}: bad span {a_, b_} (text length {len(x)})"); break
                        last = b_
                    else:
                        masked_rows[0] += bool(sp)
                        if sp and m["config"]["render"] == "plain" and not all(
                                x[a_:].startswith(("System:", "User:", "Tool result:")) for a_, _ in sp):
                            probs.append(f"{f} rg {g}: a masked span does not start at a System/User/Tool result turn")
            if rows_per_group and g < pf.num_row_groups - 1 and len(t) != rows_per_group:
                probs.append(f"{f} rg {g}: {len(t)} rows != {rows_per_group}")
            panel_hits += sum(isinstance(x, str) and hashlib.sha256(x.encode("utf-8", "surrogatepass")).hexdigest() in panel_shas
                              for x in t)
            for x in t:
                if not isinstance(x, str) or not x.strip():
                    probs.append(f"{f} rg {g}: empty or non-string row"); break
                if bad_rx.search(x):
                    probs.append(f"{f} rg {g}: literal <|endoftext|>"); break
                if m["config"]["render"] == "plain" and v0_rx.search(x):
                    probs.append(f"{f} rg {g}: FORMAT v0 marker in a plain-render shard"); break
                if x.startswith("<|bos|>"):
                    probs.append(f"{f} rg {g}: literal <|bos|> at row start"); break
    if files != m["shard_order"]:
        probs.append("file order differs from manifest shard_order")
    if len(files) < 2:
        probs.append("need >= 2 parquet files (train + val)")
    train = files[:-1]
    for r in range(cards):
        if not any(rgs[f] > r for f in train):
            probs.append(f"rank {r} of {cards}: no row group in the train files")
    st = m["stages"]
    for a, b in zip(st, st[1:]):
        if b["first_file"] != a["last_file"] + 1:
            probs.append(f"stage {b['stage']} does not follow stage {a['stage']} in file order")
    for s in m["shards"]:
        if s["split"] == "train" and s["row_groups"] < 8 * cards:
            probs.append(f"{s['file']}: {s['row_groups']} row groups < 8 x {cards} cards")
    if panel_hits:
        probs.append(f"{panel_hits} row(s) identical to a panel text")
    return dict(files=len(files), rows=rows, masked_rows=masked_rows[0], min_row_groups_train=min([rgs[f] for f in train] or [0]), panel_sha_hits=panel_hits,
                problems=probs[:20], ok=not probs)


# ============================================================================================ main
def print_arms(tokens):
    for arm in ARMS:
        plan, logical_of = arm_plan(arm, tokens)
        tot = collections.Counter()
        for si, frac, q in plan:
            tot.update(q)
            print(f"{arm} S{si + 1} ({frac:.0%}): " + ", ".join(f"{n} {v / 1e6:.1f}M" for n, v in sorted(q.items(), key=lambda x: -x[1])))
        g = collections.Counter()
        for n, v in tot.items():
            g[GROUP[logical_of[n]]] += v
        print(f"{arm} total groups: " + ", ".join(f"{k} {v / tokens:.1%}" for k, v in g.most_common()) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "arms", "panel-index", "check"])
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--arm", choices=list(ARMS), default="A_match")
    ap.add_argument("--tokens", type=float, default=4e9, help="arm size in counting-tokenizer tokens (screen: 2e9 / 3e9 / 4e9)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("KIT_CPUS") or 4))
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--tokenizer", default="gpt2")
    ap.add_argument("--render", choices=["plain", "format_v0"], default=None)
    ap.add_argument("--index", nargs="*", default=None, help="13-gram indexes (default: lab v3 + extra + panel)")
    ap.add_argument("--panel-dir", default=PANEL_DIR)
    ap.add_argument("--short-min-hits", type=int, default=decontam.SHORT_DOC_MIN_HITS)
    ap.add_argument("--rows-per-group", type=int, default=1024)
    ap.add_argument("--cards", type=int, default=8, help="the loader rule: every train file has >= 8 x cards row groups")
    ap.add_argument("--shard-tokens", type=float, default=100e6)
    ap.add_argument("--val-frac", type=float, default=0.002)
    ap.add_argument("--max-doc-tokens", type=int, default=4096)
    ap.add_argument("--max-qa-tokens", type=int, default=4096)
    ap.add_argument("--unit-time-limit", type=float, default=0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-background", action="store_true", help="panel-index: no background-template filter")
    ap.add_argument("--unit-mb", action="append", default=[], help="SRC=MB: smaller units for one source (tests)")
    ap.add_argument("--max-units", action="append", default=[], help="SRC=N: at most N units per sub-stream (tests)")
    ap.add_argument("--pack-groups", type=int, default=0, help="K > 0: runs of up to K same-topic rows share a pack_group id "
                    "(Essential-Web FDC topic, else the source); off by default")
    ap.add_argument("--loss-mask", choices=["auto", "on", "off"], default="auto",
                    help="loss_mask spans for sources with mask_roles; auto = the arm's default (ARM_LOSS_MASK)")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--stop-at", type=float, default=0)
    ap.add_argument("--assembly-reserve-s", type=float, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "arms":
        print_arms(a.tokens)
        return
    if a.cmd == "panel-index":
        configure("plain", a.panel_dir)
        print(json.dumps(build_panel_index(a.out or PANEL_INDEX, a.panel_dir, background=not a.no_background), indent=1))
        return
    if a.cmd == "check":
        r = check(a.dir or a.out, a.cards, a.rows_per_group)
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["ok"] else 1)
    a.tokenizer, a.tok_name = resolve_tokenizer(a.tokenizer)
    a.count = "tokenizer"
    a.render = a.render or ("plain" if a.tok_name == "gpt2" else "format_v0")
    if a.loss_mask == "auto":
        a.loss_mask = "on" if ARM_LOSS_MASK.get(a.arm, True) else "off"
    if a.index is None:
        a.index = [bd.LAB_INDEX, bd.EXTRA_INDEX, PANEL_INDEX]
    for p in a.index:
        if not os.path.exists(p):
            raise SystemExit(f"REFUSE: decontamination index missing: {p} (build it: build_diet.py build-decontam / "
                             f"build_v2.py panel-index)")
    if not a.out:
        raise SystemExit("--out is required")
    a.max_units_map = {k: int(v) for k, v in (x.split("=") for x in a.max_units)}
    for x in a.unit_mb:
        k, v = x.split("=")
        SOURCES[k]["unit_mb"] = float(v)
    if a.assembly_reserve_s is None:
        a.assembly_reserve_s = max(60.0, a.tokens / 4e9 * 900)
    build(a)


if __name__ == "__main__":
    main()
