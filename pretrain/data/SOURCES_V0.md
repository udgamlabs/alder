# Diet v0 sources: paths, revisions, fields (thread 12, 13 Nov 2026)

What `build_diet.py` reads for each source of `DIET_V0.md`, which fields it uses and how a row is rendered
(`FORMAT.md` v0). Schemas were read by streaming 2-3 rows of each source on 13 Nov 2026 [MEASURED: rows shown below
came out of the builder's own readers and makers]. Revisions are pinned in `build_diet.py` (`SOURCES`) and copied to
`manifest.json` on every build. A source that fails on the machine is skipped and its share redistributed to its
group (`skipped_sources` in the manifest).

Rendering, as stored in the shards: the trainer's loader puts the tokenizer's BOS in front of every row, and that BOS
stands for `<|bos|>`, so rows do not start with a literal `<|bos|>` (`--bos-literal` adds one). Plain documents are
the text. Question-and-answer rows are `<|user|>question<|end|>\n<|assistant|>answer<|end|>`. Private thinking is
removed: everything up to the last `</think>` (QwQ and R1 traces sometimes have no opening tag), or everything from an
unclosed `<think>`. If nothing is left, the source's short final answer is used when it has one (direct answer);
otherwise the row is dropped (`empty_answer`). Rows holding a literal reserved piece (`<|user|>`, `<|end|>`, ...) or
one of tokenizer_v1's special strings (`<bos>`, `<eos>`, ...) are dropped.

Generator filter: each row's generator (a column, or the dataset's single generator from its card) goes through the
lab's `GENERATOR_RULES` with three bars in front (OpenAI incl. gpt-oss; Anthropic; Gemma/Gemini). First match wins; no
match means dropped. Human-written and program-written sources have no generator filter.

| Source | HF path (files) | Revision | Fields used -> rendering | Generator filter | Problems / open points |
|---|---|---|---|---|---|
| DCLM-Edu | `HuggingFaceTB/dclm-edu` (`data/*.parquet`) | `dbad8ad71224` | `text` -> doc; `edu_int_score` >= 3 (vectorised prefilter, lab's) | none (web pages) | every file is ONE row group (up to 2.9 GB): one file = one unit (`split_files=False`). Before 13 Nov the size-based split made units k >= 1 empty, which left the first preflight's held-out web set empty and a round-0 unit at 0 tokens. About 28% of rows pass edu >= 3 (1,536 rows measured), so ~10 MB is downloaded per M kept tokens |
| FineWeb-Edu | `HuggingFaceFW/fineweb-edu` (`sample/100BT/*.parquet`) | `87f09149ef47` | `text` -> doc | none | none seen |
| FinePDFs-Edu | `HuggingFaceFW/finepdfs-edu` (`data/eng_Latn/train/*.parquet`) | `9cfabe2127fa` | `text` -> doc, cut at paragraph breaks into pieces of <= 4,096 tokens | none | both sampled `eng_Latn` docs were mostly Bulgarian and Marathi: added a filter (>= 85% of letters ASCII in the first 5,000 chars); keep rate unmeasured; one long PDF used to overshoot a tiny quota (0.090 of 0.030M at scale 0.0005): units now stop at the quota between a document's pieces |
| FineWiki (en) | `HuggingFaceFW/finewiki` (`data/enwiki/*.parquet`) | `8bd13e72e6a0` | `text` (title is already the first line) -> doc | none | CC-BY-SA-4.0 / GFDL: credit Wikipedia in the model card |
| Common Pile Stack-Edu | `common-pile/stackv2_edu_filtered` (`stack-edu-*.json.gz`, 95 files of 0.5 GB) | `c354dbe88469` | `text` -> doc; `metadata.license` (comma list) and `metadata.license_type`; `metadata.language` | none (people-written code) | files are sorted by language (0000-0017 Markdown ... Python from 0073): each file is labelled by its first row, Python files fill the Python 60%, the rest the other 40% (Markdown counts as "other"); a gzip file cannot be split, so one file = one unit; empty licence field -> dropped; the repo card has no licence tag (licences are per document) |
| FinePhrase faq | `HuggingFaceFW/finephrase` (`faq/*.parquet`) | `78cf4a5ed009` | `rollout_results[].text` -> doc (lab's `mk_finephrase`: finish_reason stop, >= 300 chars, preambles stripped) | default `SmolLM2-1.7B-Instruct` -> Apache-2.0 | the lab's 300-char floor drops most faq rollouts (26 of 28 in the sample): more rows read per token |
| FinePhrase tutorial | same (`tutorial/*.parquet`) | `78cf4a5ed009` | as above | as above | none seen |
| OpenMathReasoning | `nvidia/OpenMathReasoning` (`data/cot-*.parquet`, 144 files) | `d3d086647557` | `problem` -> question; `generated_solution` minus thinking -> answer; `expected_answer` = direct answer if nothing is left | column `generation_model` (DeepSeek-R1, QwQ-32B seen) | `tir`, `genselect` and `additional_problems` files are not read; ledger: "CHECK where the problems come from" (AoPS) still open |
| OpenR1-Math-220k | `open-r1/OpenR1-Math-220k` (`data/*.parquet`, default config, 93,733 rows) | `e4e141ec9dea` | `problem`; first `generations[i]` with `correctness_math_verify[i] == true`, minus thinking; `answer` = direct answer | default `DeepSeek-R1` (card) -> MIT | rows with no Math-Verify pass are dropped (the Llama judge's column is never read); the default config likely holds fewer tokens than its 4% (~80M) [ESTIMATE ~60-70M]: the builder moves the shortfall to the other worked-answer sources and records it |
| OpenThoughts3 | `open-thoughts/OpenThoughts3-1.2M` (`data/*.parquet`) | `61bcf9d4eb38` | `conversations[0]` (human) -> question; `conversations[1]` (gpt) minus thinking -> answer | default `QwQ-32B` (card) -> Apache-2.0 | 16 answers per question (only exact duplicates removed); traces cut before `</think>` leave no answer and are dropped (1 of 3 sampled); answers can be long code: rows over 4,096 tokens dropped; measured 13 Nov: 623 of 1,000 rows of a code-domain row group are traces cut off before `</think>` (52-59k characters, ending mid-thought) and no other field holds an answer (rows carry only `conversations` [from, value], `domain`, `source`); the first preflight kept 31.6%. The quota stays reachable (1.2M rows x ~31% x ~600 tokens, well over 160M) but this is the costliest source: ~120 MB downloaded per M kept tokens, ~19 GB of the run's ~31 GB |
| SYNTHETIC-2 (verified SFT) | `PrimeIntellect/SYNTHETIC-2-SFT-verified` (`data/*.parquet`, 104,913 rows) | `fce247fe48af` | `messages`: system -> `<|system|>` turn if present; user -> question; assistant minus thinking -> answer | default `DeepSeek-R1-0528` (card) -> MIT | this split's card has no licence tag (the parent SYNTHETIC-2 card says Apache-2.0); DeepSeek-R1-0528's licence page not fetched in D1; may hold fewer tokens than 6% after stripping -> shortfall moved |
| OpenScienceReasoning-2 | `nvidia/OpenScienceReasoning-2` (`train/OpenScienceReasoning-2.parquet`, one 35 GB file, 9 row groups) | `174b02c9cdf2` | `input` -> question; `output` minus thinking -> answer; `expected_answer` = direct answer | default `DeepSeek-R1-0528` (card) -> MIT | one file, so at most 9 units (one reserved for the held-out set); ledger: "CHECK seed questions" still open |
| APPS | `codeparrot/apps` (`train.jsonl`) | `21e74ddf8de1` | `question` (+ `starter_code` in a python block) -> question; up to 4 distinct `solutions` (JSON list) -> one row each, in a python block | none (people-written) | 5,000 problems hold about 15M tokens [ESTIMATE], under its 2% (~40M): shortfall moved to the other worked-answer sources |
| reasoning-gym | DROPPED from v0 (13 Nov 2026) | - | - | - | cannot run on the rented machine: the posttrain-v1 env pack lacks it, kit machines cannot install, and vendoring fails (`import reasoning_gym` loads every family: needs matplotlib, drawsvg and the compiled pycosat). Its 6% went to Reasoning Core; recorded in the manifest's `dropped_sources` |
| Reasoning Core (10%, or 12% / 20% with the practice fallbacks) | `reasoning-core/procedural-pile` (`data/train-*.parquet`, 98 files of 250k rows, one row group each) | `0e3216537b0c` | `prompt` -> question; `answer` -> answer | none (programs, solver-checked) | dataset licence is CC-BY-4.0 (code MIT): attribution; every sampled row has `mode = instruct` (55 task families); answers are short, no working |
| our practice programs (8%) | rows made on the machine by `python3 -m practice.cli make --family all ...` (package `reasoning-core/practice/`, pools `practice/pools/`) into the builder's `--practice-dir` | - | full FORMAT v0 conversation (`text`) -> as is | rows need `usable_for_training: true` (pools by DeepSeek/Qwen, current spec, not test-only); every other row is refused | no real pools yet (13 Nov: `pools/` partial): the 8% + the 2% voice share go to Reasoning Core and the manifest says so; with usable rows, practice 8% and Reasoning Core +2% |

Not used and why: reasoning-gym (above); `reasoning-core/reasoning-gym` on HF (1.36M pre-generated reasoning-gym rows)
has no licence tag on its card; `reasoning-core/symbolic-reasoning-env` is marked
deprecated in favour of `procedural-pile`.

## One rendered example per source (truncated; `[...]` marks a cut)

**DCLM-Edu** (doc)
```
Environment in emerging and transition economies
EaP GREEN: Reform of environmentally harmful subsidies
Reforming environmentally harmful subsidies (EHS) is a fundamental element of green growth strategies [...]
```

**FineWeb-Edu** (doc)
```
Tornadoes are the most intense storms on the planet, and they're never discussed without at least some mention of
the term wind shear. [...]
```

**FinePDFs-Edu** (doc; this sampled row would now be dropped by the ASCII-letter filter)
```
CROWN® Ceramic Hob / Instruction Manual / Installation Manual / Упътване за употреба на керамичен плот [...]
```

**FineWiki** (doc)
```
10th Tank Corps
# 10th Tank Corps
The 10th Tank Corps was a tank corps of the Red Army, formed twice. [...]
```

**Stack-Edu** (doc, Python)
```
import os
import unittest
from Implementation import param
[...]
if __name__ == '__main__':
    unittest.main()
```

**FinePhrase faq** (doc)
```
Question: What are Naxalites and what is their primary objective?
Answer: Naxalites are a group of people striving to create a classless society and fight for the rights of poor
laborers and tribal people. [...]
```

**FinePhrase tutorial** (doc)
```
Hemolytic Uremic Syndrome in Children
On this page:
- What is hemolytic uremic syndrome (HUS)? [...]
```

**OpenMathReasoning** (QA; thinking removed)
```
<|user|>How many lines can be drawn that are equidistant from \( n \) given points in the plane?<|end|>
<|assistant|>To solve the problem of finding how many lines can be drawn that are equidistant from \( n \) given
points in the plane, we need to carefully interpret the problem statement. [...]
\[
\boxed{\frac{n(n-1)}{2}}
\]<|end|>
```

**OpenR1-Math-220k** (QA; first Math-Verify-correct generation, thinking removed)
```
<|user|>3. (6 points) A construction company was building a tunnel. When $\frac{1}{3}$ of the tunnel was completed
at the original speed, they started using new equipment, [...] it would have taken $\qquad$ days to complete the tunnel.<|end|>
<|assistant|>Let \( T \) be the original number of days required to complete the tunnel. [...]
Thus, if they had not used the new equipment and continued at the original speed, it would have taken \(\boxed{180}\)
days to complete the tunnel.<|end|>
```

**OpenThoughts3** (QA; thinking removed)
```
<|user|>You are to golf a program that will take a filename as input and you must output what color the file is. [...]<|end|>
<|assistant|>[...] If true, it outputs the 6-digit hex color; otherwise, it returns `0`, a falsy value not equal to
`#000000`. The solution leverages the `PIL` library to handle image processing efficiently. [...]<|end|>
```

**SYNTHETIC-2** (QA; thinking removed)
```
<|user|>Rani works at sweet shop and is currently arranging sweets i.e. putting sweets in boxes. [...]<|end|>
<|assistant|>[...] The algorithm runs in O(n log n) time per test case due to the sorting step, which is efficient
for typical problem constraints.<|end|>
```

**OpenScienceReasoning-2** (QA; thinking removed)
```
<|user|>Solve the following problem. Make sure to put the answer (and only answer) inside \boxed{}.
In developing novel vaccine adjuvants, designing compounds that maximize immunogenicity while minimizing adverse
effects presents significant challenges due to unpredictable interactions at which level?
A: TLR agonist-receptor binding affinity thresholds [...]<|end|>
<|assistant|>[...] Thus, systemic inflammatory cytokine cascades are a primary level where unpredictable interactions
create challenges in adjuvant design.
**Final Answer:** \boxed{C}<|end|>
```

**APPS** (QA; one of up to 4 solutions)
```
<|user|>Polycarp has $n$ different binary words. A word called binary if it contains only characters '0' and '1'. [...]<|end|>
<|assistant|>```python
[...]
        if c != m:
            print(-1)
        else:
            print(len(ans))
            print(*ans)
```<|end|>
```

**Reasoning Core** (QA; direct answer)
```
<|user|>Premise:
lamp is left of box.
box is left of map.
Every left of relation creates a right of relation in the reverse direction.
From x is right of y, it follows that y is left of x.
Left Of relations followed by left of relations imply left of relations.
Question:
Which other entities can map be shown to be right of?
Answer with names in alphabetical order, comma-separated, or 'none'.<|end|>
<|assistant|>box, lamp<|end|>
```

## Held-out sets (never trained on)
- web: DCLM-Edu, the last 3 files in sorted order (reserved; training never reads them), read in turn until the
  byte target is met.
- code: Stack-Edu, the last 3 Python files (reserved), read in turn.
- worked: equal parts from the reserved last units (up to 3 each) of OpenMathReasoning, OpenR1-Math, OpenThoughts3, SYNTHETIC-2 and
  OpenScienceReasoning-2.
Each is ~20 MB of rendered text at scale 1, decontaminated like training rows; a set under half its target is a
failure reason in `run_data.py`. Training rows whose exact text or whose
question (normalised) matches a held-out row are dropped at assembly, so repeated questions (OpenThoughts3 asks each
16 times) cannot leak.

## Decontamination
13-word overlap through the lab's `decontam.py`: the lab's v3 index (MMLU, ARC, HellaSwag, GSM8K, PIQA, WinoGrande,
OpenBookQA, CommonsenseQA, IFEval, BFCL, MATH-500) plus `decontam_extra.npz` built on the rented machine by `build_diet.py build-decontam` (run_data.py phase a)
for the DIET_V0 tapes the lab index lacks: MATH (full test, 5,000), DROP (validation passages and questions), BoolQ
(validation), MBPP (all splits), HumanEval. Same rule as the lab: short rows need 2 shared 13-grams, rows over 1,500
words need 3; grams shared by 3+ eval items (templates) are not indexed.
