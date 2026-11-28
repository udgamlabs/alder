# Shard format v1 (data plan v2 builds; `data/build_v2.py`)

The contract between the data builder and the trainer for the screen arms (ClimbMix, mix A, mix B-moderate, and later
the code-heavy arm). Written 18 Nov 2026 by the data-builder helper of the "$1,000 model" thread. If either side needs a
change, change this file first.

## What the trainer reads today (checked in `trainer/nanochat/dataloader.py` and `dataset.py`, 18 Nov)
Text, tokenised on the fly: `list_parquet_files(data_dir)` takes every `*.parquet` at the top of the folder in sorted
name order; the last file is validation, the rest are training; each rank reads row groups `rank, rank + N, ...` of
each file with `read_row_group(i).column('text')`, then `tokenizer.encode(texts, prepend=bos)`; BOS-aligned best-fit
packing. So the shards are **text, not token ids**, and the builder writes exactly that.

## Files
| Item | Rule |
|---|---|
| Folder | one folder per arm, e.g. `A_match-4B/`; point `NANOCHAT_DATA_DIR` (or `data_dir`) at it |
| Names | `shard_00000.parquet`, `shard_00001.parquet`, ... contiguous, zero-padded to 5 digits; **name order = training order** |
| Validation | the **last** file (highest number); a random `val_frac` (0.2%) sample drawn from every stage |
| Other files | `manifest.json`, `build.log`, `PRIVATE_CHECK_NEVER_RELEASE.txt` (ClimbMix only) at the top; `_meta/shard_XXXXX.src.npy` (uint8 source id per row, index into `manifest.source_ids`) in a sub-folder. None of them ends in `.parquet`, so the loader never sees them |
| Schema | `text` (`large_string`, UTF-8), plus the optional `loss_mask` column below in arms that mask; zstd compression |
| Row groups | 1,024 rows each (`--rows-per-group`), the last row group of a file may be shorter |
| File size | about 100M counting-tokenizer tokens per training file (`--shard-tokens`); every training file has at least 8 x N row groups (N = cards; built with N = 8, so >= 64), checked by the builder and by `build_v2.py check` |

## Rows
- One row = one document, one piece of a long document (cut at a paragraph break at `--max-doc-tokens` 4,096), or one
  rendered question/answer, conversation or tool trace. Rows are shuffled within a stage (sources mixed).
- **No BOS and no EOS in the text.** The loader prepends the tokenizer's BOS to every row; that BOS is the document
  boundary. For GPT-2 the trainer helper picks the BOS id (`<|endoftext|>`, 50256, is the natural one).
- **No row contains the literal `<|endoftext|>`** (plain-render builds), so `encode_ordinary` and `encode(...,
  allowed_special="all")` give the same ids. Plain-render rows contain none of FORMAT v0's markers either (`<|user|>`,
  `<|call|>`, `<|r0|>` ...); the check refuses a shard that does.
- Plain render (GPT-2 builds), the same as the held-out panel's: turns are `System: ...`, `User: ...`, `Assistant: ...`,
  `Tool result: ...`, separated by one blank line; a tool call is a line `Tool call: {"tool": name, "args": {...}}`.
  Private reasoning (`<think>...</think>`) is removed; the worked answer after it is kept.
- FORMAT v0 render (`--render format_v0`, for our own tokenizers T1/T2 that hold the FORMAT tokens): FORMAT.md's
  markers, as diet v0/v1.

## Loss mask (optional column `loss_mask`; added 19 Nov 2026, plan item D5)
| Rule | Detail |
|---|---|
| Column | `loss_mask`: `list<list<int32>>`, one list per row, each element a pair `[start, end)` |
| Units | **characters of `text`**: Python `str` indices, i.e. Unicode code points of the UTF-8-decoded string (not bytes, not tokens) |
| Meaning | loss is **not** computed on any target token that overlaps a masked span by at least one character. The token still goes through the model as input; only its loss is dropped |
| Absent / empty | column absent, or `[]` for a row: train on everything (every arm without masked sources has no column) |
| Shape guarantees | spans sorted, non-overlapping, `0 <= start < end <= len(text)`; checked by `build_v2.py check` |
| Presence | in an arm that masks, **every** file (train and validation) has the column, so `read_row_group(i).column('loss_mask')` always works there |
| BOS | the loader's BOS is never masked (it is not in `text`) |
| Byte-level tokenizers | GPT-2 tokens can split a multi-byte character. Convert a span to bytes with `len(text[:start].encode('utf-8'))` and `len(text[:end].encode('utf-8'))`; a token whose byte range touches any byte of that range is masked |
| Packing | a document cropped by the loader keeps the mask of the part that is kept; masks never cross row boundaries because they belong to the document |

**What is masked (manifest `loss_mask.mask_roles`).** Whole turns, label or marker included (`System: ` / `User: ` /
`Tool result:` in plain render; `<|system|>...<|end|>`, `<|user|>...<|end|>`, `<|result|>...<|end|>` in format_v0);
the blank line or newline between turns is not masked. Assistant turns are trained, **including their tool calls**
(`Tool call: {...}` / `<|call|>{...}`): the call is what the model must learn to write.
| Source | Masked turns | Masked share of the source's tokens [MEASURED, 0.1-scale build of B's stage 3, 19 Nov] |
|---|---|---|
| `nemo_agentic` (Nemotron-Agentic tool_calling) | system (tool list), user, tool results | 66.6% |
| `toucan_qwen3` | system (tool schemas), user, tool results | 82.5% |
| `nemo_tool` (Nemotron post-training tool split) | system, user, tool results | 42.9% |
| `practice` (our practice_v0 rows) | system (tool list), user, tool results: only the assistant's answer and calls are learned | 69.8% |
| every other source | nothing | 0% |
Why assistant-only: arXiv 2610.22019 (NVIDIA open agentic midtraining recipe) masks tool responses and trains on
assistant turns only; training on tool responses "lowered SWE-bench Verified pass@1 by about 10 points" (§5.2, as
read in `learnings/research/2026-11-18-open-recipes/full-reads.md`; the 27.5 -> 37.8 figures quoted elsewhere come
from its Table 9, which was not in the fetched text). SmolLM3's SFT masks user turns and tool results. MidTool
(2608.20314) does not state its masking; SPT (2608.26563) has no tool trajectories. Question/answer sources (worked
maths, OpenCodeReasoning, SYNTH, ...) are not masked: their questions are ordinary text worth learning in pretraining.

**Arms.** `--loss-mask auto` (default) masks in every arm except `B_moderate`, which is kept exactly as built
(`B_moderate-4B-r2`, no column); `B2` and later arms carry the column. `--loss-mask off` rebuilds any arm without it.
Masked tokens still cost compute: in B2 at screen scale about 1% of the arm's tokens [ESTIMATE from the shares above
and the plan: tools and practice are 8% of stage 3, stage 3 is 18% of the arm]; the manifest records the measured
per-source and per-stage figures for every build (`loss_mask.per_source`, `loss_mask.per_stage`).

## Topic packing (optional column `pack_group`; OFF by default; a proposal, not used by any screen build)
- `--pack-groups K` writes `pack_group` (`int64`): runs of up to K rows of the same topic sit next to each other in a
  file and share one id. Topic = the first 3 digits of Essential-Web's `eai_taxonomy.free_decimal_correspondence.
  primary.code` (e.g. `004` computing, `5xx` science, `6xx` applied science) for Essential-Web rows; every other
  source has no topic field, so its rows group by source name.
- The trainer's best-fit packer picks documents by length from a 1,000-document buffer, so adjacency in the file does
  **not** put a group into one 2,048-token row. A loader that honours `pack_group` must fill a row from one group
  first (best fit inside the group), then from others. Absent column = today's behaviour.
- Evidence [EXTERNAL, not re-read today]: packing *related* documents into one context helps in-context learning and
  reading comprehension: In-Context Pretraining (Shi et al., arXiv 2310.10638; retrieval-ordered documents) and
  BM25-chunk packing (arXiv 2402.13991: +11.6% ICL, +9.8% closed-book QA at 2k context, per our notes in
  `learnings/research/2026-11-18-open-recipes/data-and-roundedness-gemini.md`). Both group by **retrieval
  similarity**; I found no published test of grouping by a metadata topic label such as FDC, so this is untested.
- Proposed $0 test: on the local PC GPU (when free) or inside an approved screen slot, two ~150M runs on B2 at equal
  tokens with `pack_group` honoured vs ignored, compared on the panel's bits per byte and the open-answer tapes; the
  only difference is the loader's packing order.

## Tokenizer: one flag
- Shards are tokenizer-independent text. The tokenizer only sets the **token budget** (quotas per source and stage) and
  the counts in the manifest. `--tokenizer gpt2` (default) uses `openai-community/gpt2@607a30d7` `tokenizer.json`
  through `tokenizers`; its ids are identical to `tiktoken.get_encoding("gpt2").encode_ordinary` on 2,808 of 2,808
  panel documents [MEASURED, 18 Nov, tiktoken 0.12.0].
- Another tokenizer: `--tokenizer PATH/tokenizer.json` (render switches to `format_v0` unless `--render plain`). A
  rebuild at the same `--tokens` then holds the same number of *that* tokenizer's tokens (so more text with T2).
- `manifest.config.tokenizer`, `tokenizer_sha256` and `render` say what a build used.

## Stages (staged arms: B-moderate has S1 0-50%, S2 50-82%, S3 82-100%)
- Each stage is built separately from disjoint source units and written as its own contiguous file range;
  `manifest.stages[k]` gives `first_file`, `last_file`, `tokens`, `rows`, `cum_tokens_before`, and its source shares.
  Mix A and ClimbMix are one stage.
- **Exact boundary:** the loader's `state_dict["pq_idx"]` is the file index. Stage k starts when `pq_idx` first equals
  `stages[k].first_file`. Log `pq_idx` every step to see it.
- **Expected step** [ESTIMATE, until the trainer measures its crop rate c]: tokens the loader consumes per step =
  B x (T + 1) / (1 - c), where each row adds one BOS; so stage k starts near
  `step_k = (stages[k].cum_tokens_before + rows before stage k) x (1 - c) / (B x (T + 1))`. With c measured in the
  first steps of a dry run, the decay (warmdown) should start at `step_3` so that S3 coincides with the decay, as
  the plan's "S3 decay, last 18%" intends.
- **One pass only.** The loader loops to epoch 2 when the files run out, which for a staged arm means S1 after S3.
  Set the number of steps so the run consumes at most the training files (build each arm ~3% above the tokens the
  run trains on; the unused tail is the end of the last stage).

## Where the screen builds go (private Hugging Face datasets; databuild0)
| Arm | Repo (private) | Path |
|---|---|---|
| Mix A | `udgamlabs/rc-screen-v2` | `A_match-<N>B/` |
| Mix B-moderate | `udgamlabs/rc-screen-v2` | `B_moderate-<N>B/` |
| ClimbMix (CC BY-NC: private check only, never release) | `udgamlabs/rc-screen-climbmix-private-nc-never-release` | `climbmix-<N>B/` |
| Code-heavy (on paper; same tooling, `--arm C_code`) | `udgamlabs/rc-screen-v2` | `C_code-<N>B/` |

Every arm passes the same exclusions: the panel (row groups, ids, text sha256, 13-gram index), the lab's eval index v3
(MMLU, ARC, HellaSwag, GSM8K, PIQA, WinoGrande, OpenBookQA, CommonsenseQA, IFEval, BFCL, MATH-500), the extra eval
index (MATH, DROP, BoolQ, MBPP, HumanEval) and exact dedup. That includes ClimbMix, so no arm sees the panel.
