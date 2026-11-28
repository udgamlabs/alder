# Alder SFT data v1 (posttrain/data)

Owner: the SFT data helper (contract section 5). Builds the instruction-training rows of `posttrain/CONTRACT.md`
section 2, rendered with the shared renderer `posttrain/common/chat_format.py`. The mixture and its reasons:
`MIX.md`. The full build runs as the kit job `jobs/sftdata1/` (CONFIG.md there).

```
 public sets (anonymous HTTPS, pinned revisions)        our programs
 Nemotron-PT-v1 math/stem · OpenCodeReasoning ·        practice/ (fresh seed) · decline twins
 Nemotron-Agentic tool_calling · Toucan Qwen3 ·
 oasst2 · Dolly-15k
          │                                                   │
          ▼   one adapter per source (adapters/)              ▼
   licence + generator check per row → contract rows (think / no_think, tools in the system message,
   native tool calls, <|no_answer|> declines) → length rule (2,048 rendered tokens, dropped never cut)
          │   workers (build.py process_unit)
          ▼
   row checks (shared renderer + schema) → secret scan (drop) → decontamination (tapes v1-v3, panel, benchmarks)
          │   candidate files
          ▼   one assembler
   exact + near-duplicate removal → 1.5% validation split by prompt → bucket quotas (mix.py, spills recorded)
   → fixed shuffle → zstd JSONL shards → every row re-read and re-checked → manifest.json
```

## Files

| File | What it does |
|---|---|
| `fmt.py` | Row checks on top of `chat_format.py` (the only renderer used for token counts) |
| `hfio.py` | Anonymous HF reads: file lists, HTTP-range parquet reads (sample), whole-file downloads (full), JSONL byte ranges |
| `adapters/common.py` | Generator rule table (first match wins, no match = barred), think splitting, tools-in-system text |
| `adapters/nemo_pt.py` | Nemotron-Post-Training-v1 math and stem (per-row licence and generator); think rows `trace_full` or `trace_from_solution` |
| `adapters/ocr.py` | OpenCodeReasoning split_0 (per-row licence; '-' dropped) |
| `adapters/tools_public.py` | Nemotron-Agentic tool_calling and Toucan Qwen3 to the native tool format |
| `adapters/oasst2.py`, `adapters/dolly.py` | Human-written chat |
| `adapters/practice.py` | Our practice programs (FORMAT v0 to the contract) and the decline twins |
| `decontam_sft.py` | 13-gram indexes and the three drop rules |
| `filters.py` | Secret / contact-data scan, exact and MinHash near-duplicate removal |
| `sources.py` | Work units per source, sample and full scale |
| `mix.py` | Bucket shares and spills |
| `build.py` | The pipeline and the manifest |
| `tests/test_sample.py` | Unit tests (seconds); `SFTDATA_E2E=1` adds the end-to-end sample build |

## Run

```
cd reasoning-core/posttrain/data
../../.venv/bin/python -m unittest tests.test_sample -v                    # unit tests, no network
SFTDATA_E2E=1 ../../.venv/bin/python -m unittest tests.test_sample -v      # + sample build, ~1 min, ~0.5 GB download
../../.venv/bin/python build.py --scale sample --out OUT --work WORK       # sample build by hand
```

The local tiktoken files are copied from `jobs/scale8/tiktoken` into `tiktoken_cache/` (gitignored).

## For RL (not built; SFT first)

The adapters can feed checkable tasks with little work, kept apart from SFT rows by prompt hash (the same
`_group_key` the validation split uses):
- maths with exact answers: Nemotron-PT-v1 math rows carry `metadata.expected_answer` (read in `nemo_pt.convert`,
  not yet emitted); decontaminate with `decontam_sft.Checker` and exclude every prompt hash in the SFT manifest;
- tool tasks with checkable calls: `practice` families `tool_choice` (gold tool and arguments in `meta`) and
  `calc_code` (gold number in `meta`), drawn with a seed different from `practice.SEED` and `SEED + 1`;
- unanswerable items: the `missing` / `none` / `search_twice_fail` modes give a gold "decline".
