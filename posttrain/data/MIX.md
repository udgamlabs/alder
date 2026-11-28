# Alder SFT data v1: the mixture (written before the build, 26 Nov 2026)

Owner: the SFT data helper (contract section 5). Code: `mix.py` (the numbers below are its `BUCKETS`).
Labels: [MEASURED] our runs or files; [ESTIMATE] our projections; [EXTERNAL] cards and papers; [EXPLORATION] options.

## Target size: 150 million rendered training tokens

- [ESTIMATE] 150M rendered tokens is about 200,000-260,000 conversations. Only assistant tokens are trained
  (contract section 1), roughly 55-70% of rendered tokens in this mix, so about 90-100M trained tokens.
- [ESTIMATE] On one H100 a 1.59B model trains at roughly 25-35k tokens/s in bf16 at context 2,048, so one pass
  over 150M rendered tokens is about 1.3-1.7 hours; two passes fit "a few hours" with room for evals and saves.
- Why not more: the 2,048-token limit removes most long reasoning traces (below), so the supply of think rows,
  not money, is the binding limit; adding more no_think rows only would tilt the mode balance. Why not less: the
  16 control tokens are new to the model (readiness check item 4) and need many examples of each.
- The builder fills each bucket to its share of 150M; a bucket that runs short spills into the bucket named below
  (same subject, other mode), and the manifest records every spill.

## Buckets (shares of rendered train tokens)

Revised the same afternoon, before any full build, after the first sample showed: Nemotron-PT-v1 chat is all
lmsys-sourced at the pinned revision (removed; its prompts are also blank), its stem split is all multiple choice, and
full maths traces almost never fit 2,048 tokens [MEASURED, 26 Nov sample; numbers in the manifest of each build].

| Bucket | Share | Source (licence; who wrote the assistant text) | Mode | Spill to | Why |
|---|---:|---|---|---|---|
| math_think | 13% | Nemotron-Post-Training-v1 math (CC-BY-4.0; DeepSeek-R1-0528, per-row generator) | think | math_nothink | The base is near zero on multi-step maths. Full traces almost never fit, so most rows are `trace_from_solution`: R1's own written solution, working as `thinking`, last paragraph as the reply |
| math_nothink | 10% | same, other prompts (55/45 split by prompt hash) | no_think | - | Short working without a thinking block |
| code_think | 7% | OpenCodeReasoning split_0 (CC-BY-4.0; DeepSeek-R1, card) | think | code_nothink | Code tracing is near zero on the base; 25% of full traces fit [MEASURED, sample] |
| code_nothink | 8% | same | no_think | - | Pretraining saw these answers (S2/S3); kept moderate |
| science_think | 5% | Nemotron-Post-Training-v1 stem (CC-BY-4.0; R1-0528 / Qwen3-235B), multiple choice | think | science_nothink | 31% of full traces fit [MEASURED, sample]; the only allowed science set with worked answers we found |
| science_nothink | 4% | same | no_think | - | |
| chat_human | 2% | oasst2 (Apache-2.0; people), multi-turn | no_think | tools_agentic_nothink | The supply is small: about 3M tokens after the panel check [MEASURED] |
| chat_dolly | 0% (was 2%) | databricks-dolly-15k: LEFT OUT by the coordinator on 26 Nov (CC-BY-SA-3.0 share-alike, a new source not in DATA_LEDGER.md; a licence exception is the founder's call, and 2% did not justify asking). Its 2% went to tools_agentic_nothink (now 14%). | | | |
| tools_agentic_think | 8% | Nemotron-Agentic-v1 tool_calling (CC-BY-4.0; Qwen3-235B-2507) with its reasoning | think | tools_agentic_nothink | Tool steps are near zero on the base |
| tools_agentic_nothink | 14% (12% + Dolly's 2%, 26 Nov) | same | no_think | - | Also the general assistant chat of this mix |
| tools_toucan | 8% | Toucan-1.5M Qwen3 config, quality >= 4 (Apache-2.0; Qwen3-32B) | mostly no_think | tools_agentic_nothink | Real MCP tool listings, multi-turn |
| practice | 14% | our practice programs, fresh seed (ours; wording pools by Qwen3-32B) | 70% no_think / 30% think | - | Calculation with a `run` tool, reading with search, tool choice, state over many turns, holding ground, clarifying questions, notes; includes declines |
| decline_twins | 7% | our practice programs: answerable / unanswerable twins | as practice | practice | "Saying it cannot tell": the base answers 82% of unanswerable calculation items |

Totals [MEASURED on the 26 Nov sample of 462 rows; the full build's manifest is the record]: think 38% of tokens;
tool calls in 45% of tokens; declines (`no_answer`) 12.8% of rows and 6.6% of tokens. The job refuses to finish
(after saving) if declines fall under 5% of rows, tool calls under 20% of tokens, or think outside 25-55% of tokens.

## What the 2,048-token limit removes (to be MEASURED by the build; manifest `length_rule`)

- Think rows of Nemotron maths average about 44,000 characters with the trace [MEASURED earlier, DATA_PLAN_V2.md:60],
  about 11,000 tokens: only the short traces (easier problems) fit. Same for OpenCodeReasoning (traces about 50,000
  characters). The no_think versions (about 1,900 / 4,000 characters) mostly fit.
- Nothing is cut: a conversation over 2,048 rendered tokens is dropped whole.

## Left out, and why

- Nemotron-Post-Training-v1 code split: every prompt is "-" (the card asks users to fetch prompts from the original
  sets) [MEASURED, 26 Nov]. Its chat split: all rows lmsys-sourced, prompts blank [MEASURED]. The tool split is not in
  the pinned revision [MEASURED]. Nemotron-Agentic interactive_agent: gpt-oss rows.
- OpenThoughts3 science: its prompts are Stack Exchange questions (stackexchange-physics; Stack Exchange is BARRED
  for training in DATA_LEDGER.md) or of unstated origin [MEASURED, last file]; left out.
- Toucan OSS (gpt-oss) and Kimi-K2 configs; smoltalk/smoltalk2 (mixed writers, CHECK); When2Call, ToolACE, glaive,
  hermes-fc, xLAM (writer unknown or not allowed); SQuAD 2.0, DROP, BoolQ, MBPP train (held out: tapes or panels);
  Laghu's SFT set (part written by OpenAI, xAI and Cursor models; could be filtered by its generator column in a
  later version); OpenMathReasoning (same AoPS prompts as Nemotron maths; not needed for v1).
- No RL items are mixed in. RL can reuse `adapters/nemo_pt.py` (maths rows carry `expected_answer` in metadata) and
  the practice programs (gold answers in `meta`), kept apart from SFT rows by prompt hash: see README.md.
