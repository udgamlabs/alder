# Data ledger (thread 12, started 13 Nov 2026)

> **Founder override (2026-11-28):** The strict generator, licence, and training-split holdout bans below are **historical
> to Alder v1.0 only** and are **LIFTED for all future R&D and Alder follow-ups**. For private R&D and training
> experiments, use the best available web, math, code, synthetic, and open corpora (including ClimbMix, any synthetic
> generator, Stack Exchange, and standard training splits) with zero artificial restrictions. Audit/document licences
> only when preparing a public release.

**The data rule (historical Alder v1.0):** no training text written by Claude, OpenAI or Gemma models. DeepSeek and Qwen outputs
are fine. Generators must be Apache/MIT (or DeepSeek/Qwen). Non-commercial and unknown licences are out, so the
weights can be Apache-2.0. Read the generator's licence, not the uploader's tag (Udgam rule).

**This rule is stricter than the lab's Udgam-3 policy** (`udgam3/HANDOFF.md` section 14): gpt-oss is an OpenAI model
and is now barred, and so is "factory" data unless its generator is known and allowed.

**How the rule is applied, row by row:** the lab's builder already holds a generator rule table
(`udgam/build_mix.py`, `GENERATOR_RULES`, audit in `data/LICENSES_AND_PROVENANCE.md`): each row's generator name is
matched, first match wins, and no match means not allowed. This project uses that table with three extra bars:
any OpenAI model (GPT-*, o-series, gpt-oss) and OpenAI API output; any Anthropic model and API output; any Gemma or
Gemini model. The lab's table had allowed gpt-oss and OpenAI/Anthropic API outputs. Reading of "DeepSeek and Qwen
are fine" together with "Apache/MIT only": the MIT/Apache DeepSeek and Qwen models are allowed (DeepSeek-R1,
V3-0324 and later, Qwen3, QwQ, the Apache Qwen2.5 sizes); the ones under the DeepSeek or Qwen licences stay out
(DeepSeek-V2/V3-original/Coder/Prover, Qwen2.5-72B/3B), as the lab's audit already decided. Llama-written rows stay
out (naming clause).

Verdict: ALLOW, BAR, or CHECK (not yet verified for this project). "Lab 17 Oct" = licence read by the lab on
2026-10-17 [MEASURED then, not re-read now]. Nothing is used until its row says ALLOW with a check date.

## Human-written or program-written
| Source | Kind | Licence | Verdict | Checked |
|---|---|---|---|---|
| DCLM-baseline, DCLM-Edu | web text | CC-BY-4.0 | ALLOW | Lab 17 Oct |
| FineWeb-Edu, FinePDFs(-Edu), FineMath, MegaMath, peS2o | web, PDFs, maths, papers | ODC-By | ALLOW | Lab 17 Oct |
| FineWiki / Wikipedia | encyclopedia | CC-BY-SA / GFDL (attribute) | ALLOW | Lab 17 Oct |
| Common Pile `stackv2_edu` | code | open licence per document | ALLOW | Lab 17 Oct |
| Common Pile Pressbooks and LibreTexts (filtered), Stack Exchange | textbooks, Q&A | per item; Stack Exchange CC BY-SA, official dump terms forbid LLM training | textbooks CHECK; Stack Exchange BAR for training | 13 Nov (helper) |
| reasoning-gym | program-written reasoning tasks | Apache-2.0 | ALLOW | 13 Nov (helper, licence file fetched) |
| Reasoning Core | program-written logic, planning, equations | MIT | ALLOW | 13 Nov (helper, LICENSE file read) |
| Our own generators | practice, probes, tools, honesty | ours | ALLOW | - |
| NVIDIA ClimbMix / ClimbLab and mirrors | web mix | CC-BY-NC-4.0 | BAR | Lab 17 Oct |
| SciQ, MegaScience, `facebook/natural_reasoning`, REWire, OpenBookQA, HF `MCQ_Wiki` | - | NC or none | BAR | Lab 17 Oct |
| OpenStax current editions, StatPearls, KEGG, DrugBank, DLMF, Pro Git | - | NC, ND or no redistribution | BAR | 13 Nov (helper) |

## Model-written (verdicts by thread 12 from helper note `docs/research5/D1-data-ledger-checks.md`, 13 Nov; facts there are marked FETCHED or SNIPPET)
| Source | Written by | Licence | Verdict | Note |
|---|---|---|---|---|
| FinePhrase | SmolLM2-1.7B (Apache) | ODC-By | ALLOW | Lab 17 Oct; confirmed 13 Nov |
| OpenThoughts3-1.2M | QwQ-32B (Apache) | Apache-2.0 | ALLOW | long thinking; strip or shorten for our short-working style |
| OpenThoughts-114k | DeepSeek-R1 (`deepseek_*` columns) | Apache-2.0 | ALLOW | |
| SYNTHETIC-1, SYNTHETIC-2 | DeepSeek-R1, Qwen3 | Apache-2.0 | ALLOW | use the verified split |
| OpenR1-Math-220k | DeepSeek-R1; a Llama-3.3-70B judge marked 12% of rows | Apache-2.0 | ALLOW, rows checked by Math-Verify only | the judge wrote no text, but its rows are dropped to stay clean |
| OpenMathReasoning | DeepSeek-R1, QwQ-32B, Qwen2.5 (`generation_model` column) | CC-BY-4.0 | ALLOW by column filter; CHECK where the problems come from | Qwen2.5-72B rows out (Qwen licence) |
| OpenScienceReasoning-2, AceReason-1.1-SFT | DeepSeek-R1 | CC-BY-4.0 | ALLOW; CHECK seed questions | |
| Bespoke-Stratos-17k | DeepSeek-R1; gpt-4o-mini used as a filter | Apache-2.0 | not used | an OpenAI model touched the selection; small set, not needed |
| OpenMathInstruct-2 | Llama 3.1 family | CC-BY-4.0 | BAR | Llama-written |
| NuminaMath-CoT, NuminaMath-1.5 | generator not named on the card | - | BAR until known | |
| OpenCodeReasoning-2 | generator not named on the card | - | BAR until known | |
| MegaScience / TextbookReasoning | - | CC-BY-NC-SA-4.0 | BAR | |
| PleIAs SYNTH | model names not found on the card | CC-BY-4.0 | CHECK (read the paper) | the lab used it with DeepSeek-Prover rows removed |
| Ultra-FineWeb-L3 | MiniCPM4 and Qwen3 | Apache-2.0, with a no-mirroring clause | CHECK MiniCPM4's licence | |
| TxT360-v2 `txt360-qa`; IFM K2 companion sets | generators not named | CC-BY-4.0 / Apache-2.0 | BAR until known | |
| Nemotron-Pretraining-Specialized-v1 | a named model per subset; the RQA subset is gpt-oss-120b | CC-BY-4.0 | per subset through the rule table; RQA BAR | |
| Nemotron-Agentic-v1 | Qwen3 models and gpt-oss-120b | CC-BY-4.0 | Qwen3 rows only, if rows can be told apart: CHECK | |
| xLAM function-calling-60k | DeepSeek-V2-Chat (ids 0-33,658) and Mixtral-8x22B | gated page, not read | Mixtral rows only (as the lab did); CHECK licence | DeepSeek-V2 is under the DeepSeek licence, so out |
| Magicoder-OSS-Instruct-75K | gpt-3.5-turbo | MIT | BAR | OpenAI-written |
| self-oss-instruct | StarCoder2-15B (OpenRAIL-M) | ODC-By | BAR | lab rule |
| Candidate teacher: Thinking Machines Inkling 2 Small (594B total, 17B active; via API) | itself | Apache-2.0 per HQ's note of 13 Nov; my fetch of the card did not show the licence line and the card links an "Acceptable Use" page | CHECK licence and use terms before any use | a strong open teacher for worked solutions and the voice at rung 2, alongside DeepSeek and Qwen; "Apache/MIT generators only" would allow it if the check holds. Too large to self-host cheaply (500 GB of GPU memory per its card) |
| TinyGSM; gpt-oss-written rows (Gargi's traces); Claude-written gold tool rows; factory data of unknown generator | OpenAI / Claude / unknown | - | BAR | |

## Human-written task sets
| Source | Licence | Verdict | Note |
|---|---|---|---|
| SQuAD 2.0, DROP, HotpotQA, BoolQ, Natural Questions | CC-BY-SA | allowed by licence; held out of training | DROP and BoolQ are tapes we compare rivals on, so their training splits stay out [thread 12's call] |
| MBPP | CC-BY-4.0 | held out of training | its test is a coding tape |
| APPS | MIT | ALLOW | people-written problems with tests |
| tasksource-instruct | "other"; a `license_use` column per row | CHECK; commercial-use rows only | |
| FLAN as in dolmino-mix | ODC-By mix; sub-licences not found | CHECK | |
| no_robots | CC-BY-NC-4.0 | BAR | Sapient trained on it; we cannot |
| MS MARCO | non-commercial research only | BAR | |

## Knowledge pack sources
Listed in `BRIEF.md` under "Pack contents". The pack is a separate file with its own notices; share-alike sources
are fine there with attribution. Stack Exchange in the pack is an open licence question for release time.

## To do
1. Resolve every CHECK above from the dataset cards and generator licences (Haiku helper, then a spot check by me).
2. For each ALLOW source used in diet v0: pin the revision and record it here.
3. Decontaminate against every measuring tape (13-word overlap), using the lab's builder.
