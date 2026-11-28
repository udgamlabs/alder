# Diet v0: the data sample for rung 1 (thread 12, 13 Nov 2026; a first guess, to be tested, not a finding)

About 2.0B tokens (counted with the lab's `tokenizer_v1` for quotas only), one phase, rendered in `FORMAT.md` v0.
Only sources marked ALLOW in `DATA_LEDGER.md`; rows filtered by generator through the lab's rule table plus this
project's three bars (OpenAI incl. gpt-oss, Anthropic, Gemma/Gemini). Revisions pinned in the manifest.

| Share | Bucket | Sources |
|---|---|---|
| 22% | web | DCLM-Edu (`edu_int_score` >= 3) 11%, FineWeb-Edu 11% |
| 3% | long documents | FinePDFs-Edu |
| 3% | encyclopedia | FineWiki-en |
| 7% | code | Common Pile `stackv2_edu`, Python first, permissive licences only |
| 10% | explanations shaped as questions and answers | FinePhrase faq and tutorial (SmolLM2-1.7B) |
| 14% | maths, worked | OpenMathReasoning (DeepSeek-R1 and QwQ-32B rows) 10%, OpenR1-Math-220k (Math-Verify rows only) 4% |
| 14% | reasoning, worked | OpenThoughts3 (QwQ-32B) 8%, SYNTHETIC-2 verified split 6% |
| 5% | science, worked | OpenScienceReasoning-2 (DeepSeek-R1) |
| 2% | code problems with solutions | APPS train (people-written) |
| 10% | program-written reasoning | Reasoning Core (procedural-pile) 10% (was reasoning-gym 6% + Reasoning Core 4%; see note of 13 Nov) |
| 10% | our own practice programs | calc by code, reading with a quote, unanswerable, tool choice, state over turns, pushback, planted instructions, recall. Wording from DeepSeek/Qwen template pools, never from Claude. Until those pools exist this share goes to Reasoning Core. |

Web, documents, encyclopedia and code: 35%. Questions with worked answers: 45%. Program-written practice: 20%
(the 2% reserved for the model's own voice is folded in here until a voice set exists).

## Rendering
- Plain documents: `<|bos|>` then the text.
- Question and worked answer: `<|bos|><|user|>question<|end|>\n<|assistant|>working and answer<|end|>`.
- Long private thinking (`<think>` blocks and the like) is removed; the worked solution after it is kept. A row
  whose answer has no working left is still kept (direct answer).
- Our practice programs emit full FORMAT v0 conversations, calls and results included.

## Held out
- Neutral text for bits per byte, never trained on: 20 MB each of web (DCLM-Edu), code and worked-answer text.
- 13-word decontamination against the public tests we will read rivals on (GSM8K, MATH, MMLU, ARC, HellaSwag,
  WinoGrande, DROP, BoolQ, MBPP, HumanEval), with the lab's `decontam.py`.
- The measuring tapes are program-made with their own templates and names, and share nothing with training.

## Not in v0
Tool episodes of several steps, search over the real pack, the model's voice, honesty doses, long-window tasks.
They enter at rung 2.

## Change note (13 Nov 2026, thread 12)
reasoning-gym is dropped from v0 and its 6% goes to Reasoning Core's procedural-pile (now 10%). The build runs on a
rented machine whose env pack (posttrain-v1) has no reasoning-gym, kit machines cannot install packages, and the
package cannot be vendored with the pack alone: importing it loads every task family, which needs matplotlib,
drawsvg and the compiled pycosat. The pre-generated copy on HF (`reasoning-core/reasoning-gym`) has no licence on its
card. Practice programs: 8% of the 10% row is practice and 2% is the model's voice; while no voice set exists the
2% goes to Reasoning Core, and while no practice rows are usable for training (real DeepSeek/Qwen pools) the whole
10% goes to Reasoning Core. Program-written share stays 20%. Builder: `data/build_diet.py`; job: `jobs/rc-data0/`.

## Built, 13 Nov 2026 (run rc-data0, 28 minutes on a rented 12-CPU machine, about $0.24) [MEASURED]
Private dataset `udgamlabs/rc-diet-v0`: 37 training shards plus validation, 3.23M rows, 1.82B training tokens
(tokenizer_v1 count), 2.56 GB; held-out web, code and worked text, 20 MB each; the trainer's own reader accepts every
shard. Built WITHOUT our practice rows (pools not yet accepted): that share went to Reasoning Core.

| Source | Planned | Actual |
|---|---|---|
| DCLM-Edu | 11% | 12.0% |
| FineWeb-Edu | 11% | 12.0% |
| FinePDFs-Edu | 3% | 3.3% |
| FineWiki | 3% | 3.3% |
| Stack-Edu code | 7% | 7.6% |
| FinePhrase faq / tutorial | 5% / 5% | 5.5% / 5.5% |
| OpenMathReasoning | 10% | 10.8% |
| OpenR1-Math | 4% | 1.5% (source ran out: only rows that passed Math-Verify are kept) |
| OpenThoughts3 | 8% | 8.0% |
| SYNTHETIC-2 verified | 6% | 2.8% (source ran out) |
| OpenScienceReasoning-2 | 5% | 5.5% |
| APPS | 2% | 0.6% (source ran out) |
| Reasoning Core (with the practice and voice shares) | 20% | 21.8% |

The job's own success test reads "false" only because OpenR1-Math and SYNTHETIC-2 are more than 2 points under plan.
Web, documents, encyclopedia and code: 38%. Worked answers: 40%. Program-written: 22%.

## Practice v0 added, 14 Nov 2026 [MEASURED]
`data/practice_v0_00000..00004.parquet` in `udgamlabs/rc-diet-v0`: 500,000 conversations, 629.7 MB of text (149 MB as
parquet), from the accepted pools (`../practice/POOLS_ACCEPTED.md`), built on the Mac in 55 s by
`make_practice_shards.py` (seed 20261114); every row passes the format check. The training shards are unchanged: a
run mixes these in at 8% of training bytes itself (`../jobs/rc-b1/CONFIG.md`). Shares by bytes: tool_choice 27.9%,
notes 18.5%, state_turns 16.1%, read_quote 10.1%, calc_code 9.0%, not_in_passage 7.7%, planted 6.9%, pushback 1.9%,
ask_clarify 1.9% (by rows: `../practice/config.py`, a first guess; pushback and ask_clarify conversations are short).
Hashes and counts: `practice_v0_meta.json`.

