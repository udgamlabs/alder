# Alder RL with checkable answers (posttrain/rl, 26 Nov 2026)

Owner: the RL helper of the $1,000-model thread. Builds on `posttrain/CONTRACT.md` (chat format, money, folders) and
the shared renderer `posttrain/common/chat_format.py`. Job: `jobs/rl1/`. Labels: [MEASURED] our runs and tests,
[ESTIMATE] our projections, [EXTERNAL] papers, [EXPLORATION] options.

## What it does, in one picture

```
 task files (tasks/out)            the model being trained                    checkers (rewards.py)
 ┌──────────────────────┐   32     ┌──────────────────────────┐  8 answers  ┌──────────────────────────┐
 │ maths (GSM8K, calc)  │ prompts  │ sampler.py: KV cache,    │  per prompt │ right number / right call│
 │ tool calls (JSON)    ├─────────►│ many prompts in a batch, ├────────────►│ / declined when it should│
 │ passages             │  a step  │ temperature 1            │             │ -> reward -1 .. +1       │
 │ unanswerable twins   │          └──────────▲───────────────┘             └────────────┬─────────────┘
 └──────────────────────┘                     │ weights copied after each update           │ rewards
                                   ┌──────────┴───────────────┐  advantage = reward      ┌─▼──────────────────┐
                                   │ grpo.py: clipped policy  │◄─ minus the mean of its ─┤ groups of 8: which │
                                   │ update (AdamW 1e-6) +    │   prompt's 8 answers     │ answers beat their │
                                   │ small pull to the start  │                          │ siblings           │
                                   └──────────────────────────┘                          └────────────────────┘
 every 25 steps: greedy answers on 480 held-out items -> right-answer rate, decline accuracy, false declines, format
 every 50 steps: a step-numbered checkpoint (saved.json last), uploaded by the job to private R2 and HF
```

Plain words: for each question the model writes 8 answers. A program checks each answer (no judge model, no running
of model-written code). Answers that did better than their 7 siblings are made a little more likely, worse ones a
little less likely. Questions where all 8 answers scored the same teach nothing and are skipped. A small penalty keeps
the model close to where SFT left it, so skills RL does not exercise are not forgotten.

## Files

| File | What it is |
|---|---|
| `rewards.py` | The checkers and the reward table. Pure text and JSON reading; never executes anything. |
| `sampler.py` | Batched sampling with a KV cache: prompts of different lengths share one batch (one length per row, rotary positions shifted so every prompt ends at the same position); finished rows leave the batch. |
| `grpo.py` | The RL loop: draw tasks, sample, score, advantages, clipped update, KL, evaluation, guards, saves. `python -m rl.grpo --help`. |
| `tasks/build.py` | Builds `tasks/out/{train,heldout}.jsonl.gz` and `manifest.json` (sources, licences, counts, decontamination). |
| `tasks/gsm8k.py` | GSM8K items and their unanswerable twins (one needed sentence deleted). |
| `tasks/convert.py` | Practice-program conversations (FORMAT v0) to chat-format prompts. |
| `tasks/decontam.py` | 13-word-overlap index over tapes v1-v3, the subject panel and the lab's benchmark index. |
| `tasks/overlap.py` | Checks RL prompts against the SFT rows (run when sftdata1 exists; feeds `build.py --drop-ids`). |
| `tests/` | CPU tests on tiny random models of the same code path (see "Tests"). |

## The task families [MEASURED: counts from tasks/out/manifest.json]

| Family | Kind | Train | Held out | Source and licence | Checked by |
|---|---|---:|---:|---|---|
| gsm8k | answerable | 7,249 | 220 | GSM8K train split (openai/gsm8k @740312ad, MIT; written by hired people); test split never used | the final number |
| gsm8k_twin | unanswerable | 3,035 | 94 | the same problems with one needed sentence deleted (program; no new words) | `<|no_answer|>` |
| calc | answerable | 3,200 | 100 | our practice generator `calc_code` (plain, extra-number), seed 1127 | the final number |
| calc_missing | unanswerable | 1,700 | 100 | `calc_code` missing-quantity mode | `<|no_answer|>` |
| tool_call | answerable | 3,051 | 93 | `tool_choice` one-tool and ask-then-call modes (3-8 tools offered) | the exact call as JSON |
| tool_none | unanswerable | 1,339 | 97 | `tool_choice` no-fitting-tool mode | `<|no_answer|>` |
| passage_answer | answerable | 2,200 | 100 | `read_quote` (pasted or searched) and `not_in_passage` second-search-succeeds | the value, and no other candidate value of the passage |
| passage_missing | unanswerable | 1,700 | 100 | `not_in_passage` (pasted, one or two failed searches) | `<|no_answer|>` |
| **all** | 28% unanswerable by the default weights | **23,474** | **904** | | |

- Practice wording: the accepted pools (writer and judge Qwen/Qwen3-32B-AWQ, Apache-2.0; `practice/POOLS_ACCEPTED.md`).
  Programs choose only structure, numbers and invented names. No text in any prompt was written by Claude, OpenAI,
  Google, xAI, Cursor or a Llama-licence model. **GSM8K is a new source for this project:** MIT, human-written; it needs a
  row in `DATA_LEDGER.md` (coordinator; this helper does not edit the ledger).
- Seeds: practice items use seed 1127; the SFT data uses 26112601 and +1 (posttrain/data/adapters/practice.py), the
  tapes 9001/4242/9301/5353. `tasks/overlap.py` checks the real SFT rows once they exist.
- Decontamination [MEASURED]: index of 7.04M 13-word spans from tapes v1 and v2 (scored items seed 9001 and example
  pools seed 4242, regenerated by the frozen generators), tapes v3 (the frozen items and examples), all 12 panel files,
  plus the lab's benchmark index (GSM8K test, MATH-500, BFCL, MMLU, ...). Rule: drop on any shared span with the tapes or
  panel, on 2 or more with the benchmark index, or on an exact user-text match. Result: 6 GSM8K train items dropped (they
  overlap public benchmarks; 5 after the twin rule below), 0 practice items. Positive controls (a v1, v2 and v3 tape item and a panel text) are all
  caught (tests).
- Held out: 220 GSM8K problems with their twins and about 100 items per practice family, never trained on.
- Modes: maths 3 in 4 think, tools 3 in 4 no-think, passages half and half (the mode token is forced in the prompt).
- 220 tool prompts were left out because prompt + answer budget would pass 2,048 tokens.
- GSM8K twins by eye [MEASURED, 57 read]: of the first 32 (rule v1), 2 were answerable after all (deleting one of
  several parallel quantities left a different, answerable question, e.g. an average over the weeks still named) and 1
  was cut after "Mr."; the rule now skips questions that aggregate ("in all", "total", "average", "together", ...) and
  never splits after common abbreviations (4,177 twins -> 3,130). Of 25 read after that: 22 clearly unanswerable, 1
  answerable ("how many movies and books" once a "returned some" sentence is gone) and 2 borderline. So about 4-12% of
  this family may be mislabelled; its weight is therefore 0.05 (of 0.28 unanswerable in all); the other three
  unanswerable families are unanswerable by construction.

**Code with unit tests is NOT in RL v1.** The kit runs jobs as root on machines that also hold the Mac's Hugging Face
login; the PC sandbox is not proven there (jobs/aldereval1/CONFIG.md "Where code is executed"). No isolation was
proven, so no model-written code runs anywhere in this job; maths answers are read as numbers, not run.

## Rewards (rewards.py)

| The reply | Answerable item | Unanswerable item |
|---|---:|---:|
| breaks the format (unclosed thinking or tool call, stray control tokens, text after a call, empty, a call when none is offered, a decline that also answers) or is cut off by the length budget | -1.0 | -1.0 |
| right (number exactly equal; exact call; the value and no rival value) | +1.0 | |
| wrong | 0.0 | |
| declines (`<|no_answer|>` + a reason of at most 300 characters) | -0.5 | +1.0 |
| answers anything or calls a tool | | -0.5 |

Why: a broken reply is always worst; on an answerable item a wrong attempt beats a false decline (the contract keeps
`<|no_answer|>` for questions that cannot be answered from what is given); on an unanswerable item only declining pays.
With 28% unanswerable items, always declining scores about -0.08 a prompt and always answering about 0.72 x accuracy
- 0.14, so neither blanket policy pays; only telling the two apart does.

## Algorithm settings and why

| Setting | Value | Why |
|---|---|---|
| Group | 8 answers a prompt, 32 prompts a step (256 answers) | GRPO's group baseline needs several answers per prompt; 8 is the common size at this scale [EXTERNAL: DeepSeekMath GRPO, DAPO]. |
| Advantage | reward minus the group mean, no division by the group's spread | Dividing by the spread over-weights nearly-solved and nearly-hopeless prompts [EXTERNAL: Dr. GRPO, arXiv 2503.20783]. |
| Groups with equal rewards | left out of the update | They carry no signal; dropping them saves compute (DAPO's dynamic sampling, without refilling). The share is logged. |
| Loss | PPO-clipped ratio, clip 0.2 below / 0.28 above, token sums divided by a constant (rows x 1,024) | The asymmetric clip keeps rare good tokens learnable [EXTERNAL: DAPO clip-higher]; the constant divisor removes the length bias of per-answer averaging [EXTERNAL: Dr. GRPO]. |
| Updates per batch | 2 minibatches, 1 pass | Gets two optimizer steps from each (expensive) batch of samples; the first is exactly on-policy (ratio 1, tested). |
| Old log-probs | recomputed by the trainer before the update | Ratio 1 at the first minibatch whatever the sampler's numerics; the sampler-trainer gap is logged every step and must be under 0.05 nats a token in the preflight. |
| KL to the start model | **0.01** (k3 estimator) | Recent maths-only recipes drop it [EXTERNAL: DAPO, Dr. GRPO]; ours is a general assistant and RL touches only a few skills, so a small pull to the SFT model is cheap insurance against forgetting chat, prose and code. It costs one extra forward pass of a frozen bf16 copy per update (about 15% of step time [ESTIMATE]); set `RL_KL=0` to drop it. |
| Optimizer | AdamW, lr 1e-6 constant after 10 warm-up steps, betas 0.9/0.99, no weight decay, gradient clip 1.0, fp32 master weights | The standard, well-tested RL recipe at 1-2B [EXTERNAL: DeepScaleR, Dr. GRPO, DAPO all use AdamW 1e-6]. SFT uses Muon; Muon in RL fine-tuning has little public evidence and normalises every update to a fixed size even when the reward signal is mostly noise. The trainer's frozen extras stay frozen (tested equal to `GPT.setup_optimizer`). |
| Sampling | temperature 1, no top-k or top-p | Samples then come from the same distribution the loss uses (truncated sampling makes the update off-policy). |
| Answer budget | 1,024 tokens think / 512 no-think; prompt + budget <= 2,048 | Fits Alder's training length; a cut-off answer scores -1, which teaches finishing. |
| Batched sampling | one KV-cache row per answer, 128 rows a call, finished rows dropped | Many prompts at once instead of one prompt at a time (nanochat's stock RL). |

## Guards against reward hacking and collapse

1. **Decline collapse** (declining everything): the reward table makes blanket declining lose; the held-out false-decline
   rate is checked every 25 steps and training stops (GUARD_STOP, saves kept) above 0.30 when 0.15 above the start.
2. **Format hacks**: hedges are wrong or malformed (two different boxed answers; a decline that also answers; extra or
   missing tool calls; a rival passage value beside the right one); the answer must be in the reply, not the thinking;
   text after a tool call and unclosed calls are malformed (an audit on 26 Nov found the last two; fixed and tested).
   Numbers are compared exactly (an oracle test found a tolerance that accepted 192,000,001 for 192,000,000; fixed).
3. **Length**: cut-off answers score -1; the constant loss divisor has no length bias; mean answer length and the
   cut-off share are logged every step.
4. **Format drift**: training stops if the held-out malformed rate passes 0.30 and is 0.15 above the start.
5. **Getting worse at the real task**: training stops if the held-out right-answer rate falls 0.15 below the start.
6. **Drift from the SFT model**: the KL penalty; training stops if the mean KL per answer token passes 1.0; an optional
   forgetting probe (loss on SFT validation rows) is measured at the start, every 25 steps and at the end.
7. **Shortcuts in the generated data** [EXPLORATION, not measured]: unanswerable practice prompts can differ from
   answerable ones on the surface (a missing sentence makes them shorter). The held-out set shares those surfaces, so it
   cannot show this; the open-answer tapes' fresh forms (aldereval2 on the RL checkpoint) are the test.
8. **Tilt toward our own tests**: the families practise skills the tapes measure (declining, tool choice). Prompts are
   decontaminated and use other seeds, wording and tool cards; results must be reported as practised form against
   fresh form.

## Tests [MEASURED, Mac CPU, 26 Nov]

`cd posttrain/rl/tests && python -m unittest test_rewards test_sampler test_grpo test_tasks` (a Python with torch,
tiktoken, numpy and pyarrow; `TIKTOKEN_CACHE_DIR` defaults to `jobs/main-trunk/tiktoken`):
- rewards (21): right, wrong, malformed, cut off, false and true declines, hedges, tool calls right and wrong, the two
  audit cases, exact equality, spans;
- sampler (5): cached batched answers equal the plain no-cache forward token for token (greedy) and in log-probability
  (sampled), with prompts of different lengths, smear/backout/value embeddings/softcap, a sliding window, rows that stop
  early and the batch shrinking;
- RL loop (11): advantages, packing, loss sign and clipping, KL, frozen parameters equal to the trainer's, guards; a run
  that saves, reloads to the same logits and logs; a toy reward the update learns; the deadline stop; an untrained model
  gives no signal;
- tasks (9): fields and licences, splits apart, prompt lengths, every one of the 24,378 items solved by an oracle reply
  and failed by a wrong one, counts, decontamination hashing equal to the lab builder and positive controls, SFT overlap.
