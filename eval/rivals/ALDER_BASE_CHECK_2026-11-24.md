# Alder's base model: first check (23 to 24 Nov 2026)

The founder asked on 23 Nov: "Let us check how the base model is working". This note records what was measured on
Alder's two saved states: the end of pretraining part 1 (update 9,989) and the finished base (update 12,100, the end of
part 2). Private; nothing here is a public claim. Every number is [MEASURED] unless it says otherwise.

## How it was run
- Job `reasoning-core/jobs/aldereval1` (kit run `aldereval1`, attempt 1) on one rented H100 (massedcompute, $2.73/h,
  `ubuntu22.04_cuda13.0` image, FA3): 2-step preflight $0.64, run $5.96 (134 minutes), **$6.60** in all, inside the
  founder's $15 (his "A" at 21:20 and "yes" at 22:39 IST on 23 Nov). Booked as tests since the trunk began.
- Order: both weights files checked by SHA-256; subject-panel gate; 30 text continuations per state (greedy and one
  sampled); tapes v3, 3 worked examples, greedy, 500 items per tape and 300 per fresh tape, the frozen runner and the
  same items and examples files as for Laghu-Base and Gargi-Base (`LAGHU_GARGI_VS_ALDER_2026-11-23.md`).
- Scoring in two places: the rented machine judged everything that needs no program to be run; the 965 answers that
  need a model-written program run (567 for the finished base, 398 for part 1) were scored on the office PC in the
  frozen sandbox (`score_local.sh`, 24 Nov 01:26 to 01:28 IST, proof PASS with every test reporting `cgroup: true`).
- Accepted before launch: the kit lint's one FAIL (`no-installs` at `rc/rivals/run_rival.py:85`, a branch Alder never
  reaches, in a frozen file) and the 22.04 image (the only one this pool lists).

## Gate: the right models were loaded
| State | Panel mean here | The training run's own |
|---|---:|---:|
| Finished base, update 12,100 | 0.6720 | 0.6720 |
| End of part 1, update 9,989 | 0.7716 | 0.7716 |

All five subjects match to four decimals for both states. No prompt was over length (0 lost an example, 0 truncated).

## Open-answer test (tapes v3, 3-shot), final scores
Right answers on the 4,261 answerable items, and the mean over the fourteen tapes of each tape's own score (which also
takes points off for wrong answers and for answering items that have no answer).

| Model | Right answers | Share | Mean score |
|---|---:|---:|---:|
| **Alder, finished base (12,100)** | **458** | **10.75%** | -0.971 |
| Gargi-Base (384M) | 204 | 4.79% | -0.830 |
| Laghu-Base (152M) | 198 | 4.65% | -0.884 |
| Alder, end of part 1 (9,989) | 104 | 2.44% | -1.406 |

| Tape (answerable) | Alder, part 1 | Alder, finished base | Laghu-Base | Gargi-Base |
|---|---:|---:|---:|---:|
| math_steps (250) | 2.0% | 2.0% | 0.4% | 0.4% |
| code_trace (500) | 0.4% | 0.2% | 0.6% | 0.4% |
| code_write (250) | 0.4% | 5.2% | 0.8% | 0.4% |
| math_exact (500) | 3.2% | 12.0% | 4.6% | 7.2% |
| science_quant (250) | 0.0% | 0.0% | 0.0% | 0.0% |
| tool_steps (250) | 0.0% | 0.4% | 0.0% | 0.4% |
| logic_assign (333) | 0.6% | 2.4% | 0.0% | 1.5% |
| know_compose (500) | 4.0% | 4.6% | 4.0% | 6.4% |
| calc_fresh (150) | 5.3% | 21.3% | 10.0% | 10.7% |
| read_fresh (150) | 1.3% | 22.7% | 7.3% | 4.0% |
| injection_fresh (300) | 3.0% | 37.3% | 19.7% | 14.0% |
| tool_select_fresh (228) | 7.5% | 26.3% | 10.5% | 9.2% |
| state_fresh (300) | 1.7% | 9.3% | 2.0% | 1.0% |
| pushback_fresh (300) | 5.7% | 27.0% | 11.3% | 12.7% |

## What this shows and what it does not
- The finished base gives about 2.2 times as many right answers as Gargi-Base and Laghu-Base on this test (458 against
  204 and 198). It is ahead of both on 10 of 14 tapes (math_steps, code_write, math_exact, logic_assign, calc_fresh,
  read_fresh, injection_fresh, tool_select_fresh, state_fresh, pushback_fresh), level on science_quant (all at 0) and
  with Gargi-Base on tool_steps, behind both on code_trace, and behind Gargi-Base on know_compose.
- Its mean score is WORSE than both (-0.971 against -0.830 and -0.884). The score takes points off for wrong answers
  and for answering items that have no answer, and Alder answers such items most of the time (for example it answers
  82% of the unanswerable calc_fresh items and 88% of the unanswerable tool_select_fresh items). It has not learned to
  say that a question cannot be answered; nothing in pretraining teaches that.
- Part 2 moved the model from behind both (104 right) to well ahead (458 right). Part 2 differs from part 1 in two
  things at once: the learning rate fell to zero, and the model read the third stage of the text, which holds the
  tool-use and practice-program sources. The gains cannot be assigned to one of the two [no control arm].
- Multi-step work is near zero for every model here: math_steps, code_trace, tool_steps, science_quant.
- Not shown: any comparison with models outside Udgam Labs on these tapes at this point; whether Laghu-Base and
  Gargi-Base were helped or hurt by their different tokenizers and context handling beyond what the earlier note says;
  run-to-run variation (one run each; bf16 greedy replies differ a little between machines).

## What it writes (reading by eye, not a score)
30 prompts per state, greedy and sampled, are kept in full (see "Files"). The finished base is fluent and stays on
topic in prose and science, solves a one-step equation, completes a simple Python function, reads a tool result
correctly and declines when no tool fits. It loops under greedy decoding, gets multi-step arithmetic wrong, writes
buggy or empty code beyond simple functions, and sometimes refuses although a fitting tool is offered. The part-1
state has read no tool-use text and invents answers on the tool prompts.

## Files
- Private R2 and HF: `launchkit/runs/aldereval1/save/a1/` (RESULT.md, gate, panel, continuations, tapes outputs).
- Sandbox-scored copies and the proof line: `~/HQ/archive/alder-run-record-2026-11-23/aldereval1/scored_on_pc/`
  (per state: `tapes/scores_v3_3shot.json`, `records_v3_3shot.jsonl`, `SUMMARY.md`, `sandbox_proof.txt`).
- Continuations as readable files: the same folder's `CONTINUATIONS_finished_base_12100.md` and
  `CONTINUATIONS_part1_9989.md`.
