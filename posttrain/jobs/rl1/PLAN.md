# rl1 · objective, success test, cost, coordinator steps · 26 Nov 2026

PREPARED, NOT APPROVED, NOT LAUNCHED. It needs an sft1 save to start from. What runs: CONFIG.md. Method:
`posttrain/rl/README.md`.

## Objective
Teach Alder's SFT model, with rewards a program can check, to (1) work multi-step maths to an exact answer, (2) make the
exact tool call a request needs, (3) answer from a passage without picking a rival value, and above all (4) decline with
`<|no_answer|>` when the question cannot be answered from what is given, without declining answerable ones. The base's
measured weak spots (rivals/ALDER_BASE_CHECK_2026-11-24.md): it answers 82% of unanswerable calc_fresh items and 88% of
unanswerable tool_select_fresh items; multi-step maths and tool steps are near zero.

## Success test (written before any run; `verdict.py` computes it)
On the full held-out task set (904 items in 8 families, never trained on, greedy), the last step against step 0 (the
SFT checkpoint), pooled over families:
- **S1** decline accuracy on unanswerable items +0.20 or more, or 0.70 or more;
- **S2** right-answer rate on answerable items not down by more than 0.02, and on gsm8k up by 0.05 or more;
- **S3** false-decline rate on answerable items 0.10 or less, and at most 0.05 above the start;
- **S4** malformed (broken or cut-off) replies 0.05 or less.
PASS = all four. Reported beside it: every family, tool-call right rate, the forgetting probe, and per family a paired
count (wrong->right, right->wrong) with a sign-test p-value. Noise [ESTIMATE]: about 400 answerable and 400 unanswerable
items pooled give a standard error near 0.025 a rate; gsm8k alone (220 items) near 0.033, so S2's gsm8k part is about one
standard error and is read with its paired p-value.
**The claim-level test is separate**: the open-answer tapes v3 in chat format (aldereval2, the chat-evaluation helper's
job) on the chosen RL save against the SFT save, reported as practised form against fresh form.

## Steps (`run_rl.py`)
fetch and SHA-256 checks -> FA3 check -> load (fp32 policy, bf16 sampler, bf16 reference) -> full held-out evaluation
-> 400 RL steps (32 prompts x 8 answers; held-out subset every 25 with the guards; saves every 50) -> save -> full held-out
evaluation -> verdict -> uploads verified -> `kit done`. Saves kept: steps 50, 100, ..., 400 (8 x 6.36 GB = about 51 GB
in private HF and R2; never pruned or overwritten). The guards stop early (GUARD_STOP, saves kept) on a decline
collapse, a format collapse, right answers falling 0.15, or KL above 1.0 a token.

## Time and cost [ESTIMATE unless marked]
| Piece | Minutes | Basis |
|---|---:|---|
| Creation to READY | 3-6 | aldereval1: 3.4 min on 7 starts [MEASURED] |
| Fetch 6.36 GB + hash, load | 5 | sft1/aldereval1 pickup rates |
| Start evaluations (904 + 480 items, greedy) | 3 | about 7 sampling calls of 128 rows |
| 400 steps at about 60 s (45 s sampling: 2-3 calls of 128 rows, up to 1,024 tokens at about 15 ms a decode step; 12 s update: about 180K answer tokens, forward and backward plus the old-policy and reference forwards; 3 s evaluation share) | 400 | from the model's FLOPs and memory traffic, not measured; the preflight measures it |
| 8 saves (torch.save 6.4 GB each; uploads run beside training) | 8 | |
| Final evaluation, last uploads with read-back | 10 | |
| **Expected run** | **about 430 = $23.7 at $3.30/h** ($19.6 at massedcompute's $2.73 [MEASURED 23 Nov]) | |
| **Run ceiling** `max_min` 540: 3.30 x (540 + 10) / 60 | **$30.25** | at 80 s a step the deadline stops it near step 330: PARTIAL, saves kept |
| Preflight: fetch, load, 2 small evaluations, 2 real-size steps, save, upload with read-back, reload | about 25 = $1.4 | |
| **Preflight ceiling** `max_min` 45: 3.30 x (45 + 10) / 60 | **$3.03** | |
| **Both, ceiling** | **$33.28** | inside the $60-115 RL line (contract section 4); above $5, so it needs the founder's go |

If the preflight shows a step much slower than 60 s, either accept a PARTIAL run (the deadline stop keeps every save)
or lower `RL_STEPS` before approval. If the curve is still rising at step 400, a second run can continue from the last
save (CONFIG.md "Resume") inside the same budget line.

## Coordinator, in order (from `training/`)
0. sft1 finished and its chat-format test (aldereval2) has picked the save to start from.
1. `git -C reasoning-core status --short posttrain/rl posttrain/common` shows nothing, then `sh reasoning-core/jobs/rl1/stage.sh`
2. `ops/launchkit/.venv/bin/python reasoning-core/jobs/rl1/mirror.py --run rl1 --dry-run` (add `--attempt A --step S` for a
   save other than sft1's last; `--probe-prefix none` to leave out the forgetting probe) -> writes `inputs.json`; commit it
3. `... mirror.py --run rl1 --mode preflight --copy`, then `... mirror.py --run rl1 --copy` (same arguments as step 2)
4. `ops/launchkit/.venv/bin/python ops/launchkit/lint/lint_job.py reasoning-core/jobs/rl1`
5. Founder's go for this exact config, then `ops/launchkit/.venv/bin/python ops/launchkit/approve.py reasoning-core/jobs/rl1 --modes preflight,run --max-usd 33.28`
6. `ops/launchkit/.venv/bin/python ops/launchkit/preflight.py reasoning-core/jobs/rl1`, then read
   `launchkit/runs/rl1-pf/save/a<n>/out/RESULT.md`: PREFLIGHT_PASS, `projection.seconds_per_step`, `peak_gb`,
   `behaviour_gap_max`, and the two steps' `informative_groups` and `informative_by_family` in `train_log.jsonl` (the
   share of prompts whose 8 answers differed: below 0.2 overall means most tasks are too easy or too hard for this
   checkpoint, so say so before the run; a family near 0 can get less weight through `RL_FAMILY_WEIGHTS`, a JSON
   object of family -> weight, which is a config change and needs the go again)
7. `ops/launchkit/.venv/bin/python ops/launchkit/launch.py reasoning-core/jobs/rl1`
8. Read `a<n>/out/RESULT.md` (verdict, family table, paired counts) and `eval_log.jsonl` (the curve); pick the save; run
   the tapes in chat format on it (aldereval2) against the SFT save
9. Log the spend in SPEND.md and the registry; add GSM8K (MIT, openai/gsm8k @740312ad, human-written) to DATA_LEDGER.md

## Tested on 26 Nov (Mac, CPU, tiny random models of Alder's code path; no real weights, no GPU) [MEASURED]
- `posttrain/rl/tests`: 46 of 46 pass (rewards 21, sampler 5, RL loop 11, tasks 9). See posttrain/rl/README.md "Tests".
- `jobs/rl1/tests/test_job.py`: 6 of 6 pass: the whole job with a stand-in kit (2 saves, each model + meta + ready.json
  saved --final, logs and evaluations uploaded, beats rising, `kit done`), a preflight that passes, a preflight with no
  reward signal that fails and never calls `kit done`, a changed weights hash refused, the deadline stop (PARTIAL with
  its save uploaded and `kit done`), and no storage or HF key in the trainer's environment.
- **Not tested:** anything on a GPU (bf16, FA3's cached attention with one length per row, memory, speed), the real
  weights, an SFT checkpoint (none exists yet), the download on a machine, `mirror.py` against real storage (it has
  nothing to find until sft1 saves). The preflight is the first test of all of these.
