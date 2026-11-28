# sft1 · plan, sizing, success test, coordinator steps · 26 Nov 2026

PREPARED, NOT APPROVED, NOT LAUNCHED. Every paid step needs the coordinator's approval and, above $5, the founder's go
for this exact config (contract section 4). Labels: [MEASURED], [ESTIMATE], [EXTERNAL].

## Objective
One SFT pass of the finished base (update 12,100) on the SFT data set in Alder's chat format, on one H100: a chat model
that uses the control tokens, both modes, tool calls and declines, ready for tomorrow's chat-format test (aldereval2) and
RL (rl1), which read its final save at `launchkit/runs/sft1/save/a<n>/ckpt/step_<s>/` (with `ready.json`).

## Success test (fixed here before any paid run; code `verdict.py`, tested)
Run mode, in order: **INVALID** if the loaded base misses its own panel numbers (`gate.json`, 0.001 bits per byte;
nothing is trained); **UNSTABLE** on a non-finite loss or gradient; **PARTIAL** if stopped before the planned end (the
last verified save is kept, not judged); otherwise seven checks (C3, C4, C6 changed and C7 added on 26 Nov after the
independent API review, `posttrain/reviews/2026-11-26-sft-code-review-opus55.md`, before any paid SFT run):

| | Check | Holds when |
|---|---|---|
| C1 | complete | every planned update ran (a deadline replanning, if any, is recorded) |
| C2 | saved | the final weights, meta and ready.json verified in R2 and HF |
| C3 | learned | held-out validation loss on the ordinary text tokens of the trained replies (control tokens left out: at update 0 each costs at least ln 50,256 nats, so learning the format alone would move the all-token loss by about 0.05-0.1) at the end at least 0.10 nats below update 0, and within 0.02 of the best evaluation (no late rise); the all-token loss is reported beside it |
| C4 | format | at least 80% of the 11 fixed samples at the end (9 of 11) in format: ended with `<|im_end|>`, the forced mode, a closed thinking block (`</think>`) in think mode, a non-empty answer (text, a valid tool call, or a decline with a reason), no stray control tokens. At the final evaluation, prompts that may think (forced think, or free) get 1,536 new tokens (think-mode code replies in the data run to about 1,050 tokens, median); replies cut by the length limit count as failures and are reported separately |
| C5 | forgetting | the base's 12-file held-out panel, mean bits per byte, at most 0.05 above its start value |
| C6 | no leak | packing puts several conversations in one row with full attention. At the end, 48 held-out conversations scored after another held-out conversation versus alone: mean loss change within +/-0.05 nats (both ways: a large fall would mean the packed validation loss flatters inference, which is the alone case; both losses are reported), the mode token's top choice changed in at most 10% of pairs, and `<|tool_call|>` becoming a top choice after a tool conversation in at most 10% of up to 48 tool pairs |

| C7 | data used | (soft) at least 90% of the training set's trained tokens were in the updates that ran, and no deadline replanning |

**PASS** = all seven. **FLAGGED** = C1-C4 hold and the only misses are C5 between +0.05 and +0.10 (compare the 50%
milestone before using the final), C6 (usable; v2 should mask attention at conversation boundaries) and/or C7 (usable,
not the planned recipe). **FAIL**
otherwise (the failing checks are named). Recorded, not judged: content checks of the samples
(right number, the tool name, `<|no_answer|>` on the unanswerable prompt, ...), validation loss by mode and by tag, the
control-token rows before and after, speed and memory. A PASS says the mechanics and the format work and the model did
not forget much; how good the chat model is, is aldereval2's question tomorrow.

## Sizing [ESTIMATE unless marked]

Speed: one H100 trains option-a at about 33,800 tokens a second (lrprobe1: 61.9 s per 2,097,152-token update, 8 x 2,048
rows, fp32 master weights, FA3, compiled) [MEASURED, scaleway]. sft1 runs the same model, rows and precision with its own
loop, so 524,288-token updates take about 15.5 s. massedcompute's H100 is the PCIe card (aldereval1, 23 Nov) [MEASURED];
its health matmul figure (440 TFLOPS) is close to scaleway's (395-444) [MEASURED, kit scorecard], so the same speed is
expected; the deadlines below also hold at 25,000 tokens a second.

Fixed time around the training, run mode: creation to READY 4 min (massedcompute median 4.0, scaleway 3.4) [MEASURED];
weights and data fetched and hashed 3; data rendered and packed 2; load and panel gate 3 (the panel took 123 s on this
card [MEASURED, aldereval1]); compiling and the first update 2 (lrprobe1: 113 s [MEASURED]); 6 evaluations (validation
256 rows + 11 samples) 7; the 50% milestone (panel, local save; its upload runs during training) 4; the end (panel, local
save, the 6.36 GB upload to both stores with full read-back, evidence, done) 15. About **40 min**.

| Training tokens (token positions; updates of 524,288) | Training at 33,800 tok/s | Expected total | at $2.73/h | at $3.30/h | At 25,000 tok/s | `max_min` | Ceiling = 3.30 x (max_min + 10) / 60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100M (190 updates) | 49 min | 89 min | $4.05 | $4.90 | 106 min | 125 | $7.43 |
| **150M rendered = the data helper's target, one epoch (about 300 updates, 158M positions) — recommended** | **78 min** | **118 min** | **$5.37** | **$6.49** | **145 min** | **195 (as set)** | **$11.28** |
| 150M, two epochs (about 600 updates) | 156 min | 196 min | $8.92 | $10.78 | 250 min | 270 | $15.40 |
| 200M (382 updates; the job's cap) | 99 min | 139 min | $6.32 | $7.65 | 174 min | 195 | $11.28 |
| 400M (763 updates) | 197 min | 237 min | $10.78 | $13.04 | 307 min | 325 | $18.43 |
| Preflight (2 updates, real weights and data, one 6.36 GB save) | 1 min | about 29 min | $1.32 | $1.60 | | 60 | $3.85 |

job.json is set for 200M (`SFT_MAX_STEPS` 382, `max_min` 195). For another size change both together. If the data set
is smaller, the run takes one epoch of what there is (updates = training rows / 256; rows are about rendered tokens /
(2,049 x 0.95) [ESTIMATE of the packing fill; the tiny test packs at 0.93 with very short rows]) and finishes sooner.

**Recommendation: one epoch of the data set for v1 tonight**, which job.json gives as set (`SFT_EPOCHS` 1, the cap of
382 updates = 200M positions only binds if the data is larger). The data helper targets 150M rendered training tokens
(`posttrain/data/MIX.md`: about 200,000-260,000 conversations, 55-70% of tokens trained [their ESTIMATE]), so about 300
updates, 78 minutes of training, about 2 hours in all and $5.4-6.5 (ceiling $11.28) of the contract's $25-45 for SFT: a
result tonight, the chat test tomorrow morning, RL after. Each conversation once: v1's evaluations (validation loss by
mode and tag, the samples, the panel, the leak check) then show whether a second epoch (about 4 hours in all, $9-11,
ceiling $15.40, `SFT_EPOCHS` 2 with `max_min` 270) or other settings are worth it. The two choices the preflight cannot
test (the rate, 0.3 x base; the control-row start) are read from v1. Approval for v1: preflight + run ceilings =
**$15.13**.

An 8-card version is not needed: 400M tokens fit one card in about 4 hours. Eight cards (about 432,000 tokens a second,
54,000 a card [MEASURED in the main run]) would train 400M in about 15 minutes but keep the same 40 minutes of fixed time
at about 8x the hourly price (about $22 at $24/h), and need a distributed version of the loop (rank-sharded rows, the
optimizer's distributed path, rank-0 saves) and its own rehearsal. Worth it only above roughly 1B tokens. Not built.

## Coordinator steps, in order (from `udgam/lab/training/`)
1. `sh reasoning-core/jobs/sft1/stage.sh` (copies the frozen trainer, shim, tiktoken, panel and the committed
   posttrain code; refuses an approved folder or uncommitted posttrain changes).
2. When the data helper's attempt is finished: set `SFT_DATA_PREFIX` in `job.json` to it (e.g.
   `launchkit/runs/sftdata1/save/a1/out`); for a size other than 200M, set `SFT_MAX_STEPS` and `max_min` from the table.
3. `ops/launchkit/.venv/bin/python reasoning-core/jobs/sft1/mirror.py --run sft1 --dry-run` (reads only; prints every
   file with size and SHA-256 and the train / validation counts; writes `inputs.json`). Stops with "no SFT data
   manifest" if the data is not there yet.
4. `... mirror.py --run sft1 --copy`, then `... mirror.py --run sft1 --mode preflight --copy` (into `sft1-pf`).
5. `ops/launchkit/.venv/bin/python ops/launchkit/lint/lint_job.py reasoning-core/jobs/sft1` (26 Nov: 0 FAIL, 1 WARN
   `providers`, Shadeform only, as aldereval1).
6. Commit `job.json` and `inputs.json`, push. (Optional re-check, about 30 s: `cd reasoning-core/jobs/sft1/tests &&
   <python with torch> -m unittest test_job`.)
7. Founder's go for this exact config, then `ops/launchkit/.venv/bin/python ops/launchkit/approve.py
   reasoning-core/jobs/sft1 --modes preflight,run --max-usd 15.13 --go "<his words>"`.
8. `ops/launchkit/.venv/bin/python ops/launchkit/preflight.py reasoning-core/jobs/sft1`. PASS needs the kit's PASS (DONE,
   2 of 2 steps, peak at most 68 GB, saves verified) and in the job log `panel_gate ok=True` and `VERDICT
   PREFLIGHT_PASS` (its marks: 2 updates, gate, token-row report, samples before and after, the leak check run on 8
   pairs, the final save verified). Read before launching: `launchkit/runs/sft1-pf/save/a1/out/token_rows_before.json` (the 16 control
   rows against ordinary rows: the first measurement on the real weights), the 11 short samples (48 new tokens each,
   every prompt path once, including the packed-prefix one), the leak numbers at update 0 (the base's baseline), the
   seconds per update and the evaluation seconds (`eval` events), peak memory. If memory is above 68 GB: `SFT_DEVICE_BATCH` 4 (same maths, 64
   micro-batches) and a new preflight.
9. `ops/launchkit/.venv/bin/python ops/launchkit/launch.py reasoning-core/jobs/sft1`. First minutes: the `data` event
   (updates 382, fill, nothing dropped), `panel_gate ok=True`, the `optimizer` group rates (Muon 0.006, table 0.052,
   head 0.00139), step lines at about 15.5 s and 34,000 tok/s, and the `time_check` after update 19 (a `replan` line
   means the card is slower than planned; the run then ends earlier but still decays and saves).
10. At the end: `launchkit/runs/sft1/save/a1/out/RESULT.md` (verdict and tables), `samples/step_000382.json`; log the run
    in SPEND.md and the registry (coordinator's job).

## Open risks
- **The data is not built yet** (26 Nov 18:10): the manifest format the trainer reads is in `posttrain/sft/README.md`;
  a different layout stops mirror.py with a clear message, not the paid machine. More than 1% of rows failing the
  renderer stops the trainer before the weights load.
- **Settings no free test can check**: the rate (0.3 x base) and the control-row start; v1's evaluations measure them.
- **GPU-only behaviour** (CONFIG.md "Not tested"): memory, speed, compile, FA3, the 6.36 GB uploads. The preflight checks
  them on the real files for about $1.3-1.6.
- **Packed rows** (audit watchpoint, 26 Nov): a conversation can attend to the one before it in its row (pretraining did
  the same; the contract asks for it); at inference nothing comes before BOS. Masking at conversation boundaries is not
  cheap here: the frozen model calls FA3's fixed-shape kernel, so a mask needs either FA3 variable-length calls patched
  into the frozen attention (a new number of conversations per row each update means new shapes, so recompiles under
  `torch.compile`, and a path no Alder job has run) or a masked SDPA kernel (roughly 2-3x slower attention [ESTIMATE]).
  v1 keeps packing and measures the effect instead (C6, and the `after_tool_conversation` sample by eye). On the tiny
  test model, which trains at a very high rate on packed rows, the check reads -0.001 nats at update 0 and +0.20 after
  24 updates [MEASURED, CPU test]: it does see a learned leak. If v1 is FLAGGED for C6, v2 adds the masking.
- **One attempt** (`max_tries` 1): a lost machine needs a relaunch, from the base again (the optimizer state is not
  saved; only weights are).
