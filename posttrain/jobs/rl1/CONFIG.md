# rl1 · Alder's RL with checkable answers · what runs · 26 Nov 2026

PREPARED, NOT APPROVED, NOT LAUNCHED. Cost, success test and the coordinator's steps: PLAN.md. Method, rewards, task
families and guards: `posttrain/rl/README.md`. Labels: [MEASURED], [ESTIMATE], [EXTERNAL], [EXPLORATION]. Everything
this job writes is private (R2 `launchkit/runs/rl1/`, private HF `launchkit-runs`).

## What runs, in order (`run_rl.py`)
1. **Inputs** (`inputs.json`, written by `mirror.py`): the start checkpoint's `model_<step>.pt` and `meta_<step>.json`
   (default: the last non-preflight save of run `sft1`, setting `RL_START_RUN`; the coordinator can name another save),
   copied server side into `launchkit/runs/rl1/inputs/weights/sft1-a<attempt>-step_<step>/`; the task files `tasks/`
   (they travel with the frozen job folder); optionally the SFT validation rows for the forgetting probe
   (`RL_PROBE_DATA_PREFIX`, decompressed with the kit's zstd). Size and full SHA-256 of every file are checked before
   anything is loaded; a difference stops the job.
2. **FA3**: the frozen kernel (`RL_FA3_REVISION`, `RL_FA3_VARIANT`, the one the base was trained with) must be the one the
   env pack recorded.
3. **The trainer** (`python -m rl.grpo`, staged from `posttrain/rl`) runs as a child process whose environment holds
   **no storage or Hugging Face keys**. It loads the start weights in fp32, makes a bf16 copy for sampling and a frozen
   bf16 copy as the KL reference, evaluates the full held-out set (904 items, greedy) and the periodic subset (60 per
   family), then trains: 400 steps of 32 prompts x 8 answers (settings `RL_*` in job.json, read into
   `work/rl_config.json`). Every 25 steps: the periodic evaluation and the guards. Every 50 steps and at the end: a
   step-numbered save `out/ckpt/step_<step>/` (fp32 model, meta with the RL settings and the start checkpoint, then
   `saved.json`). At the end: the full held-out evaluation again (paired by item with the start).
4. **Uploads** run beside training: each save goes up with `kit save --final` (model, meta, then `ready.json`:
   run, attempt, step, sizes and SHA-256, base, stage) to `a<attempt>/ckpt/step_<step>/`, the layout of sft1's saves,
   so the chat-format evaluation (aldereval2) and mirror scripts read RL saves the same way. Logs and evaluation files go
   up every 5 minutes and at the end. Once a save is verified in both stores, older local weights beyond the last
   `RL_KEEP_LOCAL` (2) are deleted from the rented disk only.
5. **Deadline**: a STOP file `RL_STOP_MARGIN_MIN` (30) before the deadline; the trainer finishes its step, saves, runs
   the final evaluation if 5 minutes remain, and ends PARTIAL (all saves kept). The driver stops the trainer 4 minutes
   before the deadline if it is still running.
6. **Verdict** (`verdict.py`, the success test of PLAN.md) to `RESULT.md` and `verdict.json`, then `kit done`.

## Preflight (required; `KIT_PREFLIGHT=1`, `KIT_MAX_STEPS=2`)
The real weights, the real batch shape (32 prompts x 8 answers, full answer budgets: so memory and step time are real),
2 held-out items per family, 2 steps, one save, then the reload check (the save read back gives identical logits).
PREFLIGHT_PASS needs: both steps done; at least one group with differing rewards (else RL would learn nothing from
this checkpoint on these tasks); the sampler-trainer gap under `RL_PF_GAP_MAX` (0.05 nats a token, which also proves
FA3's cached attention with one length per row matches the uncached forward: that kernel path has not been used by an
Alder job before); the first minibatch on-policy; finite rewards; the save verified in both stores. The verdict also
projects the run's minutes from the measured step time. If the gap fails, set `RL_CACHE_ATTN=sdpa` (the tested masked
SDPA path, slower) and preflight again.

## Code execution
**No model-written text is ever executed.** Rewards read replies as text and JSON (`rl/rewards.py`: regular
expressions with bounded patterns and `json.loads`); there is no `eval`, `exec` or subprocess on model output. Code with
unit tests is left out of RL v1 because isolation is not proven on kit machines (root, and the machine holds the Mac's
Hugging Face login; `jobs/aldereval1/CONFIG.md`). Adding it later needs a sandbox proven as root on the kit image and a
token on the machine limited to this run.

## Memory on the H100 80 GB [ESTIMATE]
fp32 weights 6.4 GB + gradients 6.4 + AdamW 12.7 + bf16 sampler copy 3.2 + bf16 reference 3.2 = 32 GB resident. Sampling:
KV cache 72 KB a token: 128 rows x up to 2,048 = 18.9 GB. Training micro-batches of 8,192 tokens: about 16 GB of
activations, 3.2 GB of bf16 weight casts, about 5 GB of logits and loss: peak about 57 GB. The preflight measures it
(`peak_gb`; kit metric `peak_mem_gb`). If it runs out of memory: `RL_MICRO_TOKENS=4096`, then `RL_SAMPLE_ROWS=64`.

## Resume
A relaunch (attempt 2) starts again from the start checkpoint named in inputs.json; to continue from an RL save instead,
point `mirror.py --start-run rl1 --attempt A --step S` at it (its meta carries the settings) and lower `RL_STEPS`. The
optimizer state is not saved (fresh AdamW on resume: a small, known approximation).

## Files
`run_rl.py` driver · `verdict.py` success test · `mirror.py` start checkpoint and probe rows · `stage.sh` staged
frozen code and tasks (run before mirror) · `transfers.py` the kit's verified download (copy of aldereval1's) ·
`job.json` H100 · `inputs.json` written by mirror.py · `tests/` CPU tests with a stand-in kit.
