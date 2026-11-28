# Alder SFT trainer (`posttrain/sft/`, 26 Nov 2026)

Owner: the SFT trainer helper of the $1,000-model thread. Built to `posttrain/CONTRACT.md` (v1). The paid job that runs
it is `jobs/sft1/`. Labels: [MEASURED] our runs or code, [ESTIMATE] our projections, [EXTERNAL] papers and other
people's code (not reproduced), [EXPLORATION] options.

| File | What it is |
|---|---|
| `sft_train.py` | the trainer (one GPU, or the CPU for tests); config in a JSON file written by the job driver |
| `data.py` | reads JSONL(.zst) shards, renders with `../common/chat_format.py`, packs rows; reads the data manifest |
| `manifest.py` | the data manifest reader, without third-party packages (the kit venv runs it in mirror.py) |
| `samples.json` | 11 fixed chat prompts sampled greedily before training and at every evaluation (one after a packed tool conversation) |
| `test_sft.py` | 24 CPU tests on a tiny model of the same code path |

## What one run does

```
 shards (.jsonl.zst) ──► chat_format.render_row ──► ids + loss mask ──► pack into 2,048-token rows (seeded)
                                                                                │
 model_012100.pt + meta ──► GPT (frozen trainer) ──► panel gate ──► control-row report + start ──┤
                                                                                                 ▼
             fresh Muon/AdamW (setup_optimizer) ──► updates of 524,288 tokens ──► evals: val loss, 11 samples
                                                                                 │
                                                  milestone + final saves (model + meta + saved.json), panel
```

1. **Data first** (before CUDA starts; render workers are spawned processes). Rows that break the contract or are longer
   than 2,048 tokens are dropped and counted by reason, never cut; more than 1% dropped stops the run (the data and the
   renderer disagree).
2. **Model** from `meta_012100.json` through the trainer's `checkpoint_config`, weights loaded strictly, fp32 master
   weights (as the base run), bf16 compute, FA3 required on Hopper.
3. **Panel gate**: the base's own held-out panel (12 files, bits per byte) must come out at the base run's numbers
   (`jobs/sft1/gate.json`, from aldereval1, tolerance 0.001) before anything else counts; a miss ends the run INVALID
   with nothing trained. The same panel at the milestone and the end measures forgetting.
4. **Control-token rows**, reported before any change (`token_rows_before.json`), then started:
   - *Report*: norms of the 16 input-table and 16 output-head rows (ids 50,257 to 50,272) against the 50,256 ordinary
     rows (mean, spread, percentiles, z-scores), their angle to the ordinary mean and to each other, the padding rows,
     and the log-probability and rank of each control token after a rendered chat prompt.
     Expected, from the code (readiness check, item 4): input rows still near their random start shrunk by weight decay
     (AdamW decay applies to every row, gradient or not), output rows pushed down (never the right answer). The real
     numbers come from the preflight [to be MEASURED].
   - *Start*: input rows are fresh draws from the per-coordinate Gaussian of the ordinary input rows (an
     ordinary-looking, distinct vector each, so the model can tell `<|im_start|>` from `<|tool_call|>` from the first
     update); output rows are set exactly to the mean ordinary output row, so for any context a control token's starting
     logit is the mean ordinary logit: by Jensen's inequality its probability is at most about an average token's, and
     the model's other predictions barely move [EXTERNAL: Hewitt 2021, "Initializing New Word Embeddings for Pretrained
     Language Models"; the bound is elementary]. Copying the rows of "User:" / "Assistant:" (the readiness check's other
     option) was not chosen: it would make `<|im_end|>` start as a copy of a text token the model already predicts in
     other places, and we have 16 tokens but only three such labels. Ordinary and padding rows are untouched (tested).
5. **Optimizer**: fresh (contract section 3), built by the trainer's own `GPT.setup_optimizer` (Muon for the block
   matrices, AdamW for the table, the head and the scalars, the base run's betas and AdamW decays). Rates below.
5a. **Think mode teaches real thinking** (`data.think_policy`, 26 Nov, after the independent review: in the data
   preflight 34% of think-mode assistant turns had empty thinking, all from our own practice and decline generators):
   a think-mode row with no thinking text in any assistant message is trained as a no-think row; in a think-mode row
   with some thinking, the assistant messages whose thinking is empty stay as context but are not trained. Counts go
   to `data.json` (`think_policy`). The reader also splits rows on newlines only, reads every zstd frame, and
   checks that it saw exactly the rows the data manifest lists.
6. **Loss**: next-token cross-entropy on the trained targets only (the contract's mask), averaged over all trained
   tokens of the update (sum over micro-batches / the update's trained-token count), so every trained token weighs the
   same whatever row it is in (tested against an independent computation).
7. **Evaluations** (`SFT_EVALS`, 5 in sft1, plus step 0): validation loss on up to 256 held-out rows (by mode and by
   first tag, and split into ordinary text targets and control-token targets: the success test judges the text part);
   the 11 fixed samples (greedy, KV cache through the SDPA path, stop at `<|im_end|>`, at most 320 new tokens, and at
   the final evaluation 1,536 for prompts that may think; cut replies are counted separately), each
   checked for format (ended with `<|im_end|>`, the forced mode, `</think>` closed in think mode, a non-empty answer or
   valid tool call or decline with a reason, no stray control tokens) and content (recorded only); and the **leak
   check**: packing puts several whole conversations in one row with full causal attention, so 48 held-out
   conversations are scored after another held-out conversation and alone (the loss change on their trained tokens,
   whether the mode token's top choice changes, and whether `<|tool_call|>` becomes a top choice after a tool
   conversation). Masking at conversation boundaries is not cheap in the frozen model (FA3 variable-length calls with
   changing shapes under compile, or a 2-3x slower masked SDPA [ESTIMATE]); v1 measures instead (jobs/sft1 C6).
8. **Saves**: `ckpt/step_<s>/model_<s>.pt` (fp32 state dict, the base's key names) + `meta_<s>.json` (the base meta with
   `step` and an `sft` record), then `saved.json` (sizes and SHA-256) written last; a folder without `saved.json` is not
   a save. Milestone at 50%, the end, and a save on a stop request. The weights reload through the trainer's own
   `checkpoint_manager.build_model` (tested).
9. **Deadline**: right after the warm-up the trainer times its updates; if the planned updates and the remaining
   evaluations, panels and saves do not fit before the deadline, it shortens the plan then (the rate is still flat), so
   the run still decays to 0 and ends with a final save instead of being cut at full rate. A stop request (the driver's
   STOP file) is the second net.

## Rates and schedule (decided 26 Nov; change only with a reason written here)

| | Muon (matrices) | AdamW table | AdamW head | scalars |
|---|---:|---:|---:|---:|
| Base run, its batch of 2,097,152 tokens [MEASURED: lrprobe1 applied rates; meta user_config] | 0.04 | 0.3464 | 0.00924 | 0.01 |
| Trainer rule at 524,288 tokens (rate x sqrt(B / 524,288)) | 0.02 | 0.1732 | 0.00462 | 0.005 |
| **SFT peak = 0.3 x that** | **0.006** | **0.0520** | **0.00139** | **0.0015** |

(AdamW figures include the trainer's width rule (2,304 / 768)^-0.5 = 0.577; the scalars are the residual lambdas.)

- **Batch 524,288 tokens** (256 rows of 2,048; 32 micro-batches of 8 on one card): nanochat's tuned reference batch
  [EXTERNAL]. A 100M to 400M-token SFT set then gives 190 to 760 updates (48 to 190 at the base's batch): enough for a
  warm-up and a decay.
- **Peak 0.3**: nanochat's own SFT starts at 0.8 x the base rates with the base's optimizer state and no warm-up, over a
  short mix (`trainer/scripts/chat_sft.py` lines 54-57, 132, 158) [EXTERNAL code, read 26 Nov]. We go lower because
  (1) the optimizer is fresh (contract), and with this optimizer a full rate and no warm-up has already gone wrong once:
  lrprobe1's 2-update check made held-out text worse within two updates [MEASURED, lrprobe1 RESULT.md; that was a model
  from scratch, so it is a warning for a fresh optimizer, not a measurement for SFT]; (2) our set is 5-20x larger,
  so forgetting has more room; (3) published SFT recipes for 1-2B models run AdamW at a few per cent of their
  pretraining peak [EXTERNAL, general practice, not checked here]. 0.3 sits between nanochat and that practice; the
  panel measures the forgetting it costs and validation loss the learning. `SFT_PEAK` in the job changes it.
- **Schedule**: warm-up 5% of the updates (at least 10), flat to 50%, linear to 0 (nanochat's 50% decay). Muon momentum
  0.85 to 0.95 over the warm-up, then 0.95 (nanochat SFT's ramp, on our warm-up). Muon weight decay 0 (nanochat SFT;
  the base's decay was for a 12,100-update horizon). One epoch by default.

## What the trainer reads from the SFT data (for the data helper)

`jobs/sft1/mirror.py` reads `manifest.json` under `SFT_DATA_PREFIX` (default
`launchkit/runs/sftdata1/save/a1/out/`). It needs `files` as a list of objects (or a dict name -> object) with `name`
(or `path`, relative to that prefix), `bytes`, `sha256`, and `split` (`train` or `val`; without it a name containing
val / valid / heldout counts as validation). Only `.jsonl` and `.jsonl.zst` files are read as rows; other files are
ignored. Each row is the contract's section 2 object; `mode`, `messages` and `tags` are used (the first tag names the
validation breakdown). zstd is decoded with the kit's own binary on the machine (the posttrain-v2 pack has no Python
zstd module).

## Tests

`cd reasoning-core/posttrain/sft && python -m unittest -v test_sft` (torch, tiktoken, numpy, pyarrow): 24 tests, about
10 s on the Mac [MEASURED 26 Nov: all pass; the tiny run's held-out loss 10.82 -> 0.50 in 40 updates]. They cover the
renderer inside the reader, packing (every trained token exactly once, conversations whole, targets = next tokens under
the mask, deterministic, epochs), the schedule and rates, the replanning, the first update's loss against an independent
masked mean, the control-row start, saves and reload (trainer loader, same samples), KV-cache generation against the full
forward, the panel gate (pass and miss), a stop request and a deadline, the sample format checks (an unclosed think
block, an empty reply, a broken tool call, a decline without a reason all fail), and the leak check's scoring (both
halves equal an independent masked cross-entropy).
