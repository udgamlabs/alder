# sft1 · configuration · 26 Nov 2026

PREPARED, NOT APPROVED, NOT LAUNCHED. Labels: [MEASURED] our runs or code, [ESTIMATE] projections, [EXTERNAL] other
people's work (not reproduced).

## Objective and the question it answers

Alder's first instruction-tuned model: the finished base (main-branch-a, update 12,100) trained on the SFT data set
(`posttrain/CONTRACT.md` section 2, built by the data helper under `launchkit/runs/sftdata1/`) in Alder's chat format
(contract section 1). Question: does one SFT pass at these settings teach the chat format (control tokens, think and
no-think modes, tool calls, declines) and lower held-out loss on held-out conversations, without forgetting much of the
base's knowledge? Success test: `PLAN.md` (fixed before the run; code: `verdict.py`).

## What runs (how the pieces connect)

```
 Mac (coordinator, $0)                         one H100 80 GB (Shadeform, kit)
 ─────────────────────                         ────────────────────────────────────────────────────────────────
 stage.sh ─► trainer/ shim/ tiktoken/ panel/   run_sft.py (driver; has the storage keys)
             posttrain/ (frozen copies)          1 fetch inputs ── SHA-256 of every file ── FA3 kernel check
 mirror.py ─► R2 server-side copies ─────────►   2 sft_train.py (child; no keys) ── stdout ──► kit beat / metric
             launchkit/runs/sft1/inputs/           data → model → panel gate → control rows → optimizer
             (weights + data + manifest)           eval(0) → updates → evals → milestone → final
             inputs.json (sizes, SHA-256)        3 uploader thread: each save → kit save --final (HF + R2) + ready.json
                                                 4 STOP file 20 min before the deadline; verdict.py → RESULT.md; kit done
```

- **Weights**: `model_012100.pt` (6,363,092,334 bytes, SHA-256 `64e07ff9…8cc8a3`) and `meta_012100.json` (4,543 bytes,
  `905255e6…29cd519f`) [MEASURED: the generation's ready.json, read 26 Nov], fp32 master weights, option-a shape (24 x
  2,304, GQA 18:6, SwiGLU, vocabulary 50,273 padded to 50,304).
- **Data**: the files of the data helper's `manifest.json` (`SFT_DATA_PREFIX`), train and validation split, rendered
  by `posttrain/common/chat_format.py` and packed into 2,048-token rows by `posttrain/sft/data.py` (seed 1).
- **Trainer**: `posttrain/sft/sft_train.py` on the frozen main-run trainer (`jobs/main-trunk/trainer`, copied by
  stage.sh, never edited). Its README has every choice and its reason.
- **Panel**: `panel/` (12 held-out files) and `gate.json` (the base's own numbers, tolerance 0.001 bits per byte).

## Settings (job.json `env`)

| Setting | Value | Why |
|---|---|---|
| `SFT_BATCH_TOKENS` | 524,288 (256 rows; 32 micro-batches of 8 x 2,048) | nanochat's reference batch; 190-760 updates for 100-400M tokens |
| `SFT_PEAK` | 0.3 | x the trainer's base rates at this batch: Muon 0.006, AdamW table 0.0520, head 0.00139, scalars 0.0015 (README "Rates") |
| warm-up / decay | 5% (at least 10 updates) / last 50% linear to 0 | fresh optimizer; nanochat's 50% decay |
| Muon momentum, decay | 0.85 -> 0.95 over the warm-up; weight decay 0 | nanochat SFT |
| `SFT_MAX_STEPS` | 382 (200,278,016 token positions) | the v1 size (PLAN.md); fewer if the data has fewer rows |
| `SFT_EPOCHS` | 1 | each conversation once |
| `SFT_EVALS`, `SFT_VAL_ROWS` | 5 (+ update 0), 256 rows (524,288 positions) | validation loss and the 11 fixed samples |
| `SFT_LEAK_PAIRS` | 48 | held-out conversations scored after another one versus alone, at every evaluation (C6) |
| `SFT_MILESTONES` | [0.5] | a save at 50% (and the final, and on a stop) |
| `SFT_STOP_MARGIN_MIN` | 20 | the trainer must end 20 min before the deadline (final panel, save, upload, done) |
| `SFT_DATA_PREFIX` | `launchkit/runs/sftdata1/save/a1/out` | **set to the data helper's finished attempt before mirror.py** |
| FA3 | revision `e29f138f…`, variant `torch-stable-abi210-cu128-x86_64-linux` | the kernel the base was trained and checked with |

Machine: one H100 80 GB on demand, Shadeform `massedcompute`, `scaleway` or `latitude`, `price_max` $3.30/h, env pack
`posttrain-v2`, image `ubuntu22.04_cuda13.0_shade_os` (aldereval1 ran this combination on massedcompute on 23 Nov
[MEASURED]); `max_min` 195; disk 80 GB (about 45 GB needed: pack, base 6.4 GB, two saves 12.7 GB, data).

## Saves (contract section 3)

Private R2 `launchkit/runs/sft1/save/a<n>/ckpt/step_<s>/` and private HF `udgamlabs/launchkit-runs` `sft1/a<n>/ckpt/...`:
`model_<s>.pt` (fp32, 6.36 GB, the base's key names), `meta_<s>.json`, `ready.json` (run, attempt, step, sizes and
SHA-256), each through `kit save --final` (SHA-256 checked in both stores). Steps: the 50% milestone (191) and the
final (382) for the v1 size; nothing is pruned or overwritten. About 13 GB in all; HF private use is checked by
`launch.py` against the kit's 1,800 GB limit. Evidence under `a<n>/out/`: `RESULT.md`, `result.json`, `verdict.json`,
`loss.jsonl`, `events.jsonl`, `data.json`, `token_rows_before.json`, `token_rows_after.json`, `samples/step_*.json`,
`trainer.log`, `driver.json`.

Reading a save: `nanochat.checkpoint_manager.build_model(dir, step, device, "eval")` (tested) or the loader in
`posttrain/sft/sft_train.py` (`load_base`); the meta's `sft` record names the run, base and tokens seen.

## Preflight (required; 2 updates)

`KIT_PREFLIGHT=1`, `KIT_MAX_STEPS=2`: the real weights and the real data, every input hashed; all data rendered and
packed; the panel gate; the control-token report before and after the start values; all 11 samples (48 new tokens
each), the validation loss on 32 rows and the leak check on 8 pairs, before and after; 2 updates at the SFT peak (a mechanics check, warm-up 1); a final save of the real 6.36 GB
weights through `kit save --final`; `PREFLIGHT_PASS` (verdict.py) then `kit done`. Anything else ends without `kit done`
and the preflight fails. The kit adds: 2 of 2 steps, peak memory at most 68 GB (85% of 80), every save verified.

## Failure handling

- Gate miss: INVALID, nothing trained, `kit done` in a run (money stops), no `kit done` in a preflight.
- Non-finite loss or gradient: UNSTABLE, no save of that state; earlier verified saves stay.
- Slow machine: after the warm-up the trainer times its updates and, if the plan does not fit before the deadline minus
  20 min, shortens it while the rate is still flat (`replan` event), so the run still decays to 0 and saves.
- Deadline: STOP 20 min before (the trainer saves and ends: PARTIAL with that save); the trainer is killed 4 min before.
- A save that does not verify in both stores: the kit holds the machine (HOLD) for rescue; no `kit done`.
- Setup errors (an input hash, the FA3 kernel, a crashed trainer): the job fails after uploading the evidence.

## Not tested before the preflight

Anything on a GPU: bf16 with FA3, `torch.compile` of this loop, memory at 8 x 2,048 rows, speed, the 6.36 GB uploads,
the zstd binary on the machine, the real data (not built yet when this was written), the panel numbers on the loaded
weights (aldereval1 reproduced them with another loader on 23 Nov). The preflight is the first test of those.
