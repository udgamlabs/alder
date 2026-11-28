# Vendored trainer (reasoning-core, thread 12; 13 Nov 2026)

**What:** a copy of the lab's nanochat fork, the trainer of the G1 proxies, for this project's batches. Our changes
live only here; the shared fork at `udgam/lab/training/nanochat/` is not edited.

| | |
|---|---|
| Source | `udgam/lab/training/nanochat/` (its own git repo; upstream `https://github.com/karpathy/nanochat`) |
| Commit | `5a1a2a43e85e66bbe789044548e843b284f6815d` (19 Oct 2026, "udgam_sft: re-tie shared embeddings after load ...") |
| How copied | `git archive HEAD LICENSE README.md pyproject.toml nanochat scripts`; the fork's working tree was clean |
| Left out | `dev/`, `runs/`, `tasks/`, `tests/`, `uv.lock`, `.claude/` (not used by `scripts/base_train.py`) |
| Licence | MIT, "Copyright (c) 2025 Andrej Karpathy" (`LICENSE`, unchanged). Our changes and additions are under the same terms. |

`diff -r` of `nanochat/` against the fork right after copying: identical.

## Changes to the vendored files (a1, a2, e; and f-j below, 18 Nov)

| # | File and lines | Change | Why |
|---|---|---|---|
| a1 | `nanochat/udgam_tokenizer.py` lines 14-21 (`__init__`) | bos id: `<bos>`, else `<|bos|>`; eos id: `<eos>`, else `<|end|>` | FORMAT v0 tokenizers can load with their own names. The exported `trainer/` folders already rename (`<|bos|>`->`<bos>`, `<|r15|>`->`<eos>`, same ids), so for B1 this is a fallback only. |
| a2 | `nanochat/udgam_tokenizer.py` lines 67-74 (`token_bytes`) | if `token_bytes.npy` is in the tokenizer folder, return it (asserting one entry per id) instead of measuring vocab strings | the string method counts byte-level pieces (`Ġthe`, bytes >= 0x80) as UTF-8 text: 40,026 (T1) and 43,205 (T2) ids wrong, bytes over-counted 25.2% on worked text (rc-tok0 `trainer_meta.json`), so bits per byte would be about 20% too low. T0's `.npy` equals the string method (0 ids differ). `get_token_bytes()` in `nanochat/tokenizer.py` calls this method, so the trainer's own val bpb and `--extra-val` use it too. |
| e | `scripts/base_train.py` lines 173-176 (added 13 Nov, after the first rc-b1 preflight) | `udgam_loop.digit_tables()` is called only when a digit feature is on (`--abacus`, `--digits-reversed`, `--synth-arith-frac`, `--arith-probe`); before, it ran for every Udgam tokenizer | it asserts SentencePiece-style `"▁0"`..`"▁9"` pieces, which byte-level T1/T2 do not have: the T1 arm died 15 s into the rc-b1 preflight with `AssertionError: tokenizer lacks single-digit tokens`. Reproduced on the Mac with the real T1 and T2 files (fails before, passes after); the tables only feed the Abacus embedding, off in B1, so nothing else changes (T0's saved config no longer lists the digit ids). |

### Changes f-j: little-lm match switches (18 Nov 2026, "$1,000 model" builder helper)

Goal: every field `jobs/match0/MATCH_SPEC.md` marks job-side, missing or differs is reachable from
`scripts/base_train.py --arch gpt`, and **no default changes** (with no new flag a run behaves as before; proof in
`jobs/lmtrain0/RESULT.md`). Additive files: `nanochat/fused_ce.py` (Liger or chunked fused linear + softcapped CE,
copied from `jobs/match0/speed.py`), `nanochat/panel_eval.py` (tokenizer-free bits per byte per panel file).

| # | File | Change | Default behaviour |
|---|---|---|---|
| f | `nanochat/tokenizer.py` | `NANOCHAT_TOKENIZER=gpt2` (set by `--tokenizer gpt2`) returns tiktoken's GPT-2 (`RustBPETokenizer.from_pretrained`, BOS `<|endoftext|>` 50256) and its exact byte lengths (`tiktoken_token_bytes`, 0 for the special id) | env unset: the old lookup |
| g | `nanochat/gpt.py` | `GPTConfig` gains `rope_base` (100,000), `norm_eps` (-1 = torch default), `qk_scale` (1.2), `smear`/`backout`/`x0_blend` (True); module `NORM_EPS` set only by a config that asks; `GPT.fused_ce` hook (training mean loss only, outside compile, head rows cut to the true vocabulary); `setup_optimizer(dmodel_lr_scale=None)`; switched-off extras' scalars are frozen and left out of the optimizer | every default reproduces the old graph and groups |
| h | `nanochat/loss_eval.py` | new `evaluate_bpb_and_loss` (bpb exactly as `evaluate_bpb`, plus mean nats per valid target) | `evaluate_bpb` untouched; base_train now prints and records both |
| i | `scripts/base_train.py` | flags `--preset {little-lm, little-lm-3.8b}`, `--tokenizer`, `--gqa-ratio`, `--rope-base`, `--norm-eps`, `--qk-scale`, `--[no-]smear/backout/x0-blend`, `--pad-vocab-to`, `--master-dtype bf16`, `--fused-ce {liger,chunked}`, `--[no-]fp8`, `--[no-]fp8-head`, `--lr-scaling off`, `--muon-momentum`, `--warmup-frac`, `--core-max-seq-len`, `--core-final-max-per-task`, `--panel-dir/-every/-max-bytes`, `--exact-loader`, `--keep-crop-tail`, `--async-h2d`, `--stop-at-step`, `--loss-log`, `--mem-cap`, `--compile-mode`, `--[no-]save-final`; a wall-clock time breakdown of the loop (end-to-end tokens/s; shares of steps, compile, eval, checkpoint, other; loader time inside steps) printed and written to the results JSON; FP8 is skipped with a warning below SM 8.9 (it used to crash there); the sample prompts take BOS by id (GPT-2 has no `<|bos|>`) and, when the tokenizer has no chat pieces (GPT-2), use `GPT.generate` instead of `Engine`; results JSON gains val nats, curves, CORE detail, panel, peak memory; param groups are printed | all new flags default to the old behaviour; the d12 reference for the batch/horizon rules is built exactly as before |
| j | `nanochat/dataloader.py` | shards may hold a pre-tokenised `ids` column instead of `text` (`text` wins; BOS added only where a row lacks it); new `ExactBestFitLoader` (same packing and order, exact snapshot/restore; opt-in `async_h2d`: pinned host buffer, non-blocking copy guarded by a CUDA event (nanochat never pins: `device == "cuda"` is False for a torch.device); opt-in `keep_tail`: a cropped document's tail goes back to the buffer as `[BOS] + tail` instead of being dropped) | text shards: identical batches |

### Changes k-n: the 19 Nov audit fixes (founder-directed audit, decisions.md "audit redirect"; proofs in `jobs/lmtrain1/`)

| # | File | Change | Default behaviour |
|---|---|---|---|
| k | `nanochat/optim.py`, `scripts/base_train.py` | bf16 master weights could lose small updates: `bf16` rounds to nearest at the write-back and keeps every optimizer state in bf16 (Muon even computes `lr * g` in bf16). New `sr_bf16` (stochastic rounding); `--master-dtype bf16-sr` writes bf16 parameters back with it (AdamW and Muon) and keeps both second moments (AdamW `exp_avg_sq`, Muon's factored variance) in fp32, with the Muon update after orthogonalisation in fp32 (`muon_step_fused_sr`); `--master-dtype fp32` makes every parameter fp32 (the tables too); `--opt-state-dtype fp32` keeps first moments (Muon momentum, AdamW `exp_avg`) fp32. Group flags `sr` / `state_fp32` survive checkpoints | `auto` (fp32 matrices, bf16 tables, state follows the parameter) and `bf16` unchanged; the old fused functions are untouched |
| l | `nanochat/gpt.py`, `nanochat/fused_ce.py` | the fused loss now takes the whole padded head (50,304 rows, a multiple of 64) instead of slicing it to 50,257; the padding columns are excluded inside the loss: chunked = -inf after the softcap (exact), Liger = a -1e4 bias (Liger has no column mask; after the softcap the pad logits sit at -15 with zero gradient, adding <= 47 e^-15 to the softmax sum) | only `--fused-ce` runs change; parity with the unfused path measured |
| m | `nanochat/dataloader.py`, `scripts/base_train.py` | optional parquet column `loss_mask` (list of [start_char, end_char) spans into `text`): every token overlapping a span by >= 1 character gets target -1. Masked tokens travel as negative ids (`-(id+2)`) through packing, `--keep-crop-tail` and the exact-resume snapshot; rows are decoded when written (inputs get the id, targets -1). Token character spans: tiktoken `decode_with_offsets`, HF tokenizers' offsets. `--loss-log` records `masked_frac` per step | shards without the column: identical batches (no negative ids, the old copy path) |
| n | `nanochat/fp8.py`, `scripts/base_train.py` | `--fp8-recipe rowwise` (it used to crash: the config accepted only tensorwise) and `rowwise-cproj` (rowwise only for `mlp.c_proj`, whose input is relu^2): one scale per row of each `_scaled_mm` operand; `--fp8-weight-cache`: the FP8 weight copies are made once per optimizer step (`refresh_fp8_weight_cache`, outside the compiled graph) instead of in every micro-step. TorchAO is not in the env pack or the PC env (Colab has 0.10.0), so it was not adopted | tensorwise uncached: the old `_Float8Matmul`, unchanged |

### Changes o-q: audit round 2 (19 Nov)

| # | File | Change | Default behaviour |
|---|---|---|---|
| o | `nanochat/gpt.py` `num_matmul_params` | counts every `nn.Linear` (FP8-converted `Float8Linear` layers subclass `nn.Linear`, not our `Linear`), so FLOPs/token and TFLOP/s stay right with `--fp8` (before: 3.04e9 instead of 1.995e10 at 3.85B) | unchanged count when nothing is converted |
| p | `nanochat/fused_ce.py`, `nanochat/gpt.py`, `scripts/base_train.py` | all-masked micro-batches: Liger runs with reduction "sum" divided by max(1, valid targets); the plain loss does the same when `model.safe_mean` (`--loss-mask-guard`, on automatically when the training shards have a `loss_mask` column); the loss log counts `all_masked_micro` per step | plain loss without masks: PyTorch's mean, unchanged |
| q | `scripts/base_train.py` | `--fused-ce auto`: the plain compiled loss unless one micro-batch's logits (rows x T x padded vocab x ~12 bytes) exceed 20% of the card, then Liger; the `little-lm` presets now use `auto` (levers0 on an H100: plain 229,934 vs Liger 133,090 tok/s at 0.35B; 24,051 / 23,668 vs 19,783 at 3.85B) | `--fused-ce` default stays `none` |

### Change r: udgam-v1 switches and preset (19 Nov; jobs/lmtrain2/EXPORT.md)

| # | File | Change | Default behaviour |
|---|---|---|---|
| r | `nanochat/gpt.py`, `nanochat/fused_ce.py`, `scripts/base_train.py` | `GPTConfig` gains `mlp` (relu2 / swiglu), `mlp_hidden`, `qk_norm_learned` (per-channel scales, applied before RoPE as Qwen3), `attn_gate` (none / head / elem, sigmoid on the SDPA output, arXiv 2505.06708), `value_embeds` (alt / none), `logit_softcap` (0 = off; the fused losses honour it); 1-D block parameters (QK gains) go to an AdamW group, not Muon; flags `--mlp`, `--mlp-hidden`, `--qk-norm-learned`, `--attn-gate`, `--value-embeds`, `--logit-softcap`; `--preset udgam-v1` (export-clean, see EXPORT.md). Known: the head-wise gate's Muon step with stochastic rounding hits a TorchInductor CPU compile error (`KeyError: 'buf32'`); GPU not yet tried | every default = the old model (same modules in the same order; CPU check: identical to the last commit except the known 1e-6 CPU noise line) |
| t | `nanochat/gpt.py`, `scripts/export_qwen3.py` | 19 Nov (Stage 1.2): SwiGLU init symmetric (gate `c_fc` and up `c_up` both uniform ±s, as Llama/Qwen3 init gate/up alike; relu² keeps c_fc at ±0.4s); the head-wise attention gate `attn.c_gate` ([n_head, n_embd]) moves from Muon to its own AdamW group (lr = unembedding_lr x width scale, betas 0.9/0.95, wd 0; mirrors jobs/screens1/moe.py's router group); the exporter writes `torch_dtype`/`dtype` from the dtype it saves and takes BOS/EOS from the shipped tokenizer (tokenizer_config, then `<bos>`/`<|bos|>`/`<|endoftext|>`; GPT-2 50256 only when no tokenizer folder and vocab 50,257), writes generation_config.json, sets `tokenizer_class: PreTrainedTokenizerFast` (transformers 5 otherwise swaps in Qwen2Tokenizer's digit split for a qwen3 model_type) and copies only tokenizer files | relu² default unchanged (c_fc drawn in the same RNG order: the zero init between draws takes no random numbers); only swiglu/head-gate models (udgam-v1 and screens) change |
| u | `scripts/base_train.py` | 20 Nov (Stage 1.1b): `--inductor-emulate-casts {auto,on,off}` sets `torch._inductor.config.emulate_precision_casts`; auto = on only with a rowwise FP8 recipe. Why: with `--fp8-recipe rowwise-cproj` (rowwise mlp.c_proj, tensorwise elsewhere) TorchInductor 2.9.1 wrote NaN/inf into every `c_fc` weight gradient at step 0 (306,831 NaN + 15,729 inf of 5.3M in layer 0, where the exact value is 0 because c_proj starts at zero); eager and `aot_eager` were exact and emulate on was exact [MEASURED, PC 4070, jobs/levers1/rehearsal_pc/FP8_NAN.md]. Cost ~2% tokens/s on that recipe | defaults unchanged (FP8 is off by default). **u2, 20 Nov:** auto now means on with any FP8 recipe: udgam-v1 (SwiGLU, tensorwise FP8, cached) went NaN at step 2-3 on the PC in the same way and was finite with emulate on or FP8 off (12-step runs, jobs/lmtrain2/pc/proof13a.sh); presets with FP8 (little-lm, udgam-v1, datascreen0's FP8 arms) now compile with it |
| v | `scripts/base_train.py` | 20 Nov: `--preset relu2-core` = the trainer's default architecture (relu², value embeddings, smear/backout/x0 blend, MHA, softcap 15, QK x1.2, RoPE 100k), screen (c)'s winner per GPU-second, with full-context attention, GPT-2, padded vocab, fused-ce auto, LR scaling auto, warmup 1%, 20% cooldown to 0, CORE crop 2,048; master weights and FP8 left at trainer defaults (datascreen0 sets them) | a new preset name; no default changes |
| x | `nanochat/panel_eval.py` | 20 Nov (audit): panel windows 2..N start with BOS (`x = [BOS] + ids[s:e]`, `y = [-1] + ids[s+1:e+1]`, continuation windows hold T-1 document tokens so a window never exceeds the sequence length; every target scored once), and a one-token window is padded to length 2 (the model asserts T > 1). `bos_windows=False` gives the old windows. Unit-checked on the Mac: every target once, length <= T, BOS at every window start | panel numbers change (closer to how a model is used); arm 1's checkpoints are rescored so all arms compare on the same panel |
| y | `nanochat/gpt.py`, `scripts/base_train.py` | 20 Nov: `--swiglu-init-scale` (GPTConfig `swiglu_init_scale`) multiplies the uniform init bound of a SwiGLU MLP's c_fc and c_up | default 1.0 = the old init (CPU check: same bounds); relu² untouched |
| z | `nanochat/tokenizer.py`, `scripts/base_train.py`, `scripts/export_qwen3.py`, `scripts/make_hf_tokenizer.py` | 20 Nov (founder, Shape X): tokenizer `gpt2-ctl16` = GPT-2 + 16 control tokens (tiktoken special tokens) at ids 50,257..50,272 (`CONTROL_TOKENS`), vocabulary 50,273 inside the padded 50,304 table; `encode()` uses encode_ordinary, so ordinary text never yields them; bits per byte gives them 0 bytes (as every special id). `--preset option-a` = Shape X (24 x 2,304, GQA 3:1, gpt2-ctl16). Exporter: exact vocabulary match with the tokenizer, `max_position_embeddings` 32768, `(resid_lambdas > 0).all()` asserted, `--tokenizer-dir` required; `make_hf_tokenizer.py` writes the matching HF tokenizer | `--tokenizer gpt2` and every other preset unchanged |
| aa | `nanochat/flash_attention.py`, `scripts/base_train.py` | 20 Nov (audit): FA3 loading on sm90 tries `NANOCHAT_FA3_DIR`, then varunneal/flash-attention-3, then kernels-community/flash-attn3, and keeps every load error (printed with the SDPA warning); `--require-fa3` exits on a Hopper card unless FA3 is in use | without the `kernels` package (posttrain-v1) nothing changes; on an sm90 card with `kernels` where varunneal fails, kernels-community is now used instead of SDPA |
| bb | `scripts/base_train.py`, `nanochat/gpt.py`, `scripts/reshard_optim.py` | 20 Nov (audit): `--wd-tokens {target,actual}` (actual = Muon weight decay rescaled with the run's own tokens instead of 12 x params) and `--wd-schedule {cosine,flat,auto}` (auto = flat when `--warmdown-ratio 0`, a constant-rate trunk); `--preset option-a` uses actual + auto. `NORM_EPS` reset to None for a default-eps model. `reshard_optim.py`: optimizer state to any card count (selftest + real checkpoint exact) | defaults unchanged: CPU default run, 12 steps, before (0d1ba2f2+u) vs now: every step loss identical (max diff 0.0) |
| cc | `nanochat/dataloader.py`, `scripts/base_train.py` | 20 Nov (audit, 20:30 IST): `--loss-mask {auto,off}`. `auto` (default) is the behaviour so far: a shard's `loss_mask` spans are applied whenever the column is present. `off` sets `NANOCHAT_LOSS_MASK=off`, the loader reads the text only (training and validation), and the all-masked guard defaults to off. Why: the screened B_moderate arm was built and trained without masks, B2 with them; a full-size corpus can now store the spans and the choice is made at training time. Tests (PC CPU, torch 2.9.1): `_read_docs` returns (text, spans) in auto and plain text in off, a shard without the column is unchanged in both; `tests_part1.py mask` in auto is identical to before (180,280 masked expected and read, resume identical), and with `NANOCHAT_LOSS_MASK=off` reads 0 masked tokens with identical resume. |
| dd | `nanochat/dataloader.py`, `scripts/base_train.py` | Optional global-step staged exact loader with one pass per rank, fixed validation, explicit weight/panel points and coordinated full recovery saves. Tests in `jobs/main-trunk/tests/`. | Without a schedule the existing batch stream is retained. |
| ee | `scripts/base_train.py`, `nanochat/dataloader.py` | The shape-only d12 reference skips setting the training epsilon. Every run with explicit norm_eps now uses that epsilon in forward passes, changing its training trajectory. Default epsilon still follows the input dtype. Assert and record the live setting. Optional shared schedule horizon, staged upload acknowledgements, save-start marker, and fatal staged panel errors. | Staged stops use the request file. |

(b) **No change.** The trainer already takes a local tokenizer folder from `NANOCHAT_TOKENIZER_DIR` (`nanochat/tokenizer.py`
`_udgam_tokenizer_dir()`) and a local shard folder from `NANOCHAT_DATA_DIR` (`nanochat/dataset.py`); the last
`*.parquet` by name is validation, all others train, read in name order.

(c) **No change.** `--extra-val NAME=DIR` (repeatable) reports bpb on the last parquet in DIR at every eval and at the
end, and writes `val_<NAME>/bpb` into `--results-json`. The job passes web, code and worked and writes their mean
into its own `result.json`. Caveat, and why the read number comes from `heldout_bpb.py` instead: that loader packs
documents best-fit, crops the tail of the document that does not fit and loops the file if asked for more tokens than
it holds, so it scores somewhat different bytes for each tokenizer. The `--extra-val` numbers are recorded, not read.

(d) Nothing else is changed apart from (e) above, a start-up bug fix. No answer-only loss in this batch.

## Additions (new files, not changes to the trainer)

- `scripts/to_gguf.py` (19 Nov, Stage 1.2d): runs llama.cpp's unchanged `convert_hf_to_gguf.py` on an exported Qwen3 folder; names the pre-tokenizer `gpt-2` only when tokenizer.json splits exactly as GPT-2, and otherwise refuses unless `--pre` names a stand-in (superword tokenizers have no llama.cpp equivalent). Results: jobs/lmtrain2/EXPORT.md, "Round trip".

| File | What |
|---|---|
| `gen_tapes.py` | Loads a finished checkpoint (or a random model of the same shape) and its tokenizer, greedy-decodes the tape items in length-sorted batches, stops at the piece that closes the assistant turn (read on decoded text with `tapes.fmt.parse`, so T0's spelled-out pieces and T1/T2's single ids follow one rule), writes `{"id","output","n_tokens","stop"}` for `tapes.cli score`. `--selfcheck` runs the path on a tiny random model on CPU (PASS on the Mac, 13 Nov, all three tokenizers, 1.7 s). |
| `heldout_bpb.py` | Exact held-out bits per byte: every byte of every document scored once, one document per row, the documents' UTF-8 bytes as the denominator (identical text for every arm). |
| `VENDORED.md` | This file. |

## Things the vendored trainer does that B1 has to work around (job side, no trainer change)

- `nanochat/tokenizer.py` imports `rustbpe` at module level; the kit's `posttrain-v1` pack has no `rustbpe`, so
  `scripts.base_train` would not import. The job puts a stub `rustbpe` module on `PYTHONPATH` (`jobs/rc-b1/shim/`);
  it is never called because `NANOCHAT_TOKENIZER_DIR` selects `UdgamTokenizer`.
- No FA3 on kit machines (`kernels` is not in the pack): attention runs through the SDPA fallback in
  `nanochat/flash_attention.py` (block-local masked SDPA for the 512-token sliding layers). Correct, a little slower.
- Weight decay: `base_train.py` scales it by `D_REF / target_tokens`, where `D_REF` comes from a d12 GPT reference
  built with the run's own vocabulary and an untied head. With 65,536 pieces that makes the effective Muon weight
  decay 0.5609 instead of the control's 0.4566 (+22.9%). The job passes `--weight-decay 0.28 x D_REF(32,768) /
  D_REF(65,536)` = 0.227906 for T1/T2 so the effective value is identical (0.456558) and checks the trainer's own log
  line.
- The periodic sample (`--sample-every`) encodes `"<|bos|>"` by name, which the exported folders renamed; the job
  passes `--sample-every -1`.
- `Gemma4LM.forward` asserts `kv_cache is None`, so `nanochat/engine.py` cannot drive it. Until 14 Nov `gen_tapes.py`
  recomputed the prefix at every step (exact, but up to ~65 min for 5,000 answers at 65M on an A6000). Since 14 Nov
  `gen_tapes.py` keeps each layer's keys and values itself (`_prefill`, `_step`, `generate_cached`; the model file is
  unchanged) and runs one token per row per step. The old path stays as `generate_full` (`--decode full`), and
  `--compare N` runs both. Checked equal to the old path: `--selfcheck` (tiny model, all three tokenizers) and the
  rung 1 shape on CPU in fp32 (`jobs/rc-b1/CONFIG.md`, "Cached decoding").

- (ff) Each GPT uses its own RMSNorm epsilon. GPT readers resolve the recorded effective epsilon before the configured value. Resume and fork require an explicit override to change it. Staged uploads use bounded acknowledgement polling.
- (gg) Staged M1 saves include full state. Workers continue after local saves and check STOP at evaluations and step boundaries. Optional rehearsal fingerprints cover batches, model and optimizer. Pinned FA3 records its resolved source. Standalone norm and runtime-default export accept an explicit epsilon.
- (ii) Resolve the pinned FA3 directory in the startup guard. Fingerprint logs include observed row-group reads per micro-batch and the applied values of every optimizer group on each rank.
- (hh) Optional staged checkpoint fingerprints verify model, optimizer and loader on restore. Rehearsal logs cover inputs, targets, applied schedule and device memory.
