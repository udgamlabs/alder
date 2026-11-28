"""
Train model. From root directory of the project, run as:

python -m scripts.base_train

or distributed as:

torchrun --nproc_per_node=8 -m scripts.base_train

If you are only on CPU/Macbook, you'll want to train a much much smaller LLM. Example:
python -m scripts.base_train --depth=4 --max-seq-len=512 --device-batch-size=1 --eval-tokens=512 --core-metric-every=-1 --total-batch-size=512 --num-iterations=20
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
from pathlib import Path
import hashlib
from nanochat.gpt import checkpoint_config, effective_eps
from nanochat.schedule import Schedule, scaled_decay
import gc
import json
import time
import math
import argparse
from dataclasses import asdict
from contextlib import contextmanager

import wandb
import torch
import torch.distributed as dist

from nanochat.gpt import GPT, GPTConfig, Linear
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit, tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, print_banner, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint
from nanochat.loss_eval import evaluate_bpb, evaluate_bpb_and_loss
from nanochat.engine import Engine
from nanochat.flash_attention import HAS_FA3
from scripts.base_eval import evaluate_core
print_banner()

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Pretrain base model")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# FP8 training
parser.add_argument("--fp8", action=argparse.BooleanOptionalAction, default=False, help="enable FP8 training (requires H100+ GPU)")
parser.add_argument("--fp8-head", action=argparse.BooleanOptionalAction, default=True, help="[reasoning-core] with --fp8, also run the lm_head in FP8 (default, as before); --no-fp8-head keeps it bf16 like little-lm")
parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise", "rowwise-cproj"], help="FP8 scaling recipe: tensorwise (default); rowwise (every FP8 layer; before 19 Nov this choice crashed); rowwise-cproj (only mlp.c_proj, whose input is relu^2)")
parser.add_argument("--require-fa3", action="store_true", help="[reasoning-core (aa)] on a Hopper (sm90) GPU, exit unless FlashAttention-3 is in use (never fall back to SDPA silently)")
parser.add_argument("--inductor-emulate-casts", type=str, default="auto", choices=["auto", "on", "off"], help="[reasoning-core (u)] torch._inductor.config.emulate_precision_casts; auto = on with any FP8 recipe (Inductor otherwise wrote NaN/inf into weight gradients with rowwise-cproj and with udgam-v1's tensorwise FP8 on torch 2.9.1, PC 4070; aot_eager and emulate were exact)")
parser.add_argument("--fp8-weight-cache", action=argparse.BooleanOptionalAction, default=False, help="quantise each FP8 weight once per optimizer step instead of in every gradient-accumulation micro-step")
# Model architecture
parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
parser.add_argument("--window-pattern", type=str, default="SSSL", help="sliding window pattern tiled across layers: L=full, S=half context (e.g. 'SSL')")
# UdgamLabs: Gemma 4 architecture (HF/GGUF/MLX-exportable). --depth sets the number of layers.
parser.add_argument("--arch", type=str, default="gpt", choices=["gpt", "gemma4"], help="model architecture")
parser.add_argument("--n-embd", type=int, default=1024, help="[gemma4] hidden size")
parser.add_argument("--n-head", type=int, default=16, help="[gemma4] query heads")
parser.add_argument("--n-kv-head", type=int, default=4, help="[gemma4] key/value heads")
parser.add_argument("--g4-head-dim", type=int, default=64, help="[gemma4] head dim of sliding-window layers")
parser.add_argument("--g4-global-head-dim", type=int, default=128, help="[gemma4] head dim of full-attention layers (must differ)")
parser.add_argument("--intermediate-size", type=int, default=4096, help="[gemma4] GeGLU hidden size")
parser.add_argument("--ple-dim", type=int, default=64, help="[gemma4] per-layer-embedding dim (0 = off)")
parser.add_argument("--sliding-window", type=int, default=512, help="[gemma4] sliding window size (HF semantics)")
parser.add_argument("--softcap", type=float, default=15.0, help="[gemma4] final logit softcap")
parser.add_argument("--loop-start", type=int, default=-1, help="[gemma4] first stored layer of the looped block (-1 = no looping)")
parser.add_argument("--loop-end", type=int, default=-1, help="[gemma4] end (exclusive) of the looped block")
parser.add_argument("--n-loops", type=int, default=1, help="[gemma4] times the looped block runs")
parser.add_argument("--mtp", action="store_true", help="[gemma4] add a DeepSeek-V3 style multi-token-prediction module (training only)")
parser.add_argument("--mtp-weight", type=float, default=0.3, help="[gemma4] weight of the MTP loss")
# Udgam-Loop (bytecore Stage 1)
parser.add_argument("--tie-embeddings", action="store_true", help="[gemma4] share input embedding and output head (Pocket Mathematician)")
parser.add_argument("--loop-loss", action="store_true", help="[gemma4] deep supervision: also train every intermediate loop pass")
parser.add_argument("--loop-loss-weight", type=float, default=-1.0, help="[gemma4] >=0: loss = final + w*mean(aux); <0: equal-weight average")
parser.add_argument("--loop-loss-stride", type=int, default=4, help="[gemma4] aux loop losses use every k-th position")
parser.add_argument("--loop-reinject", action="store_true", help="[gemma4] add the loop input back at every loop pass (custom runtime only)")
parser.add_argument("--abacus", type=int, default=0, help="[gemma4] digit-position embedding table size (0 = off; custom runtime only)")
parser.add_argument("--abacus-offset", type=int, default=0, help="[gemma4] max random training offset for digit positions")
parser.add_argument("--digits-reversed", action="store_true", help="little-endian numbers: reverse every digit run at load time")
parser.add_argument("--synth-arith-frac", type=float, default=0.0, help="token fraction of program-generated arithmetic worksheets (train only)")
parser.add_argument("--arith-probe", action="store_true", help="score the arithmetic probe at every eval and at the end")
parser.add_argument("--gsm-eval", type=str, default="none", choices=["none", "text", "code"], help="score GSM8K-test at the end (falsifier models)")
parser.add_argument("--gsm-dev-file", type=str, default="", help="jsonl {question, gold}: a held-out dev set scored during training (checkpoint choice)")
parser.add_argument("--gsm-dev-every", type=int, default=0, help="score the dev set (and save a checkpoint) every N steps")
parser.add_argument("--gsm-eval-n", type=int, default=0, help="limit GSM8K problems (0 = all 1,319)")
parser.add_argument("--results-json", type=str, default="", help="write the final metrics (val bpb, extra vals, EMA, arith probe) to this file")
parser.add_argument("--optimizer", type=str, default="muon", choices=["muon", "muonh"], help="matrix optimizer: muon (cautious WD) or muonh (Hyperball, no WD, matrix LR decays linearly over the whole run)")
parser.add_argument("--tst-s", type=int, default=1, help="Token Superposition Training bag size s (1 = off)")
parser.add_argument("--tst-frac", type=float, default=0.0, help="fraction of steps run in the TST superposition phase")
# UdgamLabs: extra held-out sets (e.g. task data) and end-of-training weight averaging
parser.add_argument("--extra-val", type=str, action="append", default=[], help="NAME=DIR: also report val bpb on the last parquet in DIR (repeatable)")
parser.add_argument("--ema-start-frac", type=float, default=-1.0, help="keep an EMA of the weights from this fraction of training onward (-1 = off)")
parser.add_argument("--ema-beta", type=float, default=0.998, help="EMA decay per step")
parser.add_argument("--seed", type=int, default=42, help="torch seed for init")
parser.add_argument("--phase-b-data-dir", type=str, default="", help="switch training data to these shards at --phase-b-start-frac (default: when LR warmdown starts)")
parser.add_argument("--phase-b-start-frac", type=float, default=-1.0, help="fraction of num_iterations at which to switch to --phase-b-data-dir (-1 = at LR warmdown start)")
parser.add_argument("--init-from", type=str, default="", help="continued pretraining: initialise the model weights from this state-dict file (e.g. model_ema_007500.pt) with a fresh optimizer and schedule; ignored when resuming this run's own checkpoint")
# Training horizon (only one used, in order of precedence)
parser.add_argument("--num-iterations", type=int, default=-1, help="explicit number of optimization steps (-1 = disable)")
parser.add_argument("--target-flops", type=float, default=-1.0, help="calculate num_iterations to reach target_flops (-1 = disable)")
parser.add_argument("--target-param-data-ratio", type=float, default=12, help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)")
# Optimization
parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.")
parser.add_argument("--total-batch-size", type=int, default=-1, help="total batch size in tokens. decent numbers are e.g. 524288. (-1 = auto-compute optimal)")
parser.add_argument("--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.008, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--weight-decay", type=float, default=0.28, help="cautious weight decay for the Muon optimizer (for weights)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
# Evaluation
parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=80*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--core-metric-every", type=int, default=2000, help="evaluate CORE metric every N steps (-1 = disable)")
parser.add_argument("--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric")
parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
# Output
parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
# reasoning-core change (i): little-lm match switches (jobs/match0/MATCH_SPEC.md). Every default keeps the old behaviour.
parser.add_argument("--preset", type=str, default="", choices=["", "little-lm", "little-lm-3.8b", "udgam-v1", "relu2-core", "option-a"], help="named defaults (explicit flags still win): little-lm = every value his write-up states, at any size; little-lm-3.8b adds his shape and batch")
parser.add_argument("--tokenizer", type=str, default="", choices=["", "gpt2", "gpt2-ctl16"], help="'' = NANOCHAT_TOKENIZER_DIR / base-dir tokenizer as before; gpt2 = tiktoken GPT-2 (50,257 ids, BOS <|endoftext|>)")
parser.add_argument("--gqa-ratio", type=int, default=1, help="[gpt] query heads per key/value head (1 = full MHA as before; little-lm 3)")
parser.add_argument("--rope-base", type=float, default=100000.0, help="[gpt] RoPE theta (little-lm 10,000)")
parser.add_argument("--norm-eps", type=float, default=-1.0, help="[gpt] RMSNorm eps; < 0 = torch default (dtype eps) as before (little-lm 1e-6)")
parser.add_argument("--qk-scale", type=float, default=1.2, help="[gpt] Q and K multiplier after QK-norm (not stated for little-lm)")
parser.add_argument("--smear", action=argparse.BooleanOptionalAction, default=True, help="[gpt] previous-token smear (nanochat extra)")
parser.add_argument("--backout", action=argparse.BooleanOptionalAction, default=True, help="[gpt] mid-layer backout (nanochat extra)")
parser.add_argument("--x0-blend", action=argparse.BooleanOptionalAction, default=True, help="[gpt] x0 blend at every layer (nanochat extra)")
parser.add_argument("--mlp", type=str, default="relu2", choices=["relu2", "swiglu"], help="[gpt] MLP: relu2 4x ungated (as before) | swiglu (exports as Llama/Qwen3)")
parser.add_argument("--swiglu-init-scale", type=float, default=1.0, help="[gpt] (y) multiplier on the uniform init bound of a SwiGLU MLP's c_fc and c_up (1.0 = as before)")
parser.add_argument("--mlp-hidden", type=int, default=0, help="[gpt] MLP hidden size (0 = 4d for relu2, 8/3 d rounded up to 128 for swiglu)")
parser.add_argument("--qk-norm-learned", action=argparse.BooleanOptionalAction, default=False, help="[gpt] learned per-channel QK-norm scales before RoPE (Qwen3's q_norm/k_norm); init --qk-scale")
parser.add_argument("--attn-gate", type=str, default="none", choices=["none", "head", "elem"], help="[gpt] sigmoid gate on the attention output per head (head) or per channel (elem), arXiv 2505.06708")
parser.add_argument("--value-embeds", type=str, default="alt", choices=["alt", "none"], help="[gpt] value embeddings on alternating layers (as before) or none")
parser.add_argument("--logit-softcap", type=float, default=15.0, help="[gpt] final logit softcap (0 = off)")
parser.add_argument("--pad-vocab-to", type=int, default=64, help="[gpt] pad the vocabulary to a multiple of this (little-lm 64)")
parser.add_argument("--master-dtype", type=str, default="auto", choices=["auto", "bf16", "bf16-sr", "fp32", "dist-fp32"], help="auto = fp32 matrices and head, bf16 tables (as before); bf16 = every parameter and optimizer state in bf16, round-to-nearest (little-lm); bf16-sr = bf16 parameters written back with stochastic rounding, second moments fp32; fp32 = every parameter (tables too) and state fp32; dist-fp32 = fp32 on more than one GPU (the sharded optimizer makes it fit), bf16-sr on one (19 Nov audit)")
parser.add_argument("--opt-state-dtype", type=str, default="param", choices=["param", "fp32"], help="first moments (Muon momentum, AdamW exp_avg): param = the parameter's dtype (as before); fp32")
parser.add_argument("--fused-ce", type=str, default="none", choices=["none", "liger", "chunked", "auto"], help="[gpt] fused linear + softcapped cross-entropy for the training loss. auto (presets, 19 Nov): the plain compiled loss unless one micro-batch's logits (rows x T x padded vocab x ~12 bytes) would exceed 20%% of the GPU's memory, then liger. levers0 (H100): plain 229,934 vs liger 133,090 tok/s at 0.35B")
parser.add_argument("--horizon-steps", type=int, help="shared update count for warmup and actual-token decay scaling")
parser.add_argument("--override-norm-eps", action="store_true", help="allow a deliberate change from checkpoint epsilon")
parser.add_argument("--state-fingerprint", action="store_true", help="verify exact staged checkpoint restores")
parser.add_argument("--fingerprint-log", help="write per-rank replay evidence for a short rehearsal")
parser.add_argument("--wd-tokens", type=str, default="target", choices=["target", "actual"], help="[reasoning-core (bb)] token horizon D in the weight-decay rescaling: target = target_param_data_ratio x params (as before); actual = the run's own tokens (num_iterations x batch)")
parser.add_argument("--wd-schedule", type=str, default="cosine", choices=["cosine", "flat", "auto"], help="[reasoning-core (bb)] Muon weight decay over the run: cosine to 0 (as before); flat; auto = flat when --warmdown-ratio is 0 (a constant-rate trunk), else cosine")
parser.add_argument("--lr-scaling", type=str, default="auto", choices=["auto", "off"], help="auto = batch sqrt(B/B_ref) and width 1/sqrt(d/768) LR scaling and weight-decay rescaling (as before); off = the LR flags are used literally")
parser.add_argument("--muon-momentum", type=float, default=-1.0, help="fixed Muon momentum (< 0 = the 0.85->0.97->0.90 schedule as before; little-lm 0.95)")
parser.add_argument("--warmup-frac", type=float, default=-1.0, help="warmup as a fraction of num_iterations (< 0 = use --warmup-steps as before; little-lm 0.05)")
parser.add_argument("--core-final-max-per-task", type=int, default=0, help="examples per task for the CORE run at the last step (0 = --core-metric-max-per-task, as before; -1 = all)")
parser.add_argument("--core-max-seq-len", type=int, default=0, help="CORE: crop prompts longer than this to their last tokens (0 = no crop, as before; little-lm 2,048)")
parser.add_argument("--panel-dir", type=str, default="", help="held-out panel folder (*.parquet, 'text'): bits per byte per file at the end and every --panel-every steps")
parser.add_argument("--panel-every", type=int, default=0, help="also score the panel every N steps (0 = only at the end)")
parser.add_argument("--panel-max-bytes", type=float, default=0, help="score at most this many UTF-8 bytes per panel file (0 = all)")
parser.add_argument("--exact-loader", action=argparse.BooleanOptionalAction, default=False, help="exact data resume: save the loader state and the next batch beside each checkpoint (ExactBestFitLoader)")
parser.add_argument("--async-h2d", action=argparse.BooleanOptionalAction, default=False, help="with --exact-loader: pinned host buffer + non-blocking batch copy guarded by a CUDA event (default: synchronous copy, as before)")
parser.add_argument("--keep-crop-tail", action=argparse.BooleanOptionalAction, default=False, help="with --exact-loader: a cropped document's tail goes back to the buffer as [BOS]+tail instead of being dropped (default: dropped, as before)")
parser.add_argument("--save-pre-cooldown", action=argparse.BooleanOptionalAction, default=False, help="also save a checkpoint at the step the LR warmdown starts (the trunk point cooldown branches start from)")
parser.add_argument("--branch-from", type=str, default="", help="start a cooldown branch: load model + optimizer from this checkpoint DIR at --branch-step, continue the step count there, fresh data loader on this run's data; the warmdown runs from --branch-step to --num-iterations")
parser.add_argument("--branch-step", type=int, default=-1, help="the trunk step to branch from (a pre-cooldown checkpoint)")
parser.add_argument("--avg-last-frac", type=float, default=0.0, help="uniform average of the weights over the last fraction of the run (snapshots every --avg-every steps, kept in fp32 on the CPU); evaluated and saved beside the raw weights (0 = off)")
parser.add_argument("--avg-every", type=int, default=10, help="steps between averaging snapshots")
parser.add_argument("--loss-mask-guard", action=argparse.BooleanOptionalAction, default=None, help="mean loss as sum / max(1, valid targets), so an all-masked micro-batch gives 0 instead of NaN (default: on when the training shards have a loss_mask column; off keeps PyTorch's mean exactly as before)")
parser.add_argument("--loss-mask", type=str, default="auto", choices=["auto", "off"], help="reasoning-core change (cc): auto (default, as before) applies a shard's loss_mask spans when the column is present; off ignores the column and trains on every target (a corpus built with spans can then be trained as the unmasked screen arm was)")
parser.add_argument("--stop-at-step", type=int, default=-1, help="save a checkpoint at this step and exit (resumable; e.g. little-lm stopped at ~28,000 of 32,000)")
parser.add_argument("--save-final", action=argparse.BooleanOptionalAction, default=True, help="save a checkpoint at the last step (default, as before); --no-save-final for speed probes")
parser.add_argument("--compile-mode", type=str, default="", help="torch.compile mode for the model ('' = default, as before; e.g. max-autotune-no-cudagraphs)")
parser.add_argument("--mem-cap", type=float, default=0.0, help="cap the CUDA caching allocator at this fraction of the card (0 = no cap, as before; WSL spills past the card instead of raising OOM)")
parser.add_argument("--loss-log", type=str, default="", help="append one JSON line per step (step, raw train loss of the last micro-step, lrm, dt) to this file")
PRESETS = {
    # Every value little-lm 3.8B states (https://hugovergnes.github.io/little-lm-3-8b, v1.1; MATCH_SPEC.md). Not set
    # here because not stated: the QK x1.2, the VE gate form, Muon's variant beyond lr/momentum/wd (ours: Polar Express,
    # NorMuon, MuonEq, Muon+ and the per-shape aspect LR factor), init details. smear, backout and the x0 blend are
    # switched off because his architecture list (which names layer_scale and value_embeddings) does not include them.
    "little-lm": dict(
        tokenizer="gpt2", max_seq_len=2048, head_dim=128, window_pattern="L", gqa_ratio=3, rope_base=10000.0,
        norm_eps=1e-6, smear=False, backout=False, x0_blend=False, pad_vocab_to=64,
        master_dtype="bf16", fused_ce="auto", fp8=True, fp8_head=False, fp8_recipe="tensorwise",
        lr_scaling="off", matrix_lr=0.02, embedding_lr=0.1414, unembedding_lr=0.002828,
        scalar_lr=0.5,   # resid_lambdas get scalar_lr x 0.01 = 0.005 = his scalars group (betas 0.8/0.95, wd 0.05)
        weight_decay=0.0, muon_momentum=0.95, warmup_frac=0.05, warmdown_ratio=0.5, final_lr_frac=0.05,
        core_max_seq_len=2048,
    ),
}
# udgam-v1 (19 Nov): every component exports to a standard architecture (Qwen3 dense: HF Qwen3ForCausalLM, llama.cpp
# "qwen3", MLX) or folds into one exactly (the per-layer residual scalars; parameter-free norms = weight 1; QK x scale ->
# q_norm/k_norm weights). Off because they cannot be exported or folded (jobs/lmtrain2/EXPORT.md): value embeddings,
# smear, backout, x0 blend, the logit softcap; relu^2 (exports only to Arcee/Nemotron, which have no QK-norm) gives way
# to SwiGLU. The attention gate is a screen flag (exports only as Qwen3-Next). Optimizer side as nanochat tuned it:
# cautious weight decay, the momentum schedule, batch and width LR scaling. Schedule: short warmup, constant, a 20%
# cooldown to 0. Not yet proven: screens decide (relu2 vs swiglu, gate, softcap, extras).
PRESETS["udgam-v1"] = dict(
    tokenizer="gpt2", max_seq_len=2048, head_dim=128, window_pattern="L", gqa_ratio=3, rope_base=10000.0,
    norm_eps=1e-6, smear=False, backout=False, x0_blend=False, value_embeds="none", mlp="swiglu", qk_norm_learned=True,
    attn_gate="none", logit_softcap=0.0, pad_vocab_to=64,
    master_dtype="dist-fp32", fused_ce="auto", fp8=True, fp8_head=False, fp8_weight_cache=True,
    lr_scaling="auto", warmup_frac=0.01, warmdown_ratio=0.2, final_lr_frac=0.0, core_max_seq_len=2048,
)
# relu2-core (20 Nov, change v): the trainer's default architecture, which won screen (c) per GPU-second at d12
# (relu^2 4x MLP, value embeddings on alternating layers, smear / backout / x0 blend, MHA, logit softcap 15, QK x1.2,
# RoPE 100k: jobs/screens1/results/colab_c/VERDICT.md), with full-context attention, GPT-2, and udgam-v1's optimizer
# side and schedule. Master weights and FP8 are left at the trainer defaults here; datascreen0 sets them per arm.
PRESETS["relu2-core"] = dict(
    tokenizer="gpt2", max_seq_len=2048, head_dim=128, window_pattern="L", pad_vocab_to=64,
    fused_ce="auto", lr_scaling="auto", warmup_frac=0.01, warmdown_ratio=0.2, final_lr_frac=0.0, core_max_seq_len=2048,
)
# option-a = "Shape X" (20 Nov; founder's lock of 09:06 IST, upgraded at 10:03 IST, registry/decisions.md "Shape X";
# changes w, z): the exportable core c2-best from the screens' one-switch ladder, at 24 x 2,304 with GQA 3:1: SwiGLU
# (hidden 6,144), no value embeddings, no smear / backout / x0 blend, no logit softcap, RoPE base 100k, fixed QK-norm
# x1.2, no attention gate, full causal attention, norm eps 1e-6, 18 query / 6 key-value heads of 128; GPT-2 with 16
# control tokens (gpt2-ctl16, vocabulary 50,273 in the padded 50,304 table). 1.591B parameters, 1.475B matmul weights,
# 6N = 8.85 GFLOPs a token. Optimizer side and schedule as udgam-v1; FP8 off until scale8's H100 check passes.
PRESETS["option-a"] = dict(
    tokenizer="gpt2-ctl16", depth=24, aspect_ratio=96, max_seq_len=2048, head_dim=128, window_pattern="L", gqa_ratio=3,
    rope_base=100000.0, norm_eps=1e-6, smear=False, backout=False, x0_blend=False, value_embeds="none", mlp="swiglu",
    qk_norm_learned=False, qk_scale=1.2, attn_gate="none", logit_softcap=0.0, pad_vocab_to=64,
    master_dtype="dist-fp32", fused_ce="auto", fp8=False, fp8_head=False, fp8_weight_cache=True,
    lr_scaling="auto", warmup_frac=0.01, warmdown_ratio=0.2, final_lr_frac=0.0, core_max_seq_len=2048,
    wd_tokens="actual", wd_schedule="auto",
)
PRESETS["little-lm-3.8b"] = dict(PRESETS["little-lm"], depth=28, aspect_ratio=109, total_batch_size=2293760,
                                 device_batch_size=20, num_iterations=32000)
parser.add_argument("--stage-schedule", help="JSON stages with start, name and files relative to NANOCHAT_DATA_DIR")
parser.add_argument("--weight-steps", type=int, nargs="+", default=[], help="weights and BOS panel at these steps")
parser.add_argument("--rolling-seconds", type=float, default=0, help="wall time between full recovery saves")
parser.add_argument("--stop-request", help="driver touches this file at the cooperative deadline")
_pre, _ = parser.parse_known_args()
if _pre.preset:
    parser.set_defaults(**PRESETS[_pre.preset])
args = parser.parse_args()
os.environ["NANOCHAT_LOSS_MASK"] = args.loss_mask   # read by nanochat.dataloader._read_docs (change cc)
if args.tokenizer:
    os.environ["NANOCHAT_TOKENIZER"] = args.tokenizer   # read by nanochat.tokenizer.get_tokenizer / get_token_bytes
user_config = vars(args).copy()  # for logging
# -----------------------------------------------------------------------------
# Compute init and wandb logging

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda" and args.mem_cap > 0:
    torch.cuda.set_per_process_memory_fraction(args.mem_cap)
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project=os.environ.get("WANDB_PROJECT", "nanochat"), name=args.run, config=user_config)

# Flash Attention status
from nanochat.flash_attention import USE_FA3, FA3_SOURCE, FA3_LOAD_ERRORS, require_fa3
using_fa3 = USE_FA3
if args.require_fa3:   # reasoning-core change (aa): fail, never fall back silently, on a Hopper card
    require_fa3()
if using_fa3:
    print0(f"✓ Using Flash Attention 3: efficient, new and awesome. ({FA3_SOURCE})")
else:
    print0("!" * 80)
    if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16:
        print0(f"WARNING: Flash Attention 3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}. Using PyTorch SDPA fallback")
    else:
        print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback" + (f" ({'; '.join(FA3_LOAD_ERRORS)[:300]})" if FA3_LOAD_ERRORS else ""))
    print0("WARNING: Training will be less efficient without FA3")
    if args.window_pattern != "L":
        print0(f"WARNING: SDPA has no support for sliding window attention (window_pattern='{args.window_pattern}'). Your GPU utilization will be terrible.")
        print0("WARNING: Recommend using --window-pattern L for full context attention without alternating sliding window patterns.")
    print0("!" * 80)

# -----------------------------------------------------------------------------
# Tokenizer will be useful for evaluation and also we need the vocab size to init the model
tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}")

# -----------------------------------------------------------------------------
# Initialize the Model

from nanochat import udgam_loop
# reasoning-core change (e): digit tables only when a digit feature uses them. They need SentencePiece-style "▁0".."▁9"
# pieces, which byte-level tokenizers (T1, T2) do not have, so the unconditional call stopped them at start-up.
_want_digits = args.abacus > 0 or args.digits_reversed or args.synth_arith_frac > 0 or args.arith_probe
_digit_tabs = udgam_loop.digit_tables(tokenizer) if (hasattr(tokenizer, "tok") and _want_digits) else ([], [])
if args.digits_reversed or args.synth_arith_frac > 0 or args.arith_probe:
    udgam_loop.configure(tokenizer, digits_reversed=args.digits_reversed, synth_frac=args.synth_arith_frac, seed=args.seed)
    print0(f"Udgam-Loop data: digits_reversed={args.digits_reversed} synth_arith_frac={args.synth_arith_frac}")

def build_model_meta(depth, arch=None, ref=False):
    """Build a model on meta device for a given depth (shapes/dtypes only, no data). ref=True: the d12 reference
    used for the batch/horizon rules, built exactly as before (MHA, default switches, pad 64)."""
    if (arch or args.arch) == "gemma4":
        from nanochat.gemma4 import Gemma4Config, Gemma4LM
        config = Gemma4Config(
            sequence_len=args.max_seq_len, vocab_size=vocab_size, n_layer=depth, n_head=args.n_head,
            n_kv_head=args.n_kv_head, n_embd=args.n_embd, head_dim=args.g4_head_dim,
            global_head_dim=args.g4_global_head_dim, intermediate_size=args.intermediate_size,
            ple_dim=args.ple_dim, window_pattern=args.window_pattern, sliding_window=args.sliding_window,
            final_logit_softcap=args.softcap,
            loop_start=args.loop_start, loop_end=args.loop_end, n_loops=args.n_loops, mtp=args.mtp,
            loop_loss=args.loop_loss, loop_loss_stride=args.loop_loss_stride, loop_loss_weight=args.loop_loss_weight, loop_reinject=args.loop_reinject,
            abacus=args.abacus, abacus_offset=args.abacus_offset, tie_embeddings=args.tie_embeddings,
            digit_ids=tuple(_digit_tabs[0]), digit_space_ids=tuple(_digit_tabs[1]),
        )
        with torch.device("meta"):
            return Gemma4LM(config)
    # Model dim is nudged up to nearest multiple of head_dim for clean division
    # (FA3 requires head_dim divisible by 8, and this guarantees head_dim == args.head_dim exactly)
    base_dim = depth * args.aspect_ratio
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    if ref:
        config = GPTConfig(
            sequence_len=args.max_seq_len, vocab_size=vocab_size,
            n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
            window_pattern=args.window_pattern,
        )
        with torch.device("meta"):
            return GPT(config)
    assert num_heads % args.gqa_ratio == 0, f"--gqa-ratio {args.gqa_ratio} does not divide {num_heads} heads (width {model_dim})"
    config = GPTConfig(
        sequence_len=args.max_seq_len, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads // args.gqa_ratio, n_embd=model_dim,
        window_pattern=args.window_pattern,
        rope_base=args.rope_base, norm_eps=args.norm_eps, qk_scale=args.qk_scale,
        smear=args.smear, backout=args.backout, x0_blend=args.x0_blend,
        mlp=args.mlp, mlp_hidden=args.mlp_hidden, swiglu_init_scale=args.swiglu_init_scale, qk_norm_learned=args.qk_norm_learned, attn_gate=args.attn_gate,
        value_embeds=args.value_embeds, logit_softcap=args.logit_softcap,
    )
    with torch.device("meta"):
        model_meta = GPT(config, pad_vocab_size_to=args.pad_vocab_to)
    return model_meta

# Build the model, move to device, init the weights
model = build_model_meta(args.depth) # 1) Build on meta device (only shapes/dtypes, no data)
model_config = model.config
model_config_kwargs = asdict(model_config)
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
torch.manual_seed(args.seed)
model.to_empty(device=device) # 2) All tensors get storage on target device but with uninitialized (garbage) data
model.init_weights() # 3) All tensors get initialized
if getattr(model, "mtp", None) is not None:
    model.mtp_weight = args.mtp_weight
if args.optimizer == "muonh":
    model.init_nonzero_outputs()
if args.master_dtype == "dist-fp32":
    args.master_dtype = "fp32" if ddp_world_size > 1 else "bf16-sr"
    print0(f"Master weights (dist-fp32): {args.master_dtype} on {ddp_world_size} GPU(s)")
if args.master_dtype in ("bf16", "bf16-sr"):   # reasoning-core change (i, k): bf16 master weights (little-lm)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    print0(f"Master weights: every parameter in bf16 ({'stochastic rounding' if args.master_dtype == 'bf16-sr' else 'round to nearest'})")
elif args.master_dtype == "fp32":   # reasoning-core change (k): the tables too (init_weights casts them to bf16)
    for p in model.parameters():
        p.data = p.data.float()
    print0("Master weights: every parameter in fp32")
if args.fused_ce == "auto":   # reasoning-core change (q): plain compiled loss unless the logits would crowd memory
    _pv = ((vocab_size + args.pad_vocab_to - 1) // args.pad_vocab_to) * args.pad_vocab_to
    _logit_bytes = args.device_batch_size * args.max_seq_len * _pv * 12
    _total = torch.cuda.get_device_properties(0).total_memory if device_type == "cuda" else float("inf")
    args.fused_ce = "none" if _logit_bytes <= 0.2 * _total else "liger"
    print0(f"fused-ce auto: logits ~{_logit_bytes / 2**30:.1f} GiB per micro-batch vs {_total / 2**30:.0f} GiB card -> {args.fused_ce}")
if args.fused_ce != "none":
    assert args.arch == "gpt", "--fused-ce is wired for --arch gpt only"
    from nanochat.fused_ce import make_fused_ce
    model.fused_ce = make_fused_ce(args.fused_ce, compiled=(device_type == "cuda"), softcap=args.logit_softcap)
    print0(f"Training loss: fused linear + softcapped CE ({args.fused_ce})")
if args.core_max_seq_len > 0:
    model.max_seq_len = args.core_max_seq_len
if args.loss_mask_guard is None and args.loss_mask == "off":   # (cc) no spans are read, so no all-masked batches
    args.loss_mask_guard = False
if args.loss_mask_guard is None:   # reasoning-core change (p): on automatically when the shards carry loss masks
    try:
        import pyarrow.parquet as _pq
        from nanochat.dataset import list_parquet_files
        _f = list_parquet_files()
        args.loss_mask_guard = bool(_f) and "loss_mask" in _pq.ParquetFile(_f[0]).schema_arrow.names
    except Exception:
        args.loss_mask_guard = False
if args.loss_mask_guard:
    model.safe_mean = True
    print0("Loss: mean over valid targets with a floor of 1 (all-masked micro-batches give 0, counted in the loss log)")   # core_eval.py crops prompts to their last tokens when this is set

# If we are resuming, overwrite the model parameters with those of the checkpoint
base_dir = get_base_dir()
output_dirname = args.model_tag if args.model_tag else f"d{args.depth}" # e.g. d12
checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
resuming = args.resume_from_step != -1
if resuming:
    print0(f"Resuming optimization from step {args.resume_from_step}")
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank)
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data # free up this memory after the copy
elif args.branch_from:   # reasoning-core change (s): a cooldown branch from a trunk checkpoint
    assert args.branch_step >= 0, "--branch-from needs --branch-step"
    print0(f"Branching from {args.branch_from} step {args.branch_step} (model + optimizer; fresh data loader)")
    model_data, branch_optimizer_data, branch_meta = load_checkpoint(args.branch_from, args.branch_step, device, load_optimizer=True, rank=ddp_rank)
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data
elif args.init_from:
    print0(f"Initialising weights from {args.init_from} (fresh optimizer, step 0)")
    init_sd = torch.load(args.init_from, map_location=device)
    init_sd = {k.removeprefix("_orig_mod."): v for k, v in init_sd.items()}
    model.load_state_dict(init_sd, strict=True, assign=True)
    del init_sd
if args.arch == "gpt" and (resuming or args.branch_from) and not args.override_norm_eps:
    saved_eps = checkpoint_config(meta_data if resuming else branch_meta)["norm_eps"]
    if effective_eps(saved_eps) != model.norm_eps:
        raise ValueError("epsilon differs from the checkpoint; use --override-norm-eps for a deliberate change")
if (resuming or args.init_from) and getattr(model.config, "tie_embeddings", False):
    model.lm_head.weight = model.model.embed_tokens.weight   # assign=True loads two separate Parameters: re-tie them

# -----------------------------------------------------------------------------
# FP8 training initialization and management (this has to be done before torch.compile)

# Convert Linear layers to Float8Linear if --fp8 is set
if args.fp8 and device_type == "cuda" and torch.cuda.get_device_capability() < (8, 9):
    print0(f"Warning: FP8 needs SM 8.9+ (this GPU: SM {torch.cuda.get_device_capability()}), ignoring --fp8")
    args.fp8 = False
if args.fp8:
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
    else:
        # our custom fp8 is simpler than torchao, written for exact API compatibility
        from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
        # from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        import torch.nn as nn

        # Filter: dims must be divisible by 16 (FP8 hardware requirement) large enough
        def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            if min(mod.in_features, mod.out_features) < 128:
                return False
            if not args.fp8_head and fqn == "lm_head":   # reasoning-core change (i): head stays bf16 (little-lm)
                return False
            return True

        fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe, cache=args.fp8_weight_cache)
        num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        convert_to_float8_training(model, config=fp8_config, module_filter_fn=fp8_module_filter)
        num_fp8 = sum(1 for m in model.modules() if 'Float8' in type(m).__name__)
        num_skipped = num_linear - num_fp8
        print0(f"✓ FP8 training enabled ({args.fp8_recipe} scaling) - converted {num_fp8}/{num_linear} linear layers, skipped {num_skipped} (too small)")

# Context manager to temporarily disable FP8 so that model evaluation remains in BF16
@contextmanager
def disable_fp8(model):
    """Temporarily swap Float8Linear modules with nn.Linear for BF16 evaluation.

    CastConfig is a frozen dataclass, so we can't mutate scaling_type. Instead,
    we swap out Float8Linear modules entirely and restore them after.
    """
    import torch.nn as nn

    # Find all Float8Linear modules and their locations
    fp8_locations = []  # list of (parent_module, attr_name, fp8_module)
    for name, module in model.named_modules():
        if 'Float8' in type(module).__name__:
            if '.' in name:
                parent_name, attr_name = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))

    if not fp8_locations:
        yield  # No FP8 modules, nothing to do
        return

    # Swap Float8Linear -> Linear (our custom class that casts weights to match input dtype)
    # Use device="meta" to avoid VRAM spike - the weight tensor will be swapped in afterwards
    for parent, attr_name, fp8_module in fp8_locations:
        linear = Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",  # Use meta device to avoid unnecessary VRAM allocation
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight  # share, don't copy
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)

    try:
        yield
    finally:
        # Restore Float8Linear modules
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)

# -----------------------------------------------------------------------------
# Compile the model

orig_model = model # original, uncompiled model, for saving raw model state_dict and for inference/evaluation (because the shapes may change shape)
# (u2, 20 Nov): auto = on with any FP8 recipe. After rowwise-cproj, udgam-v1 (SwiGLU, tensorwise FP8) also went NaN at
# step 2-3 under Inductor on the PC (torch 2.9.1) and was finite with emulate on or FP8 off [MEASURED]; on tensorwise
# the cost was ~0 (69,406 vs 69,969 tokens/s).
_emulate = args.inductor_emulate_casts == "on" or (args.inductor_emulate_casts == "auto" and args.fp8)
if _emulate:   # reasoning-core change (u), 20 Nov 2026
    import torch._inductor.config as _inductor_config
    _inductor_config.emulate_precision_casts = True
    print0("Inductor: emulate_precision_casts on (FP8; see --inductor-emulate-casts)")
model = torch.compile(model, dynamic=False, **({"mode": args.compile_mode} if args.compile_mode else {})) # the inputs to model will never change shape so dynamic=False is safe

# -----------------------------------------------------------------------------
# Scaling laws and muP extrapolations to determine the optimal training horizon, batch size, learning rates, weight decay.

# Get the parameter counts of our model
param_counts = model.num_scaling_params()
print0(f"Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts['total']
num_flops_per_token = model.estimate_flops()
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

# 1) Use scaling laws to determine the optimal training horizon in tokens
# The compute-optimal models satisfy the Tokens:Params ratio of --target-param-data-ratio (derived experimentally via scaling laws analysis).
# We've already initialized the model so we have Params. Optimal Tokens is now simply target-param-data-ratio * Params
def get_scaling_params(m):
    # As for which params to use exactly, transformer matrices + lm_head gives cleanest scaling laws (see dev/LOG.md Jan 27, 2026)
    params_counts = m.num_scaling_params()
    scaling_params = params_counts['transformer_matrices'] + params_counts['lm_head']
    return scaling_params
num_scaling_params = get_scaling_params(model)
target_tokens = int(args.target_param_data_ratio * num_scaling_params) # optimal tokens for the model we are about to train

# Our reference model is d12, this is where a lot of hyperparameters are tuned and then transfered to higher depths (muP style)

d12_ref = build_model_meta(12, arch="gpt", ref=True) # creates the model on meta device
D_REF = args.target_param_data_ratio * get_scaling_params(d12_ref) # compute-optimal d12 training horizon in tokens (measured empirically)
B_REF = 2**19 # optimal batch size at d12 ~= 524,288 tokens (measured empirically)

# 2) Now that we have the token horizon, we can calculate the optimal batch size
# We follow the Power Lines paper (Bopt ∝ D^0.383), ref: https://arxiv.org/abs/2505.13738
# The optimal batch size grows as approximately D^0.383, so e.g. if D doubles from d12 to d24, B should grow by 2^0.383 ≈ 1.3x.
total_batch_size = args.total_batch_size # user-provided override is possible
if total_batch_size == -1:
    batch_size_ratio = target_tokens / D_REF
    predicted_batch_size = B_REF * batch_size_ratio ** 0.383
    total_batch_size = 2 ** round(math.log2(predicted_batch_size)) # clamp to nearest power of 2 for efficiency
    print0(f"Auto-computed optimal batch size: {total_batch_size:,} tokens")

# 3) Knowing the batch size, we can now calculate a learning rate correction (bigger batch size allows higher learning rates)
batch_lr_scale = 1.0
batch_ratio = total_batch_size / B_REF # B/B_ref
if args.lr_scaling == "off":
    print0("LR scaling off: --matrix-lr, --embedding-lr, --unembedding-lr, --scalar-lr and --weight-decay are used literally")
elif batch_ratio != 1.0:
    # SGD: linear scaling with batch size is standard (not used in nanochat)
    # AdamW: sqrt scaling is standard: η ∝ √(B/B_ref)
    # Muon: we will use the same scaling for Muon as for AdamW: η ∝ √(B/B_ref) (not studied carefully, assumption!)
    batch_lr_scale = batch_ratio ** 0.5 # η ∝ √(B/B_ref)
    print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})")

# 4) Knowing the batch size and the token horizon, we can now calculate the appropriate weight decay scaling
# We adopt the T_epoch framework from https://arxiv.org/abs/2405.13698
# Central idea of the paper is that T_epoch = B/(η·λ·D) should remain constant.
# Above, we used learning rate scaling η ∝ √(B/B_ref). So it's a matter of ~10 lines of math to derive that to keep T_epoch constant, we need:
# λ = λ_ref · √(B/B_ref) · (D_ref/D)
# Note that these papers study AdamW, *not* Muon. We are blindly following AdamW theory for scaling hoping it ~works for Muon too.
weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)
if args.lr_scaling == "off":
    weight_decay_scaled = args.weight_decay
if weight_decay_scaled != args.weight_decay:
    print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}")

# -----------------------------------------------------------------------------
# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
optimizer = model.setup_optimizer(
    # AdamW hyperparameters
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    # Muon hyperparameters
    matrix_lr=args.matrix_lr * batch_lr_scale,
    weight_decay=weight_decay_scaled,
    **({"hyperball": True} if args.optimizer == "muonh" else {}),
    **({"dmodel_lr_scale": 1.0} if args.lr_scaling == "off" else {}),
)
for _g in optimizer.param_groups:   # reasoning-core change (k): SR and state dtype per group (read by MuonAdamW)
    if args.master_dtype == "bf16-sr":
        _g["sr"] = True
    if args.opt_state_dtype == "fp32":
        _g["state_fp32"] = True
for _g in optimizer.param_groups:
    print0(f"param group {_g['kind']:5s} n={len(_g['params']):3d} lr={_g['lr']:.6g}" + (f" betas={_g['betas']} wd={_g['weight_decay']}" if _g['kind'] == 'adamw' else f" wd={_g['weight_decay']}"))

if args.state_fingerprint and (resuming or args.branch_from):
    saved = optimizer_data if resuming else branch_optimizer_data
    for old, new in zip(saved["param_groups"], optimizer.param_groups, strict=True):
        if any(old[k] != new[k] for k in ("initial_lr", "kind")):
            raise ValueError("optimizer recipe differs at resume")
    del saved
if resuming:
    optimizer.load_state_dict(optimizer_data)
    del optimizer_data
elif args.branch_from:
    optimizer.load_state_dict(branch_optimizer_data)
    del branch_optimizer_data

# -----------------------------------------------------------------------------
# GradScaler for fp16 training (bf16/fp32 don't need it — bf16 has the same exponent range as fp32)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# -----------------------------------------------------------------------------
# Initialize the DataLoaders for train/val
dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]
data_phase = meta_data.get("data_phase", "A") if resuming else "A"
build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device)
if args.stage_schedule and not args.exact_loader:
    raise ValueError("--stage-schedule requires --exact-loader")
if args.exact_loader:
    # reasoning-core change (i): exact data resume (ExactBestFitLoader; same batches as the default loader from step 0)
    assert not args.phase_b_data_dir and args.tst_s == 1, "--exact-loader does not support Phase B or TST"
assert args.exact_loader or not (args.keep_crop_tail or args.async_h2d), "--keep-crop-tail and --async-h2d need --exact-loader"
if args.exact_loader:
    from nanochat.dataloader import ExactBestFitLoader
    loader_path = lambda st: os.path.join(checkpoint_dir, f"loader_{st:06d}_rank{ddp_rank:d}.pt")
    _ls = torch.load(loader_path(args.resume_from_step), map_location="cpu", weights_only=False) if resuming else None
    loader_opts = dict(device=device, keep_tail=args.keep_crop_tail, async_h2d=args.async_h2d)
    if args.stage_schedule:
        from nanochat.dataloader import StagedLoader
        with open(args.stage_schedule) as schedule_file:
            train_loader = StagedLoader(json.load(schedule_file), os.environ["NANOCHAT_DATA_DIR"], tokenizer,
                                        args.device_batch_size, args.max_seq_len,
                                        trace_reads=bool(args.fingerprint_log), state=_ls["loader"] if resuming else None, **loader_opts)
    else:
        train_loader = ExactBestFitLoader(tokenizer, args.device_batch_size, args.max_seq_len, split="train",
                                          state=_ls["loader"] if resuming else None, **loader_opts)
    if resuming:
        if _ls.get("stage_end"):
            # M2 sits exactly after the last S2 row. There is no prefetched S3 batch.
            x = y = None
            if args.resume_from_step < args.num_iterations:
                x, y, _ = train_loader.batch(args.resume_from_step)
        else:
            x, y = _ls["x"].to(device), _ls["y"].to(device)
        dataloader_state_dict = train_loader.light_state()
        if "reads" in _ls:
            dataloader_state_dict["reads"] = _ls["reads"]
        elif "x" in _ls:
            dataloader_state_dict.pop("reads", None)
        del _ls
        print0(f"Exact loader resumed at {dataloader_state_dict}")
    elif args.stage_schedule:
        x, y, dataloader_state_dict = train_loader.batch(args.branch_step if args.branch_from else 0)
    else:
        x, y, dataloader_state_dict = next(train_loader)
else:
    train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="train", device=device, resume_state_dict=dataloader_resume_state_dict,
                                                                              data_dir=(args.phase_b_data_dir if data_phase == "B" else None))
    x, y, dataloader_state_dict = next(train_loader) # kick off load of the very first batch of data

# -----------------------------------------------------------------------------
# Calculate the number of iterations we will train for and set up the various schedulers

# num_iterations: either it is given, or from target flops, or from target data:param ratio (in that order)
assert args.num_iterations > 0 or args.target_param_data_ratio > 0 or args.target_flops > 0
if args.num_iterations > 0:
    # Override num_iterations to a specific value if given
    num_iterations = args.num_iterations
    print0(f"Using user-provided number of iterations: {num_iterations:,}")
elif args.target_flops > 0:
    # Calculate the number of iterations from the target flops (used in scaling laws analysis, e.g. runs/scaling_laws.sh)
    num_iterations = round(args.target_flops / (num_flops_per_token * total_batch_size))
    print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
elif args.target_param_data_ratio > 0:
    # Calculate the number of iterations from the target param data ratio (the most common use case)
    num_iterations = target_tokens // total_batch_size
    print0(f"Calculated number of iterations from target data:param ratio: {num_iterations:,}")
else:
    raise ValueError("No training horizon specified")
# Token Superposition Training: the first tst_frac of steps read s*T tokens per row (udgam2/specs/tst.md)
tst_end_step = int(args.tst_frac * num_iterations) if args.tst_s > 1 else 0
loader_s = 1
if tst_end_step:
    print0(f"TST: bag size {args.tst_s} for steps [0, {tst_end_step}), then next-token training")
horizon = num_iterations if args.horizon_steps is None else args.horizon_steps
if horizon < num_iterations:
    raise ValueError("schedule horizon must cover this leg")
total_tokens = total_batch_size * num_iterations # the actual number of tokens we will train for
print0(f"Total number of training tokens: {total_tokens:,}")
print0(f"Tokens : Scaling params ratio: {total_batch_size * num_iterations / num_scaling_params:.2f}") # e.g. Chinchilla was ~20
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")
if args.wd_tokens == "actual" and args.lr_scaling != "off":   # reasoning-core change (bb): D = this run's tokens
    weight_decay_scaled = scaled_decay(args.weight_decay, total_batch_size, B_REF, D_REF, horizon)
    print0(f"Weight decay rescaled with {total_batch_size * horizon:,} horizon tokens: {weight_decay_scaled:.6f}")

# Step at which training data switches to Phase B (if --phase-b-data-dir is given)
phase_b_start_step = round(args.phase_b_start_frac * num_iterations) if args.phase_b_start_frac >= 0 else num_iterations - round(args.warmdown_ratio * num_iterations)
if args.phase_b_data_dir:
    print0(f"Phase B data switch at step {phase_b_start_step:,} of {num_iterations:,} ({args.phase_b_data_dir})")

# Learning rate schedule (linear warmup, constant, linear warmdown)
if args.branch_from and not resuming:   # (s) the cooldown runs from the branch point to the end
    args.warmdown_ratio = (num_iterations - args.branch_step) / num_iterations
    print0(f"Branch: warmdown {args.branch_step} -> {num_iterations} (ratio {args.warmdown_ratio:.4f}), final LR frac {args.final_lr_frac}")
pre_cooldown_step = num_iterations - round(args.warmdown_ratio * num_iterations)

schedule = Schedule(num_iterations, horizon, args.warmup_frac, args.warmup_steps, args.warmdown_ratio,
                    args.final_lr_frac, args.muon_momentum, weight_decay_scaled,
                    args.wd_schedule == "flat" or (args.wd_schedule == "auto" and args.warmdown_ratio == 0))

# -----------------------------------------------------------------------------
# Training loop

# Loop state (variables updated by the training loop)
if not resuming:
    step = 0 if not args.branch_from else args.branch_step   # (s) a branch continues the trunk's step count
    val_bpb = None # will be set if eval_every > 0
    min_val_bpb = float("inf")
    smooth_train_loss = 0 # EMA of training loss
    total_training_time = 0 # total wall-clock time of training
else:
    step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    val_bpb = meta_data["val_bpb"]
    min_val_bpb = loop_state["min_val_bpb"]
    smooth_train_loss = loop_state["smooth_train_loss"]
    total_training_time = loop_state["total_training_time"]

# Figure out the needed gradient accumulation micro-steps to reach the desired total batch size per step
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration for all ranks
assert total_batch_size % world_tokens_per_fwdbwd == 0, f"total_batch_size ({total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}."
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

# Go!
ema_params = None
avg_params, avg_n = None, 0   # (s) late uniform average (not restored on resume: snapshots restart)
if resuming and args.ema_start_frac >= 0:
    ema_path = os.path.join(checkpoint_dir, f"ema_{args.resume_from_step:06d}.pt")
    if os.path.exists(ema_path):
        ema_params = [t.to(device) for t in torch.load(ema_path, map_location=device)]
        print0(f"Resumed weight EMA from {ema_path}")
final_metrics = {"fa3_source": FA3_SOURCE} if args.require_fa3 else {}
gsm_dev_items = None
# reasoning-core change (i): wall-clock breakdown of this process's loop (end-to-end tokens/s vs the step rate)
_tm = {"step": 0.0, "first_step": 0.0, "data_in_step": 0.0, "eval": 0.0, "ckpt": 0.0}
_steps_done = 0
_loop_t0 = time.time()
if args.gsm_dev_file:
    import json as _json
    gsm_dev_items = [(r["question"], str(r["gold"])) for r in map(_json.loads, open(args.gsm_dev_file))]
    print0(f"GSM dev set: {len(gsm_dev_items)} problems from {args.gsm_dev_file}")
actual_eps = getattr(orig_model, "norm_eps", None)
if args.arch == "gpt":
    assert actual_eps == (args.norm_eps if args.norm_eps >= 0 else None)
    print0(f"Training RMSNorm epsilon: {actual_eps if actual_eps is not None else 'input dtype default'}")
recovery_start = max(0, args.resume_from_step, args.branch_step if args.branch_from else 0)
next_recovery = time.monotonic() + args.rolling_seconds
def stopping():
    if not args.stop_request:
        return False
    flag = torch.tensor(master_process and os.path.exists(args.stop_request), device=device)
    if is_ddp_initialized():
        dist.broadcast(flag, src=0)
    return flag.item()


def peak_mib():
    peak = torch.tensor(get_max_memory(), device=device)
    if is_ddp_initialized():
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    return peak.item() / 2**20


if args.fingerprint_log or args.state_fingerprint:
    from nanochat.fingerprint import batch_update, gather, state_record, verify_restore, write

if args.state_fingerprint and (resuming or args.branch_from):
    source = Path(checkpoint_dir if resuming else args.branch_from)
    saved_records = json.loads((source / f"state_fp_{step:06d}.json").read_text())
    if resuming:
        payload = {"loader": train_loader.snapshot()}
        if x is None:
            payload["stage_end"] = True
        else:
            payload.update(x=x, y=y)
            if "reads" in dataloader_state_dict:
                payload["reads"] = dataloader_state_dict["reads"]
    else:
        # The fork intentionally replaces the trunk loader with a fresh S3 stream.
        payload = torch.load(source / f"loader_{step:06d}_rank{ddp_rank}.pt", weights_only=False)
    verify_restore(state_record(orig_model, optimizer, payload), saved_records, step)
    if args.fingerprint_log:
        write(args.fingerprint_log, step, restored=True)
    del payload

while True:
    last_step = step == num_iterations # loop runs num_iterations+1 times so that we can eval/save at the end
    flops_so_far = num_flops_per_token * total_batch_size * step

    # once in a while: evaluate the val bpb (all ranks participate)
    _te = time.time()
    if args.eval_every > 0 and (last_step or step % args.eval_every == 0) and not stopping():
        model.eval()
        val_loader = build_val_loader()
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        with disable_fp8(model):
            _vr = evaluate_bpb_and_loss(model, val_loader, eval_steps, token_bytes)
        val_bpb = _vr["bpb"]
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f} | loss {_vr['loss_nats_per_token']:.6f} nats/token over {_vr['tokens']:,} tokens")
        extra_logs = {"val/loss_nats_per_token": _vr["loss_nats_per_token"]}
        for spec in args.extra_val:
            if stopping():
                break
            name, vdir = spec.split("=", 1)
            vl = tokenizing_distributed_data_loader_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device, data_dir=vdir)
            with disable_fp8(model):
                extra_logs[f"val_{name}/bpb"] = evaluate_bpb(model, vl, eval_steps, token_bytes)
            print0(f"Step {step:05d} | {name} bpb: {extra_logs[f'val_{name}/bpb']:.6f}")
        final_metrics.update({"step": step, "val_bpb": val_bpb, "val_loss_nats_per_token": _vr["loss_nats_per_token"], **{k: v for k, v in extra_logs.items()}})
        final_metrics.setdefault("val_curve", []).append([step, val_bpb, _vr["loss_nats_per_token"]])
        if args.arith_probe and not stopping():
            pr = udgam_loop.eval_probe(orig_model, tokenizer, device)
            final_metrics["arith_by_len"] = pr["by_len"]
            extra_logs["arith/practice"], extra_logs["arith/longer"] = pr["practice"], pr["longer"]
            print0(f"Step {step:05d} | arith probe practice {pr['practice']:.3f} longer {pr['longer']:.3f} | by_len {pr['by_len']}")
        if extra_logs:
            final_metrics.update(extra_logs)
            wandb_run.log({"step": step, **extra_logs})
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })
        model.train()

    # Pocket Mathematician: held-out dev accuracy during training (master only) + a checkpoint at the same step
    if gsm_dev_items and args.gsm_dev_every > 0 and step > 0 and (step % args.gsm_dev_every == 0 or last_step) and not stopping() and master_process:
        from nanochat.gsm_eval import eval_gsm
        mode = args.gsm_eval if args.gsm_eval != "none" else "code"
        dv = eval_gsm(orig_model, tokenizer, device, mode=mode, items=gsm_dev_items)
        final_metrics.setdefault("gsm_dev_curve", []).append([step, dv["acc"]])
        print0(f"Step {step:05d} | GSM dev ({len(gsm_dev_items)}, {mode}): {dv['acc']}%")
        wandb_run.log({"step": step, "gsm_dev/acc": dv["acc"]})

    # once in a while: estimate the CORE metric (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    # disable FP8 for evaluation to use BF16 for more consistent/accurate results
    results = {}
    if args.core_metric_every > 0 and (last_step or (step > 0 and step % args.core_metric_every == 0)) and not stopping():
        model.eval()
        with disable_fp8(orig_model):
            _mpt = args.core_final_max_per_task if (last_step and args.core_final_max_per_task != 0) else args.core_metric_max_per_task
            _tc = time.time()
            results = evaluate_core(orig_model, tokenizer, device, max_per_task=_mpt)
        print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
        final_metrics["core"] = {"step": step, "core_metric": results["core_metric"], "centered": results["centered_results"],
                                 "accuracy": results["results"], "max_per_task": _mpt, "seconds": round(time.time() - _tc, 1),
                                 "max_seq_len_crop": args.core_max_seq_len or None}
        final_metrics.setdefault("core_curve", []).append([step, results["core_metric"], _mpt])
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "core_metric": results["core_metric"],
            "centered_results": results["centered_results"],
        })
        model.train()

    # reasoning-core change (i): fixed held-out panel, bits per byte per file (tokenizer-free); all ranks participate
    if args.panel_dir and (last_step or step in args.weight_steps or (step > 0 and args.panel_every > 0 and step % args.panel_every == 0)) and (args.state_fingerprint or not stopping()):
        from nanochat.panel_eval import evaluate_panel
        model.eval()
        try:   # a panel failure is recorded, never fatal to the training run
            with disable_fp8(orig_model):
                panel = evaluate_panel(orig_model, tokenizer, device, args.panel_dir, args.max_seq_len, token_bytes,
                                       max_bytes_per_file=int(args.panel_max_bytes) or None)
        except Exception as _e:
            if args.stage_schedule:
                raise
            print0(f"Step {step:05d} | panel eval FAILED: {type(_e).__name__}: {str(_e)[:200]}")
            final_metrics.setdefault("panel_errors", []).append([step, f"{type(_e).__name__}: {str(_e)[:200]}"])
            if device_type == "cuda":
                torch.cuda.empty_cache()
            panel = {"files": {}, "groups": {}, "mean_bpb": float("nan"), "seconds": 0, "error": True}
        panel["step"] = step
        print0(f"Step {step:05d} | panel mean bpb {panel['mean_bpb']:.4f} | " + " ".join(f"{g} {v:.4f}" for g, v in panel["groups"].items()) + f" | {panel['seconds']}s")
        final_metrics.setdefault("panel_curve", []).append([step, panel["mean_bpb"], panel["groups"]])
        final_metrics["panel"] = panel
        if master_process:
            os.makedirs(checkpoint_dir, exist_ok=True)
            with open(os.path.join(checkpoint_dir, f"panel_{step:06d}.json"), "w") as _f:
                json.dump(panel, _f, indent=1)
        wandb_run.log({"step": step, "panel/mean_bpb": panel["mean_bpb"], **{f"panel/{g}": v for g, v in panel["groups"].items()}})
        model.train()

    _tm["eval"] += time.time() - _te   # val bpb, extra vals, GSM dev, CORE, panel
    _te = time.time()
    # once in a while: sample from the model (only on master process)
    # use the original uncompiled model because the inputs keep changing shape
    if args.sample_every > 0 and (last_step or (step > 0 and step % args.sample_every == 0)) and not stopping() and master_process:
        model.eval()
        prompts = [
            "The capital of France is",
            "The chemical symbol of gold is",
            "If yesterday was Friday, then tomorrow will be",
            "The opposite of hot is",
            "The planets of the solar system are:",
            "My favorite color is",
            "If 5*x + 3 = 13, then x is",
        ]
        engine = Engine(orig_model, tokenizer) # use orig_model to avoid recompilation
        try:   # reasoning-core change (i): Engine needs the chat pieces; GPT-2 has none, so use the plain greedy loop
            tokenizer.encode_special("<|assistant_end|>")
            _use_engine = True
        except Exception:
            _use_engine = False
        for prompt in prompts:
            tokens = tokenizer(prompt, prepend=tokenizer.get_bos_token_id())   # reasoning-core change (i): by id (GPT-2 has no "<|bos|>")
            with disable_fp8(orig_model):
                if _use_engine:
                    sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
                else:
                    sample = [tokens + list(orig_model.generate(tokens, max_tokens=16, temperature=0))]
            print0(tokenizer.decode(sample[0]))
        model.train()

    _tm["eval"] += time.time() - _te   # samples
    _tc0 = time.time()
    # save checkpoint: at the end of the run, or every save_every steps, except at the first step or the resume step
    stop_now = (not last_step) and args.stop_at_step > 0 and step == args.stop_at_step
    recovery = 0
    if args.rolling_seconds or args.stop_request:
        if master_process:
            if args.stop_request and os.path.exists(args.stop_request):
                recovery = 2
            elif step > recovery_start and not last_step and args.rolling_seconds and time.monotonic() >= next_recovery:
                recovery = 1
        if is_ddp_initialized():
            flag = torch.tensor(recovery, device=device)
            dist.broadcast(flag, src=0)
            recovery = int(flag.item())
        if recovery:
            next_recovery = time.monotonic() + args.rolling_seconds
            stop_now |= recovery == 2
    pre_cd_now = args.save_pre_cooldown and step == pre_cooldown_step and step > 0 and not last_step
    full_save = bool(args.stage_schedule or recovery or stop_now or last_step or pre_cd_now or step not in args.weight_steps)
    if recovery or step in args.weight_steps or (last_step and args.save_final) or stop_now or pre_cd_now or (step > 0 and step != args.resume_from_step and args.save_every > 0 and step % args.save_every == 0):
        if args.stage_schedule:
            if master_process:
                Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
                started = Path(checkpoint_dir, f"started_{step:06d}.ok")
                permanent = last_step or step in args.weight_steps
                started.write_text("permanent" if permanent else "rolling")
            if is_ddp_initialized():
                dist.barrier()
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(), # model parameters
            optimizer.state_dict() if full_save else None, # optimizer state
            { # metadata saved as json
                "step": step,
                "val_bpb": val_bpb, # loss at last step
                "model_config": model_config_kwargs,
                **({"norm_eps_in_force": actual_eps} if args.arch == "gpt" else {}),
                "user_config": user_config, # inputs to the training script
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": total_batch_size,
                "dataloader_state_dict": dataloader_state_dict,
                "data_phase": data_phase,
                "loop_state": { # all loop state (other than step) so that we can resume training
                    "min_val_bpb": min_val_bpb,
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": total_training_time,
                },
            },
            rank=ddp_rank,
        )
        if full_save and args.exact_loader:   # every rank: its loader position + buffer, and the batch already fetched for this step
            if args.stage_schedule and last_step:
                payload = {"loader": train_loader.snapshot(), "stage_end": True}
            else:
                payload = {"loader": train_loader.snapshot(), "x": x.detach().cpu(), "y": y.detach().cpu()}
            if "x" in payload and "reads" in dataloader_state_dict:
                payload["reads"] = dataloader_state_dict["reads"]
            torch.save(payload, loader_path(step))
            if args.state_fingerprint:
                records = gather(state_record(orig_model, optimizer, payload))
                if master_process:
                    Path(checkpoint_dir, f"state_fp_{step:06d}.json").write_text(json.dumps(records))
            del payload
        if ema_params is not None and master_process:  # persist the weight EMA so a resumed run keeps averaging
            torch.save([e.cpu() for e in ema_params], os.path.join(checkpoint_dir, f"ema_{step:06d}.pt"))
        if is_ddp_initialized():
            dist.barrier()  # every rank has written its optimizer shard
        if master_process:  # marker for external uploaders: this step's checkpoint is complete on disk
            marker = os.path.join(checkpoint_dir, f"saved_{step:06d}.ok")
            if args.stage_schedule:
                with open(marker + ".tmp", "w") as f:
                    json.dump({"full": full_save, **({"partial": True} if recovery == 2 else {})}, f)
                os.replace(marker + ".tmp", marker)
            else:
                open(marker, "w").close()

    _tm["ckpt"] += time.time() - _tc0
    if stop_now or last_step:
        peak = peak_mib()
    if stop_now:
        print0(f"Stopping at step {step} (--stop-at-step); resume with --resume-from-step {step}")
        if args.results_json and master_process:
            final_metrics.update({"stopped_at_step": step, "peak_mem_mib": peak, "num_iterations": num_iterations, "args": user_config})
            with open(args.results_json, "w") as _f:
                json.dump(final_metrics, _f, indent=1, default=str)
        break

    # termination conditions (TODO: possibly also add loss explosions etc.)
    if last_step and avg_params is not None and not stopping():   # (s) evaluate and save the late average beside the raw weights
        with torch.no_grad():
            backup = [p.detach().clone() for p in orig_model.parameters()]
            for p, a_ in zip(orig_model.parameters(), avg_params):
                p.copy_(a_.to(device=p.device, dtype=p.dtype))
            model.eval()
            with disable_fp8(model):
                _va = evaluate_bpb_and_loss(model, build_val_loader(), args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size), token_bytes)
            final_metrics.update({"val_avg/bpb": _va["bpb"], "val_avg/loss_nats_per_token": _va["loss_nats_per_token"], "avg_snapshots": avg_n})
            print0(f"Late average ({avg_n} snapshots over the last {args.avg_last_frac:.0%}): val bpb {_va['bpb']:.6f} (raw {val_bpb})")
            if master_process:
                os.makedirs(checkpoint_dir, exist_ok=True)
                torch.save(orig_model.state_dict(), os.path.join(checkpoint_dir, f"model_avg_{step:06d}.pt"))
            for p, b in zip(orig_model.parameters(), backup):
                p.copy_(b)
            model.train()
    if last_step and ema_params is not None and not stopping():
        with torch.no_grad():
            backup = [p.detach().clone() for p in orig_model.parameters()]
            for p, e in zip(orig_model.parameters(), ema_params):
                p.copy_(e.to(p.dtype))
            model.eval()
            with disable_fp8(model):
                ema_bpb = evaluate_bpb(model, build_val_loader(), args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size), token_bytes)
                ema_logs = {"val_ema/bpb": ema_bpb}
                for spec in args.extra_val:
                    if stopping():
                        break
                    name, vdir = spec.split("=", 1)
                    vl = tokenizing_distributed_data_loader_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device, data_dir=vdir)
                    ema_logs[f"val_ema_{name}/bpb"] = evaluate_bpb(model, vl, args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size), token_bytes)
            if args.gsm_eval != "none" and not stopping() and master_process:
                from nanochat.gsm_eval import eval_gsm
                g = eval_gsm(orig_model, tokenizer, device, mode=args.gsm_eval, n=args.gsm_eval_n)
                ema_logs["gsm8k_ema"] = g["acc"]
                final_metrics["gsm8k_ema_samples"] = g["samples"]
                print0(f"GSM8K (EMA weights, {args.gsm_eval}): {g['acc']}%")
            if args.arith_probe and not stopping():
                pr = udgam_loop.eval_probe(orig_model, tokenizer, device)
                ema_logs["arith_ema/practice"], ema_logs["arith_ema/longer"] = pr["practice"], pr["longer"]
                final_metrics["arith_ema_by_len"] = pr["by_len"]
            final_metrics.update(ema_logs)
            print0("EMA weights: " + " | ".join(f"{k} {v:.6f}" for k, v in ema_logs.items()))
            wandb_run.log({"step": step, **ema_logs})
            if master_process:
                torch.save(orig_model.state_dict(), os.path.join(checkpoint_dir, f"model_ema_{step:06d}.pt"))
            for p, b in zip(orig_model.parameters(), backup):
                p.copy_(b)
    if last_step:
        if args.gsm_eval != "none" and not stopping() and master_process:
            from nanochat.gsm_eval import eval_gsm
            g = eval_gsm(orig_model, tokenizer, device, mode=args.gsm_eval, n=args.gsm_eval_n)
            final_metrics["gsm8k_final"], final_metrics["gsm8k_final_samples"] = g["acc"], g["samples"]
            print0(f"GSM8K (final weights, {args.gsm_eval}): {g['acc']}%")
        _wall = time.time() - _loop_t0
        _tok = _steps_done * total_batch_size
        final_metrics["time_breakdown"] = {
            "wall_s": round(_wall, 1), "steps": _steps_done, "tokens": _tok,
            "end_to_end_tok_per_sec": round(_tok / _wall, 1) if _wall > 0 else None,
            "step_tok_per_sec_after_first": round((_steps_done - 1) * total_batch_size / _tm["step"], 1) if _tm["step"] > 0 else None,
            "share": {k: round(v / _wall, 4) for k, v in [("train_steps", _tm["step"]), ("first_step_compile", _tm["first_step"]),
                      ("eval", _tm["eval"]), ("checkpoint", _tm["ckpt"]),
                      ("other_logging_gc", _wall - _tm["step"] - _tm["first_step"] - _tm["eval"] - _tm["ckpt"])]} if _wall > 0 else None,
            "data_wait_inside_steps_share": round(_tm["data_in_step"] / _wall, 4) if _wall > 0 else None,
            "note": "data_wait_inside_steps is CPU time in next(loader) inside the timed steps; it overlaps queued GPU work and is lost only when the GPU idles"}
        print0(f"Time breakdown: {json.dumps(final_metrics['time_breakdown'])}")
        if args.results_json and master_process:
            import json as _json
            final_metrics.update({"num_iterations": num_iterations, "flops_per_token": num_flops_per_token,
                                  "total_batch_size": total_batch_size, "args": user_config,
                                  "params": orig_model.num_scaling_params() if hasattr(orig_model, "num_scaling_params") else None,
                                  "total_training_time": total_training_time, "peak_mem_mib": peak})
            with open(args.results_json, "w") as _f:
                _json.dump(final_metrics, _f, indent=1, default=str)
            print0(f"wrote {args.results_json}")
        break

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    if args.phase_b_data_dir and data_phase == "A" and step >= phase_b_start_step:
        data_phase = "B"
        print0(f"Step {step:05d} | switching training data to Phase B shards in {args.phase_b_data_dir}")
        train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="train", device=device, data_dir=args.phase_b_data_dir)
        x, y, dataloader_state_dict = next(train_loader)
        wandb_run.log({"step": step, "data_phase_b_start": 1})
    cur_s = args.tst_s if step < tst_end_step else 1
    if cur_s != loader_s:
        print0(f"Step {step:05d} | TST: data rows now {args.max_seq_len * cur_s} tokens (bag size {cur_s})")
        loader_s = cur_s
        train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len * cur_s, split="train", device=device,
                                                                                  resume_state_dict=dataloader_state_dict, data_dir=(args.phase_b_data_dir if data_phase == "B" else None))
        x, y, dataloader_state_dict = next(train_loader)
        wandb_run.log({"step": step, "tst_bag_size": cur_s})
    synchronize()
    t0 = time.time()
    _masked = None
    _allmasked = None
    if args.fp8 and args.fp8_weight_cache:   # reasoning-core change (n): FP8 weight copies once per optimizer step
        from nanochat.fp8 import refresh_fp8_weight_cache
        refresh_fp8_weight_cache(orig_model)
    if args.fingerprint_log:
        provenance = []
        batches = hashlib.blake2b(digest_size=8)
        step_loss = torch.zeros((), device=device, dtype=torch.float32)
    batch_stage = dataloader_state_dict.get("stage")
    for micro_step in range(grad_accum_steps):
        if args.loss_log:   # reasoning-core change (m): share of targets excluded from the loss (loss_mask, padding)
            _masked = (y == -1).sum() if _masked is None else _masked + (y == -1).sum()
            _am = (y != -1).sum() == 0   # (p) a micro-batch with no target left
            _allmasked = _am.int() if _allmasked is None else _allmasked + _am.int()
        if args.fingerprint_log:
            provenance.append((dataloader_state_dict.get("stage"), dataloader_state_dict.get("reads", [])))
            batch_update(batches, x, y)
        loss = model(x, y, tst_s=cur_s) if cur_s > 1 else model(x, y)
        train_loss = loss.detach() # for logging
        if args.fingerprint_log:
            step_loss += train_loss
        loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        _td = time.time()
        if args.stage_schedule:
            next_step = step + int(micro_step + 1 == grad_accum_steps)
            if next_step < num_iterations:
                x, y, dataloader_state_dict = train_loader.batch(next_step)
        else:
            x, y, dataloader_state_dict = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
        _tm["data_in_step"] += time.time() - _td
    # step the optimizer
    lrm = schedule.apply(step, optimizer.param_groups)
    if args.fingerprint_log:
        groups = [{k:g[k] for k in ("kind","initial_lr","lr","momentum","weight_decay") if k in g}
                  for g in optimizer.param_groups]
    if scaler is not None:
        scaler.unscale_(optimizer)
        # In distributed training, all ranks must agree on whether to skip the step.
        # Each rank may independently encounter inf/nan gradients, so we all-reduce
        # the found_inf flag (MAX = if any rank found inf, all ranks skip).
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    if args.fingerprint_log:
        muon = next(group for group in optimizer.param_groups if group["kind"] == "muon")
        memory = None
        if device_type == "cuda":
            import subprocess
            used = subprocess.check_output(["nvidia-smi", "-i", str(ddp_local_rank),
                "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
            memory = [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), int(used)*2**20]
        write(args.fingerprint_log, step, batches=gather(batches.hexdigest()), loss=gather(step_loss.item()/grad_accum_steps),
              groups=gather(groups), provenance=gather(provenance), schedule=[lrm, muon["momentum"], muon["weight_decay"]], memory=gather(memory))
    model.zero_grad(set_to_none=True)
    if args.avg_last_frac > 0 and step + 1 >= num_iterations - int(args.avg_last_frac * num_iterations) and ((num_iterations - step - 1) % args.avg_every == 0):
        with torch.no_grad():   # (s) uniform late average, fp32 on the CPU; the last step is always a snapshot
            if avg_params is None:
                avg_params, avg_n = [p.detach().float().cpu().clone() for p in orig_model.parameters()], 1
            else:
                avg_n += 1
                for a_, p in zip(avg_params, orig_model.parameters()):
                    a_.add_(p.detach().float().cpu() - a_, alpha=1.0 / avg_n)
    if args.ema_start_frac >= 0 and step >= int(args.ema_start_frac * num_iterations):
        with torch.no_grad():
            if ema_params is None:
                ema_params = [p.detach().float().clone() for p in orig_model.parameters()]
            else:
                for e, p in zip(ema_params, orig_model.parameters()):
                    e.lerp_(p.detach().float(), 1 - args.ema_beta)
    train_loss_f = train_loss.item() # .item() is a CPU-GPU sync point
    synchronize()
    t1 = time.time()
    dt = t1 - t0
    # -------------------------------------------------------------------------

    # logging (CPU action only)
    ema_beta = 0.9 # EMA decay factor for some smoothing just for nicer logging
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f # EMA the training loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA
    pct_done = 100 * step / num_iterations
    tok_per_sec = int(total_batch_size / dt)
    flops_per_sec = num_flops_per_token * total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    _steps_done += 1
    if first_step_of_run_now := ((step == 0) or (resuming and step == args.resume_from_step)):
        _tm["first_step"] += dt   # includes torch.compile
    else:
        _tm["step"] += dt
    if step > 10:
        total_training_time += dt # only count the time after the first 10 steps
    # Calculate ETA based on average time per step (excluding first 10 steps)
    steps_done = step - 10
    if steps_done > 0:
        avg_time_per_step = total_training_time / steps_done
        remaining_steps = num_iterations - step
        eta_seconds = remaining_steps * avg_time_per_step
        eta_str = f" | eta: {eta_seconds/60:.1f}m"
    else:
        eta_str = ""
    epoch = f"{dataloader_state_dict['epoch']} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
    if args.loss_log and master_process:
        with open(args.loss_log, "a") as _f:
            _f.write(json.dumps({"step": step, "loss": train_loss_f, "lrm": lrm, "dt": round(dt, 5), "tok_per_sec": tok_per_sec,
                                "epoch": dataloader_state_dict.get("epoch"),
                                **({"stage": batch_stage} if args.stage_schedule else {}),
                                "masked_frac": round(_masked.item() / (grad_accum_steps * args.device_batch_size * args.max_seq_len), 6) if _masked is not None else None,
                                "all_masked_micro": int(_allmasked.item()) if _allmasked is not None else None}) + "\n")
    print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f} | epoch: {epoch} | total time: {total_training_time/60:.2f}m{eta_str}")
    if step % 100 == 0:
        log_data = {
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "train/epoch": epoch,
        }
        wandb_run.log(log_data)

    # state update
    first_step_of_run = (step == 0) or (resuming and step == args.resume_from_step)
    step += 1

    # The garbage collector is sadly a little bit overactive and for some poorly understood reason,
    # it spends ~500ms scanning for cycles quite frequently, just to end up cleaning up very few tiny objects each time.
    # So we manually manage and help it out here
    if first_step_of_run:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # immediately freeze all currently surviving objects and exclude them from GC
        gc.disable() # nuclear intervention here: disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very, very long runs

# print a few more stats
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
if val_bpb is not None:
    print0(f"Minimum validation bpb: {min_val_bpb:.6f}")

# cleanup
wandb_run.finish() # wandb run finish
compute_cleanup()
