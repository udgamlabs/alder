# Reproducing Alder-1.6B End-to-End

This guide documents every step required to reproduce **Alder-1.6B** — either **from random weights (Stage 0 → Stage 9)** or **starting from any intermediate stage** using our 41 public checkpoints on Hugging Face ([`udgamlabs/alder-1.6b-checkpoints`](https://huggingface.co/udgamlabs/alder-1.6b-checkpoints)).

- **Total direct training & final evaluation cost:** **$702.96** (34 GPU runs on standard rented H100/L40S hardware).
- **All-in project cost (including all 139 R&D, data-screen, rehearsal & probe runs):** **$980.28** (see [`reports/SPEND.md`](reports/SPEND.md)).
- **License:** Everything (weights, 41 checkpoints, code, configs, eval transcripts) is **Apache-2.0**.

> **Note on standalone scripts vs. job wrappers:** Our internal multi-stage cloud orchestration scripts (`posttrain/jobs/*/run_*.py` and `*/job.json`) are included verbatim for full transparency so every exact hyperparameter and flag is auditable. Those wrappers handle checkpoint download/upload to our private object store. To reproduce on **your own GPU server or cluster**, call the standalone PyTorch/Python trainers directly as shown below (zero cloud-specific dependencies required).

---

## Option A: Jump In at Any Stage (No Pre-Training Required)

Every milestone checkpoint is already converted to stock `Qwen3ForCausalLM` (`bf16` `safetensors`, zero `trust_remote_code`):

| Starting Point | Hugging Face Location | Cost to Reproduce From Here |
|---|---|---:|
| Finished 25.4B Base (`step_012100`, 2K) | [`udgamlabs/alder-1.6b-base`](https://huggingface.co/udgamlabs/alder-1.6b-base) | ~$153 (Stages 3–8) |
| 32K Long-Context Base (`lc2_32k_step_000340`) | [`udgamlabs/alder-1.6b-checkpoints`](https://huggingface.co/udgamlabs/alder-1.6b-checkpoints) (`subfolder="posttrain/lc2_32k_step_000340"`) | ~$68 (Stages 5–8) |
| 32K SFT (`sft2_step_000518`) | [`udgamlabs/alder-1.6b-checkpoints`](https://huggingface.co/udgamlabs/alder-1.6b-checkpoints) (`subfolder="posttrain/sft2_step_000518"`) | ~$33 (Stages 6–8) |
| Verifiable RL (`rl1_step_000400`) | [`udgamlabs/alder-1.6b-checkpoints`](https://huggingface.co/udgamlabs/alder-1.6b-checkpoints) (`subfolder="posttrain/rl1_step_000400"`) | ~$4 (Stages 7–8) |
| All 33 Pre-training + 8 Post-training Checkpoints | [`udgamlabs/alder-1.6b-checkpoints`](https://huggingface.co/udgamlabs/alder-1.6b-checkpoints) | — |

---

## Option B: Full End-to-End Reproduction From Random Weights

### Stage 0 · Environment & Tokenizer (`$0`, local or GPU box)

Tested on **Ubuntu 22.04, Python 3.11/3.12, PyTorch 2.7+ (CUDA 12.8)** on NVIDIA H100 80 GB GPUs (with FlashAttention-3 / PyTorch SDPA fallback).

```bash
git clone https://github.com/udgamlabs/alder.git
cd alder
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Tokenizer (`gpt2-ctl16`):** Standard GPT-2 BPE (`50,257` tokens) + `16` reserved Alder chat/reasoning/tool control tokens (`50,273` active vocab, padded to `50,304` during GPU matmuls and cropped cleanly to `50,273` at export).
- Contract and exact IDs: [`posttrain/CONTRACT.md`](posttrain/CONTRACT.md) and [`posttrain/common/chat_format.py`](posttrain/common/chat_format.py).
- Tokenizer builder & tests: `pytest pretrain/tok/test_tok.py posttrain/common/test_chat_format.py`.

---

### Stage 1 & 2 · Pre-Training Corpus + 25.4B-Token Base Model (`$549.86` direct)

**Architecture (`udgam-v1`, `1,590,731,520` params):**
- `n_layer = 24`, `n_embd = 2304`, `n_head = 18`, `n_kv_head = 6` (3:1 GQA, `head_dim = 128`)
- SwiGLU `mlp_hidden = 6144`, RMSNorm (`eps = 1e-6`), QK-Norm (`qk_scale = 1.2`), untied `wte` / `lm_head`
- Base context `seq_len = 2048`, `RoPE base = 10,000`
- Optimizer: **Muon** (matrix weights) + **AdamW** (embeddings, `lm_head`, norms), `total_batch = 2,097,152` tokens/step (`device_batch = 8` on 8×H100).

1. **Build the 25.4B-token pre-training corpus (100% public permissive HF datasets, 13-gram decontaminated):**
   - Full source list, licenses, stage quotas (S1 50% / S2 32% / S3 18%), and shard schema:
     - [`pretrain/data/CONFIG.md`](pretrain/data/CONFIG.md)
     - [`pretrain/data/SOURCES_V0.md`](pretrain/data/SOURCES_V0.md)
     - [`pretrain/data/SHARD_FORMAT.md`](pretrain/data/SHARD_FORMAT.md)
     - [`reports/DATA_LEDGER.md`](reports/DATA_LEDGER.md)
   - Corpus assembly scripts: `pretrain/data/sources.py`, `pretrain/data/collect.py`, `pretrain/data/assemble.py`, `pretrain/data/run_full.py` (exact shard checksums in `pretrain/configs/main-trunk/corpus-receipt.json`).

2. **Part 1 — Trunk (`main-trunk`, 20.9B tokens, `~14 h` on 8×H100 80 GB, `$444.23`):**
   - Exact config & schedule: [`pretrain/configs/main-trunk/CONFIG.md`](pretrain/configs/main-trunk/CONFIG.md) & [`pretrain/configs/main-trunk/job.json`](pretrain/configs/main-trunk/job.json).
   - Standalone trainer: `torchrun --nproc_per_node=8 pretrain/trainer/scripts/base_train.py` (see `pretrain/configs/main-trunk/run_main.py` for the exact CLI flag assembly passed to `base_train.py`, targeting `step_009989` at `20.9B` tokens).

3. **Part 2 — Cooldown (`main-branch-a`, +4.4B tokens -> 25.4B total, `~3.2 h` on 8×H100 80 GB, `$105.63`):**
   - Exact config & linear LR cooldown schedule from trunk fork `step_009989` to final base `step_012100`: [`pretrain/configs/main-branch-a/CONFIG.md`](pretrain/configs/main-branch-a/CONFIG.md) & [`pretrain/configs/main-branch-a/job.json`](pretrain/configs/main-branch-a/job.json).
   - **Verification target (`step_012100`):** 5-subject held-out base panel **`0.6720 bpb`**, ARC-Easy raw **`65.15%`**, HellaSwag norm **`51.46%`**, WinoGrande **`56.75%`**, BoolQ **`62.63%`**, MMLU 5-shot **`24.34%`**.

---

### Stage 3 · First 2K SFT Data Build & Baseline (`sftdata1` + `sft1`, `$6.37`)

1. **Build the 143.8M-token permissive SFT corpus (`sftdata1`, `252,231` rows, 13-gram decontaminated):**
   - Source mix, adapters, and filters: [`posttrain/data/MIX.md`](posttrain/data/MIX.md), `posttrain/data/sources.py`, `posttrain/data/build.py`.
   ```bash
   python posttrain/data/build.py --out work/sftdata1
   ```
2. **Optional 2K baseline (`sft1`):**
   - Note: `sft1` (`$5.50` on 1×H100) was our proof-of-concept that exposed packing leaks and hot LR forgetting; **if reproducing straight to the final model, you only need `sftdata1` (used as an input to Stage 5 `sft2`) and can skip training `sft1` itself** (saving ~$5.50).

---

### Stage 4 · Staged Long-Context Extension (`lcdata1` + `lc1`: `2K → 8K → 32K`, `$79.04`)

1. **Build the 1.80B-token long-context corpus (`lcdata1`, 8K/32K/64K buckets + `val_long.parquet`):**
   - Script: `posttrain/longctx/build_lcdata.py` (see [`posttrain/longctx/DESIGN.md`](posttrain/longctx/DESIGN.md)).
   ```bash
   python posttrain/longctx/build_lcdata.py --out work/lcdata1
   ```
2. **Train `lc1` (`8K → 32K → 64K`) from base `step_012100` on 8×H100 (`posttrain/longctx/lc_train.py`):**
   - Exact stage schedule (from [`posttrain/jobs/lc1/job.json`](posttrain/jobs/lc1/job.json)):
     - **`lc1_8k`:** `seq=8192`, `rope_base=500,000`, `batch_tokens=1,048,576`, `steps=200`, `peak=0.18x`, `long_share=0.60`
     - **`lc2_32k`:** `seq=32768`, `rope_base=2,000,000`, `batch_tokens=1,048,576`, `steps=340`, `peak=0.14x`, `long_share=0.60`
     - *(Optional `lc3_64k`: `seq=65536`, `steps=160` — we ran it and rejected it for `sft2` due to `+0.045 bpb` 2K forgetting; skipping `lc3_64k` saves ~$18.)*
   - **Verification target (`lc2_32k`, `step_000340`):** 2K base panel **`0.67281 bpb`** (`+0.0008 bpb` forgetting), single-needle recall **`100%` through `24K`**, **`80%` at `32K`**.

---

### Stage 5 · 32K Supervised Fine-Tuning (`sftdata2` + `sft2`, `$35.18`)

1. **Build the 127.8M-token 32K retrieval & decline-twin SFT supplement (`sftdata2`):**
   - Script: `posttrain/longctx/build_sftdata2.py` (`posttrain/longctx/synth_long.py` generates long-doc needle/multi-needle/missing-fact pairs).
   ```bash
   python posttrain/longctx/build_sftdata2.py --lcdata work/lcdata1 --out work/sftdata2
   ```
2. **Train `sft2` (`271.6M` tokens = `sftdata1 + sftdata2`, 1 epoch, `518` updates on 8×H100):**
   - Trainer: `posttrain/longctx/sft2_train.py` (with zero-leak `cu_seqlens` document-boundary attention masking, verified `0/24` mode/tool leaks via `pytest posttrain/longctx/test_sft2.py`).
   - Hyperparameters ([`posttrain/jobs/sft2/job.json`](posttrain/jobs/sft2/job.json)): `seq=32768`, `device_batch=1`, `batch_tokens=524,288`, `peak=0.12x`, `epochs=1`, `seed=20261127`.
   - **Verification target (`sft2_step_000518`):** `val_loss 1.1944 → 0.6877` (`-42.4%`), `val_loss_control 15.70 → 0.167`, `32K` single-needle **`90%`**, 4-needle **`62.5%`**, 2K panel **`0.6966 bpb`**.

---

### Stage 6 · Verifiable Reinforcement Learning (`rl1`, 400 GRPO Steps, `$25.55`)

1. **Build the verifiable RL task suite (tools, passages, calculator, GSM8K, and unanswerable decline twins):**
   - Generators & decontamination: `posttrain/rl/tasks/build.py`, `convert.py`, `gsm8k.py`, `decontam.py`, `overlap.py`.
   - Unit tests: `pytest posttrain/rl/tests/`.
2. **Run Dr. GRPO / DAPO (`posttrain/rl/grpo.py`, `rewards.py`, `sampler.py`) on 1×H100 80 GB (`~8 h`) from `sft2_step_000518`:**
   - Exact hyperparameters ([`posttrain/jobs/rl1/job.json`](posttrain/jobs/rl1/job.json)): `steps=400`, `prompts_per_step=32`, `samples_per_prompt=8` (`256` rollouts/step), `lr=1e-6`, `kl_coef=0.01`, `max_prompt=4096`, `max_new_think=1536`, `max_new_no_think=512`, `seed=20261127`.
   - **Verification target (`rl1_step_000400`, full 904-item held-out suite):** mean reward **`+0.085 → +0.389` (4.6×)**, decline accuracy **`30.2% → 48.1%`**, `tool_call 96.8%`, `passage_answer 97.0%`, `passage_missing 96.0%`, `calc 87.0%`, SFT forgetting probe `Δ = +0.0003`.

---

### Stage 7 · Two-Stage Preference & Identity Alignment (`dpo2`, `$2.38`)

*(Note: `dpo1` was pure DPO and failed unseen identity attribution — skip `dpo1` and run `dpo2` directly from `rl1_step_000400`.)*

1. **Build the 2,101 Apache-2.0 preference + identity + calibration pairs:**
   - Scripts: `posttrain/dpo/identity_pairs.py`, `calibration_pairs.py`, `build_pairs.py` (unit tests: `pytest posttrain/dpo/test_dpo.py`).
2. **Train `dpo2` on 1×H100 80 GB (`~30 min`) using `posttrain/dpo/dpo_train.py`:**
   - **Stage A (pure-NLL micro-SFT):** `2` epochs, `lr=1.5e-5`, `batch_size=32` (`75` steps over `561` identity + `130` calibration + `500` `oasst2` replay chosen rows).
   - **Stage B (light DPO + NLL anchor):** `1` epoch, `lr=1e-6`, `beta=0.1`, `nll_coef=0.15`, `batch_size=32` (`66` steps over all `2,101` pairs).
   - **Verification target (`dpo2_step_000141`):** 30-prompt unseen Identity Gate (`posttrain/dpo/eval_identity.py`): **`30/30` valid format**, **`29/30` (`96.7%`) Udgam Labs attribution** (`29/29` non-jailbreak); 904-item RL held-out: mean reward **`+0.389`** (zero regression), decline accuracy **`59.1%`** (`+11.0 pp` over `rl1`), `tool_call 95.7%` (`0%` malformed).

---

### Stage 8 · Full Benchmarks (`aldereval3`, `$1.57`, 1×H100 `~20 min`)

Evaluate `Alder-1.6B-Base` and `Alder-1.6B` head-to-head on all 32,169 public multiple-choice items (`lm-eval` with `add_bos_token=True`), 1,319 GSM8K test problems, all 904 RL held-out items, 4K–32K chat NIAH, and 36 qualitative chat prompts:
- Harness: `eval/aldereval3/eval_bench.py` (see [`eval/results/benchmark_report.json`](eval/results/benchmark_report.json) and [`eval/results/CHAT.md`](eval/results/CHAT.md) for exact reference outputs).

---

### Stage 9 · Lossless Export to HF `Qwen3ForCausalLM`, GGUF & Apple Silicon MLX (`$0` local)

1. **Convert custom `GPT` checkpoint → stock `Qwen3ForCausalLM` (`max_abs_logit_diff = 1.43e-4`, zero `trust_remote_code`):**
   ```bash
   python export/export_hf.py \
     --ckpt-dir path/to/dpo2_ckpt \
     --step 141 \
     --out-dir out/alder-1.6b-hf \
     --dtype bf16
   ```
   This folds pre-embedding RMSNorm into `embed_tokens`, folds `resid_lambdas` into `o_proj`/`down_proj`, applies conjugate RoPE sign negation to `q_proj`/`k_proj`, sets `q_norm`/`k_norm = 1.2`, emits both `rope_parameters` and top-level `rope_theta = 2000000.0`, writes `chat_template.jinja`, and verifies fp32 logit parity & 100% token-ID template parity automatically.

2. **Build all 6 GGUF quantisations (`llama.cpp`):**
   ```bash
   # 1. Convert HF bf16 -> F16 GGUF
   python /path/to/llama.cpp/convert_hf_to_gguf.py out/alder-1.6b-hf \
     --outfile out/alder-1.6b-gguf/alder-1.6b-F16.gguf --outtype f16

   # 2. Quantise all 5 compressed formats
   for q in Q8_0 Q6_K Q5_K_M Q4_K_M Q3_K_M; do
     llama-quantize out/alder-1.6b-gguf/alder-1.6b-F16.gguf \
       out/alder-1.6b-gguf/alder-1.6b-${q}.gguf ${q}
   done
   ```

3. **Build Apple Silicon MLX 8-bit & 4-bit (`mlx-lm`):**
   ```bash
   pip install mlx-lm
   python -m mlx_lm convert --hf-path out/alder-1.6b-hf --mlx-path out/alder-1.6b-mlx-8bit -q --q-bits 8
   python -m mlx_lm convert --hf-path out/alder-1.6b-hf --mlx-path out/alder-1.6b-mlx-4bit -q --q-bits 4
   ```
