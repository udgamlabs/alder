# Alder 1.59B: 32K Native / 64K Stretchable Long-Context Mid-Training & SFT Plan

**Status:** DESIGN & `$0` CORE CODE READY — **NOT APPROVED, NOT LAUNCHED.**
**Outcome (added 28 Nov 2026):** `lc1` ran 8K → 32K → 64K on 27 Nov. The 32K checkpoint (`lc2_32k`) was selected; the 64K stage (`lc3_64k`) forgot `+0.0454` bpb on the 2K panel and was not used. Released Alder has `32,768` native context; retrieval holds to about 32K, not yet at 64K. The 64K goal below was not met.
**Owner:** `$1,000` model (Alder) thread · **Date:** 2026-11-26
**Goal (founder, 26 Nov 2026 23:40 IST):** Make Alder **very good at 32K context** and **stretchable up to 64K**, followed by **long-context SFT (`sft2`)**, before RL (`rl1`) and preference polish.

---

## 1. Why Alder Is Well-Suited (and What Laghu Taught Us)

1. **Architecture advantage `[MEASURED]`:** Alder (`1.59B`, 24 layers, `d=2304`, GQA `18 Q / 6 KV` heads, `head_dim=128`, SwiGLU, `logit_softcap=0`) uses **`window_pattern: "L"` (24/24 full global attention layers)** and exports losslessly to native Hugging Face `Qwen3ForCausalLM` (`transformers`, `vLLM`, `llama.cpp`, `MLX`).
   - BF16 KV cache: `73.7 KB/token` → **`2.36 GB` at 32K**, **`4.72 GB` at 64K** (fits easily on consumer Apple Silicon & single GPUs).
2. **Hard lessons from Udgam's Laghu 32K run `[MEASURED, evals/udgam2_ctx32k/results.md]`:**
   - **Effective length gap (An et al. 2024):** Training Laghu only at 32K (0.5B–1B tokens) gave `99%` needle at 16K, `87%` at 20K, `33%` at 24K, and **`0%` at 32K**. *Fix:* (a) train progressively through **8K → 32K → 64K** (training at 2× the 32K target makes 32K rock-solid AND makes 64K genuinely trained rather than fragile zero-shot extrapolation), and (b) inject **~8–10% synthetic long-range retrieval / multi-needle / variable-tracking episodes** across 8K–64K so attention heads get direct gradient signal at distances `Δ = 16K–64K`.
   - **Commonsense regression from archaic books:** Laghu's long pool was 38% 19th-century books/OCR + gov PDFs with no modern web text, costing 4–7 points on ARC-E / HellaSwag / PIQA. *Fix:* keep the long pool **modern & technical** (`FinePDFs-Edu`, repo-concatenated `Stackv2-Edu` code, `arXiv`, `DOAB`, long `FineWeb-Edu` / `DCLM` / `Essential-Web STEM & Code` / `FineMath 4+`), cap public-domain books at `≤ 8%`, and keep **40% fresh replay** from Alder's own S3 pretraining distribution + gate every stage on the 12-file base panel (`Δ ≤ +0.015` bpb).
   - **Cross-document attention leak & window cap bug in `gpt.py`:** `gpt.py` previously set `"L"` window to `config.sequence_len` (which would cap attention at 2048 if not updated) and lacked `cu_seqlens` document masking and activation checkpointing. *Fix:* `posttrain/longctx/patches.py` sets `"L"` to `(-1, 0)` (unlimited causal), adds per-block gradient checkpointing + `fused_ce`, and enforces intra-document `cu_seqlens` masking with per-document RoPE position resets (zero cross-doc attention leak).

---

## 2. Memory & Compute Math `[ESTIMATE]`

On **Alder 1.59B** (`fp32` master weights + Muon/AdamW state ≈ `20.7 GB` on 1 GPU, or sharded across 8 GPUs ≈ `~11 GB/GPU`):
- With **per-block activation checkpointing** (`24 × B × T × 2304 × 2 bytes`) + **`fused_ce` (`liger` or `chunked`)**:
  - `B=1, T=32,768`: `~3.6 GB` saved layer inputs + `~1.8 GB` recompute peak → **~26 GB total on 1 GPU** (fits 80 GB H100 with `>50 GB` headroom!).
  - `B=1, T=65,536`: `~7.25 GB` saved layer inputs + `~2.8 GB` recompute peak → **~31 GB total on 1 GPU** (fits 80 GB H100 and 141 GB H200 with zero Context Parallelism complexity!).

---

## 3. Staged Pipeline & Cost Estimate

All stages start cleanly from **Alder finished base (`main-branch-a` step `12,100`, panel `0.6720` bpb)** — NOT from `sft1` (which is our 2K SFT proof/baseline).

| Stage | Objective | Seq Len | RoPE Base | Tokens | Hardware `[ESTIMATE]` | Est. Time | Est. Cost | Hard Cap |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **LC-data** | Build & verify 6B long+replay corpus + held-out 64K eval set | 8K–64K | — | ~6.0B | 1× CPU / cheap VM | ~1–2 h | ~$1–$2 | $4 |
| **LC-1 (2K→8K)** | Smooth RoPE & attention adaptation | 8,192 | 500,000 | 1.5B | 8× H200 (`$32/h`) | ~20 min | ~$11 | $18 |
| **LC-2 (8K→32K)** | Native 32K long-doc, repo code, retrieval | 32,768 | 2,000,000 | 3.0B | 8× H200 (`$32/h`) | ~45 min | ~$24 | $38 |
| **LC-3 (32K→64K)** | Native 64K + locks in ≥95% effective 32K recall | 65,536 | 2,000,000 | 1.5B | 8× H200 (`$32/h`) | ~35 min | ~$19 | $30 |
| **LC-eval** | 12-file 2K panel + 32K/64K NIAH/multi-needle/var-track + YaRN check | 2K–64K | 2M (+YaRN) | eval | 1× H100 (`$3.30/h`) | ~20 min | ~$1.50 | $4 |
| **sftdata2** | Expand `sftdata1` with uncut 2K–32K R1/Qwen3 CoT + long-doc QA/decline | ≤32,768 | — | ~275M | 1× CPU VM | ~35 min | ~$0.50 | $2 |
| **sft2 (32K SFT)** | Full dual-mode chat + tools + decline + uncut reasoning up to 32K | 32,768 | 2,000,000 | ~275M | 1× H200 or 8× H100 | ~1.5–4 h | ~$18–$28 | $40 |
| **Total** | **32K-native / 64K-ready Base + 32K SFT** | **32K / 64K** | **2,000,000** | **~6.3B** | | **~4–6 h** | **~$75–$86** | **$136** |

*Budget fit:* After `sft1` (`~$8`), Alder has **`~$442`** left in the `$1,000` budget. Even at the expected `~$80` total, **`~$360` remains** for RL (`rl1`), preference polish (SimPO/DPO), and final evals/exports.
*(Note: enabling FP8 on H200 in LC-1..3 — verified in preflight — can cut LC-1..3 cost by another ~25–30%.)*

---

## 4. Long-Context Mid-Training Data Mix (`LC-data`, ~6.0B Tokens)

All sources obey Alder's licence & generator rule (public-domain, permissive, ODC-By, CC-BY, or DeepSeek/Qwen/human; 13-gram decontaminated against the 12-file panel, v3 tapes, and held-out `val_long`).

- **52% Modern Long Documents (≥8K for LC-1; ≥16K–64K for LC-2/LC-3):**
  - `HuggingFaceFW/finepdfs-edu` (English educational PDFs, clean modern prose/STEM, ≥8K–64K): **18%**
  - `common-pile/stackv2` repo-concatenated permissive code (`==> path <==` headers, 8K–64K): **14%**
  - `common-pile/arxiv_papers` & `common-pile/doab` (modern STEM papers & open textbooks, ≥12K–64K): **10%**
  - Long `FineWeb-Edu` / `DCLM` / `Essential-Web STEM & Code` / `FineMath 4+` / `FineWiki` (≥6K–32K): **6%**
  - Clean `common-pile/project_gutenberg` (narrative continuity, capped low — NO noisy pre-1929 OCR): **4%**
- **8% Synthetic Long-Range Retrieval & Reasoning (8K–64K, `$0` deterministic generator `synth_long.py`):**
  - Multi-key/multi-needle retrieval (4–8 facts scattered across 10%–90% of real distractor prose/code)
  - Multi-hop variable & entity state tracking across 8K–64K
  - Exact quote & cross-section lookup
- **40% Fresh Short/Medium Replay (Alder S3 pretraining distribution):**
  - Fresh unused slices of `FineWeb-Edu`, `DCLM`, `Essential-Web STEM/Code`, `FineMath 4+`, `MegaMath`, `Stackv2-Edu`, `OpenMathReasoning`, `OpenCodeReasoning`, `Nemotron-Post-Training` (plain text) — packed with `cu_seqlens` boundaries so zero cross-doc leak occurs and short-context capability stays intact.

---

## 5. Long-Context SFT Mix (`sftdata2`, ~275M Tokens, `max_tokens = 32,768`)

- **~145M tokens:** Exact verified `sftdata1/a3` mix (short/medium chat, dual think/no-think, tool calls, 9 practice families, 3 decline-twin families).
- **~85M tokens:** **Uncut long-CoT reasoning traces (`2K–28K` tokens)** from already-licensed `OpenMathReasoning`, `OpenCodeReasoning`, and `Nemotron-Post-Training` (`math`, `stem`, `code` — DeepSeek-R1 / Qwen3-235B traces that `sftdata1` dropped at the 2,048-token cap!).
- **~45M tokens:** **Long-context chat & abstention tasks (`8K–32K` tokens):**
  - Multi-document QA & synthesis over held-in `FinePDFs-Edu` / `arXiv` / `Wikipedia` chunks
  - Repo-level code understanding & symbol lookup over `Stackv2` repos
  - Long-context needle / multi-needle QA **paired with `<|no_answer|>` decline twins** (so the model never fabricates facts at 32K when the answer is absent).

---

## 6. Hard Gates (Fixed Before Any Spend)

| Gate | Target (PASS) | Soft / Investigate | Hard Stop (FAIL) |
|---|---|---|---|
| **Base 12-file panel (2K)** | `Δ ≤ +0.015` bpb vs `0.6720` | `+0.015 .. +0.030` | `> +0.030` |
| **Per-position long-doc bpb (32K & 64K)** | 24K–32K `≤` 2K–4K; 48K–64K flat | slight drift `< +0.02` | rising bpb with position |
| **Single-needle NIAH @ 32K (5 depths)** | **`≥ 95%`** | `85% – 94%` | `< 85%` |
| **4-needle multi-key @ 32K** | **`≥ 85%`** | `70% – 84%` | `< 70%` |
| **Single-needle NIAH @ 64K (native / YaRN)** | **`≥ 85%`** | `70% – 84%` | `< 70%` |
| **Multi-hop variable tracking @ 32K** | **`≥ 80%`** | `65% – 79%` | `< 65%` |
| **Qwen3 HF export parity @ 32K & 64K** | max logit diff `≤ 5e-4` (bf16) | — | mismatch |

*(Next step after founder review: approve `LC-data` + `LC-1` preflight first, verify peak VRAM and throughput on real H200/H100, then run LC-1 → LC-2 → LC-3 → LC-eval → `sft2`.)*
