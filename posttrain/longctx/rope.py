"""Rotary embeddings for Alder long-context training and evaluation: ABF and HF/Qwen3-compatible YaRN.

Alder's GPT applies RoPE via (cos, sin) buffers of shape (1, seq_len, 1, head_dim // 2) in COMPUTE_DTYPE
(with the -theta convention folded losslessly on Qwen3 export by scripts/export_qwen3.py).

For YaRN (Peng et al., 2023; exact Hugging Face `transformers` Qwen3 `rope_type="yarn"` formula):
  - high-frequency dimensions (wavelength < original_max_pos / beta_fast) are NOT interpolated
  - low-frequency dimensions (wavelength > original_max_pos / beta_slow) are linearly scaled by 1 / factor
  - intermediate dimensions blend smoothly with a linear ramp
  - attention temperature compensation `mscale = 0.1 * mscale_all_dim * ln(factor) + 1.0` multiplies both cos and sin
    (exact equivalence to scaling Q and K by mscale before dot-product attention, since apply_rotary_emb is linear in
    cos and sin!).
"""
import math
import torch


def _find_correction_dim(num_rotations, dim, base, max_position_embeddings):
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))


def _find_correction_range(low_rot, high_rot, dim, base, max_position_embeddings, truncate=True):
    low = _find_correction_dim(low_rot, dim, base, max_position_embeddings)
    high = _find_correction_dim(high_rot, dim, base, max_position_embeddings)
    if truncate:
        low = math.floor(low)
        high = math.ceil(high)
    return max(low, 0), min(high, dim - 1)


def _linear_ramp_factor(min_v, max_v, dim, device):
    if min_v == max_v:
        max_v += 0.001
    linear = (torch.arange(dim, dtype=torch.float32, device=device) - min_v) / (max_v - min_v)
    return torch.clamp(linear, 0.0, 1.0)


def yarn_mscale(factor, mscale=1.0):
    if factor <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(factor) + 1.0


def inv_freq_default(head_dim, base=100000.0, device=None):
    ch = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    return 1.0 / (float(base) ** (ch / head_dim)), 1.0


def inv_freq_yarn(head_dim, base=1000000.0, factor=2.0, original_max_pos=32768,
                  beta_fast=32.0, beta_slow=1.0, mscale=1.0, mscale_all_dim=0.0,
                  truncate=True, device=None):
    """Exact Hugging Face `transformers` YaRN inverse frequencies + attention factor."""
    if factor <= 1.0:
        return inv_freq_default(head_dim, base=base, device=device)
    pos_freqs = float(base) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (float(factor) * pos_freqs)
    low, high = _find_correction_range(beta_fast, beta_slow, head_dim, float(base), original_max_pos, truncate=truncate)
    # 0 = keep extrapolation (high freq), 1 = use interpolation (low freq)
    interp_mask = _linear_ramp_factor(low, high, head_dim // 2, device=device)
    inv_freq = inv_freq_interpolation * interp_mask + inv_freq_extrapolation * (1.0 - interp_mask)
    if mscale and mscale_all_dim:
        attn_factor = yarn_mscale(factor, mscale) / yarn_mscale(factor, mscale_all_dim)
    else:
        attn_factor = yarn_mscale(factor, mscale)
    return inv_freq, float(attn_factor)


def precompute_rope(seq_len, head_dim, base=100000.0, dtype=torch.bfloat16, device=None, yarn=None):
    """Build (cos, sin, attn_factor) for Alder's GPT, with unit-norm (cos, sin) of shape (1, seq_len, 1, head_dim // 2).

    `attn_factor` (YaRN mscale; 1.0 for standard ABF RoPE) MUST be applied AFTER post-RoPE RMSNorm (when
    qk_norm_learned=False) so RMSNorm does not cancel it out, matching HF Qwen3ForCausalLM (where q_norm/k_norm
    runs before RoPE).

    yarn: None for standard ABF RoPE, or dict(factor=2.0, original_max_pos=32768, ...).
    """
    if yarn:
        inv_freq, attn_factor = inv_freq_yarn(head_dim, base=base, device=device, **yarn)
    else:
        inv_freq, attn_factor = inv_freq_default(head_dim, base=base, device=device)
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(dtype)[None, :, None, :]
    sin = freqs.sin().to(dtype)[None, :, None, :]
    return cos, sin, float(attn_factor)


def qwen3_rope_config(rope_base, max_pos, yarn=None):
    """Exact HF Qwen3ForCausalLM config fields for export_qwen3.py compatibility."""
    if not yarn or float(yarn.get("factor", 1.0)) <= 1.0:
        return {
            "max_position_embeddings": int(max_pos),
            "rope_theta": float(rope_base),
            "rope_scaling": None,
            "rope_parameters": {"rope_type": "default", "rope_theta": float(rope_base)},
        }
    rs = {
        "rope_type": "yarn",
        "factor": float(yarn["factor"]),
        "original_max_position_embeddings": int(yarn["original_max_pos"]),
    }
    if "beta_fast" in yarn:
        rs["beta_fast"] = float(yarn["beta_fast"])
    if "beta_slow" in yarn:
        rs["beta_slow"] = float(yarn["beta_slow"])
    return {
        "max_position_embeddings": int(max_pos),
        "rope_theta": float(rope_base),
        "rope_scaling": rs,
        "rope_parameters": dict(rs, rope_theta=float(rope_base)),
    }
