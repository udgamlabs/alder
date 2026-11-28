"""
Unified Flash Attention interface with automatic FA3/SDPA switching.

Exports `flash_attn` module that matches the FA3 API exactly, but falls back
to PyTorch SDPA on incompatible CUDA GPUs, MPS, and CPU.

Usage (drop-in replacement for FA3):
    from nanochat.flash_attention import flash_attn

    # Training (no KV cache)
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)

    # Inference (with KV cache)
    y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
"""
import os
import torch
import torch.nn.functional as F


# =============================================================================
# Detection: Try to load FA3 on CUDA GPUs
# =============================================================================
FA3_SOURCE = None    # (aa) which kernel loaded: "NANOCHAT_FA3_DIR:<path>", a hub repo id, or None
FA3_LOAD_ERRORS = []


def _load_flash_attention_3():
    """Try to load Flash Attention 3. reasoning-core change (aa), 20 Nov 2026 (audit): on Hopper (sm90) try
    NANOCHAT_FA3_DIR (a local kernel folder), then varunneal/flash-attention-3, then kernels-community/flash-attn3 (the
    build rc-hw0 proved on an H100); record every failure in FA3_LOAD_ERRORS instead of swallowing it, so
    --require-fa3 can fail loudly."""
    global FA3_SOURCE
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        # FA3 kernels are currently compiled for Hopper (sm90), Ada (sm89) and Ampere (sm80/sm86)
        # Blackwell (sm100/sm120) needs SDPA fallback until FA3 is recompiled or FA4 is released.
        # (kernels-community/flash-attn3 loads on an RTX PRO 6000 / sm120 and then fails with
        # "no kernel image is available", so don't even try there.)
        if major >= 10:
            return None
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        from kernels import get_kernel, has_kernel
    except Exception as e:  # noqa: BLE001 - e.g. the env pack has no `kernels` package
        FA3_LOAD_ERRORS.append(f"kernels import: {type(e).__name__}: {str(e)[:200]}")
        return None
    local = os.environ.get("NANOCHAT_FA3_DIR")
    if local:
        try:
            from kernels import get_local_kernel
            from pathlib import Path
            variant = Path(local).resolve(strict=True)
            kernel = get_local_kernel(variant).flash_attn_interface
            FA3_SOURCE = str(variant)
            return kernel
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("pinned local FA3 failed to load") from e
    repos = ["varunneal/flash-attention-3", "kernels-community/flash-attn3"] if major == 9 else ["kernels-community/flash-attn3"]
    for repo in repos:
        try:
            if major != 9 and not has_kernel(repo):
                continue
            k = get_kernel(repo).flash_attn_interface
            FA3_SOURCE = repo
            return k
        except Exception as e:  # noqa: BLE001
            FA3_LOAD_ERRORS.append(f"{repo}: {type(e).__name__}: {str(e)[:200]}")
    return None


def require_fa3():
    """(aa) --require-fa3: on a Hopper card (sm90) the run must use FA3, never the SDPA fallback silently."""
    if os.environ.get("NANOCHAT_FA3_DIR") and not USE_FA3:
        raise SystemExit("--require-fa3: pinned local FA3 is unavailable")
    if os.environ.get("MAIN_RUNTIME_INPUTS") and FA3_SOURCE != os.path.realpath(os.environ["NANOCHAT_FA3_DIR"]):
        raise ValueError("trainer did not load the frozen FA3 implementation")
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9 and not USE_FA3:
        raise SystemExit("--require-fa3: Hopper GPU but FlashAttention-3 is not in use "
                         f"(loaded: {FA3_SOURCE}; errors: {FA3_LOAD_ERRORS or 'none'}; compute dtype must be bf16)")


_fa3 = _load_flash_attention_3()
HAS_FA3 = _fa3 is not None

# Override for testing: set to 'fa3', 'sdpa', or None (auto)
_override_impl = None


def _resolve_use_fa3():
    """Decide once whether to use FA3, based on availability, override, and dtype."""
    if _override_impl == 'fa3':
        assert HAS_FA3, "Cannot override to FA3: not available on this hardware"
        return True
    if _override_impl == 'sdpa':
        return False
    if HAS_FA3:
        # FA3 Hopper kernels only support bf16 and fp8; fp16/fp32 must use SDPA fallback
        from nanochat.common import COMPUTE_DTYPE
        if COMPUTE_DTYPE == torch.bfloat16:
            return True
        return False
    return False

USE_FA3 = _resolve_use_fa3()


# =============================================================================
# SDPA helpers
# =============================================================================
def _sdpa_attention(q, k, v, window_size, enable_gqa):
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    """
    Tq = q.size(2)
    Tk = k.size(2)
    window = window_size[0]

    # Full context, same length
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)

    # Single token generation
    if Tq == 1:
        if window >= 0 and window < Tk:
            # window is "left" tokens we need to include (window + 1) keys total
            start = max(0, Tk - (window + 1))
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

    # Training-shape sliding window (Tq == Tk, T a multiple of window+1): block-local attention. Each block of
    # Bw = window+1 queries attends to its own block and the previous one (2*Bw keys) under a fixed mask, so the
    # masked kernel does ~2*Bw work per query instead of T (the full T x T masked SDPA was ~8x slower at T=4096 on
    # non-Hopper GPUs without FA3). Exact same result as the full mask below.
    if Tq == Tk and window >= 0 and window < Tq and Tq % (window + 1) == 0 and Tq // (window + 1) >= 2:
        return _sdpa_block_local(q, k, v, window + 1, enable_gqa)

    # Need explicit mask for sliding window/chunk inference
    device = q.device
    # For chunk inference (Tq != Tk), is_causal is not aligned to cache position => build an explicit bool mask
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx

    # sliding window (left)
    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)

    if enable_gqa:
        # The memory-efficient SDPA kernel takes an explicit mask but not enable_gqa (that combination falls back to the
        # math kernel, which materialises B*H*T*T fp32 scores: OOM at T=4096 on 32 GB GPUs). Expand the KV heads instead.
        rep = q.size(1) // k.size(1)
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

def _sdpa_block_local(q, k, v, Bw, enable_gqa):
    Bt, H, T, D = q.shape
    if enable_gqa:
        rep = H // k.size(1)
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    nb = T // Bw
    def blocks(x):  # (Bt, H, T, D) -> (Bt, H, nb, Bw, D)
        return x.view(Bt, H, nb, Bw, x.size(-1))
    def with_prev(x):  # (Bt, H, nb, Bw, D) -> (Bt*nb, H, 2*Bw, D): [previous block, current block]
        prev = torch.cat([torch.zeros_like(x[:, :, :1]), x[:, :, :-1]], dim=2)
        kv = torch.cat([prev, x], dim=3)
        return kv.transpose(1, 2).reshape(Bt * nb, H, 2 * Bw, x.size(-1))
    qb = blocks(q).transpose(1, 2).reshape(Bt * nb, H, Bw, D)
    kb, vb = with_prev(blocks(k)), with_prev(blocks(v))
    r = torch.arange(Bw, device=q.device).unsqueeze(1)
    j = torch.arange(2 * Bw, device=q.device).unsqueeze(0)
    m = (j >= r + 1) & (j <= Bw + r)                      # key abs pos in (q - Bw, q]
    m0 = m & (j >= Bw)                                     # first block: no previous block
    mask = torch.stack([m0] + [m] * (nb - 1), dim=0).unsqueeze(1)      # (nb, 1, Bw, 2Bw)
    mask = mask.unsqueeze(0).expand(Bt, nb, 1, Bw, 2 * Bw).reshape(Bt * nb, 1, Bw, 2 * Bw)
    y = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=mask)       # (Bt*nb, H, Bw, Dv)
    return y.view(Bt, nb, H, Bw, -1).transpose(1, 2).reshape(Bt, H, T, -1)


# =============================================================================
# Public API: Same interface as FA3
# =============================================================================
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """
    Flash Attention for training (no KV cache).

    Args:
        q, k, v: Tensors of shape (B, T, H, D)
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T, H, D)
    """
    if USE_FA3:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

    # SDPA fallback: transpose (B, T, H, D) -> (B, H, T, D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)  # back to (B, T, H, D)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                            causal=False, window_size=(-1, -1)):
    """
    Flash Attention with KV cache for inference.

    FA3 updates k_cache/v_cache in-place. Our SDPA fallback does the same.

    Args:
        q: Queries, shape (B, T_new, H, D)
        k_cache, v_cache: Pre-allocated cache tensors, shape (B, T_max, H_kv, D)
        k, v: New keys/values to insert, shape (B, T_new, H_kv, D)
        cache_seqlens: Current position in cache, shape (B,) int32
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T_new, H, D)
    """
    if USE_FA3:
        return _fa3.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
            causal=causal, window_size=window_size
        )

    # SDPA fallback: manually manage KV cache
    B, T_new, H, D = q.shape
    pos = cache_seqlens[0].item()  # assume uniform position across batch

    # Insert new k, v into cache (in-place, matching FA3 behavior)
    if k is not None and v is not None:
        k_cache[:, pos:pos+T_new, :, :] = k
        v_cache[:, pos:pos+T_new, :, :] = v

    # Get full cache up to current position + new tokens
    end_pos = pos + T_new
    k_full = k_cache[:, :end_pos, :, :]
    v_full = v_cache[:, :end_pos, :, :]

    # Transpose to SDPA layout: (B, T, H, D) -> (B, H, T, D)
    q_sdpa = q.transpose(1, 2)
    k_sdpa = k_full.transpose(1, 2)
    v_sdpa = v_full.transpose(1, 2)

    enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
    y_sdpa = _sdpa_attention(q_sdpa, k_sdpa, v_sdpa, window_size, enable_gqa)

    return y_sdpa.transpose(1, 2)  # back to (B, T, H, D)


# =============================================================================
# Export: flash_attn module interface (drop-in replacement for FA3)
# =============================================================================
from types import SimpleNamespace
flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
)
