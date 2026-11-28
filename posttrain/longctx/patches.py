"""Non-destructive long-context upgrades for Alder's frozen GPT (trainer/nanochat/gpt.py).

Applies at runtime without modifying the frozen main-trunk / sft1 trainer copy:
  1. Unlimited window (-1, 0) for full-attention "L" layers so extending sequence_len > 2048 never truncates attention.
  2. Dynamic RoPE cache for arbitrary target length (e.g. 32K, 64K) with ABF rope_base and optional YaRN scaling.
  3. Per-block activation checkpointing (`torch.utils.checkpoint`, use_reentrant=False) so 1.59B @ 64K fits on 1x H100.
  4. Document-boundary attention masking (`cu_seqlens`) with per-document RoPE position reset:
       - Uses FA3 `flash_attn_varlen_func` on Hopper CUDA when available.
       - Exact block-diagonal causal SDPA fallback on CPU / MPS / non-FA3 GPUs (for $0 unit tests & parity checks).
"""
import types
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from rope import precompute_rope


def bos_to_doc_spans(idx, bos_id):
    """Build (cu_seqlens, max_seqlen, pos_ids, doc_ids) from packed (B, T) token ids where every document starts with bos_id.

    Tokens before the first BOS in a row (if any) form an initial span starting at 0; every BOS starts a new document
    with RoPE position reset to 0.
    """
    B, T = idx.shape
    device = idx.device
    idx_cpu = idx.detach().cpu().tolist()
    cu = [0]
    max_s = 0
    pos_rows = []
    doc_rows = []
    doc_counter = 0
    for b in range(B):
        row = idx_cpu[b]
        starts = [i for i, tok in enumerate(row) if tok == bos_id]
        if not starts or starts[0] != 0:
            starts = [0] + starts
        starts.append(T)
        prow = [0] * T
        drow = [0] * T
        for s, e in zip(starts[:-1], starts[1:]):
            length = e - s
            if length <= 0:
                continue
            cu.append(cu[-1] + length)
            if length > max_s:
                max_s = length
            for k in range(length):
                prow[s + k] = k
                drow[s + k] = doc_counter
            doc_counter += 1
        pos_rows.append(prow)
        doc_rows.append(drow)
    cu_t = torch.tensor(cu, dtype=torch.int32, device=device)
    pos_t = torch.tensor(pos_rows, dtype=torch.long, device=device)
    doc_t = torch.tensor(doc_rows, dtype=torch.long, device=device)
    return cu_t, int(max_s), pos_t, doc_t


def _varlen_sdpa(q, k, v, doc_ids, window_size):
    """Exact block-diagonal causal SDPA fallback for (B, T, H, D) tensors with per-token doc_ids (B, T)."""
    B, T, H, D = q.shape
    Hkv = k.size(2)
    q_t = q.transpose(1, 2)  # (B, H, T, D)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    if Hkv != H:
        rep = H // Hkv
        k_t = k_t.repeat_interleave(rep, dim=1)
        v_t = v_t.repeat_interleave(rep, dim=1)
    # Build (B, 1, T, T) boolean mask: same document AND causal (and optional sliding window)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # (B, T, T)
    ar = torch.arange(T, device=q.device)
    causal = ar.unsqueeze(0) <= ar.unsqueeze(1)              # col <= row
    mask = same_doc & causal.unsqueeze(0)
    w = window_size[0]
    if w >= 0 and w < T:
        mask = mask & ((ar.unsqueeze(1) - ar.unsqueeze(0)) <= w).unsqueeze(0)
    y = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=mask.unsqueeze(1))
    return y.transpose(1, 2)


def varlen_attention(q, k, v, cu_seqlens, max_seqlen, doc_ids, window_size=(-1, 0)):
    """Attention with intra-document causal masking. Uses FA3 varlen when active, else exact block-diagonal SDPA."""
    from nanochat import flash_attention as FA
    if FA.USE_FA3 and hasattr(FA._fa3, "flash_attn_varlen_func"):
        B, T, H, D = q.shape
        Hkv = k.size(2)
        qf = q.reshape(B * T, H, D)
        kf = k.reshape(B * T, Hkv, D)
        vf = v.reshape(B * T, Hkv, D)
        out = FA._fa3.flash_attn_varlen_func(
            qf, kf, vf,
            cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
            causal=True, window_size=window_size,
        )
        return out.view(B, T, H, D)
    return _varlen_sdpa(q, k, v, doc_ids, window_size)


def _attn_forward_long(self, x, ve, cos_sin, window_size, kv_cache, doc_meta=None):
    from nanochat.gpt import apply_rotary_emb, norm
    from nanochat.flash_attention import flash_attn

    B, T, _ = x.size()
    q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
    k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
    v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

    if ve is not None:
        ve = ve.view(B, T, self.n_kv_head, self.head_dim)
        gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
        v = v + gate.unsqueeze(-1) * ve

    cos, sin = cos_sin
    af = float(getattr(self, "_rope_attn_factor", 1.0))
    if self.qk_norm_learned:
        q = norm(q, self.norm_eps) * self.q_gain.to(q.dtype)
        k = norm(k, self.norm_eps) * self.k_gain.to(k.dtype)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if af != 1.0:
            q = q * af
            k = k * af
    else:
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q, self.norm_eps), norm(k, self.norm_eps)
        scale = self.qk_scale * af
        q = q * scale
        k = k * scale

    if kv_cache is None:
        if doc_meta is not None:
            cu_seqlens, max_seqlen, doc_ids = doc_meta
            y = varlen_attention(q, k, v, cu_seqlens, max_seqlen, doc_ids, window_size=window_size)
        else:
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
    else:
        k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
        y = flash_attn.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v,
            cache_seqlens=kv_cache.cache_seqlens,
            causal=True, window_size=window_size,
        )
        if self.layer_idx == kv_cache.n_layers - 1:
            kv_cache.advance(T)

    if self.attn_gate != "none":
        g = torch.sigmoid(self.c_gate(x))
        y = y * (g.view(B, T, self.n_head, 1) if self.attn_gate == "head" else g.view(B, T, self.n_head, self.head_dim))
    return self.c_proj(y.contiguous().view(B, T, -1))


def _block_forward_long(self, x, ve, cos_sin, window_size, kv_cache, doc_meta=None):
    from nanochat.gpt import norm
    x = x + self.attn(norm(x, self.norm_eps), ve, cos_sin, window_size, kv_cache, doc_meta=doc_meta)
    x = x + self.mlp(norm(x, self.norm_eps))
    return x


def _gpt_forward_long(self, idx, targets=None, kv_cache=None, loss_reduction="mean", doc_bos_id=None, last_k=None):
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.gpt import norm

    B, T = idx.size()
    assert T <= self.cos.size(1), f"Sequence length {T} > rotary cache {self.cos.size(1)}"
    assert idx.device == self.cos.device
    assert self.cos.dtype == COMPUTE_DTYPE

    doc_meta = None
    if doc_bos_id is not None and kv_cache is None:
        cu_seqlens, max_seqlen, pos_ids, doc_ids = bos_to_doc_spans(idx, doc_bos_id)
        # Gather per-token RoPE (cos, sin): shape (B, T, 1, head_dim//2)
        cos = self.cos[0, pos_ids, :, :]
        sin = self.sin[0, pos_ids, :, :]
        cos_sin = (cos, sin)
        doc_meta = (cu_seqlens, max_seqlen, doc_ids)
    else:
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = (self.cos[:, T0:T0 + T], self.sin[:, T0:T0 + T])

    x = norm(self.transformer.wte(idx).to(COMPUTE_DTYPE), self.norm_eps)
    if self.config.smear:
        raise NotImplementedError("longctx patch assumes smear=False (Alder config)")

    x0 = x
    n_layer = self.config.n_layer
    backout_layer = n_layer // 2
    x_backout = None
    use_ckpt = bool(getattr(self, "_grad_checkpoint", False)) and self.training and kv_cache is None and torch.is_grad_enabled()

    for i, block in enumerate(self.transformer.h):
        x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0 if self.config.x0_blend else self.resid_lambdas[i] * x
        ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
        if use_ckpt:
            cos_t, sin_t = cos_sin
            ws = self.window_sizes[i]
            def _run(x_in, ve_in, c_in, s_in, blk=block, w=ws, dm=doc_meta):
                return blk(x_in, ve_in, (c_in, s_in), w, None, doc_meta=dm)
            x = grad_ckpt(_run, x, ve, cos_t, sin_t, use_reentrant=False)
        else:
            x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache, doc_meta=doc_meta)
        if i == backout_layer and self.config.backout:
            x_backout = x

    if x_backout is not None:
        x = x - self.backout_lambda.to(x.dtype) * x_backout
    x = norm(x, self.norm_eps)

    if self.fused_ce is not None and targets is not None and loss_reduction == "mean":
        return self._fused_loss(x, targets)

    softcap = self.config.logit_softcap
    vocab = self.config.vocab_size
    chunk_tok = int(getattr(self, "_eval_logit_chunk", 4096))

    # Suffix-only logits for long-context scoring (e.g. NIAH at 64K -> <1 MB instead of 40+ GB!)
    if targets is None and last_k is not None:
        x_tail = x[:, -int(last_k):]
        logits = self.lm_head(x_tail)[..., :vocab].float()
        if softcap > 0:
            logits = softcap * torch.tanh(logits / softcap)
        return logits

    # Chunked per-token NLL for long-context bpb/panel eval so T=65,536 never materializes (T, V) fp32 logits
    if targets is not None and loss_reduction == "none" and (B * T) > chunk_tok:
        xf = x.reshape(-1, x.size(-1))
        tf = targets.reshape(-1)
        out_chunks = []
        for s in range(0, xf.size(0), chunk_tok):
            lg = self.lm_head(xf[s:s + chunk_tok])[..., :vocab].float()
            if softcap > 0:
                lg = softcap * torch.tanh(lg / softcap)
            out_chunks.append(F.cross_entropy(lg, tf[s:s + chunk_tok], ignore_index=-1, reduction="none"))
        return torch.cat(out_chunks, dim=0)

    logits = self.lm_head(x)[..., :vocab].float()
    if softcap > 0:
        logits = softcap * torch.tanh(logits / softcap)
    if targets is not None:
        if self.safe_mean and loss_reduction == "mean":
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction="sum")
            return loss / (targets != -1).sum().clamp_min(1)
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
    return logits


def patch_alder_longctx(model, max_seq_len=65536, rope_base=None, yarn=None, grad_checkpoint=False):
    """Upgrade an Alder GPT instance in-place for long-context training/eval up to `max_seq_len`."""
    from nanochat.common import COMPUTE_DTYPE

    cfg = model.config
    if rope_base is not None:
        cfg.rope_base = float(rope_base)
    cfg.sequence_len = max(int(cfg.sequence_len), int(max_seq_len))

    # Unlimited causal attention on every "L" layer (never clamp to old 2048!)
    pat = cfg.window_pattern.upper()
    short_w = -(-cfg.sequence_len // 4 // 128) * 128
    model.window_sizes = [(-1, 0) if pat[i % len(pat)] == "L" else (short_w, 0) for i in range(cfg.n_layer)]
    model.window_sizes[-1] = (-1, 0)

    # Rebuild RoPE cache up to max_seq_len (unit-norm cos/sin + separate YaRN attn_factor applied after RMSNorm)
    head_dim = cfg.n_embd // cfg.n_head
    device = model.get_device()
    model.rotary_seq_len = int(max_seq_len)
    cos, sin, attn_factor = precompute_rope(model.rotary_seq_len, head_dim, base=cfg.rope_base,
                                            dtype=COMPUTE_DTYPE, device=device, yarn=yarn)
    model.cos = cos
    model.sin = sin
    model._rope_attn_factor = attn_factor
    model._grad_checkpoint = bool(grad_checkpoint)

    # Bind upgraded forward methods
    for blk in model.transformer.h:
        blk.attn._rope_attn_factor = attn_factor
        blk.attn.forward = types.MethodType(_attn_forward_long, blk.attn)
        blk.forward = types.MethodType(_block_forward_long, blk)
    model.forward = types.MethodType(_gpt_forward_long, model)
    return model
