"""Batched sampling for RL with a KV cache: many prompts of different lengths, several answers each, in one batch.

The frozen GPT (jobs/main-trunk/trainer/nanochat/gpt.py) takes any cache object that offers get_pos(), advance(),
get_layer_cache(), cache_seqlens, n_layers and prev_embedding. RowCache below keeps one length per row (FA3's
flash_attn_with_kvcache reads cache_seqlens per row, so each row attends only to its own tokens) and one shared
rotary position for the whole batch:

  - prompts are prefilled one at a time (batch 1) with their rotary positions shifted so that every prompt ENDS at
    the same position P0 = the longest prompt of the batch; a prompt of length L sits at positions P0-L .. P0-1;
  - every decode step then writes one token per row at the shared position P0 + t.
Rotary attention depends only on the distance between positions, so each row sees exactly the distances it would
see alone (tested against the full no-cache forward). Nothing in the trainer is edited.

Without FA3 (the Mac tests, CPU, any non-Hopper card) the trainer's SDPA fallback assumes one length for the whole
batch, so `install_row_attention()` swaps in an attention function that honours per-row lengths (explicit mask). On a
Hopper card with FA3 nothing is swapped: the stock FA3 call already handles per-row lengths.

Rows stop at <|im_end|> (kept: it is part of the trained answer) or at BOS (a malformed end); the length budget is
per call. Finished rows are dropped from the batch when half of it is done (`compact_at`), which saves most of the
decode time when a few answers are long.
"""
import math
import os

import torch
import torch.nn.functional as F

IM_END = 50258
BOS = 50256


class RowCache:
    def __init__(self, batch, max_len, n_kv_head, head_dim, n_layers, device, dtype, rot_pos=0):
        self.batch_size, self.max_seq_len, self.n_layers = batch, max_len, n_layers
        self.k_cache = torch.zeros(n_layers, batch, max_len, n_kv_head, head_dim, device=device, dtype=dtype)
        self.v_cache = torch.zeros_like(self.k_cache)
        self.cache_seqlens = torch.zeros(batch, dtype=torch.int32, device=device)
        self.rot_pos = int(rot_pos)
        self.prev_embedding = None

    def get_pos(self):              # GPT.forward: the rotary offset of the tokens being fed (shared by the batch)
        return self.rot_pos

    def get_layer_cache(self, i):
        return self.k_cache[i], self.v_cache[i]

    def advance(self, n):           # called by the last layer
        self.cache_seqlens += n
        self.rot_pos += n

    def keep(self, rows):
        """Drop every row not in `rows` (a LongTensor of row indices)."""
        self.k_cache = self.k_cache[:, rows].contiguous()
        self.v_cache = self.v_cache[:, rows].contiguous()
        self.cache_seqlens = self.cache_seqlens[rows].contiguous()
        if self.prev_embedding is not None:
            self.prev_embedding = self.prev_embedding[rows].contiguous()
        self.batch_size = int(rows.numel())


def _rows_attention(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, causal=True, window_size=(-1, -1)):
    """flash_attn_with_kvcache with one cache length per row, for machines without FA3. Writes k, v at each row's own
    position, then attends with an explicit mask (causal within the new tokens, each row's own length, the window)."""
    B, Tn, H, D = q.shape
    pos = cache_seqlens.long()
    if k is not None:
        if Tn == 1:
            r = torch.arange(B, device=q.device)
            k_cache[r, pos] = k[:, 0]
            v_cache[r, pos] = v[:, 0]
        else:
            for b in range(B):
                p = int(pos[b])
                k_cache[b, p:p + Tn] = k[b]
                v_cache[b, p:p + Tn] = v[b]
    end = int((pos + Tn).max())
    kk = k_cache[:, :end].transpose(1, 2)
    vv = v_cache[:, :end].transpose(1, 2)
    if kk.size(1) != H:
        rep = H // kk.size(1)
        kk, vv = kk.repeat_interleave(rep, dim=1), vv.repeat_interleave(rep, dim=1)
    qpos = pos[:, None] + torch.arange(Tn, device=q.device)[None, :]              # (B, Tn) slot of each query
    kpos = torch.arange(end, device=q.device)[None, None, :]                       # (1, 1, end)
    allow = kpos <= qpos[:, :, None]                                               # causal and within the row
    if window_size[0] >= 0:
        allow &= (qpos[:, :, None] - kpos) <= window_size[0]
    y = F.scaled_dot_product_attention(q.transpose(1, 2), kk, vv, attn_mask=allow[:, None])
    return y.transpose(1, 2)


def install_row_attention(force=False):
    """Without FA3, or with force=True (setting cache_attn = "sdpa"): route the trainer's CACHED attention through
    _rows_attention; the training attention (flash_attn_func) is untouched. Returns "fa3" or "sdpa-rows"."""
    from nanochat import flash_attention as fa
    if fa.USE_FA3 and not force:
        return "fa3"
    fa.flash_attn.flash_attn_with_kvcache = _rows_attention
    return "sdpa-rows"


def _sample(logits, gen, temperature, top_k, top_p):
    """logits (B, V) fp32 -> (tokens (B,), logprob of each chosen token under the UNTEMPERED model (B,))."""
    logp_full = torch.log_softmax(logits.float(), dim=-1)
    if temperature <= 0:
        tok = logits.argmax(dim=-1)
        return tok, logp_full.gather(1, tok[:, None])[:, 0]
    z = logits.float() / temperature
    if top_k and top_k > 0:
        kth = torch.topk(z, min(top_k, z.size(-1)), dim=-1).values[:, -1:]
        z = z.masked_fill(z < kth, -math.inf)
    if top_p and top_p < 1.0:
        sz, si = torch.sort(z, descending=True, dim=-1)
        cum = torch.softmax(sz, dim=-1).cumsum(dim=-1)
        drop = cum - torch.softmax(sz, dim=-1) > top_p
        sz = sz.masked_fill(drop, -math.inf)
        z = torch.full_like(z, -math.inf).scatter(1, si, sz)
    probs = torch.softmax(z, dim=-1)
    tok = torch.multinomial(probs, 1, generator=gen)[:, 0]
    return tok, logp_full.gather(1, tok[:, None])[:, 0]


@torch.inference_mode()
def generate(model, prompts, n_per_prompt=1, max_new=256, temperature=1.0, top_k=0, top_p=1.0, seed=0,
             stop_ids=(IM_END, BOS), compact_at=0.5, max_ctx=None):
    """prompts: list of token-id lists. Returns a list (len(prompts) * n_per_prompt, prompt-major) of dicts:
    {prompt: i, tokens: [generated ids, including the stop token if one was produced], logprobs: [log-probability of
    each token under the untempered model], ended: "stop" | "length"}. Each answer may use max_new tokens; the longest
    prompt + max_new must fit max_ctx (default: the model's training length, 2,048 for Alder)."""
    from nanochat.common import COMPUTE_DTYPE
    m, c = model, model.config
    dev = m.get_device()
    max_ctx = max_ctx or c.sequence_len
    P0 = max(len(p) for p in prompts)
    if P0 + max_new > max_ctx:
        raise ValueError(f"longest prompt {P0} + max_new {max_new} > {max_ctx}")
    head_dim = c.n_embd // c.n_head
    B = len(prompts) * n_per_prompt
    big = RowCache(B, P0 + max_new, c.n_kv_head, head_dim, c.n_layer, dev, COMPUTE_DTYPE, rot_pos=P0)
    logits = torch.empty(B, c.vocab_size, device=dev, dtype=torch.float32)
    prev = None
    for i, p in enumerate(prompts):            # prefill one prompt at a time, shifted to end at P0
        L = len(p)
        small = RowCache(1, L, c.n_kv_head, head_dim, c.n_layer, dev, COMPUTE_DTYPE, rot_pos=P0 - L)
        lg = m.forward(torch.tensor([p], dtype=torch.long, device=dev), kv_cache=small)[:, -1, :]
        rows = slice(i * n_per_prompt, (i + 1) * n_per_prompt)
        big.k_cache[:, rows, :L] = small.k_cache[:, 0:1, :L]
        big.v_cache[:, rows, :L] = small.v_cache[:, 0:1, :L]
        big.cache_seqlens[rows] = L
        logits[rows] = lg.float()
        if small.prev_embedding is not None:   # smear state (Alder has smear off; kept for other shapes)
            if prev is None:
                prev = torch.zeros(B, 1, small.prev_embedding.size(-1), device=dev, dtype=small.prev_embedding.dtype)
            prev[rows] = small.prev_embedding
        del small
    big.prev_embedding = prev
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed) & 0x7FFFFFFFFFFF)
    toks = torch.zeros(B, max_new, dtype=torch.long, device=dev)
    lps = torch.zeros(B, max_new, dtype=torch.float32, device=dev)
    length = torch.zeros(B, dtype=torch.long, device=dev)
    stopped = torch.zeros(B, dtype=torch.bool, device=dev)
    stop = torch.tensor(list(stop_ids), device=dev)
    alive = torch.arange(B, device=dev)        # output row of each batch row
    active = torch.ones(B, dtype=torch.bool, device=dev)
    for t in range(max_new):
        tok, lp = _sample(logits, gen, temperature, top_k, top_p)
        rows = alive[active]
        toks[rows, t] = tok[active]
        lps[rows, t] = lp[active]
        length[rows] = t + 1
        hit = active & torch.isin(tok, stop)
        stopped[alive[hit]] = True
        active = active & ~hit
        n_active = int(active.sum())
        if n_active == 0 or t == max_new - 1:
            break
        if n_active <= compact_at * active.numel():   # drop finished rows from the batch
            keep = torch.nonzero(active)[:, 0]
            big.keep(keep)
            alive, tok, active = alive[keep], tok[keep], active[keep]
        tok = torch.where(active, tok, torch.full_like(tok, IM_END))   # finished rows idle on a harmless token
        logits = m.forward(tok[:, None], kv_cache=big)[:, -1, :].float()
    L, T, S, LP = length.tolist(), toks.tolist(), stopped.tolist(), lps.tolist()
    return [{"prompt": r // n_per_prompt, "tokens": T[r][:L[r]], "logprobs": LP[r][:L[r]],
             "ended": "stop" if S[r] else "length"} for r in range(B)]
