"""Fused linear + softcapped cross-entropy for GPT training (reasoning-core addition, 18 Nov 2026).

Two implementations behind one call `fn(h2d, w, t1d) -> mean loss over targets != -1`:
  liger    Liger-Kernel's LigerFusedLinearCrossEntropyLoss(softcap=15) (BSD-2), what little-lm uses
  chunked  written here (copied from jobs/match0/speed.py, parity-checked there: fp32 loss 1.9e-6, grads <= 4.5e-6
           relative against the plain path; RESULT.md section 3): the (rows x vocab) logits exist one chunk at a time

Both apply the trainer's softcap (15 * tanh(z / 15)) and ignore_index -1. The weight passed in is the head's true
vocabulary rows (GPT._fused_loss cuts the padding), so the result equals GPT.forward's unfused mean loss.
"""
import torch

SOFTCAP = 15.0


def _chunk_core(xs, wc, ts, softcap, inv_n, zbias):
    """One chunk: logits, softcap, log-sum-exp, loss sum and d(loss)/d(logits) (already divided by the row count).
    zbias (V,): 0 for real columns, -inf for the vocabulary padding (added after the softcap: exact exclusion)."""
    logits = (xs @ wc.t()).float()
    zc = softcap * torch.tanh(logits / softcap) if softcap > 0 else logits
    z = zc + zbias
    lse = torch.logsumexp(z, dim=-1)
    valid = ts != -1
    tsafe = ts.clamp_min(0)
    zt = z.gather(1, tsafe.unsqueeze(1)).squeeze(1)
    loss_sum = ((lse - zt) * valid).sum()
    p = torch.softmax(z, dim=-1)
    p.scatter_add_(1, tsafe.unsqueeze(1), -torch.ones_like(zt).unsqueeze(1))
    dcap = (1 - (zc / softcap) ** 2) if softcap > 0 else 1.0
    g = p * dcap * (valid.float() * inv_n).unsqueeze(1)
    return loss_sum, g.to(xs.dtype)


_CHUNK_FN = {}


def _chunk_fn(compiled):
    if compiled not in _CHUNK_FN:
        _CHUNK_FN[compiled] = torch.compile(_chunk_core, dynamic=False, fullgraph=True) if compiled else _chunk_core
    return _CHUNK_FN[compiled]


def make_chunked_ce(chunk_rows=2048, compiled=True, softcap=SOFTCAP):
    class ChunkedSoftcapCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, targets, n_valid):
            fn = _chunk_fn(compiled)
            wc = w.to(x.dtype)
            zbias = torch.zeros(w.shape[0], dtype=torch.float32, device=w.device)
            zbias[n_valid:] = float("-inf")
            n = x.shape[0]
            inv_n = 1.0 / max(1, int((targets != -1).sum().item()))
            gx = torch.empty_like(x)
            gw = torch.zeros(w.shape, dtype=torch.float32, device=w.device)
            loss = torch.zeros((), dtype=torch.float32, device=x.device)
            for s in range(0, n, chunk_rows):
                xs, ts = x[s:s + chunk_rows], targets[s:s + chunk_rows]
                ls, g = fn(xs, wc, ts, softcap, inv_n, zbias)
                loss += ls
                gx[s:s + chunk_rows] = g @ wc
                gw += (g.t() @ xs).float()
            ctx.save_for_backward(gx, gw)
            ctx.w_dtype = w.dtype
            return loss * inv_n

        @staticmethod
        def backward(ctx, go):
            gx, gw = ctx.saved_tensors
            return gx * go.to(gx.dtype), (gw * go).to(ctx.w_dtype), None, None

    def ce(h2d, w, t1d, n_valid=None):
        return ChunkedSoftcapCE.apply(h2d, w, t1d, w.shape[0] if n_valid is None else n_valid)
    return ce


def make_liger_ce(softcap=SOFTCAP):
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    # reasoning-core change (p): reduction "sum", divided by max(1, valid targets) below, so a micro-batch whose targets
    # are all ignored (a long masked tool reply) gives 0 with a graph instead of 0/0 = NaN; otherwise the same mean
    try:
        lf = LigerFusedLinearCrossEntropyLoss(ignore_index=-1, softcap=softcap or None, reduction="sum", accum_dtype=torch.float32)
    except TypeError:   # older Liger without accum_dtype
        lf = LigerFusedLinearCrossEntropyLoss(ignore_index=-1, softcap=softcap or None, reduction="sum")

    bias_cache = {}

    def ce(h2d, w, t1d, n_valid=None):
        # reasoning-core change (l): the full padded head (a multiple of 64 rows) goes into the matmul; Liger has no
        # column mask, so the padding columns get a -1e4 bias: after the softcap they sit at exactly -15 with zero
        # gradient (tanh saturated). Their only trace: 47 x e^-15 in the softmax sum (<= ~1.4e-5 nats; measured).
        wc = w.to(h2d.dtype) if w.dtype != h2d.dtype else w
        denom = (t1d != -1).sum().clamp_min(1)
        if n_valid is None or n_valid >= w.shape[0]:
            return lf(wc, h2d, t1d) / denom
        key = (w.shape[0], n_valid, h2d.dtype, h2d.device)
        if key not in bias_cache:
            b = torch.zeros(w.shape[0], dtype=h2d.dtype, device=h2d.device)
            b[n_valid:] = -1e4
            bias_cache[key] = b
        return lf(wc, h2d, t1d, bias_cache[key]) / denom
    return ce


def make_fused_ce(kind, compiled=True, softcap=SOFTCAP):
    """softcap 0 = no softcap (reasoning-core change (r)); the pad-column bias/mask still applies."""
    if kind == "liger":
        return make_liger_ce(softcap=softcap)
    if kind == "chunked":
        return make_chunked_ce(compiled=compiled, softcap=softcap)
    raise ValueError(f"unknown fused CE {kind!r}")
