"""Generate tape outputs from a finished checkpoint (or a random model of the same shape) for `tapes.cli score`.

    python gen_tapes.py --items ITEMS_DIR --tokenizer TOK_DIR --checkpoint CKPT_DIR --out outputs.jsonl
    python gen_tapes.py --items ITEMS_DIR --tokenizer TOK_DIR --random-like CKPT_DIR --seed 424242 --limit-per-probe 100 --out r.jsonl
    python gen_tapes.py --selfcheck --tokenizer TOK_DIR [--tokenizer TOK_DIR2 ...]     # tiny CPU check, no scoring

ITEMS_DIR is what `python3 -m tapes.cli make` writes (one JSONL per probe). Output: one line per item,
{"id", "output", "n_tokens", "stop"}; `tapes.cli score` reads id and output and ignores the rest.

Decoding: greedy, no sampling. Each prompt is FORMAT v0 text that starts with "<|bos|>" and ends with "<|assistant|>":
the literal "<|bos|>" is dropped and the tokenizer's bos id is prepended instead, exactly as the trainer's loader
does for every training document (diet rows never hold a literal "<|bos|>"). The rest is encoded as the trainer
encodes data: tokenizer.encode(text) with add_special_tokens=False, so in T1/T2 the reserved pieces become their
single ids and in T0 (no reserved pieces) they stay spelled-out text.

Stopping (identical rule for every arm, read on the decoded text with the scorers' own parser `tapes.fmt.parse`):
  - "end":   the assistant turn is closed: the first <|end|> that does not close an inner piece (call, quote, cannot,
             ask), or any role piece. Calls end with <|end|> too, so a call does not stop the turn. Works the same for
             one-id pieces (T1/T2) and spelled-out pieces (T0) because it is read on text, not on ids.
  - "bos":   the model emits the bos id (it thinks the document is over); the bos is not part of the output.
  - "bytes": the output reached --max-bytes UTF-8 bytes (a tokenizer-neutral cap; counted with token_bytes).
  - "tokens": --max-new-tokens reached (a safety ceiling; the byte cap normally binds first).
  - "context": prompt + output reached the rotary table (4 x the training context; never hit by the v0 tapes).
Two decoding paths, same greedy rule and the same stop rule:
  - "cached" (default, 14 Nov 2026): the prompt goes through the model once and every layer's keys and values are
    kept; each later step runs only the new token against them. The vendored Gemma4LM has no KV cache of its own (its
    forward asserts kv_cache is None), so the cached step is written here from the model's own modules (the model code
    is unchanged). Used when the model has no per-layer embeddings, loops or abacus (the rung 1 shape); otherwise
    the full path runs.
  - "full": every step recomputes the whole prefix (the path before 14 Nov; kept as the reference).
`--compare N` runs both on the first N items of each probe and reports how many outputs are identical.
Prompts are sorted by length and batched (right padding: with causal attention the padding after a row's last real
token never influences that row); only the last real position of each row goes through the output head.
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)                       # the vendored nanochat package next to this file


def _add_tapes_path():
    """Find the tapes package: $TAPES_PARENT, the job folder (tapes/ staged beside trainer/), or reasoning-core/."""
    for parent in (os.environ.get("TAPES_PARENT"), os.path.dirname(HERE), os.path.normpath(os.path.join(HERE, ".."))):
        if parent and os.path.exists(os.path.join(parent, "tapes", "fmt.py")):
            if parent not in sys.path:
                sys.path.insert(0, parent)
            return parent
    raise SystemExit("gen_tapes: cannot find the tapes package (set TAPES_PARENT to the folder that holds tapes/)")


BOS_TEXT = "<|bos|>"
_PIECE_AT = re.compile(r"<\|[a-z]+\|>")
RANDOM_SEED = 424242


# --------------------------------------------------------------------------------------------- loading
def load_tokenizer(tok_dir):
    from nanochat.udgam_tokenizer import UdgamTokenizer
    return UdgamTokenizer.from_directory(tok_dir)


def find_checkpoint(ckpt_dir, step=None):
    """(model_path, meta_path, step) of model_NNNNNN.pt in a base_train checkpoint folder (latest step by default)."""
    if step is None:
        steps = sorted(int(os.path.basename(p)[6:12]) for p in glob.glob(os.path.join(ckpt_dir, "model_[0-9]*.pt"))
                       if os.path.basename(p)[6:12].isdigit())
        if not steps:
            raise SystemExit(f"no model_NNNNNN.pt in {ckpt_dir}")
        step = steps[-1]
    return (os.path.join(ckpt_dir, f"model_{step:06d}.pt"), os.path.join(ckpt_dir, f"meta_{step:06d}.json"), step)


def build_model(model_config, device, seed=None, nonzero_outputs=False):
    """A Gemma4LM exactly as base_train builds it: meta -> to_empty -> init_weights (re-ties the table, makes rope)."""
    import torch
    from nanochat.gemma4 import Gemma4Config, Gemma4LM
    cfg = Gemma4Config(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in model_config.items()})
    with torch.device("meta"):
        model = Gemma4LM(cfg)
    if seed is not None:
        torch.manual_seed(seed)
    model.to_empty(device=device)
    model.init_weights()
    if nonzero_outputs:
        model.init_nonzero_outputs()
    return model


def load_model(ckpt_dir=None, random_like=None, step=None, device="cuda", seed=RANDOM_SEED):
    """Trained model from a checkpoint folder, or (random_like) a freshly initialised model of the same shape.
    Returns (model, info)."""
    import torch
    src = ckpt_dir or random_like
    mpath, meta_path, step = find_checkpoint(src, step)
    meta = json.load(open(meta_path))
    if random_like:
        model = build_model(meta["model_config"], device, seed=seed)
        info = {"kind": "random", "seed": seed, "shape_from": mpath}
    else:
        model = build_model(meta["model_config"], device, seed=0)
        sd = torch.load(mpath, map_location=device)
        sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=True)
        if model.config.tie_embeddings:                 # same Parameter for input table and head
            assert model.lm_head.weight is model.model.embed_tokens.weight
        info = {"kind": "trained", "checkpoint": mpath, "step": step}
    model.eval()
    info["params"] = sum(p.numel() for p in model.parameters())
    info["vocab_size"] = model.config.vocab_size
    return model, info


# --------------------------------------------------------------------------------------------- stopping
class StopRule:
    """The end-of-turn test of the module docstring, shared by every arm. `check(ids)` -> None or a stop reason."""

    def __init__(self, tok, max_bytes, max_new_tokens):
        _add_tapes_path()
        from tapes.fmt import parse
        self.parse = parse
        self.tok = tok
        self.bos = tok.get_bos_token_id()
        tb = tok.token_bytes()
        self.tb = tb
        self.max_bytes = max_bytes
        self.max_new = max_new_tokens
        self._has_gt = {}

    def _gt(self, i):
        v = self._has_gt.get(i)
        if v is None:
            v = ">" in self.tok.decode([i])
            self._has_gt[i] = v
        return v

    def check(self, ids, nbytes):
        """ids: the generated ids so far (bos excluded); nbytes: their UTF-8 byte count."""
        if ids and ids[-1] == self.bos:
            return "bos"
        if ids and self._gt(ids[-1]):                   # every piece ends with '>': only then can the turn close
            text = self.tok.decode(ids)
            if len(self.parse(text).region) < len(text):
                return "end"
        if nbytes >= self.max_bytes:
            return "bytes"
        if len(ids) >= self.max_new:
            return "tokens"
        return None

    def text(self, ids, reason):
        """The output text; after an "end" stop it is cut right after the closing piece (a spelled-out T0 token can
        carry the start of the next piece, e.g. "|><|"; the scorers ignore it either way)."""
        text = self.tok.decode(ids[:-1] if reason == "bos" else ids)
        if reason == "end":
            cut = len(self.parse(text).region)
            m = _PIECE_AT.match(text, cut)
            if m:
                text = text[:m.end()]
        return text


# --------------------------------------------------------------------------------------------- generation
def encode_prompts(tok, prompts):
    bos = tok.get_bos_token_id()
    bodies = [p[len(BOS_TEXT):] if p.startswith(BOS_TEXT) else p for p in prompts]
    return [[bos] + ids for ids in tok.encode(bodies)]


def _last_logits(model, x, last_idx):
    """Logits (n, V) at each row's last real position, without the (B, T, V) head over every position."""
    import torch
    from nanochat.gemma4 import Gemma4LM
    if isinstance(model, Gemma4LM):
        ar = torch.arange(x.size(0), device=x.device)

        def head_at_last(h):
            return Gemma4LM._logits(model, h[ar, last_idx].unsqueeze(1))
        model._logits = head_at_last                    # instance attribute shadows the method for this call only
        try:
            out = model(x)
        finally:
            del model._logits
        return out[:, 0, :]
    out = model(x)
    return out[torch.arange(x.size(0), device=x.device), last_idx]


def generate_full(model, tok, prompts, device, max_new_tokens=384, max_bytes=768, batch_tokens=65536, max_batch=128,
                  log_every=0):
    """Greedy outputs for a list of prompts, recomputing the whole prefix at every step (the reference path).
    Returns a list of dicts {output, n_tokens, stop}, in prompt order."""
    import torch
    rule = StopRule(tok, max_bytes, max_new_tokens)
    enc = encode_prompts(tok, prompts)
    limit = getattr(getattr(model, "config", None), "sequence_len", 2048) * 4    # rotary table length
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    res = [None] * len(enc)
    pad = tok.get_bos_token_id()
    t0, done = time.time(), 0
    pos = 0
    while pos < len(order):
        group = []
        while pos < len(order):
            L = len(enc[order[pos]]) + max_new_tokens
            if group and (len(group) + 1 > max_batch or (len(group) + 1) * L > batch_tokens):
                break
            group.append(order[pos])
            pos += 1
        seqs = {i: list(enc[i]) for i in group}
        gen = {i: [] for i in group}
        nb = {i: 0 for i in group}
        active = list(group)
        with torch.inference_mode():
            while active:
                L = max(len(seqs[i]) for i in active)
                x = torch.full((len(active), L), pad, dtype=torch.long)
                last = torch.empty(len(active), dtype=torch.long)
                for r, i in enumerate(active):
                    s = seqs[i]
                    x[r, :len(s)] = torch.tensor(s, dtype=torch.long)
                    last[r] = len(s) - 1
                x, last = x.to(device), last.to(device)
                nxt = _last_logits(model, x, last).argmax(dim=-1).tolist()
                still = []
                for i, t in zip(active, nxt):
                    seqs[i].append(t)
                    gen[i].append(t)
                    nb[i] += rule.tb[t]
                    reason = rule.check(gen[i], nb[i])
                    if reason is None and len(seqs[i]) >= limit:
                        reason = "context"
                    if reason is None:
                        still.append(i)
                    else:
                        res[i] = {"output": rule.text(gen[i], reason), "n_tokens": len(gen[i]), "stop": reason, "_ids": list(gen[i])}
                active = still
        done += len(group)
        if log_every and (done // log_every) != ((done - len(group)) // log_every):
            print(json.dumps({"gen_done": done, "of": len(enc), "s": round(time.time() - t0, 1)}), flush=True)
    return res


def cache_supported(model):
    """The cached step covers the plain Gemma-4 path: no per-layer embeddings, no loops, no abacus."""
    try:
        from nanochat.gemma4 import Gemma4LM
    except Exception:
        return False
    if not isinstance(model, Gemma4LM):
        return False
    c = model.config
    return c.ple_dim == 0 and not (c.n_loops > 1 and c.loop_start >= 0) and model.abacus is None


def _prefill(model, idx, ck, cv):
    """The model's own forward over the (right-padded) prompts, layer by layer with the same calls as
    Gemma4LM.forward / DecoderLayer.forward / Attention.forward, keeping every layer's keys and values in ck / cv
    ((B, n_kv_head, T, head_dim) per layer). Returns the hidden states before the final norm, (B, L, d)."""
    import torch
    from nanochat.common import COMPUTE_DTYPE as dt
    from nanochat.flash_attention import flash_attn
    from nanochat.gemma4 import rotate_half
    cfg, m = model.config, model.model
    B, L = idx.shape
    x = m.embed_tokens(idx).to(dt) * torch.tensor(cfg.n_embd ** 0.5, dtype=dt)
    for li, layer in enumerate(m.layers):
        a = layer.self_attn
        cos, sin = (model.cos_s, model.sin_s) if a.is_sliding else (model.cos_f, model.sin_f)
        cos, sin = cos[:, :L].to(dt), sin[:, :L].to(dt)
        h = layer.input_layernorm(x)
        q = a.q_norm(a.q_proj(h).view(B, L, a.n_head, a.head_dim))
        k = a.k_norm(a.k_proj(h).view(B, L, a.n_kv_head, a.head_dim))
        v = a.v_norm(a.v_proj(h).view(B, L, a.n_kv_head, a.head_dim))
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        ck[li][:, :, :L] = k.transpose(1, 2)
        cv[li][:, :, :L] = v.transpose(1, 2)
        q = q * math.sqrt(a.head_dim)
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=a.window)
        x = x + layer.post_attention_layernorm(a.o_proj(y.contiguous().view(B, L, -1)))
        x = x + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(x)))
        x = x * layer.layer_scalar.to(x.dtype)
    return x


def _step(model, tok_ids, pos, ck, cv):
    """One new token per row. tok_ids, pos: (B,) long; row r's token sits at position pos[r] and sees the cached
    positions j <= pos[r] (and, in sliding layers, pos[r] - j <= window). Writes the new keys and values at pos and
    returns the hidden state before the final norm, (B, 1, d). Attention scale 1.0, as in the model (there q is
    multiplied by sqrt(head_dim) only to cancel the kernel's own 1/sqrt(head_dim))."""
    import torch
    from nanochat.common import COMPUTE_DTYPE as dt
    from nanochat.gemma4 import rotate_half
    cfg, m = model.config, model.model
    B = tok_ids.size(0)
    ar = torch.arange(B, device=tok_ids.device)
    Tk = int(pos.max().item()) + 1
    j = torch.arange(Tk, device=tok_ids.device)[None, :]
    p = pos[:, None]
    x = m.embed_tokens(tok_ids[:, None]).to(dt) * torch.tensor(cfg.n_embd ** 0.5, dtype=dt)
    for li, layer in enumerate(m.layers):
        a = layer.self_attn
        cos, sin = (model.cos_s, model.sin_s) if a.is_sliding else (model.cos_f, model.sin_f)
        cos, sin = cos[0, pos].unsqueeze(1).to(dt), sin[0, pos].unsqueeze(1).to(dt)       # (B, 1, 1, D)
        h = layer.input_layernorm(x)
        q = a.q_norm(a.q_proj(h).view(B, 1, a.n_head, a.head_dim))
        k = a.k_norm(a.k_proj(h).view(B, 1, a.n_kv_head, a.head_dim))
        v = a.v_norm(a.v_proj(h).view(B, 1, a.n_kv_head, a.head_dim))
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        ck[li][ar, :, pos] = k[:, 0].to(ck[li].dtype)
        cv[li][ar, :, pos] = v[:, 0].to(cv[li].dtype)
        K, V = ck[li][:, :, :Tk], cv[li][:, :, :Tk]                                         # (B, n_kv, Tk, D)
        rep = a.n_head // a.n_kv_head                      # head h uses kv head h // rep (as repeat_interleave does)
        qg = q[:, 0].reshape(B, a.n_kv_head, rep, a.head_dim)
        scores = torch.matmul(qg, K.transpose(-1, -2)).float()                              # (B, n_kv, rep, Tk)
        mask = j <= p
        if a.window[0] >= 0:
            mask = mask & ((p - j) <= a.window[0])
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        y = torch.matmul(torch.softmax(scores, dim=-1).to(V.dtype), V)                      # (B, n_kv, rep, D)
        x = x + layer.post_attention_layernorm(a.o_proj(y.reshape(B, 1, a.n_head * a.head_dim).to(x.dtype)))
        x = x + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(x)))
        x = x * layer.layer_scalar.to(x.dtype)
    return x


def generate_cached(model, tok, prompts, device, max_new_tokens=384, max_bytes=768, batch_tokens=65536, max_batch=128,
                    log_every=0):
    """Greedy outputs with a key/value cache: same batches, same greedy rule, same stop rule as generate_full; each
    step after the first runs one token per row instead of the whole prefix."""
    import torch
    from nanochat.common import COMPUTE_DTYPE as dt
    from nanochat.gemma4 import Gemma4LM
    rule = StopRule(tok, max_bytes, max_new_tokens)
    enc = encode_prompts(tok, prompts)
    limit = model.config.sequence_len * 4                                                   # rotary table length
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    res = [None] * len(enc)
    pad = tok.get_bos_token_id()
    layers = model.model.layers
    t0, done = time.time(), 0
    at = 0
    while at < len(order):
        group = []
        while at < len(order):
            L = len(enc[order[at]]) + max_new_tokens
            if group and (len(group) + 1 > max_batch or (len(group) + 1) * L > batch_tokens):
                break
            group.append(order[at])
            at += 1
        B = len(group)
        lens = [len(enc[i]) for i in group]
        L = max(lens)
        T = min(L + max_new_tokens, limit)
        gen = {i: [] for i in group}
        nb = {i: 0 for i in group}
        with torch.inference_mode():
            x = torch.full((B, L), pad, dtype=torch.long)
            for r, i in enumerate(group):
                x[r, :lens[r]] = torch.tensor(enc[i], dtype=torch.long)
            x = x.to(device)
            ck = [torch.zeros((B, a.self_attn.n_kv_head, T, a.self_attn.head_dim), dtype=dt, device=device) for a in layers]
            cv = [torch.zeros_like(c) for c in ck]
            h = _prefill(model, x, ck, cv)
            last = torch.tensor([n - 1 for n in lens], device=device)
            hl = h[torch.arange(B, device=device), last].unsqueeze(1)
            del h
            rows = list(group)                                  # ids of the rows still held in the tensors
            pos = torch.tensor(lens, device=device)             # position of each row's next token
            while True:
                nxt = Gemma4LM._logits(model, model.model.norm(hl))[:, 0, :].argmax(dim=-1)
                keep = []
                for r, (i, t) in enumerate(zip(rows, nxt.tolist())):
                    gen[i].append(t)
                    nb[i] += rule.tb[t]
                    reason = rule.check(gen[i], nb[i])
                    if reason is None and len(enc[i]) + len(gen[i]) >= limit:
                        reason = "context"
                    if reason is None:
                        keep.append(r)
                    else:
                        res[i] = {"output": rule.text(gen[i], reason), "n_tokens": len(gen[i]), "stop": reason, "_ids": list(gen[i])}
                if not keep:
                    break
                if len(keep) < len(rows):                       # drop finished rows from the tensors
                    sel = torch.tensor(keep, device=device)
                    ck = [c.index_select(0, sel) for c in ck]
                    cv = [c.index_select(0, sel) for c in cv]
                    nxt, pos = nxt.index_select(0, sel), pos.index_select(0, sel)
                    rows = [rows[r] for r in keep]
                hl = _step(model, nxt, pos, ck, cv)
                pos = pos + 1
        done += B
        if log_every and (done // log_every) != ((done - B) // log_every):
            print(json.dumps({"gen_done": done, "of": len(enc), "s": round(time.time() - t0, 1)}), flush=True)
    return res


def generate(model, tok, prompts, device, max_new_tokens=384, max_bytes=768, batch_tokens=65536, max_batch=128,
             log_every=0, decode="cached", keep_ids=False):
    """Greedy outputs for a list of prompts. Returns a list of dicts {output, n_tokens, stop}, in prompt order.
    decode: "cached" (falls back to "full" when the model shape is not covered) or "full"."""
    fn = generate_cached if decode == "cached" and cache_supported(model) else generate_full
    res = fn(model, tok, prompts, device, max_new_tokens, max_bytes, batch_tokens, max_batch, log_every)
    if not keep_ids:
        for o in res:
            o.pop("_ids", None)
    return res


def compare_paths(model, tok, prompts, device, max_new_tokens=384, max_bytes=768, batch_tokens=65536):
    """Both paths on the same prompts: seconds each, identical outputs, and for every differing item the first
    differing piece with the FULL path's top-2 logit gap there (a near-tie if small). Returns (summary, cached, full)."""
    import torch
    t0 = time.time()
    c = generate(model, tok, prompts, device, max_new_tokens, max_bytes, batch_tokens, decode="cached", keep_ids=True)
    t1 = time.time()
    f = generate(model, tok, prompts, device, max_new_tokens, max_bytes, batch_tokens, decode="full", keep_ids=True)
    t2 = time.time()
    same = sum(1 for a, b in zip(c, f) if a["output"] == b["output"] and a["stop"] == b["stop"])
    enc = encode_prompts(tok, prompts)
    diffs = []
    for n, (a, b) in enumerate(zip(c, f)):
        if a["_ids"] == b["_ids"]:
            continue
        k = next((q for q, (u, w) in enumerate(zip(a["_ids"], b["_ids"])) if u != w), min(len(a["_ids"]), len(b["_ids"])))
        d = {"item": n, "first_diff_piece": k, "text_identical": a["output"] == b["output"]}
        if k < len(a["_ids"]) and k < len(b["_ids"]):
            with torch.inference_mode():
                x = torch.tensor([enc[n] + b["_ids"][:k]], dtype=torch.long, device=device)
                lg = _last_logits(model, x, torch.tensor([x.size(1) - 1], device=device))[0].float()
            top = lg.topk(2)
            d.update(full_top2_gap=round(float(top.values[0] - top.values[1]), 5),
                     gap_between_the_two_choices=round(abs(float(lg[b["_ids"][k]] - lg[a["_ids"][k]])), 5),
                     both_in_full_top2=bool({a["_ids"][k], b["_ids"][k]} <= set(top.indices.tolist())))
        diffs.append(d)
    gaps = [d["gap_between_the_two_choices"] for d in diffs if "gap_between_the_two_choices" in d]
    summ = {"items": len(prompts), "identical": same, "cached_supported": cache_supported(model),
            "cached_seconds": round(t1 - t0, 1), "full_seconds": round(t2 - t1, 1),
            "speedup": round((t2 - t1) / max(t1 - t0, 1e-9), 1),
            "differing_items": len(diffs), "largest_gap_at_first_difference": max(gaps) if gaps else None,
            "differences": diffs[:60],
            "mean_new_tokens_cached": round(sum(o["n_tokens"] for o in c) / max(1, len(c)), 1),
            "mean_new_tokens_full": round(sum(o["n_tokens"] for o in f) / max(1, len(f)), 1)}
    for o in c + f:
        o.pop("_ids", None)
    return summ, c, f


# --------------------------------------------------------------------------------------------- items
def load_items(items_dir, limit_per_probe=None):
    _add_tapes_path()
    from tapes.runner import load_items as _load
    probes = _load(items_dir)
    if limit_per_probe:
        probes = {k: v[:limit_per_probe] for k, v in probes.items()}
    return probes


def write_items_subset(items_dir, out_dir, n):
    """The first n items of every probe file (items are a pure function of (probe, seed, index), so this is the
    same set as `tapes.cli make --n n` with the same seed)."""
    os.makedirs(out_dir, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(items_dir, "*.jsonl"))):
        with open(f, encoding="utf-8") as src, open(os.path.join(out_dir, os.path.basename(f)), "w", encoding="utf-8") as dst:
            for k, line in enumerate(src):
                if k >= n:
                    break
                dst.write(line)
    return out_dir


def run(args):
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(args.tokenizer[0])
    model, info = load_model(args.checkpoint, args.random_like, args.step, device, args.seed)
    if model.config.vocab_size != tok.get_vocab_size():
        raise SystemExit(f"vocab mismatch: model {model.config.vocab_size} vs tokenizer {tok.get_vocab_size()}")
    probes = load_items(args.items, args.limit_per_probe)
    items = [it for v in probes.values() for it in v]
    if args.compare:
        sub = [it for v in probes.values() for it in v[:args.compare]]
        summ_, oc, of = compare_paths(model, tok, [it["prompt"] for it in sub], device, args.max_new_tokens,
                                      args.max_bytes, args.batch_tokens)
        cmp_ = dict(info, **summ_)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        for tag, outs_ in (("cached", oc), ("full", of)):
            with open(f"{args.out}.{tag}.jsonl", "w", encoding="utf-8") as fo:
                for it, o in zip(sub, outs_):
                    fo.write(json.dumps({"id": it["id"], **o}, ensure_ascii=False) + "\n")
        json.dump(cmp_, open(args.out, "w"), indent=1)
        print(json.dumps(cmp_), flush=True)
        return
    t0 = time.time()
    outs = generate(model, tok, [it["prompt"] for it in items], device, args.max_new_tokens, args.max_bytes,
                    args.batch_tokens, log_every=500, decode=args.decode)
    secs = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for it, o in zip(items, outs):
            f.write(json.dumps({"id": it["id"], **o}, ensure_ascii=False) + "\n")
    stops = {}
    for o in outs:
        stops[o["stop"]] = stops.get(o["stop"], 0) + 1
    summ = dict(info, items=len(items), seconds=round(secs, 1), stops=stops,
                mean_new_tokens=round(sum(o["n_tokens"] for o in outs) / max(1, len(outs)), 1),
                max_new_tokens=args.max_new_tokens, max_bytes=args.max_bytes, out=args.out,
                decode="cached" if args.decode == "cached" and cache_supported(model) else "full")
    json.dump(summ, open(args.out + ".summary.json", "w"), indent=1)
    print(json.dumps(summ), flush=True)


# --------------------------------------------------------------------------------------------- self-check
TINY = dict(sequence_len=512, n_layer=2, n_head=2, n_kv_head=1, n_embd=64, head_dim=16, global_head_dim=32,
            intermediate_size=128, ple_dim=0, window_pattern="SL", sliding_window=16, tie_embeddings=True)


def selfcheck(tok_dirs):
    """CPU only, seconds: (1) the stop rule on scripted id sequences, for spelled-out (T0) and one-id (T1/T2) pieces;
    (2) the whole path (load tokenizer, tiny random Gemma4LM, two items per probe, greedy batched generation, the
    output file shape). Nothing is scored here: scoring executes model-written code (rented machine only)."""
    import torch
    _add_tapes_path()
    from tapes.probes import make_suite
    problems = []
    script = ('Working: 3*12+2*45.<|call|>{"tool": "run", "args": {"code": "print(3*12+2*45)"}}<|end|>'
              'The total is 126.<|quote|>126<|end|><|end|>AFTER THE TURN')
    expect = script[:script.index("AFTER")]
    for td in tok_dirs:
        tok = load_tokenizer(td)
        name = os.path.basename(os.path.dirname(td.rstrip("/"))) or td
        one_id = tok.tok.token_to_id("<|end|>") is not None
        rule = StopRule(tok, max_bytes=10_000, max_new_tokens=10_000)
        ids = tok.encode(script)
        got = None
        nb = 0
        for k in range(1, len(ids) + 1):
            nb += rule.tb[ids[k - 1]]
            r = rule.check(ids[:k], nb)
            if r:
                got = (k, r)
                break
        if not got or got[1] != "end" or rule.text(ids[:got[0]], "end") != expect:
            problems.append(f"{name}: scripted stop wrong: {got} -> {rule.text(ids[:got[0]], 'end') if got else None!r}")
        # bos stops and is dropped
        r = rule.check([ids[0], tok.get_bos_token_id()], 3)
        if r != "bos" or rule.text([ids[0], tok.get_bos_token_id()], "bos") != tok.decode([ids[0]]):
            problems.append(f"{name}: bos stop wrong ({r})")
        # byte cap
        if rule.check(ids[:3], 10_000) != "bytes" and not (got and got[0] <= 3):
            problems.append(f"{name}: byte cap not applied")
        # whole path on a tiny random model
        cfg = dict(TINY, vocab_size=tok.get_vocab_size())
        model = build_model(cfg, "cpu", seed=1, nonzero_outputs=True).eval()
        suite = make_suite(1, 2)
        items = [it for v in suite.values() for it in v]
        enc = encode_prompts(tok, [it["prompt"] for it in items])
        if any(e[0] != tok.get_bos_token_id() for e in enc) or any(BOS_TEXT in tok.decode(e[1:]) for e in enc):
            problems.append(f"{name}: prompt encoding: bos not prepended once")
        if one_id and not all(tok.tok.token_to_id("<|assistant|>") == e[-1] for e in enc):
            problems.append(f"{name}: one-id tokenizer but prompts do not end with the <|assistant|> id")
        t0 = time.time()
        outs = generate(model, tok, [it["prompt"] for it in items], "cpu", max_new_tokens=12, max_bytes=200,
                        batch_tokens=4096)
        dt = time.time() - t0
        if len(outs) != len(items) or any(o is None or not isinstance(o["output"], str) for o in outs):
            problems.append(f"{name}: generation returned {len(outs)} outputs for {len(items)} items")
        # batched == one at a time (right padding must not change any row)
        one = [generate(model, tok, [it["prompt"]], "cpu", max_new_tokens=12, max_bytes=200)[0] for it in items[:4]]
        if [o["output"] for o in one] != [o["output"] for o in outs[:4]]:
            problems.append(f"{name}: batched outputs differ from single-prompt outputs")
        # cached decoding == full decoding (tiny model, fp32 on CPU: every output identical)
        if not cache_supported(model):
            problems.append(f"{name}: the cached path does not cover the tiny model")
        full = generate_full(model, tok, [it["prompt"] for it in items], "cpu", max_new_tokens=40, max_bytes=400,
                             batch_tokens=4096)
        cach = generate_cached(model, tok, [it["prompt"] for it in items], "cpu", max_new_tokens=40, max_bytes=400,
                               batch_tokens=4096)
        ndiff = sum(1 for u, w in zip(full, cach) if u != w)
        if ndiff:
            problems.append(f"{name}: cached decoding differs from full decoding on {ndiff} of {len(items)} items")
        # last-position head equals the full forward's last position
        with torch.inference_mode():
            x = torch.tensor([enc[0]])
            full = model(x)[0, -1]
            last = _last_logits(model, x, torch.tensor([len(enc[0]) - 1]))[0]
        if not torch.allclose(full, last, atol=1e-4):
            problems.append(f"{name}: last-position logits differ from the full forward")
        print(json.dumps({"tokenizer": name, "one_id_pieces": one_id, "scripted_stop": got, "items": len(items),
                          "gen_seconds": round(dt, 2), "stops": sorted({o['stop'] for o in outs}),
                          "example_output": outs[0]["output"][:60]}), flush=True)
    print("SELFCHECK " + ("PASS" if not problems else "FAIL: " + "; ".join(problems)), flush=True)
    return 0 if not problems else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items")
    ap.add_argument("--tokenizer", action="append", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--random-like", help="checkpoint folder whose shape a random model copies")
    ap.add_argument("--step", type=int)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED, help="init seed of the random model")
    ap.add_argument("--out")
    ap.add_argument("--limit-per-probe", type=int)
    ap.add_argument("--device")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--max-bytes", type=int, default=768)
    ap.add_argument("--batch-tokens", type=int, default=65536)
    ap.add_argument("--decode", choices=["cached", "full"], default="cached")
    ap.add_argument("--compare", type=int, default=0,
                    help="run both decoding paths on the first N items of each probe; --out gets the comparison JSON")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        sys.exit(selfcheck(a.tokenizer))
    if not (a.items and a.out and (bool(a.checkpoint) != bool(a.random_like))):
        ap.error("need --items, --out and exactly one of --checkpoint / --random-like")
    run(a)


if __name__ == "__main__":
    main()
