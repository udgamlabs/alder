"""Alder SFT trainer: instruction training of the finished base (update 12,100) in the chat format of CONTRACT.md.

    python sft_train.py --config CONFIG.json          (the job driver writes CONFIG.json; jobs/sft1/run_sft.py)

Runs on one GPU (or the CPU, for the tests) with the frozen main-run trainer on PYTHONPATH (jobs/*/trainer, staged) and
NANOCHAT_TOKENIZER=gpt2-ctl16. Everything is in this one process, in this order (README.md has the reasons):

 1. Build the model from the base's meta_<step>.json (checkpoint_config) and load model_<step>.pt (strict, fp32).
 2. Panel gate: the base's own held-out panel numbers must be reproduced (gate in CONFIG) before anything else counts.
 3. Control-token rows (ids 50,257..50,272, input table and output head) reported against ordinary rows; then given a
    start: input rows drawn from the per-coordinate Gaussian of the ordinary input rows, output rows = the mean of the
    ordinary output rows (so each control token starts at about the average token's probability; Hewitt 2021).
 4. Data: train and validation files rendered with chat_format, packed into seq-token rows (data.py), deterministic.
 5. Fresh optimizer through GPT.setup_optimizer (Muon for matrices, AdamW for tables, head and scalars), at PEAK x
    the trainer's base rates for this batch (sqrt batch rule, as base_train), Muon weight decay 0, warm-up, flat,
    linear decay to 0. Loss = mean over the update's trained tokens (exact token weighting across micro-batches).
 6. Fixed chat samples (greedy, KV cache) and validation loss before training and at every evaluation; panel at the
    milestones and the end (forgetting check).
 7. Step-numbered saves (model_<s>.pt fp32 + meta_<s>.json) at the milestones, at a STOP request and at the end, each
    finished by an atomic saved.json (sizes and SHA-256). A cut run keeps every save that has its saved.json.

Events go to OUT/events.jsonl and stdout; per-update numbers to OUT/loss.jsonl; the summary to OUT/result.json.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))
import chat_format as C  # noqa: E402

BASE_RATES = dict(matrix_lr=0.02, embedding_lr=0.3, unembedding_lr=0.008, scalar_lr=0.5)   # base_train argparse defaults
B_REF = 2 ** 19
ORDINARY = C.BOS                     # ids 0..50,255 are ordinary GPT-2 tokens; 50,256 = BOS
CTL = list(range(C.FIRST_CONTROL, C.VOCAB))

DEFAULTS = dict(seq=2048, device_batch=8, batch_tokens=524288, peak=0.3, warmup_frac=0.05, warmup_min=10,
                warmdown_frac=0.5, momentum_start=0.85, momentum_end=0.95, grad_clip=1.0, epochs=1, max_steps=None, steps=None,
                evals=6, val_rows=256, milestones=[0.5], seed=1, compile=True, device="cuda", require_fa3=False,
                workers=1, panel_dir=None, gate=None, panel_batch=8, samples=str(HERE / "samples.json"), max_new=None,
                max_new_final_think=None, expected_rows=None,
                ctl_init="gauss_mean", stop_file=None, preflight=False, save_final=True, panel_end=True, sample_limit=None,
                max_drop_frac=0.01, deadline=None, save_seconds=150, leak_pairs=48)


# ------------------------------------------------------------------ small helpers
class Log:
    def __init__(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.events = (self.out / "events.jsonl").open("a")
        self.loss = (self.out / "loss.jsonl").open("a")

    def event(self, kind, **kw):
        rec = dict(t=round(time.time(), 3), kind=kind, **kw)
        self.events.write(json.dumps(rec) + "\n")
        self.events.flush()
        short = {k: v for k, v in kw.items() if not isinstance(v, (dict, list))}
        print(f"[sft {time.strftime('%H:%M:%S')}] {kind} " + " ".join(f"{k}={v}" for k, v in short.items()), flush=True)

    def step(self, **kw):
        self.loss.write(json.dumps(kw) + "\n")
        self.loss.flush()

    def close(self):
        self.events.close()
        self.loss.close()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lr_multiplier(it, n, warmup, warmdown):
    """Linear warm-up (it+1)/warmup, flat 1, then linear decay: (n - it)/warmdown over the last `warmdown` updates
    (the frozen trainer's Schedule.get_lr_multiplier with final_lr_frac 0)."""
    if it < warmup:
        return (it + 1) / warmup
    if it <= n - warmdown:
        return 1.0
    return (n - it) / warmdown


def momentum(it, warmup, start, end):
    """Muon momentum: start -> end over the warm-up (a fresh momentum buffer), then end (nanochat chat_sft's 0.85 ->
    0.95 ramp, over our warm-up instead of its 300 updates)."""
    return end if it >= warmup else start + (end - start) * it / max(1, warmup)


def plan(cfg, n_rows):
    """Updates, micro-batches and schedule lengths. Every update has accum x device_batch rows."""
    rows_per_update = cfg["batch_tokens"] // cfg["seq"]
    if rows_per_update * cfg["seq"] != cfg["batch_tokens"] or rows_per_update % cfg["device_batch"]:
        raise ValueError("batch_tokens must be a whole number of device batches of seq tokens")
    n = n_rows // rows_per_update
    if cfg["max_steps"]:
        n = min(n, int(cfg["max_steps"]))
    if cfg["steps"]:
        n = int(cfg["steps"])
        if n * rows_per_update > n_rows:
            raise ValueError(f"{n} updates need {n * rows_per_update} rows; the data gives {n_rows}")
    if n < 1:
        raise ValueError(f"the data gives {n_rows} rows, less than one update of {rows_per_update}")
    warmup = min(n, max(int(cfg["warmup_min"]), round(cfg["warmup_frac"] * n))) if n > 2 else 1
    warmdown = max(1, round(cfg["warmdown_frac"] * n))
    if warmup + warmdown > n:
        warmdown = max(1, n - warmup)
    every = max(1, math.ceil(n / max(1, int(cfg["evals"]))))
    evals = sorted({s for s in range(every, n, every)} | {n})
    miles = sorted({max(1, min(n, round(f * n))) for f in cfg["milestones"]} - {n})
    return dict(updates=n, rows_per_update=rows_per_update, accum=rows_per_update // cfg["device_batch"], warmup=warmup,
                warmdown=warmdown, evals=evals, milestones=miles, tokens_per_update=rows_per_update * cfg["seq"])


def estimate_reserve(result, P, s, cfg, n_long, long_new, max_new):
    """Remaining non-training wall-clock reserve (seconds) for evals, panels, and saves after update `s`.

    If the only recorded evaluation is step 0 (untuned base model, uncompiled and typically hitting the full sample
    length cap on every prompt), cap its sample time so an anomalous step-0 decode (e.g. 980s vs 24-44s post-warmup in
    sft1-a1 on 27 Nov 2026) cannot create a multi-hour phantom reserve and trigger a premature replan.
    """
    evals_left = sum(e > s for e in P["evals"])
    panels = cfg["panel_dir"] is not None
    panel_s = result["panel"].get("start", {}).get("seconds", 0) if panels else 0
    panels_left = (sum(m > s for m in P["milestones"]) + bool(cfg["panel_end"])) if panels else 0
    saves_left = sum(m > s for m in P["milestones"]) + bool(cfg["save_final"])
    ev = result["evals"][-1]
    ev_s = float(ev["seconds"])
    samp_s = float(ev.get("samples_seconds", 0.0))
    samp_tok = max(1, int(ev.get("samples_tokens", 0)))
    sec_per_tok = samp_s / samp_tok
    if int(ev.get("step", 0)) == 0:
        # Before the first post-training eval, bound step-0's uncompiled decode time to a realistic ceiling (90s)
        # and decode latency to <= 0.02 s/tok (50 tok/s) so only genuine step-time shortfalls replan at warmup end.
        ev_s = min(ev_s, max(0.0, ev_s - samp_s) + min(samp_s, 90.0))
        sec_per_tok = min(sec_per_tok, 0.02)
    extra_final = sec_per_tok * n_long * max(0, (long_new or 0) - max_new)
    return evals_left * ev_s + panels_left * panel_s + saves_left * cfg["save_seconds"] + extra_final


def replan(P, done, n_new, cfg):
    """A shorter plan after `done` updates, made while the rate is still flat (sft_train checks right after the
    warm-up): same warm-up, decay over warmdown_frac of the new length (never starting before `done`), evaluations and
    milestones on the new length. The run still ends at rate 0 instead of being cut at full rate by the deadline."""
    n_new = max(done + 1, int(n_new))
    warmdown = min(max(1, round(cfg["warmdown_frac"] * n_new)), n_new - done)
    every = max(1, math.ceil(n_new / max(1, int(cfg["evals"]))))
    evals = sorted({s for s in range(every, n_new, every) if s > done} | {n_new})
    miles = sorted({max(1, min(n_new, round(f * n_new))) for f in cfg["milestones"]} - {n_new})
    miles = [m for m in miles if m > done]
    return dict(P, updates=n_new, warmdown=warmdown, evals=evals, milestones=miles, replanned_from=P["updates"],
                replanned_at=done)


def rates(peak, batch_tokens):
    """The base_train rates for this batch (sqrt(B / 524,288) rule), times peak. setup_optimizer then applies its AdamW
    width rule (n_embd / 768)^-0.5, as in the base run."""
    s = math.sqrt(batch_tokens / B_REF)
    return {k: v * s * peak for k, v in BASE_RATES.items()}


# ------------------------------------------------------------------ model
def load_base(d, step, device):
    import torch
    from nanochat.gpt import GPT, GPTConfig, checkpoint_config
    meta = json.loads((Path(d) / f"meta_{step:06d}.json").read_text())
    if meta.get("step", step) != step:
        raise SystemExit(f"meta file is for step {meta.get('step')}, not {step}")
    cfg = checkpoint_config(meta)
    with torch.device("meta"):
        model = GPT(GPTConfig(**cfg))
    sd = torch.load(Path(d) / f"model_{step:06d}.pt", map_location="cpu", mmap=True, weights_only=True)
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    dtypes = {str(v.dtype) for v in sd.values()}
    if dtypes != {"torch.float32"}:
        raise SystemExit(f"expected fp32 master weights, found {sorted(dtypes)}")
    model.load_state_dict({k: v.to(device, copy=True) for k, v in sd.items()}, strict=True, assign=True)   # never the mmap
    c = model.config
    model.cos, model.sin = model._precompute_rotary_embeddings(model.rotary_seq_len, c.n_embd // c.n_head,
                                                               base=c.rope_base, device=device)
    for p in model.parameters():
        p.requires_grad_(True)
    return model, meta


def row_stats(w, ids):
    import torch
    n = w[ids].norm(dim=1)
    q = torch.quantile(n.cpu(), torch.tensor([0.01, 0.5, 0.99]))
    return dict(mean=float(n.mean()), std=float(n.std()), min=float(n.min()), p01=float(q[0]), p50=float(q[1]),
                p99=float(q[2]), max=float(n.max()))


def token_rows(model, probe_ids):
    """The 16 control rows of the input table and the output head against ordinary rows, and what the model predicts
    after a rendered chat prompt (log-probability and rank of each control token)."""
    import torch
    ordinary = torch.arange(ORDINARY)
    out = {}
    for name, w in (("input", model.transformer.wte.weight), ("output", model.lm_head.weight)):
        w = w.detach().float()
        mu, sd = w[ordinary].mean(0), w[ordinary].std(0)
        ctl = w[CTL]
        cos_mu = torch.nn.functional.cosine_similarity(ctl, mu[None], dim=1)
        cn = torch.nn.functional.normalize(ctl, dim=1)
        pair = (cn @ cn.T)[~torch.eye(len(CTL), dtype=torch.bool, device=cn.device)]
        o = row_stats(w, ordinary)
        out[name] = dict(
            ordinary_norm=o, bos_norm=float(w[C.BOS].norm()),
            ordinary_mean_vector_norm=float(mu.norm()), ordinary_elem_std=float(sd.mean()),
            padding_rows=int(w.shape[0] - C.VOCAB), padding_norm_mean=float(w[C.VOCAB:].norm(dim=1).mean()) if w.shape[0] > C.VOCAB else None,
            control=[dict(id=i, token=C.CONTROL_TOKENS[i - C.FIRST_CONTROL], norm=float(ctl[k].norm()),
                          z=float((ctl[k].norm() - o["mean"]) / max(o["std"], 1e-12)), elem_std=float(ctl[k].std()),
                          cos_to_ordinary_mean=float(cos_mu[k])) for k, i in enumerate(CTL)],
            control_pairwise_cos_mean=float(pair.mean()))
    with torch.no_grad():
        x = torch.tensor([probe_ids], device=model.get_device())
        logp = torch.log_softmax(model(x)[0, -1].float(), dim=-1)
        rank = (logp[None] > logp[CTL][:, None]).sum(1) + 1
    out["after_chat_prompt"] = dict(
        prompt=C.describe(probe_ids), uniform_logp=-math.log(C.VOCAB),
        control=[dict(token=C.CONTROL_TOKENS[k], logp=float(logp[i]), rank=int(rank[k])) for k, i in enumerate(CTL)],
        top_ordinary=[[C.ENC.decode([int(i)]), float(logp[i])] for i in torch.topk(logp[:ORDINARY], 5).indices])
    return out


def init_control_rows(model, how, seed):
    """Start values of the 16 control rows (README.md "Control-token rows"). Input: a draw from N(mu, diag(sd^2)) of the
    ordinary input rows (an ordinary-looking, distinct token each). Output: exactly the mean ordinary output row, so
    every control token's starting logit is the mean ordinary logit for any context: by Jensen its probability is at
    most about that of an average token, and the model's other predictions barely move (Hewitt 2021)."""
    import torch
    if how != "gauss_mean":
        raise ValueError(f"unknown ctl_init {how!r}")
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        w = model.transformer.wte.weight
        o = w[:ORDINARY].float()
        mu, sd = o.mean(0), o.std(0)
        draw = mu.cpu() + sd.cpu() * torch.randn(len(CTL), w.shape[1], generator=g)
        w[CTL] = draw.to(w.device, w.dtype)
        h = model.lm_head.weight
        h[CTL] = h[:ORDINARY].float().mean(0).to(h.dtype)[None].expand(len(CTL), -1)


# ------------------------------------------------------------------ generation
def generate(model, prompt, max_new, stop=(C.IM_END,)):
    """Greedy decoding with the trainer's KV cache (batch 1). Returns the generated ids (stop token included).
    Attention runs through the trainer's SDPA cache path (the one the CPU tests check against a full forward), not the
    FA3 cache kernel, which no Alder job has used yet; training and validation keep FA3."""
    import torch
    from nanochat import flash_attention as FA
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.engine import KVCache
    was, FA.USE_FA3 = FA.USE_FA3, False
    try:
        return _generate(model, prompt, max_new, stop, torch, COMPUTE_DTYPE, KVCache)
    finally:
        FA.USE_FA3 = was


def _generate(model, prompt, max_new, stop, torch, COMPUTE_DTYPE, KVCache):
    c = model.config
    dev = model.get_device()
    cache = KVCache(batch_size=1, num_heads=c.n_kv_head, seq_len=len(prompt) + max_new + 1, head_dim=c.n_embd // c.n_head,
                    num_layers=c.n_layer, device=dev, dtype=COMPUTE_DTYPE)
    out = []
    with torch.no_grad():
        logits = model(torch.tensor([prompt], device=dev), kv_cache=cache)
        for _ in range(max_new):
            nxt = int(logits[0, -1].argmax())
            out.append(nxt)
            if nxt in stop:
                break
            logits = model(torch.tensor([[nxt]], device=dev), kv_cache=cache)
    return out


def check_sample(p, r):
    """Format checks (used by the success test) and content checks (recorded only)."""
    calls_ok = bool(r["tool_calls"]) and all("error" not in c for c in r["tool_calls"])
    fmt = dict(ended=r["ended"] == "im_end", no_unexpected=not r["unexpected"],
               mode_ok=(r["mode"] == p["force"]) if p.get("force") else r["mode"] in C.MODES,
               answered=(bool(r["no_answer_reason"]) if r["no_answer"] else (bool(r["reply"].strip()) or calls_ok)),
               calls_parse=all("error" not in c for c in r["tool_calls"]))
    if r["mode"] == "think":
        fmt["thinking_closed"] = r.get("thinking_closed") is True
    e, text = p.get("expect", {}), (r["reply"] or "")
    content = {}
    if r["mode"] == "think":           # recorded only: think mode is trained on real thinking (data.think_policy)
        content["thought"] = bool((r.get("thinking") or "").strip())
    if "contains" in e:
        content["contains"] = e["contains"] in text
    if "contains_any" in e:
        content["contains_any"] = any(s.lower() in text.lower() for s in e["contains_any"])
    if "contains_all" in e:
        content["contains_all"] = all(s.lower() in text.lower() for s in e["contains_all"])
    if "tool" in e:
        content["tool"] = any(c.get("name") == e["tool"] for c in r["tool_calls"])
    if "no_answer" in e:
        content["no_answer"] = r["no_answer"] == e["no_answer"]
    if "no_tool" in e:
        content["no_tool"] = not r["tool_calls"]
    return dict(format_ok=all(fmt.values()), format=fmt, content=content)


def samples(model, spec, max_new, long_new=None):
    """Greedy replies to the fixed prompts, max_new tokens each; with long_new (the final evaluation), prompts that may
    think (forced think, or free) get long_new tokens instead: think-mode replies in the data run to about 1,000 tokens
    for code (median, data preflight 26 Nov), so a short budget would cut good replies and count them as format errors."""
    out = []
    t0 = time.time()
    was = model.training
    model.eval()
    for p in spec["prompts"][:spec.get("limit")]:
        ids = C.build_prompt(p["messages"], force=p.get("force"))
        if p.get("prefix_row"):          # a whole conversation in front, as packing places one (the leak watch)
            ids = C.render_row(p["prefix_row"])[0] + ids
        budget = int(long_new) if long_new and p.get("force") != "no_think" else int(max_new)
        gen = generate(model, ids, budget)
        r = C.parse_reply(gen, forced=p.get("force"))
        out.append(dict(id=p["id"], force=p.get("force"), max_new=budget, n_new=len(gen), truncated=r["ended"] == "length",
                        text=C.describe(gen), parsed=r, **check_sample(p, r)))
    model.train(was)
    return out, time.time() - t0


# ------------------------------------------------------------------ evaluation
def val_loss(model, packed, rows, device_batch, meta):
    """Mean loss over the trained target tokens of the first `rows` validation rows; also by mode and by first tag, and
    split into ordinary text targets (ids below the control tokens) and control-token targets. The success test (C3)
    judges the text part: at step 0 every control target costs at least ln 50,256 nats (their output rows start as the
    mean ordinary row), so learning the format alone would move the all-token loss by about 0.05-0.1 nats (independent
    review, 26 Nov 2026)."""
    import torch
    dev = model.get_device()
    tot = torch.zeros(6, dtype=torch.float64)       # all: sum, count; text: sum, count; control: sum, count
    by = {}
    n = min(rows, len(packed.x))
    with torch.no_grad():
        for i in range(0, n, device_batch):
            x = torch.from_numpy(packed.x[i:i + device_batch]).long().to(dev)
            y = torch.from_numpy(packed.y[i:i + device_batch]).long().to(dev)
            if len(x) < device_batch:       # keep the compiled shape: pad with fully-masked rows
                padn = device_batch - len(x)
                x = torch.cat([x, torch.full((padn, x.shape[1]), C.BOS, device=dev, dtype=torch.long)])
                y = torch.cat([y, torch.full((padn, y.shape[1]), -1, device=dev, dtype=torch.long)])
            loss = model(x, y, loss_reduction="none").view(y.shape).double().cpu()
            yc = y.cpu()
            valid = yc >= 0
            text = valid & (yc < C.FIRST_CONTROL)
            ctl = valid & (yc >= C.FIRST_CONTROL)
            tot += torch.tensor([float((loss * valid).sum()), float(valid.sum()), float((loss * text).sum()),
                                 float(text.sum()), float((loss * ctl).sum()), float(ctl.sum())], dtype=torch.float64)
            conv = packed.conv[i:i + device_batch]
            lv = loss[:len(conv)].numpy()
            for key_of in (lambda m: "mode:" + m[1], lambda m: "tag:" + m[2]):
                sel = conv >= 0
                keys = [key_of(meta[c]) for c in conv[sel]]
                vals = lv[sel]
                for k, v in zip(keys, vals):
                    s = by.setdefault(k, [0.0, 0])
                    s[0] += float(v)
                    s[1] += 1
    return dict(loss=float(tot[0] / max(1, tot[1])), tokens=int(tot[1]), rows=n,
                loss_text=float(tot[2] / max(1, tot[3])), tokens_text=int(tot[3]),
                loss_control=float(tot[4] / max(1, tot[5])), tokens_control=int(tot[5]),
                by={k: dict(loss=s[0] / s[1], tokens=s[1]) for k, s in sorted(by.items())})


def pair_scores(model, a, b, msk_b):
    """Loss and top choice at every trained target of conversation b (ids, mask as numpy arrays), with conversation a
    in front (as packing places it) or, for a = None, alone (as at inference)."""
    import numpy as np
    import torch
    dev = model.get_device()
    seq_ids = np.concatenate([a, b]) if a is not None else b
    bm = np.concatenate([np.zeros(len(a), np.uint8), msk_b]) if a is not None else msk_b
    with torch.no_grad():
        logits = model(torch.tensor(seq_ids[:-1][None], device=dev))[0].float()
    logp = torch.log_softmax(logits, dim=-1)
    tgt = torch.tensor(seq_ids[1:], device=dev)
    pos = torch.tensor(np.nonzero(bm[1:])[0], device=dev)
    return (-logp[pos, tgt[pos]]).cpu(), logp[pos].argmax(-1).cpu()


def leak_check(model, r, n_pairs, seq):
    """Does a conversation packed before another one change how the model treats the second (data.py packs whole
    conversations into one row with full causal attention, as pretraining did)? For held-out conversations B, the
    trained tokens of B are scored alone (B starts the sequence, as at inference) and after another held-out
    conversation A (A then B, exactly as packing places them); B's positions line up one for one.
      generic pairs: A = the next held-out conversation. delta_loss = mean over B's trained tokens of loss(after) -
        loss(alone), nats; mode_flips = pairs whose most likely first answer token (the mode token) differs.
      tool pairs: A calls a tool, B never does. tool_leaks = pairs where, after A, the most likely token at some trained
        position of B is <|tool_call|> but not when B is alone.
    Returns counts and means; jobs/sft1/verdict.py C6 judges them."""
    import numpy as np
    import torch
    n = len(r.lengths)
    starts = np.r_[0, np.cumsum(r.lengths)[:-1]].astype(np.int64)
    ids = [r.ids[starts[i]:starts[i] + r.lengths[i]].astype(np.int64) for i in range(n)]
    msk = [r.mask[starts[i]:starts[i] + r.lengths[i]] for i in range(n)]
    tool = [bool((x == C.TOOL_CALL).any()) for x in ids]
    score = lambda a, b, mb: pair_scores(model, a, b, mb)   # noqa: E731

    generic, tools = [], []
    for i in range(n):
        j = (i + 1) % n
        if j != i and len(ids[j]) + len(ids[i]) <= seq + 1 and len(generic) < n_pairs:
            generic.append((j, i))
    tool_a = [i for i in range(n) if tool[i]]
    for k, i in enumerate([i for i in range(n) if not tool[i]][:n_pairs]):
        if tool_a:
            j = tool_a[k % len(tool_a)]
            if len(ids[j]) + len(ids[i]) <= seq + 1:
                tools.append((j, i))
    was = model.training
    model.eval()
    t0 = time.time()
    d_sum, d_n, flips, alone_sum, after_sum = 0.0, 0, 0, 0.0, 0.0
    for a, b in generic:
        la, aa = score(None, ids[b], msk[b])
        lb, ab = score(ids[a], ids[b], msk[b])
        d_sum += float((lb - la).sum())
        alone_sum += float(la.sum())
        after_sum += float(lb.sum())
        d_n += len(la)
        flips += int(aa[0] != ab[0])
    leaks, alone_tool, after_tool = 0, 0, 0
    for a, b in tools:
        _, aa = score(None, ids[b], msk[b])
        _, ab = score(ids[a], ids[b], msk[b])
        x, y = bool((aa == C.TOOL_CALL).any()), bool((ab == C.TOOL_CALL).any())
        alone_tool += x
        after_tool += y
        leaks += int(y and not x)
    model.train(was)
    return dict(pairs=len(generic), delta_loss=d_sum / max(1, d_n), tokens=d_n, mode_flips=flips,
                loss_alone=alone_sum / max(1, d_n), loss_after=after_sum / max(1, d_n), tool_pairs=len(tools),
                tool_leaks=leaks, tool_argmax_alone=alone_tool, tool_argmax_after=after_tool, seconds=round(time.time() - t0, 1))


def panel(model, cfg):
    from nanochat.panel_eval import evaluate_panel
    from nanochat.tokenizer import get_tokenizer
    tok = get_tokenizer()          # the call aldereval1 (rivals/alder_panel.py) and the base run made: T 2,048, BOS windows
    p = evaluate_panel(model, tok, model.get_device(), cfg["panel_dir"], cfg["seq"], None, batch_rows=cfg["panel_batch"])
    return dict(mean_bpb=p["mean_bpb"], groups=p["groups"], seconds=p["seconds"], files={k: v["bpb"] for k, v in p["files"].items()})


def gate_check(rec, gate):
    rows, ok = [], True
    for k, want in gate.items():
        if k == "tol":
            continue
        got = rec["mean_bpb"] if k == "mean" else rec["groups"].get(k)
        good = got is not None and math.isfinite(got) and abs(got - want) <= gate["tol"]
        ok &= good
        rows.append(dict(what=k, base_run=want, here=got, ok=good))
    return ok, rows


# ------------------------------------------------------------------ saving
def save(model, base_meta, out, step, info, log):
    """model_<step>.pt (fp32 state dict, the base's key names) and meta_<step>.json in OUT/ckpt/step_<step>/, then
    saved.json with sizes and SHA-256, written last and atomically: a folder without saved.json is not a save."""
    import torch
    d = Path(out) / "ckpt" / f"step_{step:06d}"
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mp, jp = d / f"model_{step:06d}.pt", d / f"meta_{step:06d}.json"
    sd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    torch.save(sd, str(mp) + ".tmp")
    os.replace(str(mp) + ".tmp", mp)
    meta = {k: v for k, v in base_meta.items() if k not in ("dataloader_state_dict", "loop_state", "val_bpb")}
    meta.update(step=step, sft=info)
    write_json(jp, meta)
    files = {p.name: [p.stat().st_size, sha256(p)] for p in (mp, jp)}
    write_json(d / "saved.json", dict(step=step, files=files, t=time.time()))
    log.event("save", step=step, dir=str(d), seconds=round(time.time() - t0, 1), files=files)
    return d


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS, **json.loads(Path(a.config).read_text()))
    out = Path(cfg["out"])
    log = Log(out)
    import numpy as np
    import torch
    import data as D
    from nanochat.common import COMPUTE_DTYPE
    from nanochat import flash_attention as FA

    torch.manual_seed(cfg["seed"])
    dev = torch.device(cfg["device"])
    if cfg["device"] == "cuda":
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if float(cfg.get("mem_fraction") or 0) > 0:          # the kit's KIT_MEM_FRACTION, as base_train --mem-cap
            torch.cuda.set_per_process_memory_fraction(float(cfg["mem_fraction"]))
    if cfg["require_fa3"]:
        FA.require_fa3()
    log.event("start", device=cfg["device"], compute_dtype=str(COMPUTE_DTYPE), fa3=bool(getattr(FA, "USE_FA3", False)),
              fa3_source=getattr(FA, "FA3_SOURCE", None), preflight=cfg["preflight"], torch=torch.__version__)
    stop_file = Path(cfg["stop_file"]) if cfg["stop_file"] else out / "STOP"
    result = dict(config={k: v for k, v in cfg.items() if k != "gate"}, gate=cfg["gate"], saves=[], evals=[], panel={})

    def finish(status, why):
        result.update(status=status, why=why, t_end=time.time())
        write_json(out / "result.json", result)
        log.event("finish", status=status, why=why)
        log.close()
        return 0

    # 1. data (before CUDA starts: the render workers are spawned processes)
    t0 = time.time()
    tr = D.render_files(cfg["train_files"], cfg["seq"], cfg["workers"])
    va = D.render_files(cfg["val_files"], cfg["seq"], cfg["workers"])
    st = dict(train=D.stats(tr), val=D.stats(va))
    for k in ("train", "val"):
        s = st[k]
        nd = sum(s["dropped"].values())
        want = (cfg.get("expected_rows") or {}).get(k)
        if want is not None and nd + s["conversations"] != want:
            raise SystemExit(f"{k}: read {nd + s['conversations']} rows but the data manifest lists {want}: the reader lost or "
                             "split rows")
        if nd > cfg.get("max_drop_frac", 0.01) * (nd + s["conversations"]):
            raise SystemExit(f"{k}: {nd} of {nd + s['conversations']} rows dropped ({s['dropped']}): data and renderer disagree")
    packed = D.pack(tr, cfg["seq"], cfg["seed"], int(cfg["epochs"]), with_conv=False)
    vpacked = D.pack(va, cfg["seq"], cfg["seed"] + 1, 1, max_rows=cfg["val_rows"])
    P = plan(cfg, len(packed.x))
    st.update(train_rows=len(packed.x), train_fill=packed.fill, val_rows=len(vpacked.x), val_fill=vpacked.fill,
              seconds=round(time.time() - t0, 1), plan=P,
              trained_tokens_used=int((packed.y[:P["updates"] * P["rows_per_update"]] >= 0).sum()))
    result["data"] = st
    write_json(out / "data.json", st)
    log.event("data", train_conversations=st["train"]["conversations"], train_tokens=st["train"]["tokens"],
              train_rows=len(packed.x), fill=round(packed.fill, 4), val_rows=len(vpacked.x), updates=P["updates"],
              accum=P["accum"], warmup=P["warmup"], warmdown=P["warmdown"], seconds=st["seconds"], plan=P,
              think_policy=st["train"]["think_policy"], val_think_policy=st["val"]["think_policy"])
    del tr

    # 2. model
    t0 = time.time()
    model, base_meta = load_base(cfg["base_dir"], int(cfg["base_step"]), dev)
    n_params = sum(p.numel() for p in model.parameters())
    log.event("loaded", params=n_params, seconds=round(time.time() - t0, 1), config=base_meta["model_config"])
    result["params"] = n_params

    # 3. panel gate
    if cfg["panel_dir"]:
        rec = panel(model, cfg)
        result["panel"]["start"] = rec
        if cfg["gate"]:
            ok, rows = gate_check(rec, cfg["gate"])
            result["gate_rows"] = rows
            log.event("panel_gate", ok=ok, mean_bpb=round(rec["mean_bpb"], 5), rows=rows)
            if not ok:
                return finish("INVALID", "the loaded base does not reproduce its own held-out panel numbers")
        else:
            log.event("panel", step=0, mean_bpb=round(rec["mean_bpb"], 5), groups=rec["groups"])

    # 4. control-token rows
    probe = C.build_prompt([{"role": "user", "content": "Hello! What is the capital of France?"}], force="no_think") + \
        C.ENC.encode_ordinary("The capital of France is Paris.")
    result["token_rows_before"] = token_rows(model, probe)
    write_json(out / "token_rows_before.json", result["token_rows_before"])
    init_control_rows(model, cfg["ctl_init"], cfg["seed"])
    result["token_rows_after"] = token_rows(model, probe)
    write_json(out / "token_rows_after.json", result["token_rows_after"])
    tb, ta = result["token_rows_before"], result["token_rows_after"]
    im = C.IM_END - C.FIRST_CONTROL
    log.event("token_rows", input_ordinary_norm=round(tb["input"]["ordinary_norm"]["mean"], 4),
              input_ctl_norm_mean=round(sum(r["norm"] for r in tb["input"]["control"]) / 16, 4),
              output_ordinary_norm=round(tb["output"]["ordinary_norm"]["mean"], 4),
              output_ctl_norm_mean=round(sum(r["norm"] for r in tb["output"]["control"]) / 16, 4),
              im_end_logp_before=round(tb["after_chat_prompt"]["control"][im]["logp"], 3),
              im_end_logp_after=round(ta["after_chat_prompt"]["control"][im]["logp"], 3))

    # 5. optimizer
    r = rates(cfg["peak"], cfg["batch_tokens"])
    opt = model.setup_optimizer(unembedding_lr=r["unembedding_lr"], embedding_lr=r["embedding_lr"], matrix_lr=r["matrix_lr"],
                                weight_decay=0.0, scalar_lr=r["scalar_lr"])
    for g in opt.param_groups:
        g["state_fp32"] = True
    groups = [dict(kind=g["kind"], n=len(g["params"]), lr=g["initial_lr"], weight_decay=g["weight_decay"]) for g in opt.param_groups]
    result["optimizer"] = dict(rates=r, groups=groups)
    log.event("optimizer", groups=groups, peak=cfg["peak"])
    train_model = torch.compile(model, dynamic=False) if cfg["compile"] else model

    spec = json.loads(Path(cfg["samples"]).read_text())
    spec["limit"] = cfg["sample_limit"]
    max_new = int(cfg["max_new"] or spec.get("max_new", 320))
    long_new = int(cfg["max_new_final_think"] or spec.get("max_new_final_think", 0)) or None   # final evaluation only
    n_long = sum(1 for p in spec["prompts"][:spec.get("limit")] if p.get("force") != "no_think")

    def evaluate(step):
        te = time.time()
        v = val_loss(train_model, vpacked, cfg["val_rows"], cfg["device_batch"], va.meta)
        s, secs = samples(model, spec, max_new, long_new if step == P["updates"] else None)
        write_json(out / "samples" / f"step_{step:06d}.json", s)
        lk = leak_check(model, va, int(cfg["leak_pairs"]), cfg["seq"]) if cfg["leak_pairs"] else None
        rec = dict(step=step, seconds=round(time.time() - te, 1), val=v, samples_format_ok=sum(x["format_ok"] for x in s), samples_n=len(s),
                   samples_truncated=sum(x["truncated"] for x in s), samples_tokens=sum(x["n_new"] for x in s),
                   samples_content=sum(all(x["content"].values()) for x in s if x["content"]), samples_seconds=round(secs, 1),
                   leak=lk)
        result["evals"].append(rec)
        write_json(out / "result.json", result)
        log.event("eval", step=step, val_loss=round(v["loss"], 4), val_loss_text=round(v["loss_text"], 4),
                  val_loss_control=round(v["loss_control"], 4), val_tokens=v["tokens"], format_ok=rec["samples_format_ok"],
                  truncated=rec["samples_truncated"], content_ok=rec["samples_content"], samples_seconds=rec["samples_seconds"],
                  by=v["by"], leak=lk)
        for x in s:
            print(f"  sample {x['id']} ({'ok' if x['format_ok'] else 'FORMAT'}): {x['text'][:300]!r}", flush=True)
        return v

    def do_save(step, kind):
        info = dict(kind=kind, base_step=int(cfg["base_step"]), updates_planned=P["updates"], peak=cfg["peak"],
                    tokens_seen=step * P["tokens_per_update"], data=cfg.get("data_id"), job=cfg.get("job"))
        d = save(model, base_meta, out, step, info, log)
        result["saves"].append(dict(step=step, kind=kind, dir=str(d)))
        write_json(out / "result.json", result)

    # 6. before training
    evaluate(0)

    # 7. train
    accum, B = P["accum"], cfg["device_batch"]
    rows_per = P["rows_per_update"]
    peak_mem = 0.0
    times = []
    model.train()
    step = 0
    while step < P["updates"]:
        n = P["updates"]
        if stop_file.exists():
            do_save(step, "stop")
            return finish("STOPPED", f"stop requested before update {step} of {n}; save at {step} kept")
        t = time.time()
        lrm = lr_multiplier(step, n, P["warmup"], P["warmdown"])
        mom = momentum(step, P["warmup"], cfg["momentum_start"], cfg["momentum_end"])
        for g in opt.param_groups:
            g["lr"] = g["initial_lr"] * lrm
            if g["kind"] == "muon":
                g["momentum"] = mom
                g["weight_decay"] = 0.0
        base_row = step * rows_per
        yb = packed.y[base_row:base_row + rows_per]
        n_valid = int((yb >= 0).sum())
        loss_sum = torch.zeros((), device=dev, dtype=torch.float32)
        for m in range(accum):
            sl = slice(base_row + m * B, base_row + (m + 1) * B)
            x = torch.from_numpy(packed.x[sl]).to(dev, dtype=torch.long, non_blocking=True)
            y = torch.from_numpy(packed.y[sl]).to(dev, dtype=torch.long, non_blocking=True)
            ls = train_model(x, y, loss_reduction="sum")
            (ls / max(1, n_valid)).backward()
            loss_sum += ls.detach().float()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip") or float("inf"))))
        opt.step()
        model.zero_grad(set_to_none=True)
        loss = float(loss_sum) / max(1, n_valid)
        if cfg["device"] == "cuda":
            torch.cuda.synchronize()
            peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / 2 ** 30)
        dt = time.time() - t
        times.append(dt)
        tps = P["tokens_per_update"] / dt
        log.step(step=step + 1, loss=loss, lrm=lrm, momentum=mom, trained_tokens=n_valid, grad_norm=gnorm, seconds=dt,
                 tok_per_s=tps, peak_mem_gb=peak_mem)
        print(f"step {step + 1}/{n} | loss {loss:.4f} | lrm {lrm:.4f} | gnorm {gnorm:.3f} | {dt:.2f}s | {tps:,.0f} tok/s | "
              f"mem {peak_mem:.1f}GB", flush=True)
        if not math.isfinite(loss) or not math.isfinite(gnorm):
            result.update(peak_mem_gb=peak_mem, step_seconds_median=float(np.median(times)))
            return finish("UNSTABLE", f"non-finite loss or gradient at update {step + 1}; no save of this state")
        s = step + 1
        if s in P["evals"]:
            evaluate(s)
        if s in P["milestones"]:
            if cfg["panel_dir"]:
                result["panel"][f"step_{s}"] = panel(model, cfg)
                log.event("panel", step=s, mean_bpb=round(result["panel"][f"step_{s}"]["mean_bpb"], 5))
            do_save(s, "milestone")
        result.update(updates_done=s, peak_mem_gb=peak_mem, step_seconds_median=float(np.median(times)))
        warmup_check = min(n - 1, max(P["warmup"], 5))
        first_post_eval = next((e for e in P["evals"] if e > warmup_check and e <= n - P["warmdown"]), None)
        if cfg["deadline"] and not P.get("replanned_from") and s in (warmup_check, first_post_eval):
            t_step = float(np.median(times[1:] or times))              # the first update includes compiling
            reserve = estimate_reserve(result, P, s, cfg, n_long, long_new, max_new)
            fit = int((cfg["deadline"] - time.time() - reserve) // t_step)
            log.event("time_check", after=s, step_seconds=round(t_step, 2), updates_left=n - s, updates_that_fit=fit,
                      reserve_seconds=round(reserve), eval_step_used=int(result["evals"][-1].get("step", 0)))
            if s + fit < n:
                P = replan(P, s, s + max(1, fit), cfg)
                result["data"]["plan"] = P
                result["data"]["trained_tokens_used"] = int((packed.y[:P["updates"] * P["rows_per_update"]] >= 0).sum())
                write_json(out / "data.json", result["data"])
                log.event("replan", updates=P["updates"], was=P["replanned_from"], warmdown=P["warmdown"],
                          why="the measured speed does not finish the planned updates before the deadline")
        step += 1
    if cfg["panel_dir"] and cfg["panel_end"]:
        result["panel"]["end"] = panel(model, cfg)
        log.event("panel", step=n, mean_bpb=round(result["panel"]["end"]["mean_bpb"], 5), groups=result["panel"]["end"]["groups"])
    if cfg["save_final"]:
        do_save(n, "final")
    return finish("COMPLETE", f"{n} of {n} updates")


if __name__ == "__main__":
    sys.exit(main())
