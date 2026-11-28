"""GRPO-style RL with checkable answers for Alder (posttrain/rl, 26 Nov 2026). One GPU, the frozen trainer's GPT.

    python -m rl.grpo --ckpt DIR --step N --tasks train.jsonl --heldout heldout.jsonl --out OUT [--config cfg.json]
                      [--preflight]

One step:
  1. draw `prompts_per_step` task items (families weighted by `family_weights`), render each with the shared renderer
     (build_prompt, the item's mode token forced);
  2. sample `samples_per_prompt` answers per prompt from the current model (rl.sampler: KV cache, many prompts in one
     batch, temperature 1, no top-k or top-p, so the samples come from the same distribution the loss uses);
  3. score every answer with rl.rewards (no model-written text is ever executed);
  4. advantage = reward - mean reward of its prompt's group (no division by the group's spread: Dr. GRPO,
     arXiv 2503.20783); groups whose answers all scored the same carry no signal and are left out (DAPO's dynamic
     sampling, arXiv 2503.14476, without refilling);
  5. policy-gradient loss with a clipped probability ratio (PPO clip, asymmetric 0.2 / 0.28 as DAPO's clip-higher),
     summed over answer tokens and divided by a constant (rows x max_new: Dr. GRPO's length-unbiased form), plus a small
     KL penalty to the start model (k3 estimator, coefficient `kl_coef`, default 0.01; see README.md for why);
     `minibatches` optimizer steps per batch of samples; AdamW at a constant 1e-6 after a short warm-up.
Every `eval_every` steps: greedy answers on the held-out tasks, by family: reward, right-answer rate, decline accuracy,
false-decline rate, malformed rate (and an optional SFT-validation loss probe). Guards stop the run early when the
held-out numbers show a collapse (README.md). Every `save_every` steps and at the end: a step-numbered checkpoint
(fp32 weights + meta, the format of the start checkpoint, then saved.json) in OUT/ckpt/step_<step>/; a line "SAVED <dir>" tells
the job driver to upload it. Nothing is ever overwritten.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _paths():
    """chat_format (posttrain/common) and the frozen trainer (nanochat) on sys.path. In a job folder the staged copies
    sit next to rl/ (common/, trainer/); in the repo they are found from here."""
    core = HERE.parents[1]
    cands = [os.environ.get("RL_COMMON_DIR"), HERE.parent / "common", core / "posttrain/common"]
    trainers = [os.environ.get("RL_TRAINER_DIR"), HERE.parent / "trainer", core / "jobs/main-trunk/trainer"]
    for group in (cands, trainers):
        for c in group:
            if c and Path(c).is_dir():
                if str(c) not in sys.path:
                    sys.path.insert(0, str(c))
                break


_paths()
import chat_format as cf  # noqa: E402
from rl import rewards as RW  # noqa: E402
from rl import sampler as SM  # noqa: E402

# Unanswerable families: 28% in all. gsm8k_twin is kept low: reading 57 twins found 2 clear mislabels and 3 borderline
# ones (a deleted sentence can leave a different but answerable question); the other three are unanswerable by
# construction (the generator removes the needed value or the fitting tool).
DEFAULT_WEIGHTS = {"gsm8k": 0.30, "gsm8k_twin": 0.05, "calc": 0.12, "calc_missing": 0.08, "tool_call": 0.20,
                   "tool_none": 0.07, "passage_answer": 0.10, "passage_missing": 0.08}


@dataclass
class RLConfig:
    steps: int = 400
    prompts_per_step: int = 32
    samples_per_prompt: int = 8
    max_prompt: int = 1536                  # prompts longer than this are skipped (and prompt + answer budget <= ctx)
    max_new_think: int = 1024               # answer budget in think mode (prompt + answer <= 2,048)
    max_new_no_think: int = 512
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    lr: float = 1e-6
    warmup_steps: int = 10                  # optimizer steps
    betas: tuple = (0.9, 0.99)
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    clip_low: float = 0.2
    clip_high: float = 0.28
    kl_coef: float = 0.01
    minibatches: int = 2
    micro_tokens: int = 8192                # tokens per forward/backward micro-batch
    sample_rows: int = 128                  # rows per sampling call (bounds the KV cache)
    eval_every: int = 25
    eval_max_new_think: int = 1024
    eval_max_new_no_think: int = 512
    save_every: int = 50
    seed: int = 20261127
    family_weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    rewards: dict = field(default_factory=lambda: dict(RW.REWARDS))
    # guards (README.md): checked at every held-out evaluation from step guard_after on
    guard_after: int = 25
    guard_false_decline: float = 0.30       # held-out false-decline rate above this AND 0.15 above the start: stop
    guard_malformed: float = 0.30           # held-out malformed rate above this AND 0.15 above the start: stop
    guard_right_drop: float = 0.15          # held-out right-answer rate this far below the start: stop
    guard_kl: float = 1.0                   # mean KL to the start model per answer token above this: stop
    stop_margin_s: float = 1200.0           # stop training this long before RL_DEADLINE to save and upload
    cache_attn: str = "auto"                # cached attention for sampling: auto (FA3 when loaded) | sdpa (masked SDPA)

    @classmethod
    def load(cls, path=None, **over):
        d = json.loads(Path(path).read_text()) if path else {}
        d.update({k: v for k, v in over.items() if v is not None})
        known = {f for f in cls.__dataclass_fields__}
        bad = set(d) - known - {"_doc"}
        if bad:
            raise SystemExit(f"unknown RL settings: {sorted(bad)}")
        d.pop("_doc", None)
        if "betas" in d:
            d["betas"] = tuple(d["betas"])
        return cls(**d)


def say(msg):
    print(f"[rl {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ models
def load_policy(folder, step, device):
    """The start checkpoint as the trainer saves it (model_<step>.pt + meta_<step>.json), every tensor in fp32 (the
    master weights AdamW updates; Linear casts to bf16 in forward on a GPU)."""
    from nanochat.gpt import GPT, GPTConfig, checkpoint_config
    folder = Path(folder)
    meta = json.loads((folder / f"meta_{step:06d}.json").read_text())
    if meta.get("step", step) != step:
        raise SystemExit(f"meta file is for step {meta.get('step')}, not {step}")
    cfg = checkpoint_config(meta)
    with torch.device("meta"):
        m = GPT(GPTConfig(**cfg))
    sd = torch.load(folder / f"model_{step:06d}.pt", map_location="cpu", mmap=True, weights_only=True)
    sd = {k.removeprefix("_orig_mod."): v.to(device=device, dtype=torch.float32) for k, v in sd.items()}
    m.load_state_dict(sd, strict=True, assign=True)
    c = m.config
    # Clamp rotary cache for long-context checkpoints (e.g. sft2 sequence_len=32768 -> avoid 10x=327,680 bloat on 1 GPU)
    m.rotary_seq_len = min(max(int(c.sequence_len), 4096), 65536)
    pat = c.window_pattern.upper()
    short_w = -(-int(c.sequence_len) // 4 // 128) * 128
    m.window_sizes = [(-1, 0) if pat[i % len(pat)] == "L" else (short_w, 0) for i in range(c.n_layer)]
    m.window_sizes[-1] = (-1, 0)
    m.cos, m.sin = m._precompute_rotary_embeddings(m.rotary_seq_len, c.n_embd // c.n_head, base=c.rope_base,
                                                   device=torch.device(device))
    return m, meta


def frozen_names(model):
    """Parameters the trainer's setup_optimizer freezes (switched-off extras); RL keeps them frozen too."""
    c = model.config
    names = []
    if not c.x0_blend:
        names.append("x0_lambdas")
    if not c.smear:
        names += ["smear_gate.weight", "smear_lambda"]
    if not c.backout:
        names.append("backout_lambda")
    return names


def trainable(model):
    fz = set(frozen_names(model))
    out = []
    for n, p in model.named_parameters():
        p.requires_grad_(n not in fz)
        if n not in fz:
            out.append(p)
    return out


def inference_copy(model):
    """A frozen copy for sampling or as the KL reference: on a GPU the 2-D weights in bf16 (what Linear casts them to
    in forward anyway), the rest as in the policy."""
    m = copy.deepcopy(model)
    lowp = m.get_device().type == "cuda"
    for p in m.parameters():
        p.requires_grad_(False)
        if lowp and p.dim() >= 2:
            p.data = p.data.to(torch.bfloat16)
    return m.eval()


@torch.no_grad()
def sync(dst, src):
    for a, b in zip(dst.parameters(), src.parameters()):
        a.copy_(b)


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_checkpoint(model, meta_base, out_dir, step, extra):
    """out_dir/ckpt/step_<step>/model_<step>.pt (fp32 state dict, the start checkpoint's key names) + meta_<step>.json,
    then saved.json (sizes and SHA-256), written last and atomically: a folder without saved.json is not a save (the
    layout of posttrain/sft, so one loader and one uploader read both). Never overwrites."""
    d = Path(out_dir) / "ckpt" / f"step_{step:06d}"
    d.mkdir(parents=True, exist_ok=False)
    mp, jp = d / f"model_{step:06d}.pt", d / f"meta_{step:06d}.json"
    torch.save({k: v.detach().float().cpu() for k, v in model.state_dict().items()}, str(mp) + ".tmp")
    os.replace(str(mp) + ".tmp", mp)
    meta = {k: v for k, v in meta_base.items() if k not in ("step",)}
    if "posttrain" in meta_base:            # the start checkpoint's own record (SFT): kept, never overwritten
        meta["posttrain_history"] = list(meta_base.get("posttrain_history", [])) + [meta_base["posttrain"]]
    meta.update(step=step, start_step=meta_base.get("step"), posttrain=extra)
    jp.write_text(json.dumps(meta, indent=1))
    files = {p.name: [p.stat().st_size, _sha256(p)] for p in (mp, jp)}
    (d / "saved.json.tmp").write_text(json.dumps({"step": step, "files": files, "t": time.time()}))
    os.replace(d / "saved.json.tmp", d / "saved.json")
    return d


# ------------------------------------------------------------------ tasks
def read_jsonl(path):
    """JSONL, or gzip-compressed JSONL (.gz)."""
    p = Path(path)
    if p.suffix == ".gz":
        import gzip
        text = gzip.decompress(p.read_bytes()).decode()
    else:
        text = p.read_text()
    return [json.loads(x) for x in text.split("\n") if x.strip()]


class TaskStream:
    """Weighted draw over families; within a family a seeded shuffle, cycled (a new shuffle each pass)."""

    def __init__(self, items, weights, seed, cfg, ctx):
        self.rng = random.Random(seed)
        self.by = {}
        kept = prepare(items, cfg, ctx)
        self.skipped = len(items) - len(kept)
        for it in kept:
            self.by.setdefault(it["family"], []).append(it)
        missing = [f for f, w in weights.items() if w > 0 and f not in self.by]
        if missing:
            say(f"no items for families {missing}: their weight is dropped")
        self.fams = [f for f in self.by if weights.get(f, 0) > 0]
        if not self.fams:
            raise SystemExit("no task family with a positive weight has items")
        self.w = [weights[f] for f in self.fams]
        self.order = {f: [] for f in self.fams}
        self.passes = {f: 0 for f in self.fams}

    def draw(self, n):
        out = []
        for f in self.rng.choices(self.fams, weights=self.w, k=n):
            if not self.order[f]:
                self.order[f] = list(range(len(self.by[f])))
                self.rng.shuffle(self.order[f])
                self.passes[f] += 1
            out.append(self.by[f][self.order[f].pop()])
        return out


def prepare(items, cfg, ctx, budget=None):
    """Render each prompt; keep items whose prompt fits max_prompt and whose prompt + answer budget fits ctx."""
    budget = budget or {"think": cfg.max_new_think, "no_think": cfg.max_new_no_think}
    out = []
    for it in items:
        it = dict(it)
        it["prompt_ids"] = cf.build_prompt(it["messages"], force=it["mode"])
        n = len(it["prompt_ids"])
        if n <= cfg.max_prompt and n + budget[it["mode"]] <= ctx:
            out.append(it)
    return out


# ------------------------------------------------------------------ sampling and scoring
def rollouts(model, items, n, cfg, seed, greedy=False, budget=None):
    """Answers for each item (n per item), sampled in chunks of cfg.sample_rows rows, think and no-think apart (their
    budgets differ). Returns a list aligned with items: [ [ {tokens, logprobs, ended}, ... n ], ... ]."""
    budget = budget or {"think": cfg.max_new_think, "no_think": cfg.max_new_no_think}
    res = [None] * len(items)
    for mode in ("think", "no_think"):
        idx = [i for i, it in enumerate(items) if it["mode"] == mode]
        per_call = max(1, cfg.sample_rows // n)
        for k in range(0, len(idx), per_call):
            chunk = idx[k:k + per_call]
            ps = [items[i]["prompt_ids"] for i in chunk]
            mx = min(budget[mode], model.config.sequence_len - max(len(p) for p in ps))
            outs = SM.generate(model, ps, n_per_prompt=n, max_new=mx, temperature=0.0 if greedy else cfg.temperature,
                               top_k=cfg.top_k, top_p=cfg.top_p, seed=seed * 1000003 + k)
            for j, i in enumerate(chunk):
                res[i] = outs[j * n:(j + 1) * n]
    return res


def judge_all(items, outs, cfg):
    recs = []
    for it, group in zip(items, outs):
        for o in group:
            r = RW.score(it, o["tokens"], it["mode"], cf, cfg.rewards)
            recs.append(dict(r, family=it["family"], id=it["id"]))
    return recs


# ------------------------------------------------------------------ the loss
def pack(rows, micro_tokens):
    """rows: list of {"ids", "n_prompt", "blp"}. Micro-batches of row indices whose padded size (rows x longest) <= micro_tokens
    (a row longer than that goes alone). Every row exactly once."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    out, cur, longest = [], [], 0
    for i in order:
        L = len(rows[i]["ids"])
        if cur and max(longest, L) * (len(cur) + 1) > micro_tokens:
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, L)
    if cur:
        out.append(cur)
    return out


def batch_tensors(rows, idx, device):
    """inputs (b, T-1), targets (b, T-1) with -1 outside the answer tokens."""
    T = max(len(rows[i]["ids"]) for i in idx)
    inp = torch.full((len(idx), T - 1), cf.BOS, dtype=torch.long)
    tgt = torch.full((len(idx), T - 1), -1, dtype=torch.long)
    for j, i in enumerate(idx):
        ids, n_prompt = rows[i]["ids"], rows[i]["n_prompt"]
        x = torch.tensor(ids, dtype=torch.long)
        inp[j, :len(ids) - 1] = x[:-1]
        tgt[j, n_prompt - 1:len(ids) - 1] = x[n_prompt:]
    return inp.to(device), tgt.to(device)


def token_logp(model, inp, tgt):
    """log-probability of every target token (0 where the target is -1)."""
    nll = model(inp, tgt, loss_reduction="none").view(tgt.shape)
    return -nll


def policy_loss(logp, old, ref, adv, mask, cfg, norm, kl_norm=None):
    """Clipped surrogate + KL (k3) per token; PG uses Dr.GRPO constant `norm`, KL uses `kl_norm` (defaults to `norm`)."""
    ratio = torch.exp(logp - old)
    a = adv[:, None]
    surr = torch.minimum(ratio * a, torch.clamp(ratio, 1 - cfg.clip_low, 1 + cfg.clip_high) * a)
    pg = -(surr * mask).sum() / norm
    if ref is not None and cfg.kl_coef > 0:
        d = (ref - logp).clamp(-20.0, 20.0)
        kl = (torch.exp(d) - d - 1) * mask
        loss = pg + cfg.kl_coef * kl.sum() / (kl_norm if kl_norm is not None else norm)
    else:
        kl = torch.zeros_like(logp)
        loss = pg
    clipped = ((ratio < 1 - cfg.clip_low) | (ratio > 1 + cfg.clip_high)).float() * mask
    return loss, {"pg": pg.detach(), "kl_sum": kl.detach().sum(), "clipped": clipped.sum(),
                  "ratio_dev": ((ratio - 1).abs() * mask).sum().detach(), "tokens": mask.sum()}


def _padded(vecs, T):
    out = torch.zeros(len(vecs), T, dtype=vecs[0].dtype, device=vecs[0].device)
    for j, v in enumerate(vecs):
        n = min(T, v.numel())
        out[j, :n] = v[:n]
    return out


def train_on(policy, ref, opt, rows, adv, cfg, step_lr):
    """rows: list of {"ids", "n_prompt", "blp" (the sampler's log-probs of the answer tokens)}; adv: floats. `cfg.minibatches` optimizer steps. Returns stats."""
    dev = policy.get_device()
    rnd = random.Random(len(rows) * 7919 + int(sum(abs(a) for a in adv) * 1e6))
    perm = list(range(len(rows)))
    rnd.shuffle(perm)
    mbs = [perm[k::cfg.minibatches] for k in range(cfg.minibatches)]
    mbs = [m for m in mbs if m]
    # old (behaviour) and reference log-probs, before any update in this batch
    old, refl = {}, {}
    gap_sum, gap_n = 0.0, 0
    with torch.no_grad():
        for mb in pack(rows, cfg.micro_tokens):
            inp, tgt = batch_tensors(rows, mb, dev)
            lp = token_logp(policy, inp, tgt)
            rl = token_logp(ref, inp, tgt) if (ref is not None and cfg.kl_coef > 0) else None
            for j, i in enumerate(mb):
                n = len(rows[i]["ids"]) - 1
                old[i] = lp[j, :n].clone()
                if rl is not None:
                    refl[i] = rl[j, :n].clone()
                # how far the sampler's numbers are from the trainer's on the same tokens (bf16 cache vs full forward)
                a0 = rows[i]["n_prompt"] - 1
                b = torch.tensor(rows[i]["blp"], dtype=torch.float32, device=dev)
                gap_sum += float((old[i][a0:a0 + b.numel()] - b).abs().sum())
                gap_n += b.numel()
    stats = {"pg": 0.0, "kl_tokens": 0.0, "kl_sum": 0.0, "clipped": 0.0, "ratio_dev": 0.0, "tokens": 0.0,
             "grad_norm": [], "first_mb_ratio_dev": None, "nll_sum": 0.0}
    for k, mb in enumerate(mbs):
        opt.zero_grad(set_to_none=True)
        norm = float(len(mb) * cfg.max_new_think)
        kl_norm = float(max(1, sum(len(rows[i]["ids"]) - rows[i]["n_prompt"] for i in mb)))
        sub = [rows[i] for i in mb]
        st_mb = {"ratio_dev": 0.0, "tokens": 0.0}
        for micro in pack(sub, cfg.micro_tokens):
            ids_ = [mb[j] for j in micro]
            inp, tgt = batch_tensors(rows, ids_, dev)
            T = tgt.size(1)
            mask = (tgt >= 0).float()
            lp = token_logp(policy, inp, tgt)
            o = _padded([old[i] for i in ids_], T)
            r = _padded([refl[i] for i in ids_], T) if refl else None
            a = torch.tensor([adv[i] for i in ids_], dtype=torch.float32, device=dev)
            loss, s = policy_loss(lp, o, r, a, mask, cfg, norm, kl_norm=kl_norm)
            loss.backward()
            stats["pg"] += float(s["pg"])
            stats["kl_sum"] += float(s["kl_sum"])
            stats["clipped"] += float(s["clipped"])
            stats["ratio_dev"] += float(s["ratio_dev"])
            stats["tokens"] += float(s["tokens"])
            stats["nll_sum"] += float(-(lp.detach() * mask).sum())
            st_mb["ratio_dev"] += float(s["ratio_dev"])
            st_mb["tokens"] += float(s["tokens"])
        if k == 0:
            stats["first_mb_ratio_dev"] = st_mb["ratio_dev"] / max(1.0, st_mb["tokens"])
        gn = torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], cfg.grad_clip)
        stats["grad_norm"].append(float(gn))
        if not math.isfinite(float(gn)):
            opt.zero_grad(set_to_none=True)
            raise FloatingPointError("non-finite gradient norm")
        for g in opt.param_groups:
            g["lr"] = step_lr()
        opt.step()
    opt.zero_grad(set_to_none=True)
    t = max(1.0, stats["tokens"])
    return {"pg_loss": stats["pg"], "kl_per_token": stats["kl_sum"] / t, "clip_frac": stats["clipped"] / t,
            "ratio_dev": stats["ratio_dev"] / t, "first_mb_ratio_dev": stats["first_mb_ratio_dev"],
            "grad_norm": max(stats["grad_norm"]) if stats["grad_norm"] else 0.0, "train_tokens": stats["tokens"],
            "sampled_nll": stats["nll_sum"] / t, "optimizer_steps": len(mbs),
            "behaviour_gap": gap_sum / max(1, gap_n)}


def advantages(recs, n):
    """Group-relative advantages (reward - group mean), and which groups carry signal (not all rewards equal)."""
    adv, keep = [], []
    for g in range(len(recs) // n):
        rs = [recs[g * n + j]["reward"] for j in range(n)]
        mu = sum(rs) / n
        informative = max(rs) - min(rs) > 1e-9
        for j in range(n):
            adv.append(rs[j] - mu)
            keep.append(informative)
    return adv, keep


# ------------------------------------------------------------------ evaluation and guards
def evaluate(model, items, cfg, probe=None):
    t0 = time.time()
    budget = {"think": cfg.eval_max_new_think, "no_think": cfg.eval_max_new_no_think}
    outs = rollouts(model, items, 1, cfg, seed=0, greedy=True, budget=budget)
    recs = judge_all(items, outs, cfg)
    summ = RW.summarize(recs)
    res = {"summary": summ, "seconds": round(time.time() - t0, 1)}
    if probe:
        res["probe_nll"] = probe_nll(model, probe, cfg)
    examples = []
    for it, o, r in zip(items, outs, recs):
        if len(examples) < 24 and (len(examples) < 12 or r["outcome"] in ("malformed", "false_decline")):
            examples.append({"id": it["id"], "family": it["family"], "outcome": r["outcome"], "why": r["why"],
                             "text": cf.describe(o[0]["tokens"])[:600]})
    res["examples"] = examples
    return res, recs


@torch.no_grad()
def probe_nll(model, rows, cfg):
    """Mean loss per trained token on SFT validation rows (a forgetting probe for the chat skills RL does not train)."""
    dev = model.get_device()
    seqs = []
    for r in rows:
        ids, mask = cf.render_row(r)
        seqs.append((ids, mask))
    tot, n = 0.0, 0
    for k in range(0, len(seqs), 8):
        chunk = seqs[k:k + 8]
        T = max(len(s[0]) for s in chunk)
        inp = torch.full((len(chunk), T - 1), cf.BOS, dtype=torch.long)
        tgt = torch.full((len(chunk), T - 1), -1, dtype=torch.long)
        for j, (ids, mask) in enumerate(chunk):
            x = torch.tensor(ids)
            inp[j, :len(ids) - 1] = x[:-1]
            y = x[1:].clone()
            y[torch.tensor(mask[1:]) == 0] = -1
            tgt[j, :len(ids) - 1] = y
        nll = model(inp.to(dev), tgt.to(dev), loss_reduction="none").view(tgt.shape)
        tot += float(nll.sum())
        n += int((tgt >= 0).sum())
    return tot / max(1, n)


def answerable_rates(summ):
    """Pooled over families: right-answer rate and false-decline rate of the answerable, malformed rate of all."""
    a = summ["all"]
    return {"right": a["right_rate"], "false_decline": a["false_decline_rate"], "malformed": a["malformed_rate"],
            "decline_accuracy": a["decline_accuracy"]}


def guard(cfg, step, start, now, kl):
    """None, or the reason to stop."""
    if step < cfg.guard_after:
        return None
    s, n = answerable_rates(start), answerable_rates(now)
    if n["false_decline"] is not None and n["false_decline"] > cfg.guard_false_decline \
            and n["false_decline"] > (s["false_decline"] or 0) + 0.15:
        return f"decline collapse: held-out false-decline rate {n['false_decline']:.3f} (start {s['false_decline']:.3f})"
    if n["malformed"] > cfg.guard_malformed and n["malformed"] > s["malformed"] + 0.15:
        return f"format collapse: held-out malformed rate {n['malformed']:.3f} (start {s['malformed']:.3f})"
    if n["right"] is not None and s["right"] is not None and n["right"] < s["right"] - cfg.guard_right_drop:
        return f"right answers fell: held-out right-answer rate {n['right']:.3f} (start {s['right']:.3f})"
    if kl is not None and kl > cfg.guard_kl:
        return f"drift: KL to the start model {kl:.3f} per answer token"
    return None


# ------------------------------------------------------------------ the run
class Stop(Exception):
    pass


def peak_gb():
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def run(cfg, ckpt, step0, train_items, heldout_items, out, device, preflight=False, probe=None, reward_override=None,
        log=None, start_meta_extra=None, stop_file=None, heldout_full=None):
    """The whole RL run; returns the verdict dict. `reward_override(item, out) -> reward` is for the toy learning test
    only."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get("NANOCHAT_FA3_DIR"):     # a kit run handed over the frozen kernel: it must be the one in use
        from nanochat.flash_attention import require_fa3
        require_fa3()
    if cfg.cache_attn not in ("auto", "sdpa"):
        raise SystemExit(f"cache_attn must be auto or sdpa, not {cfg.cache_attn!r}")
    install = SM.install_row_attention(force=cfg.cache_attn == "sdpa")
    torch.manual_seed(cfg.seed)
    policy, meta = load_policy(ckpt, step0, device)
    params = trainable(policy)
    say(f"loaded {ckpt} step {step0}: {sum(p.numel() for p in policy.parameters()):,} parameters, "
        f"{sum(p.numel() for p in params):,} trained; cached attention: {install}")
    sampler = inference_copy(policy)
    ref = inference_copy(policy) if cfg.kl_coef > 0 else None
    fused = device.startswith("cuda") if isinstance(device, str) else device.type == "cuda"
    opt = torch.optim.AdamW(params, lr=0.0, betas=tuple(cfg.betas), eps=1e-8, weight_decay=cfg.weight_decay,
                            **({"fused": True} if fused else {}))
    ctx = policy.config.sequence_len
    stream = TaskStream(train_items, cfg.family_weights, cfg.seed, cfg, ctx)
    ebudget = {"think": cfg.eval_max_new_think, "no_think": cfg.eval_max_new_no_think}
    held = prepare(heldout_items, cfg, ctx, ebudget)
    full = prepare(heldout_full, cfg, ctx, ebudget) if heldout_full else held
    say(f"tasks: {sum(len(v) for v in stream.by.values())} train ({stream.skipped} too long) in "
        f"{len(stream.fams)} families; {len(held)} held out")
    logf = open(log or out / "train_log.jsonl", "a")
    evalf = open(out / "eval_log.jsonl", "a")
    n_opt = [0]

    def lr_now():
        n_opt[0] += 1
        return cfg.lr * min(1.0, n_opt[0] / max(1, cfg.warmup_steps))

    deadline = float(os.environ.get("RL_DEADLINE", "inf"))
    stop_flag = []
    signal.signal(signal.SIGTERM, lambda *a: stop_flag.append("SIGTERM"))
    saves = []
    saved_at = {}

    def save(step, why):
        if step in saved_at:
            return saved_at[step]
        d = save_checkpoint(policy, meta, out, step, {"stage": "rl1", "rl_step": step, "why": why,
                                                    "start": {"ckpt": str(ckpt), "step": step0, **(start_meta_extra or {})},
                                                    "config": asdict(cfg)})
        saves.append(str(d))
        saved_at[step] = d
        print(f"SAVED {d}", flush=True)
        return d

    def write_items(name, recs):
        with open(out / name, "w") as f:
            for r in recs:
                f.write(json.dumps({k: r[k] for k in ("id", "family", "outcome", "reward", "answerable", "why", "n_tokens")}) + "\n")

    start_eval, recs0 = evaluate(sampler, full, cfg, probe)
    write_items("eval_start_items.jsonl", recs0)
    evalf.write(json.dumps({"step": 0, "set": "full" if full is not held else "periodic", **start_eval}) + "\n")
    evalf.flush()
    say(f"EVAL step 0: {json.dumps(answerable_rates(start_eval['summary']))} ({start_eval['seconds']} s)")
    if full is not held:          # the guards compare like with like: the periodic set at step 0
        guard_base, _ = evaluate(sampler, held, cfg, None)
        evalf.write(json.dumps({"step": 0, "set": "periodic", **guard_base}) + "\n")
        evalf.flush()
    else:
        guard_base = start_eval
    verdict, why, step, done_step = "COMPLETE", f"all {cfg.steps} steps done", 0, 0
    last_kl = None
    try:
        for step in range(1, cfg.steps + 1):
            if stop_file and Path(stop_file).exists():
                stop_flag.append("STOP file")
            if stop_flag:
                raise Stop(f"stopped by {stop_flag[0]}")
            if time.time() > deadline - cfg.stop_margin_s:
                raise Stop("deadline margin reached")
            t0 = time.time()
            items = stream.draw(cfg.prompts_per_step)
            outs = rollouts(sampler, items, cfg.samples_per_prompt, cfg, seed=cfg.seed + step)
            recs = judge_all(items, outs, cfg)
            if reward_override:
                k = 0
                for it, g in zip(items, outs):
                    for o in g:
                        recs[k]["reward"] = float(reward_override(it, o))
                        k += 1
            t_sample = time.time() - t0
            adv, keep = advantages(recs, cfg.samples_per_prompt)
            rows, A = [], []
            flat = [o for g in outs for o in g]
            flat_items = [it for it, g in zip(items, outs) for _ in g]
            for o, it, a, kp in zip(flat, flat_items, adv, keep):
                if kp:
                    rows.append({"ids": it["prompt_ids"] + o["tokens"], "n_prompt": len(it["prompt_ids"]),
                                 "blp": o["logprobs"]})
                    A.append(a)
            t1 = time.time()
            ts = train_on(policy, ref, opt, rows, A, cfg, lr_now) if rows else {"optimizer_steps": 0}
            if rows:
                sync(sampler, policy)
            done_step = step                     # the weights now hold this step's update
            last_kl = ts.get("kl_per_token", last_kl)
            summ = RW.summarize(recs)
            rec = {"step": step, "reward": summ["all"]["reward"], "informative_groups": sum(keep) / len(keep),
                   "rows_trained": len(rows), "lr": opt.param_groups[0]["lr"], "optimizer_steps_total": n_opt[0],
                   "sample_s": round(t_sample, 1), "train_s": round(time.time() - t1, 1), **ts,
                   "families": {f: {k: v for k, v in s.items() if v is not None} for f, s in summ.items()},
                   "informative_by_family": {f: round(sum(k for k, it in zip(keep[::cfg.samples_per_prompt], items)
                                                          if it["family"] == f) / n, 3)
                                             for f, n in Counter(it["family"] for it in items).items()},
                   "mean_answer_tokens": sum(len(o["tokens"]) for o in flat) / len(flat), "peak_gb": round(peak_gb(), 2),
                   "truncated_share": sum(o["ended"] != "stop" for o in flat) / len(flat)}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"STEP {step}/{cfg.steps} reward {rec['reward']:.3f} informative {rec['informative_groups']:.2f} "
                  f"kl {ts.get('kl_per_token', 0):.4f} clip {ts.get('clip_frac', 0):.3f} tokens {rec['mean_answer_tokens']:.0f} "
                  f"sample {t_sample:.0f}s train {rec['train_s']:.0f}s mem {rec['peak_gb']:.1f}GB", flush=True)
            if not math.isfinite(rec["reward"]) or ("pg_loss" in ts and not math.isfinite(ts["pg_loss"])):
                raise Stop("non-finite loss")
            if step % cfg.eval_every == 0 and step != cfg.steps:
                ev, _ = evaluate(sampler, held, cfg, probe)
                evalf.write(json.dumps({"step": step, "set": "periodic", **ev}) + "\n")
                evalf.flush()
                say(f"EVAL step {step}: {json.dumps(answerable_rates(ev['summary']))} ({ev['seconds']} s)")
                g = guard(cfg, step, guard_base["summary"], ev["summary"], last_kl)
                if g:
                    verdict = "GUARD_STOP"
                    raise Stop(g)
            if step % cfg.save_every == 0 and step != cfg.steps:
                save(step, "periodic")
    except Stop as exc:
        why = str(exc)
        if verdict != "GUARD_STOP":
            verdict = "PARTIAL"
    except FloatingPointError as exc:            # raised before the optimizer step: the weights are intact
        verdict, why = "PARTIAL", str(exc)
    step = done_step
    finite = all(bool(torch.isfinite(p).all()) for p in policy.parameters())
    if not finite:
        verdict, why = "FAILED", why + "; the weights are not finite, so no final save"
        final = None
    elif step == 0:
        final = None                              # nothing was trained: no copy of the start weights
    else:
        final = save(step, verdict.lower())
    end_eval = None
    if step > 0 and final is not None and (time.time() < deadline - 300 or not math.isfinite(deadline)):
        end_eval, recs1 = evaluate(sampler, full, cfg, probe)
        write_items("eval_final_items.jsonl", recs1)
        evalf.write(json.dumps({"step": step, "set": "full" if full is not held else "periodic", "final": True, **end_eval}) + "\n")
        evalf.flush()
        say(f"EVAL final step {step}: {json.dumps(answerable_rates(end_eval['summary']))} ({end_eval['seconds']} s)")
    reload_ok = None
    if final is not None and preflight:
        # the save reads back to the weights in memory: same logits on a fixed prompt
        m2, _ = load_policy(final, step, device)
        x = torch.tensor([held[0]["prompt_ids"] if held else [cf.BOS, 10, 20]], device=policy.get_device())
        with torch.no_grad():
            reload_ok = bool(torch.equal(m2(x), policy(x)))
        del m2
        say(f"reload check of {final}: {'identical logits' if reload_ok else 'LOGITS DIFFER'}")
    res = {"verdict": verdict, "why": why, "last_step": step, "saves": saves, "final": str(final) if final else None,
           "start_eval": answerable_rates(start_eval["summary"]),
           "end_eval": answerable_rates(end_eval["summary"]) if end_eval else None,
           "start_summary": start_eval["summary"], "end_summary": end_eval["summary"] if end_eval else None,
           "start_probe_nll": start_eval.get("probe_nll"), "end_probe_nll": (end_eval or {}).get("probe_nll"),
           "preflight": preflight, "reload_ok": reload_ok,
           "peak_gb": round(peak_gb(), 2)}
    (out / "rl_result.json").write_text(json.dumps(res, indent=1))
    say(f"VERDICT {verdict}: {why}")
    logf.close()
    evalf.close()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config")
    ap.add_argument("--probe", help="SFT validation rows (JSONL) for the forgetting probe")
    ap.add_argument("--probe-n", type=int, default=64)
    ap.add_argument("--heldout-n", type=int, default=0, help="use only the first N held-out items per family")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="override one setting: key=json")
    ap.add_argument("--stop-file", help="training stops (and saves) when this file appears")
    a = ap.parse_args(argv)
    over = {}
    for kv in a.set:
        k, _, v = kv.partition("=")
        over[k] = json.loads(v)
    cfg = RLConfig.load(a.config, **over)
    held = read_jsonl(a.heldout)
    held_full = list(held) if a.heldout_n else None
    if a.heldout_n:
        seen = {}
        keep = []
        for it in held:
            seen[it["family"]] = seen.get(it["family"], 0) + 1
            if seen[it["family"]] <= a.heldout_n:
                keep.append(it)
        held = keep
    probe = read_jsonl(a.probe)[:a.probe_n] if a.probe else None
    say(f"settings: {json.dumps(asdict(cfg))}")
    res = run(cfg, a.ckpt, a.step, read_jsonl(a.tasks), held, a.out, a.device, a.preflight, probe,
              stop_file=a.stop_file, heldout_full=None if a.preflight else held_full)
    return 0 if res["verdict"] in ("COMPLETE", "PARTIAL", "GUARD_STOP") else 1


if __name__ == "__main__":
    sys.exit(main())
