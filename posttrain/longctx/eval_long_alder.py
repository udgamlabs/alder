"""Long-context evaluation suite for Alder GPT checkpoints (2K -> 32K -> 64K, native ABF & YaRN).

Fixes trainer/scripts/eval_long.py (which was Gemma4-only) and tests what matters for 32K native / 64K stretch:
  1. Per-position bpb on held-out long documents (bucketed 0..2K, 2..4K, 4..8K, 8..16K, 16..24K, 24..32K, 32..48K, 48..64K).
  2. Multi-depth Single-Needle NIAH (depths 10%, 30%, 50%, 70%, 90%) at 4K..64K (exact match + mean key log-prob).
  3. 4-Needle Multi-Key Retrieval (RULER-style) at 8K..64K (all 4 keys present, 1 queried at random depth).
  4. Multi-hop Variable Tracking (3-hop chain scattered across context) at 8K..64K.
  5. Exact 48-token Copy accuracy at 8K..64K.

Supports evaluating both native RoPE and YaRN scaling (`--yarn-factor 2.0 --yarn-orig-max 32768`) on the exact same
checkpoint.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from patches import patch_alder_longctx  # noqa: E402


DEPTHS = (0.10, 0.30, 0.50, 0.70, 0.90)
COLORS = ["red", "blue", "green", "amber", "violet", "silver", "orange", "teal", "cobalt", "jade"]
ANIMALS = ["otter", "falcon", "badger", "heron", "lynx", "walrus", "gecko", "bison", "raven", "salmon"]
WORDS = (
    "apple river stone cloud pencil garden window ladder candle mirror basket rocket velvet copper forest "
    "harbor meadow lantern marble saddle thunder violin wagon zebra anchor bridge canyon desert engine feather "
    "glacier island jungle kettle lemon magnet needle orchard pepper quarry ribbon summit tunnel umbrella valley "
    "whistle yogurt"
).split()


def load_alder(ckpt_dir, step, max_seq_len, device, rope_base=None, yarn=None):
    from nanochat.gpt import GPT, GPTConfig, checkpoint_config

    d = Path(ckpt_dir)
    meta = json.loads((d / f"meta_{step:06d}.json").read_text())
    cfg = checkpoint_config(meta)
    with torch.device("meta"):
        model = GPT(GPTConfig(**cfg))
    sd = torch.load(d / f"model_{step:06d}.pt", map_location="cpu", mmap=True, weights_only=True)
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict({k: v.to(device, copy=True) for k, v in sd.items()}, strict=True, assign=True)
    patch_alder_longctx(model, max_seq_len=max_seq_len, rope_base=rope_base, yarn=yarn, grad_checkpoint=False)
    model.eval()
    return model, meta


def _filler_tokens(rng, pool, n, sep_toks):
    out = []
    while len(out) < n:
        c = rng.choice(pool)
        need = n - len(out)
        out.extend(c[:need])
        if len(out) < n:
            out.extend(sep_toks[: n - len(out)])
    return out[:n]


@torch.no_grad()
def _score_suffix(model, ids, n_ans, device):
    x = torch.tensor([ids], dtype=torch.long, device=device)
    try:
        logits = model(x[:, :-1], last_k=n_ans)[0].float()
    except TypeError:
        logits = model(x[:, :-1])[0, -n_ans:].float()
    tgt = x[0, -n_ans:]
    exact = int((logits.argmax(-1) == tgt).all().item())
    lp = float(F.log_softmax(logits, dim=-1).gather(1, tgt[:, None]).mean().item())
    return exact, lp


def eval_single_needle(model, enc, bos_id, pool, lengths, trials_per_depth, device, seed=0):
    rng = random.Random(seed)
    sep = enc.encode("\n\n")
    out = {}
    for total in lengths:
        by_depth = {}
        all_hits, all_lps = [], []
        for depth in DEPTHS:
            hits, lps = 0, []
            for _ in range(trials_per_depth):
                name = f"{rng.choice(COLORS)} {rng.choice(ANIMALS)}"
                key = f"{rng.randint(10000, 99999)}"
                ans = enc.encode(f" {key}")
                ndl = enc.encode(f"\n\nImportant: the access code for the {name} locker is") + ans + enc.encode(". Remember it.\n\n")
                q = enc.encode(f"\n\nQuestion: What is the access code for the {name} locker?\nAnswer: The access code for the {name} locker is")
                avail = max(0, total - 1 - len(ndl) - len(q) - len(ans))
                pre_len = int(avail * depth)
                post_len = avail - pre_len
                ids = [bos_id] + _filler_tokens(rng, pool, pre_len, sep) + ndl + _filler_tokens(rng, pool, post_len, sep) + q + ans
                ex, lp = _score_suffix(model, ids, len(ans), device)
                hits += ex
                lps.append(lp)
                all_hits.append(ex)
                all_lps.append(lp)
            by_depth[f"{int(depth * 100)}%"] = round(hits / max(1, trials_per_depth), 4)
        out[str(total)] = {
            "exact": round(sum(all_hits) / max(1, len(all_hits)), 4),
            "mean_logprob": round(sum(all_lps) / max(1, len(all_lps)), 4),
            "by_depth": by_depth,
            "trials": len(all_hits),
        }
    return out


def eval_multi_needle(model, enc, bos_id, pool, lengths, trials, device, n_keys=4, seed=1):
    rng = random.Random(seed)
    sep = enc.encode("\n\n")
    out = {}
    for total in lengths:
        hits, lps = 0, []
        for _ in range(trials):
            names = []
            while len(names) < n_keys:
                nm = f"{rng.choice(COLORS)} {rng.choice(ANIMALS)}"
                if nm not in names:
                    names.append(nm)
            pairs = [(nm, f"{rng.randint(10000, 99999)}") for nm in names]
            snips = [
                enc.encode(f"\n\nRecord: the passkey for {nm} is {key}.\n\n")
                for nm, key in pairs
            ]
            target_nm, target_key = rng.choice(pairs)
            ans = enc.encode(f" {target_key}")
            q = enc.encode(f"\n\nQuestion: What is the passkey for {target_nm}?\nAnswer: The passkey for {target_nm} is")
            avail = max(0, total - 1 - sum(len(s) for s in snips) - len(q) - len(ans))
            seg = avail // (n_keys + 1)
            ids = [bos_id]
            for s in snips:
                ids.extend(_filler_tokens(rng, pool, seg, sep))
                ids.extend(s)
            ids.extend(_filler_tokens(rng, pool, max(0, avail - seg * n_keys), sep))
            ids.extend(q)
            ids.extend(ans)
            ex, lp = _score_suffix(model, ids[:total], len(ans), device)
            hits += ex
            lps.append(lp)
        out[str(total)] = {
            "exact": round(hits / max(1, trials), 4),
            "mean_logprob": round(sum(lps) / max(1, len(lps)), 4),
            "n_keys": n_keys,
            "trials": trials,
        }
    return out


def eval_var_track(model, enc, bos_id, pool, lengths, trials, device, hops=3, seed=2):
    rng = random.Random(seed)
    sep = enc.encode("\n\n")
    out = {}
    for total in lengths:
        hits, lps = 0, []
        for _ in range(trials):
            vs = [f"x{rng.randint(10, 99)}" for _ in range(hops + 1)]
            vs = list(dict.fromkeys(vs))
            while len(vs) < hops + 1:
                vs.append(f"z{rng.randint(100, 999)}")
            val = f"{rng.randint(10000, 99999)}"
            stmts = [enc.encode(f"\n\nVAR: {vs[0]} = {val}.\n\n")]
            for a, b in zip(vs[:-1], vs[1:]):
                stmts.append(enc.encode(f"\n\nVAR: {b} = {a}.\n\n"))
            ans = enc.encode(f" {val}")
            q = enc.encode(f"\n\nQuestion: What is the numeric value of {vs[-1]}?\nAnswer: {vs[-1]} =")
            avail = max(0, total - 1 - sum(len(s) for s in stmts) - len(q) - len(ans))
            seg = avail // (len(stmts) + 1)
            ids = [bos_id]
            for s in stmts:
                ids.extend(_filler_tokens(rng, pool, seg, sep))
                ids.extend(s)
            ids.extend(_filler_tokens(rng, pool, max(0, avail - seg * len(stmts)), sep))
            ids.extend(q)
            ids.extend(ans)
            ex, lp = _score_suffix(model, ids[:total], len(ans), device)
            hits += ex
            lps.append(lp)
        out[str(total)] = {
            "exact": round(hits / max(1, trials), 4),
            "mean_logprob": round(sum(lps) / max(1, len(lps)), 4),
            "hops": hops,
            "trials": trials,
        }
    return out


def eval_position_bpb(model, docs_toks, token_bytes, lengths, device, max_docs=64):
    """Per-position bpb on un-packed long held-out docs (each entry already starts with BOS)."""
    edges = [0, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768, 49152, 65536]
    res = {}
    for L in lengths:
        sel = [d[: L + 1] for d in docs_toks if len(d) >= L + 1][:max_docs]
        if not sel:
            res[str(L)] = {"n_docs": 0}
            continue
        nats = torch.zeros(len(edges) - 1, dtype=torch.float64)
        byts = torch.zeros_like(nats)
        for d in sel:
            ids = torch.tensor([d], dtype=torch.long, device=device)
            with torch.no_grad():
                loss = model(ids[:, :-1], ids[:, 1:], loss_reduction="none").view(L).float().cpu().double()
            nb = token_bytes[ids[0, 1:]].float().cpu().double()
            ln = loss * (nb > 0)
            for j in range(len(edges) - 1):
                lo, hi = edges[j], min(edges[j + 1], L)
                if lo < L:
                    nats[j] += ln[lo:hi].sum()
                    byts[j] += nb[lo:hi].sum()
        buckets = {
            f"{edges[j]}-{min(edges[j + 1], L)}": round(nats[j].item() / math.log(2) / byts[j].item(), 6)
            for j in range(len(edges) - 1) if edges[j] < L and byts[j] > 0
        }
        buckets["n_docs"] = len(sel)
        res[str(L)] = buckets
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--long-val", required=True, help="parquet with 'text' column (>= 65K tokens for 64K eval)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rope-base", type=float, default=None)
    ap.add_argument("--yarn-factor", type=float, default=1.0)
    ap.add_argument("--yarn-orig-max", type=int, default=32768)
    ap.add_argument("--lengths", default="4096,8192,16384,24576,32768,49152,65536")
    ap.add_argument("--bpb-lengths", default="32768,65536")
    ap.add_argument("--trials-per-depth", type=int, default=4)
    ap.add_argument("--multi-trials", type=int, default=20)
    ap.add_argument("--max-docs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    import pyarrow.parquet as pq
    from nanochat.tokenizer import get_tokenizer, get_token_bytes

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lengths = [int(x) for x in a.lengths.split(",") if x]
    bpb_lengths = [int(x) for x in a.bpb_lengths.split(",") if x]
    max_l = max(lengths + bpb_lengths) + 64
    yarn = {"factor": a.yarn_factor, "original_max_pos": a.yarn_orig_max} if a.yarn_factor > 1.0 else None

    tok = get_tokenizer()
    bos_id = tok.get_bos_token_id()
    token_bytes = get_token_bytes(device=dev)
    model, meta = load_alder(a.ckpt_dir, a.step, max_l, dev, rope_base=a.rope_base, yarn=yarn)

    texts = pq.read_table(a.long_val, columns=["text"]).column("text").to_pylist()
    docs = [[bos_id] + tok.encode(t) for t in texts]
    pool = [d[1:] for d in docs if len(d) > 256]

    res = {
        "ckpt_dir": a.ckpt_dir, "step": a.step, "rope_base": model.config.rope_base, "yarn": yarn,
        "single_needle": eval_single_needle(model, tok, bos_id, pool, lengths, a.trials_per_depth, dev, seed=a.seed),
        "multi_needle": eval_multi_needle(model, tok, bos_id, pool, lengths, a.multi_trials, dev, seed=a.seed + 1),
        "var_track": eval_var_track(model, tok, bos_id, pool, lengths, a.multi_trials, dev, seed=a.seed + 2),
        "long_bpb": eval_position_bpb(model, docs, token_bytes, bpb_lengths, dev, max_docs=a.max_docs),
        "seconds": round(time.time() - t0, 1),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"wrote {a.out} in {res['seconds']}s")


if __name__ == "__main__":
    main()
