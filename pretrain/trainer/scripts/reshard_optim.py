"""Unshard / reshard a checkpoint's optimizer state to another card count (reasoning-core change bb, 20 Nov 2026), so
`--branch-from` (or a resume) works from any number of cards 1..8 to any other.

    python -m scripts.reshard_optim --checkpoint DIR --step N --to-ranks R2 --out OUT_DIR

Reads optim_<step>_rank<r>.pt for every source rank r (the count is taken from the files), rebuilds the full state,
and writes optim_<step>_rank<r>.pt for r < R2 into OUT_DIR, plus links to model_<step>.pt and meta_<step>.json.
The layout follows nanochat/optim.py MuonAdamW exactly:
- AdamW, one rank or a parameter with < 1,024 elements: full state on every rank (replicated);
- AdamW, more ranks and >= 1,024 elements: rank r holds rows [r*n/R, (r+1)*n/R) of exp_avg / exp_avg_sq (dim 0);
- Muon (a group of K same-shaped matrices; the state lives on the group's first parameter): rank r owns matrices
  [r*c, (r+1)*c) with c = ceil(K/R), stored as momentum_buffer (c, *shape) and second_momentum_buffer (c, ...) (plus
  `radius` for MuonH), zero-padded past K.
Parameter shapes and order come from the model rebuilt from meta_<step>.json on the meta device and its own
setup_optimizer(), the same grouping the trainer uses. `selftest` checks unshard(reshard(x)) == x exactly.
"""
import argparse
import glob
import json
import math
import os
import re

from nanochat.gpt import checkpoint_config
import torch


def model_groups(meta):
    """[(kind, [param shapes])] in the optimizer's group order, from the model the trainer would build."""
    from nanochat.gpt import GPT, GPTConfig
    cfg = GPTConfig(**checkpoint_config(meta))
    with torch.device("meta"):
        m = GPT(cfg)
    opt = m.setup_optimizer(dmodel_lr_scale=1.0)
    return [(g["kind"], [tuple(p.shape) for p in g["params"]]) for g in opt.param_groups]


def _numel(shape):
    return math.prod(shape)


def unshard(states, groups, R):
    """states: list over ranks of optimizer state_dicts -> full per-parameter state {index: {...}}."""
    full, idx = {}, 0
    for kind, shapes in groups:
        if kind == "adamw":
            for sh in shapes:
                if idx in states[0]["state"]:
                    s0 = states[0]["state"][idx]
                    if R == 1 or _numel(sh) < 1024:
                        full[idx] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in s0.items()}
                    else:
                        full[idx] = {k: (torch.cat([st["state"][idx][k] for st in states], 0) if torch.is_tensor(v) and v.dim() > 0 else v)
                                     for k, v in s0.items()}
                idx += 1
        else:
            K = len(shapes)
            if idx in states[0]["state"]:
                s0 = states[0]["state"][idx]
                full[idx] = {k: (torch.cat([st["state"][idx][k] for st in states], 0)[:K] if torch.is_tensor(v) and v.dim() > 0 else v)
                             for k, v in s0.items()}
            idx += K
    return full


def reshard(full, groups, R2):
    """full per-parameter state -> list over R2 ranks of {'state': {...}} in the trainer's layout."""
    out = [dict() for _ in range(R2)]
    idx = 0
    for kind, shapes in groups:
        if kind == "adamw":
            for sh in shapes:
                if idx in full:
                    for r in range(R2):
                        if R2 == 1 or _numel(sh) < 1024:
                            out[r][idx] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in full[idx].items()}
                        else:
                            assert sh[0] % R2 == 0, f"AdamW param {sh}: rows not divisible by {R2} ranks"
                            n = sh[0] // R2
                            out[r][idx] = {k: (v[r * n:(r + 1) * n].clone() if torch.is_tensor(v) and v.dim() > 0 else v)
                                           for k, v in full[idx].items()}
                idx += 1
        else:
            K = len(shapes)
            c = (K + R2 - 1) // R2
            if idx in full:
                for r in range(R2):
                    d = {}
                    for k, v in full[idx].items():
                        if torch.is_tensor(v) and v.dim() > 0:
                            pad = torch.zeros((c * R2 - K, *v.shape[1:]), dtype=v.dtype, device=v.device)
                            d[k] = torch.cat([v, pad], 0)[r * c:(r + 1) * c].clone()
                        else:
                            d[k] = v
                    out[r][idx] = d
            idx += K
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "selftest"])
    ap.add_argument("--checkpoint")
    ap.add_argument("--step", type=int)
    ap.add_argument("--to-ranks", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    meta = json.load(open(os.path.join(a.checkpoint, f"meta_{a.step:06d}.json")))
    files = sorted(glob.glob(os.path.join(a.checkpoint, f"optim_{a.step:06d}_rank*.pt")),
                   key=lambda p: int(re.search(r"rank(\d+)\.pt$", p).group(1)))
    R = len(files)
    assert R and [int(re.search(r"rank(\d+)\.pt$", p).group(1)) for p in files] == list(range(R)), files
    states = [torch.load(p, map_location="cpu") for p in files]
    groups = model_groups(meta)
    full = unshard(states, groups, R)
    new = reshard(full, groups, a.to_ranks)
    os.makedirs(a.out, exist_ok=True)
    for r in range(a.to_ranks):
        torch.save({"state": new[r], "param_groups": states[0]["param_groups"]},
                   os.path.join(a.out, f"optim_{a.step:06d}_rank{r}.pt"))
    for f in (f"model_{a.step:06d}.pt", f"meta_{a.step:06d}.json"):
        dst = os.path.join(a.out, f)
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(os.path.join(a.checkpoint, f)), dst)
    print(f"resharded {a.checkpoint} step {a.step}: {R} -> {a.to_ranks} ranks into {a.out}")


def selftest():
    """Random full states for a mixed group list; reshard to R and back for every pair of rank counts."""
    torch.manual_seed(0)
    groups = [("adamw", [(64, 32), (10,), (512, 8)]), ("muon", [(16, 8)] * 5), ("muon", [(8, 16)] * 3)]
    full, idx = {}, 0
    for kind, shapes in groups:
        if kind == "adamw":
            for sh in shapes:
                full[idx] = {"step": 7, "exp_avg": torch.randn(sh), "exp_avg_sq": torch.rand(sh)}
                idx += 1
        else:
            K = len(shapes)
            sh = shapes[0]
            full[idx] = {"momentum_buffer": torch.randn(K, *sh),
                         "second_momentum_buffer": torch.rand(K, sh[0], 1) if sh[0] >= sh[1] else torch.rand(K, 1, sh[1])}
            idx += K
    bad = 0
    for R in (1, 2, 4, 8):
        for R2 in (1, 2, 4, 8):
            shards = reshard(full, groups, R)
            back = unshard([{"state": s} for s in shards], groups, R)
            again = unshard([{"state": s} for s in reshard(back, groups, R2)], groups, R2)
            for i in full:
                for k, v in full[i].items():
                    if torch.is_tensor(v) and not (torch.equal(back[i][k], v) and torch.equal(again[i][k], v)):
                        bad += 1
    print("SELFTEST", "PASS" if not bad else f"FAIL ({bad})", "(rank counts 1, 2, 4, 8 each way)")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
