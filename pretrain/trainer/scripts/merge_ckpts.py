"""Weight merge ("model soup") of checkpoints of one trunk (reasoning-core addition, 19 Nov 2026).

    python -m scripts.merge_ckpts --in A/model_000600.pt B/model_000600.pt [--weights 0.5 0.5] --meta A/meta_000600.json --out OUT_DIR

Uniform by default; --weights gives a weighted soup (normalised to sum 1). All inputs must have the same keys and shapes
(cooldown branches of one trunk do). Floating tensors are averaged in fp32 and stored in the first input's dtype; the
result is written as OUT_DIR/model_<step>.pt with a copy of the meta, so scripts.eval_ckpt and the exporter read it.
"""
import argparse
import json
import os
import shutil

import torch


def merge(paths, weights=None):
    sds = [{k.removeprefix("_orig_mod."): v for k, v in torch.load(p, map_location="cpu").items()} for p in paths]
    w = weights or [1.0] * len(sds)
    tot = float(sum(w))
    w = [x / tot for x in w]
    keys = list(sds[0].keys())
    for sd in sds[1:]:
        assert list(sd.keys()) == keys, "checkpoints have different keys"
    out = {}
    for k in keys:
        t0 = sds[0][k]
        assert all(sd[k].shape == t0.shape for sd in sds), f"shape mismatch at {k}"
        if t0.is_floating_point():
            out[k] = sum(wi * sd[k].float() for wi, sd in zip(w, sds)).to(t0.dtype)
        else:
            out[k] = t0.clone()
    return out, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float)
    ap.add_argument("--meta", required=True, help="a meta_<step>.json of one input (config for eval/export)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sd, w = merge(a.inputs, a.weights)
    meta = json.load(open(a.meta))
    step = meta.get("step", 0)
    os.makedirs(a.out, exist_ok=True)
    torch.save(sd, os.path.join(a.out, f"model_{step:06d}.pt"))
    meta["merged_from"] = [os.path.abspath(p) for p in a.inputs]
    meta["merge_weights"] = w
    json.dump(meta, open(os.path.join(a.out, f"meta_{step:06d}.json"), "w"), indent=1)
    print(f"merged {len(a.inputs)} checkpoints with weights {[round(x, 4) for x in w]} -> {a.out}")


if __name__ == "__main__":
    main()
