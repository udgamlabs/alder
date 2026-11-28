"""Validation loss (nats/token) and bits per byte of a checkpoint on a data folder's validation shard (reasoning-core
addition, 19 Nov 2026). Works for raw, averaged (model_avg_*.pt) and merged checkpoints.

    NANOCHAT_TOKENIZER=gpt2 python -m scripts.eval_ckpt --checkpoint DIR --step N [--weights FILE] --data-dir D [--tokens 2097152]
Prints "EVAL {json}".
"""
import argparse
import json
import os

from nanochat.gpt import checkpoint_config
import torch

from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.loss_eval import evaluate_bpb_and_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--weights", default="", help="a state dict to evaluate instead of model_<step>.pt (e.g. model_avg_*.pt)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--tokens", type=int, default=2097152)
    ap.add_argument("--rows", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(os.path.join(a.checkpoint, f"meta_{a.step:06d}.json")))
    cfg = GPTConfig(**checkpoint_config(meta))
    with torch.device("meta"):
        m = GPT(cfg, pad_vocab_size_to=meta.get("user_config", {}).get("pad_vocab_to", 64))
    m.to_empty(device=dev)
    m.init_weights()
    path = a.weights or os.path.join(a.checkpoint, f"model_{a.step:06d}.pt")
    sd = {k.removeprefix("_orig_mod."): v for k, v in torch.load(path, map_location=dev).items()}
    m.load_state_dict(sd, strict=True, assign=True)
    m.eval()
    tok = get_tokenizer()
    tb = get_token_bytes(device=dev)
    T = meta["model_config"]["sequence_len"]
    loader = tokenizing_distributed_data_loader_bos_bestfit(tok, a.rows, T, split="val", device=dev, data_dir=a.data_dir)
    with torch.no_grad():
        r = evaluate_bpb_and_loss(m, loader, a.tokens // (a.rows * T), tb)
    r.update(checkpoint=os.path.abspath(path), data_dir=os.path.abspath(a.data_dir))
    print("EVAL " + json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
