"""Exact held-out bits per byte: every byte of every held-out document scored exactly once, for any tokenizer.

    python heldout_bpb.py --tokenizer TOK_DIR --checkpoint CKPT_DIR --set web=web.parquet --set code=code.parquet \
        --set worked=worked.parquet --out heldout_bpb.json [--max-bytes-per-set N] [--random-like CKPT_DIR --seed S]

Why not only the trainer's --extra-val: that loader packs documents best-fit into 2,048-token rows, crops the
document that does not fit (its tail is dropped) and loops the file when asked for more tokens than it holds, so the
bytes it scores differ between tokenizers. Here each document is encoded as the trainer encodes training data
([bos] + encode(text), reserved pieces as single ids where the tokenizer has them), cut into consecutive windows of
at most sequence_len inputs whose targets cover the document's tokens exactly once (no overlap; a long document's
next window starts without the previous window as context), one document per row, padding targets = -1.

Reported per set (and the mean of the sets):
  bpb       = sum of the loss over every target token (nats) / (ln 2 x the documents' UTF-8 bytes)   <- the read number
              The denominator is the same text for every arm. Reserved pieces written in the text (the worked set is
              rendered "<|user|>...<|end|>") are paid for in every arm: one id in T1/T2, several in T0.
  bpb_trainer_style = as nanochat's evaluate_bpb: targets with token_bytes 0 (special ids) are left out of both sums.
  bytes_ratio = token-bytes sum / UTF-8 bytes (1.0 for a byte-exact token_bytes; T0's SentencePiece-style pieces
              may differ slightly).
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def read_texts(path, max_bytes=None):
    import pyarrow.parquet as pq
    texts = pq.read_table(path, columns=["text"]).column(0).to_pylist()
    if max_bytes:
        out, nb = [], 0
        for t in texts:
            if nb >= max_bytes:
                break
            out.append(t)
            nb += len(t.encode("utf-8"))
        texts = out
    return texts


def windows_for(ids, T):
    """Input/target pairs covering targets ids[1:] exactly once; inputs at most T long."""
    out = []
    n = len(ids) - 1
    start = 0
    while start < n:
        end = min(start + T, n)
        out.append((ids[start:end], ids[start + 1:end + 1]))
        start = end
    return out


def evaluate(model, tok, texts, device, T, batch_rows=8):
    import torch
    tb = torch.tensor(tok.token_bytes(), dtype=torch.long, device=device)
    bos = tok.get_bos_token_id()
    enc = [[bos] + ids for ids in tok.encode(texts)]
    wins = [w for ids in enc for w in windows_for(ids, T)]
    wins.sort(key=lambda w: len(w[0]))
    nats = 0.0
    nats_counted = 0.0
    tok_bytes = 0
    ntok = 0
    with torch.inference_mode():
        for i in range(0, len(wins), batch_rows):
            chunk = wins[i:i + batch_rows]
            L = max(len(x) for x, _ in chunk)
            x = torch.full((len(chunk), L), bos, dtype=torch.long)
            y = torch.full((len(chunk), L), -1, dtype=torch.long)
            for r, (xi, yi) in enumerate(chunk):
                x[r, :len(xi)] = torch.tensor(xi)
                y[r, :len(yi)] = torch.tensor(yi)
            x, y = x.to(device), y.to(device)
            loss = model(x, y, loss_reduction="none").view(len(chunk), L).float()
            valid = y >= 0
            yb = torch.where(valid, tb[y.clamp_min(0)], torch.zeros_like(y))
            nats += float((loss * valid).sum())
            nats_counted += float((loss * (yb > 0)).sum())
            tok_bytes += int(yb.sum())
            ntok += int(valid.sum())
    utf8 = sum(len(t.encode("utf-8")) for t in texts)
    return {"bpb": nats / (math.log(2) * utf8), "bpb_trainer_style": nats_counted / (math.log(2) * max(1, tok_bytes)),
            "docs": len(texts), "utf8_bytes": utf8, "tokens": ntok, "windows": len(wins),
            "bytes_per_token": round(utf8 / max(1, ntok), 4), "bytes_ratio": round(tok_bytes / max(1, utf8), 6)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--random-like")
    ap.add_argument("--seed", type=int, default=424242)
    ap.add_argument("--step", type=int, help="checkpoint step (default: the latest), e.g. the mid-run one")
    ap.add_argument("--set", action="append", required=True, help="NAME=PATH.parquet (repeatable)")
    ap.add_argument("--max-bytes-per-set", type=float, default=0)
    ap.add_argument("--batch-rows", type=int, default=8)
    ap.add_argument("--device")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if bool(a.checkpoint) == bool(a.random_like):
        ap.error("exactly one of --checkpoint / --random-like")
    import torch
    from gen_tapes import load_model, load_tokenizer
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(a.tokenizer)
    model, info = load_model(a.checkpoint, a.random_like, a.step, device, a.seed)
    T = model.config.sequence_len
    res = {"model": info, "sequence_len": T, "sets": {}}
    t0 = time.time()
    for spec in a.set:
        name, path = spec.split("=", 1)
        texts = read_texts(path, int(a.max_bytes_per_set) or None)
        r = evaluate(model, tok, texts, device, T, a.batch_rows)
        r["path"] = os.path.basename(path)
        res["sets"][name] = r
        print(json.dumps({"set": name, **{k: r[k] for k in ("bpb", "bpb_trainer_style", "docs", "tokens", "bytes_ratio")}}),
              flush=True)
    vals = [r["bpb"] for r in res["sets"].values()]
    res["mean_bpb"] = sum(vals) / len(vals)
    res["mean_bpb_trainer_style"] = sum(r["bpb_trainer_style"] for r in res["sets"].values()) / len(vals)
    res["max_bytes_per_set"] = a.max_bytes_per_set or None
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"mean_bpb": res["mean_bpb"], "seconds": res["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
