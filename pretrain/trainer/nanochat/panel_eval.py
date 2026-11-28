"""Fixed held-out panel eval for training checkpoints (reasoning-core addition, 18 Nov 2026).

Scores every `*.parquet` file in a panel folder (default use: reasoning-core/data/panel_v2/, DATA_PLAN_V2.md section 3)
in bits per byte with the UTF-8 bytes of the documents as the denominator, so the number is tokenizer-free: the same
text is paid for whatever the tokenizer. Same method as trainer/heldout_bpb.py: each document is [bos] + encode(text),
cut into consecutive windows of at most sequence_len inputs whose targets cover the document's tokens exactly once
(no overlap; a long document's next window starts without the previous one as context), one document per row.

Distributed: windows are strided across ranks and the sums all-reduced, so every rank must call it.
Groups (DATA_PLAN_V2 section 3, "How to read it"): prose, science, maths, code, tools; in-mix vs out-of-mix is in
MANIFEST.json and is left to the reader.
"""
import glob
import math
import os
import time

import torch
import torch.distributed as dist

GROUPS = {
    "prose": ["web_fineweb_edu", "web_dclm", "pdf_finepdfs_edu", "books_gutenberg", "dialogue_oasst2"],
    "science": ["science_arxiv", "science_libretexts"],
    "maths": ["math_finemath4", "math_worked_omr"],
    "code": ["code_stackv2_edu"],
    "tools": ["tool_toucan_qwen3", "tool_glaive"],
}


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


def _windows(ids, T, bos=None):
    """Consecutive windows of a document (ids starts with BOS). Change (x, 20 Nov 2026; audit): windows 2..N also start
    with BOS, as a model's context always does: x = [BOS] + ids[s:e], y = [-1] + ids[s+1:e+1] (the BOS position scores
    nothing; every target is scored exactly once), and a continuation window holds T - 1 document tokens so it never
    exceeds the sequence length. bos=None keeps the old windows (no BOS after the first)."""
    out, n, start = [], len(ids) - 1, 0
    while start < n:
        cont = start > 0 and bos is not None
        end = min(start + (T - 1 if cont else T), n)
        x, y = ids[start:end], ids[start + 1:end + 1]
        if cont:
            x, y = [bos] + x, [-1] + y
        out.append((x, y))
        start = end
    return out


@torch.no_grad()
def score_texts(model, tokenizer, texts, device, T, token_bytes=None, batch_rows=8, bos_windows=True):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    bos = tokenizer.get_bos_token_id()
    enc = tokenizer.encode(texts, prepend=bos)
    wins = [w for ids in enc for w in _windows(ids, T, bos if bos_windows else None)]
    wins.sort(key=lambda w: len(w[0]))
    mine = wins[rank::world]
    sums = torch.zeros(4, dtype=torch.float64, device=device)   # nats, nats on byte-bearing targets, token bytes, tokens
    i = 0
    while i < len(mine):
        chunk = mine[i:i + batch_rows]
        L = max(2, max(len(x) for x, _ in chunk))   # (x) the model asserts T > 1: a one-token window is padded (BOS, target -1)
        x = torch.full((len(chunk), L), bos, dtype=torch.long)
        y = torch.full((len(chunk), L), -1, dtype=torch.long)
        for r, (xi, yi) in enumerate(chunk):
            x[r, :len(xi)] = torch.tensor(xi)
            y[r, :len(yi)] = torch.tensor(yi)
        x, y = x.to(device), y.to(device)
        try:
            loss = model(x, y, loss_reduction="none").view(len(chunk), L).float()
        except torch.OutOfMemoryError:
            # the full-vocabulary logits of a batch are large (8 x 2,048 x 50K fp32 = 3.3 GB): halve and retry
            del x, y
            torch.cuda.empty_cache()
            if batch_rows == 1:
                raise
            batch_rows = max(1, batch_rows // 2)
            continue
        i += len(chunk)
        valid = y >= 0
        sums[0] += (loss * valid).sum().double()
        sums[3] += valid.sum()
        if token_bytes is not None:
            yb = torch.where(valid, token_bytes[y.clamp_min(0)].long(), torch.zeros_like(y))
            sums[1] += (loss * (yb > 0)).sum().double()
            sums[2] += yb.sum()
    if world > 1:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    nats, nats_b, tok_bytes, ntok = (float(v) for v in sums.tolist())
    utf8 = sum(len(t.encode("utf-8")) for t in texts)
    out = {"bpb": nats / (math.log(2) * utf8), "nats_per_token": nats / max(1.0, ntok), "docs": len(texts),
           "utf8_bytes": utf8, "tokens": int(ntok), "bytes_per_token": round(utf8 / max(1.0, ntok), 4)}
    if token_bytes is not None:
        out["bpb_trainer_style"] = nats_b / (math.log(2) * max(1.0, tok_bytes))
        out["bytes_ratio"] = round(tok_bytes / max(1, utf8), 6)
    return out


def evaluate_panel(model, tokenizer, device, panel_dir, T, token_bytes=None, max_bytes_per_file=None, batch_rows=8,
                   bos_windows=True):
    """Returns {"files": {name: {...}}, "groups": {group: mean bpb}, "mean_bpb", "seconds"}."""
    t0 = time.time()
    paths = sorted(glob.glob(os.path.join(panel_dir, "*.parquet")))
    assert paths, f"no *.parquet in panel dir {panel_dir}"
    was_training = model.training
    model.eval()
    files = {}
    for p in paths:
        name = os.path.basename(p)[:-len(".parquet")]
        files[name] = score_texts(model, tokenizer, read_texts(p, max_bytes_per_file), device, T, token_bytes, batch_rows,
                                  bos_windows=bos_windows)
    if was_training:
        model.train()
    groups = {}
    for g, names in GROUPS.items():
        vals = [files[n]["bpb"] for n in names if n in files]
        if vals:
            groups[g] = sum(vals) / len(vals)
    other = [n for n in files if not any(n in v for v in GROUPS.values())]
    if other:
        groups["other"] = sum(files[n]["bpb"] for n in other) / len(other)
    return {"files": files, "groups": groups, "windows": "bos" if bos_windows else "standard",
            "mean_bpb": sum(f["bpb"] for f in files.values()) / len(files),
            "max_bytes_per_file": max_bytes_per_file, "seconds": round(time.time() - t0, 1)}
