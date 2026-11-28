"""Alder SFT2 Trainer: 32K Long-Context Instruction & Reasoning SFT (8-GPU DDP / 1-GPU / CPU).

    torchrun --nproc_per_node=8 sft2_train.py --config CONFIG.json

Built directly on Alder's `sft1` and `lc1` lessons:
  1. Loads `lc3_64k` weights (preserving native `rope_base=2,000,000`), patches unlimited "L" attention + per-block
     activation checkpointing + `cu_seqlens` FA3 varlen document boundary masking (`doc_bos_id=BOS`) -> ZERO packing
     leak (fixes sft1 C6 20.8% mode-flip leak!).
  2. Uses Liger Fused CE with exact global token-weighted SFT loss across all DDP ranks & gradient accumulation steps.
  3. Rank 0 renders & packs combined `sftdata1` + `sftdata2` shards once into NVMe-backed `.npy` arrays; all ranks
     memory-map them with zero RAM duplication and identical row order.
  4. Lowers peak LR to `0.12x` base rates (fixes sft1 C5 +0.067 bpb forgetting from 0.30x) and broadcasts Hewitt
     `gauss_mean` control-token init from rank 0 to all ranks.
  5. All-rank DDP-safe 2K panel eval (`evaluate_panel`), 45-min NCCL timeout, saves final checkpoint BEFORE end evals,
     and evaluates `val_loss` (text vs control, by mode & tag), `leak_check`, fixed chat + 16K retrieval/decline samples,
     and 32K/64K NIAH (`eval_long_alder`) so long-context retention is verified end-to-end.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "sft"))
import chat_format as C  # noqa: E402
import data as D  # noqa: E402
import eval_long_alder as ELA  # noqa: E402
import patches  # noqa: E402
import sft_train as S1  # noqa: E402

BASE_RATES = dict(matrix_lr=0.02, embedding_lr=0.3, unembedding_lr=0.008, scalar_lr=0.5)
B_REF = 2 ** 19

DEFAULTS = dict(
    seq=32768,
    device_batch=1,
    batch_tokens=524288,
    peak=0.12,
    warmup_frac=0.05,
    warmup_min=10,
    warmdown_frac=0.35,
    momentum_start=0.85,
    momentum_end=0.95,
    grad_clip=1.0,
    epochs=1,
    max_steps=None,
    steps=None,
    val_rows=64,
    seed=20261127,
    grad_checkpoint=True,
    fused_ce="auto",          # auto -> liger on CUDA, none on CPU
    doc_mask=True,            # cu_seqlens + per-doc RoPE reset (0 packing leak!)
    compile=False,            # varlen cu_seqlens runs compiled FA3+Liger kernels eagerly
    require_fa3=False,
    device="cuda",
    workers=8,
    ctl_init="gauss_mean",
    panel_dir=None,
    panel_batch=8,
    samples=str(HERE.parent / "sft" / "samples.json"),
    max_new=320,
    max_new_final_think=1536,
    sample_limit=None,
    leak_pairs=24,
    val_long=None,
    eval_lengths=[8192, 32768, 65536],
    eval_bpb_lengths=[32768, 65536],
    eval_trials_per_depth=2,
    eval_multi_trials=8,
    eval_max_docs=16,
    save_final=True,
    stop_file=None,
    max_drop_frac=0.02,
    log_every=1,
)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_ckpt_native(ckpt_dir, step, device, max_seq_len=65536, grad_checkpoint=True):
    from nanochat.gpt import GPT, GPTConfig, checkpoint_config

    d = Path(ckpt_dir)
    meta = json.loads((d / f"meta_{step:06d}.json").read_text())
    cfg = checkpoint_config(meta)
    with torch.device("meta"):
        model = GPT(GPTConfig(**cfg))
    sd = torch.load(d / f"model_{step:06d}.pt", map_location="cpu", mmap=True, weights_only=True)
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict({k: v.to(device, copy=True) for k, v in sd.items()}, strict=True, assign=True)
    native_rope = float(meta["model_config"].get("rope_base", 100000.0))
    native_seq = int(meta["model_config"].get("sequence_len", 2048))
    prior_yarn = (meta.get("longctx") or {}).get("yarn")
    patches.patch_alder_longctx(
        model,
        max_seq_len=max(int(max_seq_len), native_seq),
        rope_base=native_rope,
        yarn=prior_yarn,
        grad_checkpoint=grad_checkpoint,
    )
    model.safe_mean = True
    for p in model.parameters():
        p.requires_grad_(True)
    return model, meta


def save_ckpt(model, base_meta, step, out_dir, cfg, extra=None):
    save_dir = Path(out_dir) / "ckpt" / f"step_{step:06d}"
    save_dir.mkdir(parents=True, exist_ok=True)
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    sd = {k: v.detach().cpu().float() for k, v in raw.state_dict().items()}
    pt = save_dir / f"model_{step:06d}.pt"
    torch.save(sd, str(pt) + ".tmp")
    os.replace(str(pt) + ".tmp", pt)
    mc = dict(base_meta["model_config"])
    mc["sequence_len"] = max(int(mc.get("sequence_len", 2048)), int(cfg["seq"]))
    meta = {k: v for k, v in base_meta.items() if k not in ("dataloader_state_dict", "loop_state", "val_bpb")}
    meta.update(
        step=int(step),
        model_config=mc,
        sft=dict(seq=int(cfg["seq"]), peak=float(cfg["peak"]), doc_mask=bool(cfg["doc_mask"]), **(extra or {})),
    )
    mp = save_dir / f"meta_{step:06d}.json"
    write_json(mp, meta)
    files = {
        pt.name: [pt.stat().st_size, sha256_file(pt)],
        mp.name: [mp.stat().st_size, sha256_file(mp)],
    }
    write_json(save_dir / "saved.json", {"step": int(step), "files": files, "t": time.time()})
    return save_dir, files


def eval_panel(model, cfg, dev):
    from nanochat.panel_eval import evaluate_panel
    from nanochat.tokenizer import get_token_bytes, get_tokenizer

    was_train = model.training
    was_ckpt = getattr(model, "_grad_checkpoint", False)
    model.eval()
    model._grad_checkpoint = False
    t0 = time.time()
    try:
        tok = get_tokenizer()
        tb = get_token_bytes(device=dev)
        panel_t = min(2048, int(model.cos.size(1)))
        res = evaluate_panel(model, tok, dev, cfg["panel_dir"], T=panel_t, token_bytes=tb,
                             batch_rows=cfg["panel_batch"])
    finally:
        model._grad_checkpoint = was_ckpt
        if was_train:
            model.train()
    res["seconds"] = round(time.time() - t0, 1)
    return res


def eval_val_loss(model, vpacked, rows, device_batch, meta, doc_mask=True):
    """Chunked, doc-masked validation loss split into all / ordinary text / control tokens + mode & tag breakdown."""
    dev = model.get_device()
    was_train = model.training
    was_ckpt = getattr(model, "_grad_checkpoint", False)
    model.eval()
    model._grad_checkpoint = False
    tot = torch.zeros(6, dtype=torch.float64)
    by = {}
    n = min(rows, len(vpacked.x))
    bos_arg = C.BOS if doc_mask else None
    try:
        with torch.no_grad():
            for i in range(0, n, device_batch):
                x = torch.from_numpy(vpacked.x[i:i + device_batch]).long().to(dev)
                y = torch.from_numpy(vpacked.y[i:i + device_batch]).long().to(dev)
                loss = model(x, y, loss_reduction="none", doc_bos_id=bos_arg).view(y.shape).double().cpu()
                yc = y.cpu()
                valid = yc >= 0
                text = valid & (yc < C.FIRST_CONTROL)
                ctl = valid & (yc >= C.FIRST_CONTROL)
                tot += torch.tensor([
                    float((loss * valid).sum()), float(valid.sum()),
                    float((loss * text).sum()), float(text.sum()),
                    float((loss * ctl).sum()), float(ctl.sum()),
                ], dtype=torch.float64)
                conv = vpacked.conv[i:i + device_batch]
                lv = loss[:len(conv)].numpy()
                for key_of in (lambda m: "mode:" + m[1], lambda m: "tag:" + m[2]):
                    sel = conv >= 0
                    keys = [key_of(meta[c]) for c in conv[sel]]
                    vals = lv[sel]
                    for k, v in zip(keys, vals):
                        s = by.setdefault(k, [0.0, 0])
                        s[0] += float(v)
                        s[1] += 1
    finally:
        model._grad_checkpoint = was_ckpt
        if was_train:
            model.train()
    return dict(
        loss=float(tot[0] / max(1, tot[1])), tokens=int(tot[1]), rows=n,
        loss_text=float(tot[2] / max(1, tot[3])), tokens_text=int(tot[3]),
        loss_control=float(tot[4] / max(1, tot[5])), tokens_control=int(tot[5]),
        by={k: dict(loss=s[0] / s[1], tokens=s[1]) for k, s in sorted(by.items())},
    )


@torch.no_grad()
def pair_scores_long(model, a, b, msk_b, doc_mask=True):
    """Memory-safe pair scoring using chunked loss + suffix-only logits for first trained token (mode flip check)."""
    dev = model.get_device()
    seq_ids = np.concatenate([a, b]) if a is not None else b
    bm = np.concatenate([np.zeros(len(a), np.uint8), msk_b]) if a is not None else msk_b
    bos_arg = C.BOS if doc_mask else None
    x = torch.tensor(seq_ids[:-1][None], dtype=torch.long, device=dev)
    y = torch.tensor(seq_ids[1:][None], dtype=torch.long, device=dev)
    pos = np.nonzero(bm[1:])[0]
    if len(pos) == 0:
        return torch.zeros(0), torch.zeros(0, dtype=torch.long)
    # Chunked NLL (safe up to 32K/64K!)
    y_masked = torch.full_like(y, -1)
    pos_t = torch.tensor(pos, dtype=torch.long, device=dev)
    y_masked[0, pos_t] = y[0, pos_t]
    nll = model(x, y_masked, loss_reduction="none", doc_bos_id=bos_arg).view(-1)[pos_t].float().cpu()
    # Argmax on the suffix of b (for mode-flip & tool-leak checks) — project only b's trained tail
    first_p = int(pos[0])
    tail_len = int(x.size(1) - first_p)
    if tail_len <= 4096:
        lg = model(x, last_k=tail_len, doc_bos_id=bos_arg)[0].float()
        rel_pos = pos_t - first_p
        argmax = lg[rel_pos].argmax(-1).cpu()
    else:
        # Fallback for ultra-long answers: check first 256 trained positions (covers mode token + tool call)
        lg = model(x[:, :first_p + 256], last_k=min(256, x.size(1) - first_p), doc_bos_id=bos_arg)[0].float()
        argmax = lg.argmax(-1).cpu()
    return nll, argmax


def leak_check_long(model, va, n_pairs, seq, doc_mask=True):
    """Packing-leak test with doc_mask=True: verifies mode_flips == 0 and tool_leaks == 0 even when packed."""
    n = len(va.lengths)
    starts = np.r_[0, np.cumsum(va.lengths)[:-1]].astype(np.int64)
    ids = [va.ids[starts[i]:starts[i] + va.lengths[i]].astype(np.int64) for i in range(n)]
    msk = [va.mask[starts[i]:starts[i] + va.lengths[i]] for i in range(n)]
    tool = [bool((x == C.TOOL_CALL).any()) for x in ids]
    cap = min(seq, 8192)  # Keep leak check crisp & fast while covering packed pairs

    generic, tools = [], []
    for i in range(n):
        j = (i + 1) % n
        if j != i and len(ids[j]) + len(ids[i]) <= cap + 1 and len(generic) < n_pairs:
            generic.append((j, i))
    tool_a = [i for i in range(n) if tool[i]]
    for k, i in enumerate([i for i in range(n) if not tool[i]][:n_pairs]):
        if tool_a:
            j = tool_a[k % len(tool_a)]
            if len(ids[j]) + len(ids[i]) <= cap + 1:
                tools.append((j, i))

    was = model.training
    was_ckpt = getattr(model, "_grad_checkpoint", False)
    model.eval()
    model._grad_checkpoint = False
    t0 = time.time()
    d_sum, d_n, flips, alone_sum, after_sum = 0.0, 0, 0, 0.0, 0.0
    leaks = 0
    try:
        for a, b in generic:
            la, aa = pair_scores_long(model, None, ids[b], msk[b], doc_mask=doc_mask)
            lb, ab = pair_scores_long(model, ids[a], ids[b], msk[b], doc_mask=doc_mask)
            if len(la) == 0:
                continue
            d_sum += float((lb - la).sum())
            alone_sum += float(la.sum())
            after_sum += float(lb.sum())
            d_n += len(la)
            flips += int(aa[0] != ab[0])
        for a, b in tools:
            _, aa = pair_scores_long(model, None, ids[b], msk[b], doc_mask=doc_mask)
            _, ab = pair_scores_long(model, ids[a], ids[b], msk[b], doc_mask=doc_mask)
            x_t = bool((aa == C.TOOL_CALL).any())
            y_t = bool((ab == C.TOOL_CALL).any())
            leaks += int(y_t and not x_t)
    finally:
        model._grad_checkpoint = was_ckpt
        model.train(was)
    return dict(
        pairs=len(generic), delta_loss=d_sum / max(1, d_n), tokens=d_n, mode_flips=flips,
        loss_alone=alone_sum / max(1, d_n), loss_after=after_sum / max(1, d_n),
        tool_pairs=len(tools), tool_leaks=leaks, seconds=round(time.time() - t0, 1),
    )


def eval_samples_long(model, spec, max_new, long_new=None):
    """Run fixed chat prompts with KV cache (disable grad_checkpoint cleanly during decode)."""
    was = model.training
    was_ckpt = getattr(model, "_grad_checkpoint", False)
    model.eval()
    model._grad_checkpoint = False
    try:
        return S1.samples(model, spec, max_new, long_new=long_new)
    finally:
        model._grad_checkpoint = was_ckpt
        model.train(was)


def run_long_eval(model, cfg, dev):
    import pyarrow.parquet as pq
    import tiktoken
    from nanochat.tokenizer import get_token_bytes

    was_train = model.training
    was_ckpt = getattr(model, "_grad_checkpoint", False)
    model.eval()
    model._grad_checkpoint = False
    t0 = time.time()
    try:
        max_eval = max(list(cfg.get("eval_lengths") or [0]) + list(cfg.get("eval_bpb_lengths") or [0]))
        if max_eval > int(model.cos.size(1)):
            patches.patch_alder_longctx(
                model, max_seq_len=max_eval,
                rope_base=float(model.config.rope_base),
                grad_checkpoint=False,
            )
        tok = tiktoken.get_encoding("gpt2")
        token_bytes = get_token_bytes(device=dev)
        texts = pq.read_table(cfg["val_long"], columns=["text"]).column("text").to_pylist()
        docs = [[C.BOS] + tok.encode_ordinary(t) for t in texts]
        pool = [d[1:] for d in docs if len(d) > 256]
        return {
            "single_needle": ELA.eval_single_needle(
                model, tok, C.BOS, pool, cfg["eval_lengths"], cfg["eval_trials_per_depth"], dev, seed=0
            ),
            "multi_needle": ELA.eval_multi_needle(
                model, tok, C.BOS, pool, cfg["eval_lengths"], cfg["eval_multi_trials"], dev, seed=1
            ),
            "var_track": ELA.eval_var_track(
                model, tok, C.BOS, pool, cfg["eval_lengths"], cfg["eval_multi_trials"], dev, seed=2
            ),
            "long_bpb": ELA.eval_position_bpb(
                model, docs, token_bytes, cfg["eval_bpb_lengths"], dev, max_docs=cfg["eval_max_docs"]
            ),
            "seconds": round(time.time() - t0, 1),
        }
    finally:
        model._grad_checkpoint = was_ckpt
        if was_train:
            model.train()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS, **json.loads(Path(a.config).read_text()))

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=45))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() and cfg["device"] == "cuda" else "cpu")
    is_master = (rank == 0)

    out = Path(cfg["out"])
    if is_master:
        out.mkdir(parents=True, exist_ok=True)
    events_f = (out / "events.jsonl").open("a") if is_master else None
    loss_f = (out / "loss.jsonl").open("a") if is_master else None

    def log_ev(kind, **kw):
        if not is_master:
            return
        rec = dict(t=round(time.time(), 3), kind=kind, **kw)
        events_f.write(json.dumps(rec) + "\n")
        events_f.flush()
        short = {k: v for k, v in kw.items() if not isinstance(v, (dict, list))}
        print(f"[sft2 {time.strftime('%H:%M:%S')}] {kind} " + " ".join(f"{k}={v}" for k, v in short.items()), flush=True)

    if cfg["require_fa3"] and dev.type == "cuda":
        from nanochat import flash_attention as FA
        FA.require_fa3()

    seq = int(cfg["seq"])
    B = int(cfg["device_batch"])
    per_step_tok = B * seq * world_size
    if cfg["batch_tokens"] % per_step_tok != 0:
        raise ValueError(f"batch_tokens {cfg['batch_tokens']} must be divisible by B*seq*world_size={per_step_tok}")
    rows_per_update = cfg["batch_tokens"] // seq
    accum = rows_per_update // (B * world_size)
    rows_per_rank = B * accum

    pack_dir = out / "_packed"
    va = None
    vpacked = None
    data_stats = None

    # 1. Rank 0 renders & packs once -> NVMe-backed .npy arrays -> all ranks mmap cleanly with 0 RAM duplication
    if is_master:
        t0 = time.time()
        tr = D.render_files(cfg["train_files"], seq, int(cfg["workers"]))
        va = D.render_files(cfg["val_files"], seq, int(cfg["workers"]))
        st = dict(train=D.stats(tr), val=D.stats(va))
        for k in ("train", "val"):
            nd = sum(st[k]["dropped"].values())
            tot_r = nd + st[k]["conversations"]
            if tot_r > 0 and nd > cfg["max_drop_frac"] * tot_r:
                raise SystemExit(f"{k}: dropped {nd}/{tot_r} rows ({st[k]['dropped']})")
        packed = D.pack(tr, seq, int(cfg["seed"]), int(cfg["epochs"]), with_conv=False)
        vpacked = D.pack(va, seq, int(cfg["seed"]) + 1, 1, max_rows=int(cfg["val_rows"]))
        pack_dir.mkdir(parents=True, exist_ok=True)
        np.save(pack_dir / "train_x.npy", packed.x)
        np.save(pack_dir / "train_y.npy", packed.y)
        n_rows = len(packed.x)
        n_updates = n_rows // rows_per_update
        if cfg.get("max_steps"):
            n_updates = min(n_updates, int(cfg["max_steps"]))
        if cfg.get("steps"):
            n_updates = min(int(cfg["steps"]), n_updates)
        if n_updates < 1:
            raise SystemExit(f"data gives {n_rows} packed rows, less than 1 update of {rows_per_update}")
        warmup = min(n_updates, max(int(cfg["warmup_min"]), round(cfg["warmup_frac"] * n_updates))) if n_updates > 2 else 1
        warmdown = max(1, round(cfg["warmdown_frac"] * n_updates))
        if warmup + warmdown > n_updates:
            warmdown = max(1, n_updates - warmup)
        P = dict(
            updates=n_updates, rows_per_update=rows_per_update, accum=accum, world_size=world_size,
            warmup=warmup, warmdown=warmdown, tokens_per_update=cfg["batch_tokens"],
        )
        st.update(
            train_rows=n_rows, train_fill=round(packed.fill, 4),
            val_rows=len(vpacked.x), val_fill=round(vpacked.fill, 4),
            seconds=round(time.time() - t0, 1), plan=P,
            trained_tokens_used=int((packed.y[:n_updates * rows_per_update] >= 0).sum()),
        )
        write_json(pack_dir / "plan.json", P)
        write_json(out / "data.json", st)
        data_stats = st
        log_ev("data", train_convs=st["train"]["conversations"], train_tokens=st["train"]["tokens"],
               train_rows=n_rows, fill=st["train_fill"], updates=n_updates, accum=accum,
               warmup=warmup, warmdown=warmdown, trained_tokens=st["trained_tokens_used"], seconds=st["seconds"])
        del tr, packed
    if ddp:
        dist.barrier()

    P = json.loads((pack_dir / "plan.json").read_text())
    train_x = np.load(pack_dir / "train_x.npy", mmap_mode="r")
    train_y = np.load(pack_dir / "train_y.npy", mmap_mode="r")

    # 2. Load checkpoint with native RoPE (e.g. lc3_64k with rope_base=2,000,000)
    model, base_meta = load_ckpt_native(
        cfg["ckpt_dir"], int(cfg["ckpt_step"]), dev,
        max_seq_len=max(seq, 65536 if seq >= 32768 else seq),
        grad_checkpoint=cfg["grad_checkpoint"],
    )
    fce = cfg["fused_ce"]
    if fce == "auto":
        fce = "liger" if dev.type == "cuda" else "none"
    if fce != "none":
        from nanochat.fused_ce import make_fused_ce
        model.fused_ce = make_fused_ce(fce, compiled=(dev.type == "cuda"), softcap=model.config.logit_softcap)

    result = {
        "config": cfg, "status": "RUNNING", "world_size": world_size, "plan": P,
        "data": data_stats, "panel": {}, "evals": [], "long_eval": {}, "saves": [],
    }
    log_ev("loaded", params=sum(p.numel() for p in model.parameters()), rope_base=model.config.rope_base,
           fused_ce=fce, grad_checkpoint=cfg["grad_checkpoint"], doc_mask=cfg["doc_mask"])

    # 3. Start 2K panel (ALL ranks participate in evaluate_panel's all_reduce)
    if cfg["panel_dir"]:
        p0 = eval_panel(model, cfg, dev)
        result["panel"]["start"] = p0
        log_ev("panel_start", mean_bpb=round(p0["mean_bpb"], 5), seconds=p0["seconds"])

    # 4. Hewitt control-token initialization on rank 0 -> broadcast to all ranks
    if cfg.get("ctl_init"):
        if is_master:
            S1.init_control_rows(model, cfg["ctl_init"], int(cfg["seed"]))
        if ddp:
            dist.broadcast(model.transformer.wte.weight.data, src=0)
            dist.broadcast(model.lm_head.weight.data, src=0)
        log_ev("ctl_init", how=cfg["ctl_init"])

    # 5. Step-0 validation & sample smoke (rank 0)
    spec = json.loads(Path(cfg["samples"]).read_text()) if cfg.get("samples") and Path(cfg["samples"]).exists() else None
    if is_master and vpacked is not None:
        v0 = eval_val_loss(model, vpacked, int(cfg["val_rows"]), B, va.meta, doc_mask=cfg["doc_mask"])
        result["evals"].append({"step": 0, "val": v0})
        log_ev("eval0", val_loss=round(v0["loss"], 4), val_loss_text=round(v0["loss_text"], 4),
               val_loss_control=round(v0["loss_control"], 4), tokens=v0["tokens"])
    if ddp:
        dist.barrier()

    # 6. Optimizer
    r = S1.rates(cfg["peak"], cfg["batch_tokens"])
    opt = model.setup_optimizer(
        matrix_lr=r["matrix_lr"], embedding_lr=r["embedding_lr"],
        unembedding_lr=r["unembedding_lr"], scalar_lr=r["scalar_lr"],
        weight_decay=0.0,
    )
    for g in opt.param_groups:
        g["state_fp32"] = True

    # 7. Training loop (exact global token-weighted SFT loss with cu_seqlens doc masking!)
    n_steps = int(P["updates"])
    stop_file = Path(cfg["stop_file"]) if cfg.get("stop_file") else None
    peak_mem = 0.0
    times = []
    model.train()
    done_steps = 0
    bos_arg = C.BOS if cfg["doc_mask"] else None

    for step in range(n_steps):
        if stop_file:
            stop_now = torch.tensor(1 if (is_master and stop_file.exists()) else 0, device=dev)
            if ddp:
                dist.broadcast(stop_now, src=0)
            if int(stop_now.item()):
                result["status"] = "STOPPED"
                if is_master:
                    sdir, _ = save_ckpt(model, base_meta, step, out, cfg, extra={"kind": "stop"})
                    result["saves"].append({"step": step, "kind": "stop", "dir": str(sdir)})
                    result["updates_done"] = step
                    write_json(out / "result.json", result)
                log_ev("stopped", step=step)
                break

        t0 = time.time()
        lrm = S1.lr_multiplier(step, n_steps, P["warmup"], P["warmdown"])
        mom = S1.momentum(step, P["warmup"], cfg["momentum_start"], cfg["momentum_end"])
        for g in opt.param_groups:
            g["lr"] = g["initial_lr"] * lrm
            if g["kind"] == "muon":
                g["momentum"] = mom
                g["weight_decay"] = 0.0

        base_row = step * rows_per_update + rank * rows_per_rank
        y_rank = train_y[base_row:base_row + rows_per_rank]
        n_valid_t = torch.tensor([int((y_rank >= 0).sum())], device=dev, dtype=torch.long)
        if ddp:
            dist.all_reduce(n_valid_t, op=dist.ReduceOp.SUM)
        n_valid_global = max(1, int(n_valid_t.item()))

        loss_sum = torch.zeros((), device=dev, dtype=torch.float32)
        for m in range(accum):
            sl = slice(base_row + m * B, base_row + (m + 1) * B)
            x = torch.from_numpy(np.array(train_x[sl], copy=True)).to(dev, dtype=torch.long, non_blocking=True)
            y = torch.from_numpy(np.array(train_y[sl], copy=True)).to(dev, dtype=torch.long, non_blocking=True)
            n_micro = int((y >= 0).sum().item())
            loss_m = model(x, y, doc_bos_id=bos_arg)
            weight = (n_micro * world_size) / float(n_valid_global)
            (loss_m * weight).backward()
            loss_sum += loss_m.detach().float() * n_micro

        if ddp:
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
            for p in model.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"])))
        opt.step()
        model.zero_grad(set_to_none=True)

        if dev.type == "cuda":
            torch.cuda.synchronize()
            peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / 2 ** 30)
        dt = time.time() - t0
        times.append(dt)
        done_steps = step + 1
        loss_val = float(loss_sum.item()) / float(n_valid_global)
        tps = cfg["batch_tokens"] / dt

        if is_master and (done_steps % cfg["log_every"] == 0 or done_steps == n_steps):
            rec = dict(step=done_steps, loss=loss_val, lrm=lrm, gnorm=gnorm, trained_tokens=n_valid_global,
                       seconds=dt, tok_per_s=tps, peak_mem_gb=peak_mem)
            loss_f.write(json.dumps(rec) + "\n")
            loss_f.flush()
            print(f"step {done_steps}/{n_steps} | loss {loss_val:.4f} | lrm {lrm:.4f} | gnorm {gnorm:.3f} | "
                  f"{dt:.2f}s | {tps:,.0f} tok/s | mem {peak_mem:.1f}GB", flush=True)

        if not math.isfinite(loss_val) or not math.isfinite(gnorm):
            result["status"] = "UNSTABLE"
            if is_master:
                result["why"] = f"non-finite loss={loss_val} gnorm={gnorm} at step {done_steps}"
                result["updates_done"] = done_steps
                write_json(out / "result.json", result)
            log_ev("unstable", step=done_steps, loss=loss_val, gnorm=gnorm)
            break

    # 8. Save final checkpoint FIRST, then ALL-RANK end panel, then rank-0 val_loss + leak_check + samples + long_eval
    if result["status"] == "RUNNING":
        if cfg["save_final"]:
            if is_master:
                sdir, _ = save_ckpt(model, base_meta, done_steps, out, cfg, extra={"kind": "final"})
                result["saves"].append({"step": done_steps, "kind": "final", "dir": str(sdir)})
                log_ev("save", step=done_steps, save_kind="final")
            if ddp:
                dist.barrier()

        if cfg["panel_dir"]:
            pe = eval_panel(model, cfg, dev)
            if is_master:
                result["panel"]["end"] = pe
                start_bpb = result["panel"].get("start", {}).get("mean_bpb", pe["mean_bpb"])
                log_ev("panel_end", mean_bpb=round(pe["mean_bpb"], 5),
                       delta=round(pe["mean_bpb"] - start_bpb, 5), seconds=pe["seconds"])

        if is_master:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            ev_end = {"step": done_steps}
            if vpacked is not None:
                ve = eval_val_loss(model, vpacked, int(cfg["val_rows"]), B, va.meta, doc_mask=cfg["doc_mask"])
                ev_end["val"] = ve
                log_ev("eval_end", val_loss=round(ve["loss"], 4), val_loss_text=round(ve["loss_text"], 4),
                       val_loss_control=round(ve["loss_control"], 4))
                if int(cfg["leak_pairs"]) > 0:
                    lk = leak_check_long(model, va, int(cfg["leak_pairs"]), seq, doc_mask=cfg["doc_mask"])
                    ev_end["leak"] = lk
                    log_ev("leak_check", pairs=lk["pairs"], mode_flips=lk["mode_flips"],
                           tool_leaks=lk["tool_leaks"], delta_loss=round(lk["delta_loss"], 6))
            if spec is not None:
                spec_run = dict(spec, limit=cfg.get("sample_limit"))
                s_out, s_sec = eval_samples_long(
                    model, spec_run, int(cfg["max_new"]), long_new=int(cfg["max_new_final_think"])
                )
                write_json(out / "samples" / f"step_{done_steps:06d}.json", s_out)
                ev_end["samples_format_ok"] = sum(x["format_ok"] for x in s_out)
                ev_end["samples_n"] = len(s_out)
                ev_end["samples_content_ok"] = sum(all(x["content"].values()) for x in s_out if x["content"])
                ev_end["samples_seconds"] = round(s_sec, 1)
                log_ev("samples", format_ok=ev_end["samples_format_ok"], n=ev_end["samples_n"],
                       content_ok=ev_end["samples_content_ok"], seconds=ev_end["samples_seconds"])
            result["evals"].append(ev_end)

            if cfg.get("val_long") and Path(cfg["val_long"]).exists():
                le = run_long_eval(model, cfg, dev)
                result["long_eval"] = le
                log_ev("long_eval", seconds=le["seconds"],
                       n32=le["single_needle"].get("32768", {}).get("exact"),
                       n64=le["single_needle"].get("65536", {}).get("exact"))

            result["status"] = "COMPLETE"
            result["updates_done"] = done_steps
            result["peak_mem_gb"] = round(peak_mem, 2)
            result["step_seconds_median"] = round(float(np.median(times[1:] or times)), 3) if times else 0.0
            result["tok_per_s_median"] = round(cfg["batch_tokens"] / max(1e-6, result["step_seconds_median"]), 1) if times else 0.0
            write_json(out / "result.json", result)
            log_ev("finish", status="COMPLETE", updates=done_steps, tok_per_s=result["tok_per_s_median"],
                   peak_mem_gb=result["peak_mem_gb"])
        if ddp:
            dist.barrier()

    if events_f:
        events_f.close()
    if loss_f:
        loss_f.close()
    if ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
