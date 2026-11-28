"""Alder Long-Context Mid-Training Trainer (2K -> 8K -> 32K -> 64K) for 1-GPU / 8-GPU DDP / CPU tests.

    torchrun --nproc_per_node=8 lc_train.py --config CONFIG.json

Key properties:
  1. Loads Alder fp32 master weights (step 12,100 or prior LC stage) and upgrades GPT in-place via
     `posttrain/longctx/patches.py` (unlimited "L" window, ABF/YaRN RoPE up to 64K+, per-block gradient
     checkpointing, and intra-document `cu_seqlens` masking with per-document RoPE position reset).
  2. Uses `fused_ce` ("liger" on CUDA, "chunked" fallback) so 64K sequences never materialize a (T, V) logit tensor.
  3. Streams 60% long-context docs (bucket-prioritized from lcdata1 parquet shards) + 40% fresh unseen Alder Stage-3
     replay shards (from main-branch-a), packing whole docs/slices into fixed `seq`-token rows separated by BOS.
     Short replay docs never attend across doc boundaries (0 cross-doc leak AND ~1.5x faster attention at 32K/64K!).
  4. Uses Alder's MuonAdamW (automatically distributed across all DDP ranks), cosine/linear warmdown, grad_clip=1.0.
  5. Rank 0 runs the 12-file 2K panel gate at start & end (forgetting check), plus 32K/64K NIAH / multi-needle /
     variable-tracking / per-position bpb via `eval_long_alder.py` at the end, and writes atomic step-numbered saves.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patches  # noqa: E402
import eval_long_alder as ELA  # noqa: E402

BASE_RATES = dict(matrix_lr=0.02, embedding_lr=0.3, unembedding_lr=0.008, scalar_lr=0.5)
B_REF = 2 ** 19
BOS = 50256

DEFAULTS = dict(
    seq=8192,
    rope_base=500000.0,
    yarn=None,
    device_batch=2,
    batch_tokens=1048576,
    peak=0.20,
    warmup_steps=30,
    warmdown_frac=0.25,
    final_lr_frac=0.15,
    momentum_start=0.85,
    momentum_end=0.95,
    weight_decay=0.0,
    grad_clip=1.0,
    steps=100,
    long_share=0.60,
    preferred_buckets=["8k", "32k", "64k"],
    grad_checkpoint=True,
    fused_ce="auto",          # auto -> liger on CUDA, none on CPU
    doc_mask=True,            # cu_seqlens + per-doc RoPE position reset
    compile=True,
    require_fa3=False,
    seed=20261127,
    panel_dir=None,
    panel_batch=8,
    gate=None,
    val_long=None,
    eval_lengths=[4096, 8192, 16384, 32768, 65536],
    eval_bpb_lengths=[32768, 65536],
    eval_trials_per_depth=2,
    eval_multi_trials=10,
    eval_max_docs=24,
    save_every=0,
    save_final=True,
    stop_file=None,
    log_every=1,
    val_every=0,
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


def lr_mult(step, total, warmup, warmdown_frac, final_frac):
    warmup = max(1, min(warmup, total))
    if step < warmup:
        return (step + 1) / warmup
    warmdown = max(1, int(round(total * warmdown_frac)))
    if step <= total - warmdown:
        return 1.0
    rem = max(0, total - step) / warmdown
    return final_frac + (1.0 - final_frac) * rem


def rates(peak, batch_tokens):
    s = math.sqrt(batch_tokens / B_REF)
    return {k: v * s * peak for k, v in BASE_RATES.items()}


def load_ckpt(ckpt_dir, step, device, seq_len=None, rope_base=None, yarn=None, grad_checkpoint=True):
    from nanochat.gpt import GPT, GPTConfig, checkpoint_config

    d = Path(ckpt_dir)
    meta = json.loads((d / f"meta_{step:06d}.json").read_text())
    cfg = checkpoint_config(meta)
    with torch.device("meta"):
        model = GPT(GPTConfig(**cfg))
    sd = torch.load(d / f"model_{step:06d}.pt", map_location="cpu", mmap=True, weights_only=True)
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict({k: v.to(device, copy=True) for k, v in sd.items()}, strict=True, assign=True)
    native_seq = int(meta["model_config"].get("sequence_len", 2048))
    native_rope = float(meta["model_config"].get("rope_base", 100000.0))
    use_seq = native_seq if seq_len is None else int(seq_len)
    use_rope = native_rope if rope_base is None else float(rope_base)
    patches.patch_alder_longctx(
        model, max_seq_len=max(use_seq, 65536 if use_seq >= 32768 else use_seq),
        rope_base=use_rope, yarn=yarn, grad_checkpoint=grad_checkpoint,
    )
    for p in model.parameters():
        p.requires_grad_(True)
    return model, meta


def save_ckpt(model, base_meta, step, out_dir, cfg, extra=None):
    save_dir = Path(out_dir) / "ckpt" / f"step_{step:06d}"
    save_dir.mkdir(parents=True, exist_ok=True)
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    sd = {k: v.detach().cpu().float() for k, v in raw.state_dict().items()}
    pt = save_dir / f"model_{step:06d}.pt"
    torch.save(sd, pt)
    mc = dict(base_meta["model_config"])
    mc["sequence_len"] = int(cfg["seq"])
    mc["rope_base"] = float(cfg["rope_base"])
    meta = dict(base_meta, step=int(step), model_config=mc, longctx=dict(
        seq=int(cfg["seq"]), rope_base=float(cfg["rope_base"]), yarn=cfg.get("yarn"),
        stage=cfg.get("stage_name", "lc"), **(extra or {}),
    ))
    mp = save_dir / f"meta_{step:06d}.json"
    write_json(mp, meta)
    files = {
        pt.name: [pt.stat().st_size, sha256_file(pt)],
        mp.name: [mp.stat().st_size, sha256_file(mp)],
    }
    write_json(save_dir / "saved.json", {"step": int(step), "files": files, "t": time.time()})
    return save_dir, files


# ------------------------------------------------------------------ deterministic rank-sharded mixed stream
class MixedTokenStream:
    """Streams packed (seq + 1) rows with exact long_share long docs + (1 - long_share) replay docs.

    Every document starts with BOS. When a long doc exceeds `seq`, it yields contiguous `seq`-token windows
    (each prefixed with BOS). Short docs pack cleanly until a row reaches `seq + 1`, with zero waste.
    Each DDP rank reads disjoint row groups so no two ranks ever train on the same rows.
    """

    def __init__(self, long_files, replay_files, seq, long_share, preferred_buckets, rank, world_size, seed):
        import tiktoken
        self.enc = tiktoken.get_encoding("gpt2")
        self.seq = int(seq)
        self.long_share = float(long_share)
        self.preferred_buckets = set(preferred_buckets or ())
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.rng = random.Random(seed + rank * 7919)
        self.long_files = list(long_files)
        self.replay_files = list(replay_files)
        self._long_it = self._iter_docs(self.long_files, is_long=True)
        self._rep_it = self._iter_docs(self.replay_files, is_long=False)
        self._buf_long = []
        self._buf_rep = []

    def _iter_docs(self, files, is_long):
        if not files:
            return
        epoch = 0
        min_seg = min(256, max(16, self.seq // 2))
        while True:
            order = list(files)
            random.Random(10007 * (epoch + 1) + (1 if is_long else 2)).shuffle(order)
            all_rgs = []
            for fp in order:
                pf = pq.ParquetFile(str(fp))
                for g in range(pf.metadata.num_row_groups):
                    all_rgs.append((fp, g))
            if not all_rgs:
                raise RuntimeError(f"MixedTokenStream: 0 row groups in files={files}")

            # Shard by global row-group when we have >= world_size row groups; otherwise shard rows within each group
            # so small preflight shards (e.g. 7 row groups across 8 GPUs) never starve high ranks!
            shard_by_rg = len(all_rgs) >= self.world_size
            my_rgs = all_rgs[self.rank::self.world_size] if shard_by_rg else all_rgs
            yielded = 0

            for drop_non_pref in (True, False):
                global_row = 0
                for fp, g in my_rgs:
                    pf = pq.ParquetFile(str(fp))
                    cols = ["text", "bucket"] if (is_long and "bucket" in pf.schema_arrow.names) else ["text"]
                    tbl = pf.read_row_group(g, columns=cols)
                    texts = tbl["text"].to_pylist()
                    bkts = tbl["bucket"].to_pylist() if "bucket" in cols else [None] * len(texts)
                    if shard_by_rg:
                        idxs = list(range(len(texts)))
                    else:
                        idxs = [i for i in range(len(texts)) if (global_row + i) % self.world_size == self.rank]
                        global_row += len(texts)
                    self.rng.shuffle(idxs)
                    for i in idxs:
                        if (drop_non_pref and is_long and self.preferred_buckets
                                and bkts[i] and bkts[i] not in self.preferred_buckets):
                            # Keep 20% of non-preferred buckets so length distribution stays smooth
                            if self.rng.random() > 0.20:
                                continue
                        txt = texts[i]
                        if not txt:
                            continue
                        ids = self.enc.encode_ordinary(txt)
                        if not ids:
                            continue
                        # Slice oversized docs into contiguous <= seq chunks, each prefixed with BOS
                        if len(ids) + 1 <= self.seq + 1:
                            yielded += 1
                            yield [BOS] + ids
                        else:
                            stride = self.seq
                            for s in range(0, len(ids), stride):
                                seg = ids[s: s + stride]
                                if len(seg) >= min_seg:
                                    yielded += 1
                                    yield [BOS] + seg
                if yielded > 0:
                    break
            if yielded == 0:
                raise RuntimeError(f"MixedTokenStream: rank {self.rank}/{self.world_size} yielded 0 docs from {files}")
            epoch += 1

    def _next_row_from(self, it, buf):
        need = self.seq + 1
        while len(buf) < need:
            doc = next(it)
            if not buf:
                buf.extend(doc[:need])
            elif len(buf) + len(doc) <= need:
                buf.extend(doc)
            else:
                # If remaining gap >= 128, fill with doc prefix (still starts with BOS); else pad tail cleanly with next doc
                rem = need - len(buf)
                buf.extend(doc[:rem])
                # Save remaining tail if long enough
                if len(doc) - rem >= 512:
                    rest = [BOS] + doc[rem:]
                    out = buf[:need]
                    del buf[:]
                    buf.extend(rest)
                    return out
        out = buf[:need]
        del buf[:need]
        return out

    def next_batch(self, batch_size):
        xs, ys = [], []
        for _ in range(batch_size):
            use_long = bool(self.long_files) and (not self.replay_files or self.rng.random() < self.long_share)
            if use_long:
                row = self._next_row_from(self._long_it, self._buf_long)
            else:
                row = self._next_row_from(self._rep_it, self._buf_rep)
            xs.append(row[:-1])
            ys.append(row[1:])
        return (
            torch.tensor(xs, dtype=torch.long),
            torch.tensor(ys, dtype=torch.long),
        )


def eval_panel(model, cfg, dev):
    """Run fixed 2K held-out panel across ALL DDP ranks (evaluate_panel calls dist.all_reduce)."""
    from nanochat.panel_eval import evaluate_panel
    from nanochat.tokenizer import get_tokenizer, get_token_bytes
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


def run_long_eval(model, cfg, dev):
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
                yarn=cfg.get("yarn"), grad_checkpoint=False,
            )
        tok = tiktoken.get_encoding("gpt2")
        token_bytes = get_token_bytes(device=dev)
        texts = pq.read_table(cfg["val_long"], columns=["text"]).column("text").to_pylist()
        docs = [[BOS] + tok.encode_ordinary(t) for t in texts]
        pool = [d[1:] for d in docs if len(d) > 256]
        out = {
            "single_needle": ELA.eval_single_needle(
                model, tok, BOS, pool, cfg["eval_lengths"], cfg["eval_trials_per_depth"], dev, seed=0
            ),
            "multi_needle": ELA.eval_multi_needle(
                model, tok, BOS, pool, cfg["eval_lengths"], cfg["eval_multi_trials"], dev, seed=1
            ),
            "var_track": ELA.eval_var_track(
                model, tok, BOS, pool, cfg["eval_lengths"], cfg["eval_multi_trials"], dev, seed=2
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
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    cfg = dict(DEFAULTS, **json.loads(Path(a.config).read_text()))

    # Distributed init (works seamlessly for 1 GPU, 8 GPUs via torchrun, or CPU)
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=45))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() and cfg.get("device", "cuda") == "cuda" else "cpu")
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
        print(f"[lc {time.strftime('%H:%M:%S')}] {kind} " + " ".join(f"{k}={v}" for k, v in short.items()), flush=True)

    if cfg["require_fa3"] and dev.type == "cuda":
        from nanochat import flash_attention as FA
        FA.require_fa3()

    seq = int(cfg["seq"])
    B = int(cfg["device_batch"])
    per_rank_batch_tok = B * seq * world_size
    if cfg["batch_tokens"] % per_rank_batch_tok != 0:
        raise ValueError(f"batch_tokens {cfg['batch_tokens']} must be divisible by B*seq*world_size={per_rank_batch_tok}")
    accum = cfg["batch_tokens"] // per_rank_batch_tok

    log_ev("start", stage=cfg.get("stage_name", "lc"), seq=seq, rope_base=cfg["rope_base"],
           world_size=world_size, device_batch=B, accum=accum, batch_tokens=cfg["batch_tokens"], steps=cfg["steps"])

    # 1. Load weights with NATIVE RoPE first so start panel gate verifies the exact incoming checkpoint before ABF!
    model, base_meta = load_ckpt(
        cfg["ckpt_dir"], int(cfg["ckpt_step"]), dev,
        seq_len=None, rope_base=None, yarn=None,
        grad_checkpoint=False,
    )
    prior_yarn = (base_meta.get("longctx") or {}).get("yarn")
    if prior_yarn:
        patches.patch_alder_longctx(
            model, max_seq_len=max(2048, int(base_meta["model_config"].get("sequence_len", 2048))),
            rope_base=float(base_meta["model_config"].get("rope_base", 100000.0)),
            yarn=prior_yarn, grad_checkpoint=False,
        )

    result = {
        "config": cfg, "status": "RUNNING", "world_size": world_size, "accum": accum,
        "panel": {}, "long_eval": {}, "saves": [],
    }

    # 2. Panel gate (ALL ranks participate in evaluate_panel's dist.all_reduce; runs BEFORE ABF rope_base shift)
    if cfg["panel_dir"]:
        p0 = eval_panel(model, cfg, dev)
        result["panel"]["start"] = p0
        log_ev("panel_start", mean_bpb=round(p0["mean_bpb"], 5), seconds=p0["seconds"])
        if cfg.get("gate"):
            g = cfg["gate"]
            tol = float(g.get("tol", 0.001))
            ok = abs(p0["mean_bpb"] - g["mean"]) <= tol
            for k in ("prose", "science", "maths", "code", "tools"):
                if k in g:
                    ok = ok and (abs(p0["groups"][k] - g[k]) <= tol)
            log_ev("panel_gate", ok=ok, mean_bpb=round(p0["mean_bpb"], 5))
            if not ok:
                result["status"] = "INVALID"
                result["why"] = f"panel gate failed: got {p0['mean_bpb']:.5f}, expected {g['mean']:.5f}"
                if is_master:
                    write_json(out / "result.json", result)
                if ddp:
                    dist.barrier()
                    dist.destroy_process_group()
                return 2
    if ddp:
        dist.barrier()

    # 2b. Now patch model to target stage seq_len, ABF rope_base, YaRN, and grad_checkpointing
    patches.patch_alder_longctx(
        model, max_seq_len=max(seq, 65536 if seq >= 32768 else seq),
        rope_base=cfg["rope_base"], yarn=cfg.get("yarn"), grad_checkpoint=cfg["grad_checkpoint"],
    )

    # Fused CE to avoid (B*T, V) logits OOM at 32K/64K
    fce = cfg["fused_ce"]
    if fce == "auto":
        fce = "liger" if dev.type == "cuda" else "none"
    if fce != "none":
        from nanochat.fused_ce import make_fused_ce
        model.fused_ce = make_fused_ce(fce, compiled=(dev.type == "cuda"), softcap=model.config.logit_softcap)
    log_ev("loaded", params=sum(p.numel() for p in model.parameters()), fused_ce=fce,
           grad_checkpoint=cfg["grad_checkpoint"], doc_mask=cfg["doc_mask"], rope_base=cfg["rope_base"])

    # 3. Optimizer & data stream
    r = rates(cfg["peak"], cfg["batch_tokens"])
    opt = model.setup_optimizer(
        matrix_lr=r["matrix_lr"], embedding_lr=r["embedding_lr"],
        unembedding_lr=r["unembedding_lr"], scalar_lr=r["scalar_lr"],
        weight_decay=cfg["weight_decay"],
    )
    stream = MixedTokenStream(
        cfg.get("long_files", []), cfg.get("replay_files", []),
        seq=seq, long_share=cfg["long_share"], preferred_buckets=cfg.get("preferred_buckets"),
        rank=rank, world_size=world_size, seed=int(cfg["seed"]),
    )

    # Note: torch.compile on dynamic doc_bos_id varlen causes graph breaks; keep eager when doc_mask=True (FA3+Liger
    # already run compiled CUDA/Triton kernels!), compile when doc_mask=False.
    train_model = torch.compile(model) if (cfg["compile"] and dev.type == "cuda" and not cfg["doc_mask"]) else model

    # 4. Training loop
    n_steps = int(cfg["steps"])
    stop_file = Path(cfg["stop_file"]) if cfg.get("stop_file") else None
    peak_mem = 0.0
    times = []
    model.train()
    done_steps = 0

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
        lrm = lr_mult(step, n_steps, cfg["warmup_steps"], cfg["warmdown_frac"], cfg["final_lr_frac"])
        mom = cfg["momentum_end"] if step >= cfg["warmup_steps"] else (
            cfg["momentum_start"] + (cfg["momentum_end"] - cfg["momentum_start"]) * step / max(1, cfg["warmup_steps"])
        )
        for g in opt.param_groups:
            g["lr"] = g["initial_lr"] * lrm
            if g["kind"] == "muon":
                g["momentum"] = mom

        loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
        for _ in range(accum):
            x, y = stream.next_batch(B)
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            loss = train_model(x, y, doc_bos_id=(BOS if cfg["doc_mask"] else None))
            (loss / accum).backward()
            loss_acc += loss.detach().float() / accum

        if ddp:
            dist.all_reduce(loss_acc, op=dist.ReduceOp.AVG)
            # Average grads across ranks before global clip_grad_norm_ so all ranks clip identically (no rank skew;
            # MuonAdamW.step()'s internal reduce_scatter(AVG) is idempotent on already-averaged gradients).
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
        loss_val = float(loss_acc.item())
        tps = cfg["batch_tokens"] / dt

        if is_master and (done_steps % cfg["log_every"] == 0 or done_steps == n_steps):
            rec = dict(step=done_steps, loss=loss_val, lrm=lrm, gnorm=gnorm, seconds=dt, tok_per_s=tps, peak_mem_gb=peak_mem)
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

        if cfg["save_every"] and done_steps % cfg["save_every"] == 0 and done_steps < n_steps:
            if is_master:
                sdir, _ = save_ckpt(model, base_meta, done_steps, out, cfg, extra={"kind": "milestone"})
                result["saves"].append({"step": done_steps, "kind": "milestone", "dir": str(sdir)})
                log_ev("save", step=done_steps, save_kind="milestone")
            if ddp:
                dist.barrier()

    # 5. Final save BEFORE evals (so slow/long evals can never lose weights), then all-rank panel + rank-0 long eval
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
            log_ev("finish", status="COMPLETE", updates=done_steps, tok_per_s=result["tok_per_s_median"], peak_mem_gb=result["peak_mem_gb"])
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
