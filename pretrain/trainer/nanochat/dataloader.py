"""
Distributed dataloaders for pretraining.

BOS-aligned bestfit:
   - Every row starts with BOS token
   - Documents packed using best-fit algorithm to minimize cropping
   - When no document fits remaining space, crops a document to fill exactly
   - 100% utilization (no padding), ~35% tokens cropped at T=2048

Compared to the original tokenizing_distributed_data_loader:
BOS-aligned loses ~35% of tokens to cropping, but ensures that
there are fewer "confusing" tokens in the train/val batches as every token can
now attend back to the BOS token and sees the full context of the document.

Fallback to the original if you have very limited data AND long documents:
https://github.com/karpathy/nanochat/blob/3c3a3d7/nanochat/dataloader.py#L78-L117
"""

import os
import torch
import pyarrow.parquet as pq

from nanochat.common import get_dist_info
from nanochat.dataset import list_parquet_files
from nanochat import udgam_loop

_LOADER_COUNT = [0]   # distinct synthetic-worksheet streams for every loader instance

def _document_batches(split, resume_state_dict, tokenizer_batch_size, data_dir=None):
    """
    Infinite iterator over document batches (list of text strings) from parquet files.

    Handles DDP sharding and approximate resume. Each yield is (text_batch, (pq_idx, rg_idx, epoch))
    where text_batch is a list of document strings, indices track position for resumption,
    and epoch counts how many times we've cycled through the dataset (starts at 1).
    """
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()

    warn_on_legacy = ddp_rank == 0 and split == "train" # rank 0 on train split will warn on legacy
    parquet_paths = list_parquet_files(data_dir=data_dir, warn_on_legacy=warn_on_legacy)
    assert len(parquet_paths) != 0, "No dataset parquet files found, did you run dataset.py?"
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]
    # every rank must own at least one row group (row groups are strided by rank), otherwise it would wait forever
    # inside a collective while the other ranks move on (NCCL timeout)
    assert any(pq.ParquetFile(p).num_row_groups > ddp_rank for p in parquet_paths), \
        f"rank {ddp_rank}: no row groups in {parquet_paths} (need > {ddp_world_size - 1} row groups per file set)"

    resume_pq_idx = resume_state_dict["pq_idx"] if resume_state_dict is not None else 0
    resume_rg_idx = resume_state_dict["rg_idx"] if resume_state_dict is not None else None
    resume_epoch = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1
    first_pass = True
    pq_idx = resume_pq_idx
    epoch = resume_epoch

    while True:  # iterate infinitely (multi-epoch)
        pq_idx = resume_pq_idx if first_pass else 0
        while pq_idx < len(parquet_paths):
            filepath = parquet_paths[pq_idx]
            pf = pq.ParquetFile(filepath)
            # Start from resume point if resuming on same file, otherwise from DDP rank
            if first_pass and (resume_rg_idx is not None) and (pq_idx == resume_pq_idx):
                base_idx = resume_rg_idx // ddp_world_size
                base_idx += 1  # advance by 1 so we don't repeat data after resuming
                rg_idx = base_idx * ddp_world_size + ddp_rank
                if rg_idx >= pf.num_row_groups:
                    pq_idx += 1
                    continue
                resume_rg_idx = None  # only do this once
            else:
                rg_idx = ddp_rank
            while rg_idx < pf.num_row_groups:
                batch = _read_docs(pf, rg_idx)
                for i in range(0, len(batch), tokenizer_batch_size):
                    yield batch[i:i+tokenizer_batch_size], (pq_idx, rg_idx, epoch)
                rg_idx += ddp_world_size
            pq_idx += 1
        first_pass = False
        epoch += 1


def _doc_column(pf):
    """reasoning-core change (j): a shard holds either a 'text' column (tokenised here, as before) or an 'ids' column
    (pre-tokenised documents, list of ints, normally starting with BOS). 'text' wins when both exist."""
    names = pf.schema_arrow.names
    if "text" in names:
        return "text"
    assert "ids" in names, f"shard has neither a 'text' nor an 'ids' column: {names}"
    return "ids"


def _read_docs(pf, rg_idx):
    """One row group's documents: str (text), list of ints (ids), or (str, spans) when the shard has a 'loss_mask'
    column and the row's list of [start_char, end_char) spans is not empty (reasoning-core change (m))."""
    col = _doc_column(pf)
    names = pf.schema_arrow.names
    # reasoning-core change (cc): NANOCHAT_LOSS_MASK=off (base_train --loss-mask off) reads the text only, so a corpus
    # that stores spans can be trained with or without them (an environment variable: loader workers inherit it).
    if col == "text" and "loss_mask" in names and os.environ.get("NANOCHAT_LOSS_MASK", "auto") != "off":
        rg = pf.read_row_group(rg_idx, columns=["text", "loss_mask"])
        texts, masks = rg.column("text").to_pylist(), rg.column("loss_mask").to_pylist()
        return [(t, m) if m else t for t, m in zip(texts, masks)]
    return pf.read_row_group(rg_idx, columns=[col]).column(col).to_pylist()


def masked_id(i):
    """reasoning-core change (m): a token whose target is excluded from the loss travels through the buffers as a
    negative id; rows are decoded when they are written (inputs get the id back, targets get -1)."""
    return -i - 2


def encode_masked(tokenizer, text, spans, bos_token):
    """[bos] + ids of text, with every token that overlaps a [start_char, end_char) span by >= 1 character stored as
    masked_id(id). Character spans of tokens: tiktoken via decode_with_offsets, HF tokenizers via their offsets."""
    if hasattr(tokenizer, "enc"):           # tiktoken (RustBPETokenizer, GPT-2)
        ids = tokenizer.enc.encode_ordinary(text)
        _, starts = tokenizer.enc.decode_with_offsets(ids)
        ends = list(starts[1:]) + [len(text)]
        tok_spans = [(a, max(b, a + 1)) for a, b in zip(starts, ends)]
    else:                                   # HF tokenizers (UdgamTokenizer)
        e = tokenizer.tok.encode(text, add_special_tokens=False)
        ids = list(e.ids)
        tok_spans = [(a, max(b, a + 1)) for a, b in e.offsets]
    cover = [0] * (len(text) + 1)           # prefix sums of masked characters
    marked = bytearray(len(text) + 1)
    for a, b in spans:
        for c in range(max(0, a), min(len(text), b)):
            marked[c] = 1
    for c in range(len(text)):
        cover[c + 1] = cover[c] + marked[c]
    out = [bos_token]
    for t, (a, b) in zip(ids, tok_spans):
        a, b = min(a, len(text)), min(b, len(text))
        out.append(masked_id(t) if b > a and cover[b] - cover[a] > 0 else t)
    return out


def decode_rows(raw):
    """Rows of (possibly masked) ids -> (ids, targets with -1 where masked)."""
    return torch.where(raw < 0, -raw - 2, raw), torch.where(raw < 0, torch.full_like(raw, -1), raw)


def _to_token_lists(tokenizer, doc_batch, bos_token, tokenizer_threads):
    if any(isinstance(d, tuple) for d in doc_batch):   # rows with a loss mask: per row, order kept
        plain = [d for d in doc_batch if isinstance(d, str)]
        enc = iter(tokenizer.encode(plain, prepend=bos_token, num_threads=tokenizer_threads)) if plain else iter(())
        return [next(enc) if isinstance(d, str) else encode_masked(tokenizer, d[0], d[1], bos_token) for d in doc_batch]
    if not doc_batch or isinstance(doc_batch[0], str):
        return tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
    # pre-tokenised rows: the builder's ids are used as they are; BOS is added only where a row lacks it
    return [list(d) if (len(d) and d[0] == bos_token) else [bos_token] + list(d) for d in doc_batch]


def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None,
    buffer_size=1000, data_dir=None
):
    """
    BOS-aligned dataloader with Best-Fit Cropping.

    Reduces token waste compared to simple greedy cropping by searching a buffer
    for documents that fit well, while maintaining 100% utilization (no padding).

    Algorithm for each row:
    1. From buffered docs, pick the LARGEST doc that fits entirely
    2. Repeat until no doc fits
    3. When nothing fits, crop a doc to fill remaining space exactly

    Key properties:
    - Every row starts with BOS
    - 100% utilization (no padding, every token is trained on)
    - Approximately 35% of all tokens are discarded due to cropping
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"

    row_capacity = T + 1
    batches = _document_batches(split, resume_state_dict, tokenizer_batch_size, data_dir=data_dir)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    pq_idx, rg_idx, epoch = 0, 0, 1
    # Udgam-Loop: program-generated arithmetic (train only) and little-endian digits (train and val)
    reverser = udgam_loop.CONFIG["reverser"]
    mixer = None
    if split == "train" and udgam_loop.CONFIG["synth_frac"] > 0:
        _LOADER_COUNT[0] += 1
        mixer = udgam_loop.SynthMixer(udgam_loop.CONFIG["synth_frac"],
                                      seed=(udgam_loop.CONFIG["seed"], get_dist_info()[1], _LOADER_COUNT[0]).__hash__())

    def refill_buffer():
        nonlocal pq_idx, rg_idx, epoch
        doc_batch, (pq_idx, rg_idx, epoch) = next(batches)
        token_lists = _to_token_lists(tokenizer, doc_batch, bos_token, tokenizer_threads)
        if mixer is not None:
            token_lists += mixer.extra_docs(sum(len(t) for t in token_lists),
                                            lambda text: tokenizer.encode(text, prepend=bos_token))
        for tokens in token_lists:
            doc_buffer.append(list(reverser(tokens)) if reverser is not None else tokens)

    # Pre-allocate buffers once: layout is [inputs (B*T) | targets (B*T)]
    # This gives us contiguous views and a single HtoD transfer
    use_cuda = device == "cuda"
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long) # for building rows without creating Python lists
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda) # staging area (CPU)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device) # on-device buffer
    cpu_inputs = cpu_buffer[:B * T].view(B, T) # a few views into these buffers just for convenience
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                # Ensure buffer has documents
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                # Find largest doc that fits entirely
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    doc_len = len(doc)
                    row_buffer[row_idx, pos:pos + doc_len] = torch.tensor(doc, dtype=torch.long)
                    pos += doc_len
                else:
                    # No doc fits - crop shortest in buffer to fill remaining and minimize waste
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining

        # Copy to pinned CPU buffer, then single HtoD transfer
        if (row_buffer < 0).any():   # reasoning-core change (m): masked targets
            cpu_inputs.copy_(decode_rows(row_buffer[:, :-1])[0])
            cpu_targets.copy_(decode_rows(row_buffer[:, 1:])[1])
        else:
            cpu_inputs.copy_(row_buffer[:, :-1])
            cpu_targets.copy_(row_buffer[:, 1:])

        state_dict = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}

        # Single HtoD copy into persistent GPU buffer and yield
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        yield inputs, targets, state_dict

def tokenizing_distributed_data_loader_bos_bestfit(*args, **kwargs):
    """Helper that omits state_dict from yields."""
    for inputs, targets, state_dict in tokenizing_distributed_data_loader_with_state_bos_bestfit(*args, **kwargs):
        yield inputs, targets


class ExactBestFitLoader:
    """reasoning-core addition (j): the same BOS-aligned best-fit packing as
    tokenizing_distributed_data_loader_with_state_bos_bestfit (from a fresh start it yields the identical batches), but
    its state is exact: snapshot() returns the read position (epoch, file, row group, offset inside the row group) and
    the document buffer, and a loader built from that snapshot continues with exactly the batches the original would
    have produced next. The default loader resumes approximately (it skips to the next row group and drops its buffer),
    so a resumed run sees different data from an uninterrupted one. base_train --exact-loader saves the snapshot and the
    already-fetched next batch beside each checkpoint (loader_<step>_rank<r>.pt).
    Not supported with the Udgam-Loop synthetic mixer or digit reversal (asserted)."""

    def __init__(self, tokenizer, B, T, split, tokenizer_threads=4, tokenizer_batch_size=128, device="cuda",
                 state=None, buffer_size=1000, data_dir=None, keep_tail=False, async_h2d=False, stage_paths=None, trace_reads=False):
        assert split in ["train", "val"]
        assert udgam_loop.CONFIG["reverser"] is None and udgam_loop.CONFIG["synth_frac"] <= 0, \
            "ExactBestFitLoader does not support digit reversal or the synthetic mixer"
        _, self.rank, _, self.world = get_dist_info()
        self.reads = [] if trace_reads else None
        self.single_pass = stage_paths is not None
        if self.single_pass:
            self.paths = stage_paths
        else:
            paths = list_parquet_files(data_dir=data_dir, warn_on_legacy=(self.rank == 0 and split == "train"))
            assert len(paths) != 0, "No dataset parquet files found"
            self.paths = paths[:-1] if split == "train" else paths[-1:]
        assert (self.single_pass and state is not None) or any(pq.ParquetFile(p).num_row_groups > self.rank for p in self.paths), \
            f"rank {self.rank}: no row groups in {self.paths} (need > {self.world - 1} row groups per file set)"
        self.tokenizer, self.B, self.T = tokenizer, B, T
        self.threads, self.tbs, self.buffer_size = tokenizer_threads, tokenizer_batch_size, buffer_size
        self.bos = tokenizer.get_bos_token_id()
        # keep_tail (opt-in, 19 Nov): when a document is cropped to fill a row, its unused tail goes back into the buffer
        # as a new piece [BOS] + tail instead of being dropped. The default (False) drops it, as nanochat and little-lm.
        # Measured drop without it: 7.8% (ClimbMix) to 22.8% (mix A) of document tokens (jobs/lmtrain0/RESULT.md).
        self.keep_tail = keep_tail
        if state is None:
            self.pos = {"epoch": 1, "pq_idx": 0, "rg_idx": self.rank, "off": 0}
            self.buffer = []
        else:
            assert state["world"] == self.world and state["rank"] == self.rank, "loader state from another world size"
            self.pos = dict(state["pos"])
            self.buffer = [list(map(int, d)) for d in state["buffer"]]
        self.last = {"pq_idx": self.pos["pq_idx"], "rg_idx": self.pos["rg_idx"], "epoch": self.pos["epoch"]}
        self._pf_cache = (None, None)
        self._rg_cache = (None, None)
        # NOTE (19 Nov): nanochat's `device == "cuda"` is False for the torch.device base_train passes, so the default
        # loaders never pin memory and every batch copy is synchronous (the CPU cannot run ahead of the GPU). That is
        # kept as the default here too. async_h2d=True: pinned host buffer, non-blocking copy, and a CUDA event that is
        # waited on before the host buffer is rewritten (the previous copy must have run). Same data either way.
        self.async_h2d = bool(async_h2d) and torch.device(device).type == "cuda"
        use_cuda = device == "cuda" or self.async_h2d
        self.row_buffer = torch.empty((B, T + 1), dtype=torch.long)
        self.cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda)
        self.gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device)
        self.use_cuda = use_cuda
        self._copy_done = None

    def _pf(self, i):
        if self._pf_cache[0] != i:
            self._pf_cache = (i, pq.ParquetFile(self.paths[i]))
        return self._pf_cache[1]

    def _next_doc_batch(self):
        """The next tokenizer batch in the default loader's order: files in order, row groups rank, rank+world, ...,
        slices of tokenizer_batch_size rows; then the next epoch from file 0."""
        p = self.pos
        while True:
            if p["pq_idx"] >= len(self.paths):
                if self.single_pass:
                    raise EOFError(f"rank {self.rank} exhausted staged data before its scheduled boundary")
                p.update(epoch=p["epoch"] + 1, pq_idx=0, rg_idx=self.rank, off=0)
                continue
            pf = self._pf(p["pq_idx"])
            if p["rg_idx"] >= pf.num_row_groups:
                p.update(pq_idx=p["pq_idx"] + 1, rg_idx=self.rank, off=0)
                continue
            key = (p["pq_idx"], p["rg_idx"])
            if self._rg_cache[0] != key:
                self._rg_cache = (key, _read_docs(pf, p["rg_idx"]))
                if self.reads is not None:
                    self.reads.append((os.path.basename(self.paths[self._pf_cache[0]]), p["rg_idx"]))
            rows = self._rg_cache[1]
            if p["off"] >= len(rows):
                p.update(rg_idx=p["rg_idx"] + self.world, off=0)
                continue
            batch = rows[p["off"]:p["off"] + self.tbs]
            self.last = {"pq_idx": p["pq_idx"], "rg_idx": p["rg_idx"], "epoch": p["epoch"]}
            p["off"] += self.tbs
            return batch

    def _refill(self):
        self.buffer.extend(_to_token_lists(self.tokenizer, self._next_doc_batch(), self.bos, self.threads))

    def __iter__(self):
        return self

    def __next__(self):
        B, T = self.B, self.T
        row_capacity = T + 1
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                while len(self.buffer) < self.buffer_size:
                    try:
                        self._refill()
                    except EOFError:
                        if not self.buffer:
                            raise
                        break  # finish packing the last documents without opening a second epoch
                remaining = row_capacity - pos
                best_idx, best_len = -1, 0
                for i, doc in enumerate(self.buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx, best_len = i, doc_len
                if best_idx >= 0:
                    doc = self.buffer.pop(best_idx)
                    self.row_buffer[row_idx, pos:pos + len(doc)] = torch.tensor(doc, dtype=torch.long)
                    pos += len(doc)
                else:
                    shortest_idx = min(range(len(self.buffer)), key=lambda i: len(self.buffer[i]))
                    doc = self.buffer.pop(shortest_idx)
                    self.row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining
                    if self.keep_tail and len(doc) - remaining > 1:
                        self.buffer.append([self.bos] + doc[remaining:])
        if self._copy_done is not None:
            self._copy_done.synchronize()   # the previous async copy has read the host buffer
        if (self.row_buffer < 0).any():   # reasoning-core change (m): masked targets
            self.cpu_buffer[:B * T].view(B, T).copy_(decode_rows(self.row_buffer[:, :-1])[0])
            self.cpu_buffer[B * T:].view(B, T).copy_(decode_rows(self.row_buffer[:, 1:])[1])
        else:
            self.cpu_buffer[:B * T].view(B, T).copy_(self.row_buffer[:, :-1])
            self.cpu_buffer[B * T:].view(B, T).copy_(self.row_buffer[:, 1:])
        self.gpu_buffer.copy_(self.cpu_buffer, non_blocking=self.use_cuda)
        if self.async_h2d:
            self._copy_done = torch.cuda.Event()
            self._copy_done.record()
        return self.gpu_buffer[:B * T].view(B, T), self.gpu_buffer[B * T:].view(B, T), self.light_state()

    def light_state(self):
        """The default loader's (pq_idx, rg_idx, epoch) of the last batch read, for logs and the checkpoint meta."""
        return dict(self.last, exact=True)

    def snapshot(self):
        import numpy as np
        return {"pos": dict(self.pos), "buffer": [np.asarray(d, dtype=np.int32) for d in self.buffer],
                "rank": self.rank, "world": self.world, "B": self.B, "T": self.T}


class StagedLoader:
    """Select files before fetching a microbatch. The trainer owns the global step."""
    def __init__(self, schedule, root, tokenizer, B, T, state=None, **kwargs):
        self.schedule = schedule
        self.root = root
        self.make = lambda paths, saved: ExactBestFitLoader(
            tokenizer, B, T, "train", stage_paths=paths, state=saved, **kwargs)
        self.index = None
        self.loader = None
        starts = [s["start"] for s in schedule]
        if not starts or starts != sorted(set(starts)) or starts[0] < 0:
            raise ValueError("stage starts must be unique and increasing")
        if state is not None:
            if state["schedule"] != schedule:
                raise ValueError("stage schedule changed since checkpoint")
            self.select(state["index"], state["loader"])

    def select(self, index, state=None):
        files = self.schedule[index]["files"]
        self.loader = self.make([os.path.join(self.root, f) for f in files], state)
        self.index = index

    def batch(self, step):
        index = next((i for i in reversed(range(len(self.schedule)))
                      if step >= self.schedule[i]["start"]), None)
        if index is None:
            raise ValueError(f"no training stage at step {step}")
        if self.index != index:
            self.select(index)
        if self.loader.reads is not None:
            self.loader.reads.clear()
        x, y, _ = next(self.loader)
        return x, y, self.light_state()

    def light_state(self):
        state = dict(self.loader.light_state(), stage=self.schedule[self.index]["name"])
        if self.loader.reads is not None:
            state["reads"] = list(self.loader.reads)
        return state

    def snapshot(self):
        return dict(index=self.index, schedule=self.schedule, loader=self.loader.snapshot())
