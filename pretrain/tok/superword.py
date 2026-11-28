"""Stage 2 of SuperBPE (superwords), written here because the official trainer needs a patched Rust build of
`tokenizers` that cannot be installed on kit machines (no pip, no cargo).

  python tok/superword.py count --sample SAMPLE_DIR --frac 0.33 --out CHUNKS.parquet
  python tok/superword.py train --stage1 S1_DIR --chunks CHUNKS.parquet --t 56000 --vocab 65536 --out S2_DIR

What it does
1. count: every sample document is split at reserved pieces and cut by the P2 pre-tokenizer (common.py) into
   chunks: runs of words joined by single spaces and letter->punctuation joins, never across digits, newlines,
   tabs or other whitespace, never across a reserved piece. Identical chunks are counted once with a weight.
2. train: each distinct chunk is encoded with the stage-1 tokenizer cut at t pieces (the first t-26-256 merges);
   then BPE merging continues on these token sequences, where a merge may now join pieces across the spaces inside
   a chunk, until the final vocabulary size. Rules for a new merge (a, b):
     - the new piece may hold at most --max-words words (runs of non-space bytes; default 4, as in the paper);
     - the new piece's bytes must not already be a piece (such merges add nothing to the vocabulary; skipping them
       keeps exactly one new id per merge);
     - pairs are counted over all adjacent positions (overlapping pairs too, as HF and the paper do); the best is
       the highest weighted count, ties broken by the smaller (a, b) id pair; merges are applied left to right.
   Digits, newlines and reserved pieces cannot be joined because they never sit inside a chunk.

Algorithm (fast_bpe): exact incremental BPE, not an approximation. Positions live in flat numpy arrays (token id,
next, previous, weight); old pairs (both pieces from stage 1) are indexed once by a sort; their counts can only
fall, so a list sorted by initial count plus a lazy heap finds the best pair; pairs that involve a new piece are
counted in a dict and found through a position list per new piece. Each merge updates only the positions it
touches, all vectorised in numpy. reference_bpe is the plain re-count-everything version; tests check both give
the same merge list.
"""
import argparse
import heapq
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RESERVED, split_reserved, make_pretok, bl_to_bytes, bytes_to_bl, n_words, dump, log,  # noqa: E402
                    cpus)

M32 = (1 << 32) - 1


# ------------------------------------------------------------------------------------------- chunks
_PRE = None


def _init_worker():
    global _PRE
    _PRE = make_pretok("P2")


def _count_batch(texts):
    c = Counter()
    for t in texts:
        for part in split_reserved(t):
            c.update(s for s, _ in _PRE.pre_tokenize_str(part))
    return c


def count_chunks(texts, workers=None, batch_docs=500):
    """Counter of P2 chunks (byte-level strings) over an iterable of documents, in `workers` processes."""
    from multiprocessing import Pool
    total = Counter()
    nbytes = 0

    def batches():
        nonlocal nbytes
        b = []
        for t in texts:
            b.append(t)
            nbytes += len(t.encode("utf-8"))
            if len(b) >= batch_docs:
                yield b
                b = []
        if b:
            yield b
    w = workers or cpus()
    if w <= 1:
        _init_worker()
        for b in batches():
            total.update(_count_batch(b))
    else:
        with Pool(w, initializer=_init_worker) as pool:
            for c in pool.imap_unordered(_count_batch, batches(), chunksize=1):
                total.update(c)
    return total, nbytes


def save_chunks(counter, path, meta=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    keys = list(counter.keys())
    tbl = pa.table({"chunk": keys, "count": pa.array([counter[k] for k in keys], type=pa.int64())})
    pq.write_table(tbl, path + ".tmp", compression="zstd")
    os.replace(path + ".tmp", path)


def load_chunks(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    return t.column("chunk").to_pylist(), t.column("count").to_numpy()


# ------------------------------------------------------------------------------------------- stage 1 at t
def truncate_stage1(tj, t):
    """Stage-1 tokenizer JSON cut to its first t pieces (ids < t; merges = the prefix that builds them)."""
    import copy
    vocab = tj["model"]["vocab"]
    merges = [m.split(" ") if isinstance(m, str) else list(m) for m in tj["model"]["merges"]]
    keep = []
    for a, b in merges:
        if vocab[a + b] >= t:
            break
        keep.append([a, b])
    nv = {s: i for s, i in vocab.items() if i < t}
    if len(nv) != t or sorted(nv.values()) != list(range(t)):
        raise ValueError(f"stage-1 ids below {t} are not contiguous ({len(nv)} pieces)")
    out = copy.deepcopy(tj)
    out["model"]["vocab"] = nv
    out["model"]["merges"] = keep
    out["added_tokens"] = [x for x in out["added_tokens"] if x["id"] < t]
    return out


def encode_chunks(chunks, counts, tj_t, batch=20000):
    """Stage-1 (cut at t) encoding of every distinct chunk -> (ids int32 with -1 after each chunk, weights int32).
    Chunks of a single piece hold no pair and are dropped. Uses HF BPE (Rust, all cores) on chunks joined by a
    newline added token (byte-level chunk strings never contain a raw newline)."""
    import numpy as np
    from tokenizers import Tokenizer, models
    vocab = tj_t["model"]["vocab"]
    t = len(vocab)
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[tuple(m) for m in tj_t["model"]["merges"]], unk_token=None,
                              byte_fallback=False, ignore_merges=False))
    tk.add_special_tokens(["\n"])
    sep = tk.token_to_id("\n")
    assert sep == t, (sep, t)
    ids_parts, w_parts = [], []
    n_tokens = 0
    counts = np.asarray(counts, dtype=np.int64)
    strs = ["\n".join(chunks[i:i + batch]) + "\n" for i in range(0, len(chunks), batch)]
    for bi, enc in enumerate(tk.encode_batch(strs, add_special_tokens=False)):
        arr = np.array(enc.ids, dtype=np.int32)
        sep_pos = np.flatnonzero(arr == sep)
        cnt = counts[bi * batch: bi * batch + len(sep_pos)]
        assert len(sep_pos) == len(cnt), "chunk count mismatch (a chunk contained a raw newline?)"
        starts = np.r_[0, sep_pos[:-1] + 1]
        lens = sep_pos - starts
        n_tokens += int((lens * cnt).sum())
        per_pos_len = np.repeat(lens, lens + 1)
        per_pos_w = np.repeat(cnt, lens + 1)
        keep = per_pos_len >= 2
        a = arr[keep]
        a[a == sep] = -1
        ids_parts.append(a)
        w_parts.append(np.where(a >= 0, per_pos_w[keep], 0).astype(np.int32))
    ids = np.concatenate(ids_parts) if ids_parts else np.zeros(0, np.int32)
    w = np.concatenate(w_parts) if w_parts else np.zeros(0, np.int32)
    return ids, w, n_tokens


def stage1_token_bytes(tj_t):
    t = len(tj_t["model"]["vocab"])
    tb = [None] * t
    for s, i in tj_t["model"]["vocab"].items():
        tb[i] = bl_to_bytes(s) if s not in RESERVED else ("\x00SPECIAL%d" % i).encode()
    return tb


# ------------------------------------------------------------------------------------------- BPE: rules
class Rules:
    def __init__(self, tok_bytes, max_words):
        self.tb = list(tok_bytes)
        self.nw = [n_words(b) for b in self.tb]
        self.sns = [len(b) > 0 and b[0] != 0x20 for b in self.tb]
        self.ens = [len(b) > 0 and b[-1] != 0x20 for b in self.tb]
        self.vs = set(self.tb)
        self.max_words = max_words

    def allowed(self, a, b):
        if self.nw[a] + self.nw[b] - (1 if (self.ens[a] and self.sns[b]) else 0) > self.max_words:
            return False
        return (self.tb[a] + self.tb[b]) not in self.vs

    def add(self, a, b):
        nb = self.tb[a] + self.tb[b]
        self.tb.append(nb)
        self.nw.append(self.nw[a] + self.nw[b] - (1 if (self.ens[a] and self.sns[b]) else 0))
        self.sns.append(self.sns[a] if self.tb[a] else self.sns[b])
        self.ens.append(self.ens[b] if self.tb[b] else self.ens[a])
        self.vs.add(nb)
        return len(self.tb) - 1


# ------------------------------------------------------------------------------------------- BPE: reference
def reference_bpe(words, tok_bytes, n_merges, max_words=4, min_count=2):
    """Exact, slow: re-count every pair after every merge. words = [(list of ids, weight)]."""
    words = [(list(ws), wt) for ws, wt in words]
    R = Rules(tok_bytes, max_words)
    merges = []
    while len(merges) < n_merges:
        counts = {}
        for ws, wt in words:
            for i in range(len(ws) - 1):
                k = (ws[i] << 32) | ws[i + 1]
                counts[k] = counts.get(k, 0) + wt
        best = None
        for k, c in counts.items():
            if c < min_count or not R.allowed(k >> 32, k & M32):
                continue
            if best is None or (-c, k) < best:
                best = (-c, k)
        if best is None:
            break
        a, b = best[1] >> 32, best[1] & M32
        new = R.add(a, b)
        merges.append((a, b, -best[0]))
        for ws, _ in words:
            i = 0
            while i < len(ws) - 1:
                if ws[i] == a and ws[i + 1] == b:
                    ws[i:i + 2] = [new]
                i += 1
    return merges, R


# ------------------------------------------------------------------------------------------- BPE: fast, exact
def fast_bpe(ids, w, tok_bytes, n_merges, max_words=4, min_count=2, progress=None, every=500):
    """Exact incremental BPE on a flat id array (-1 = chunk end) with per-position weights. See module doc."""
    import numpy as np
    ids = np.array(ids, dtype=np.int32)
    w = np.asarray(w, dtype=np.int64)
    n = len(ids)
    V0 = len(tok_bytes)
    R = Rules(tok_bytes, max_words)
    merges = []
    if n < 2:
        return merges, R
    it = np.int32 if n < 2 ** 31 - 2 else np.int64
    nxt = np.arange(1, n + 1, dtype=it)
    nxt[-1] = -1
    prv = np.arange(-1, n - 1, dtype=it)
    p0 = np.flatnonzero((ids[:-1] >= 0) & (ids[1:] >= 0)).astype(it)
    keys = (ids[p0].astype(np.int64) << 32) | ids[p0 + 1].astype(np.int64)
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    pos_sorted = p0[order]
    del order
    del keys, p0
    if len(sk) == 0:
        return merges, R
    starts = np.r_[0, np.flatnonzero(sk[1:] != sk[:-1]) + 1]
    ends = np.r_[starts[1:], len(sk)]
    ukeys = sk[starts]
    del sk
    cnt_old = np.add.reduceat(w[pos_sorted], starts).astype(np.int64)
    init = cnt_old.copy()
    vorder = np.lexsort((ukeys, -init))
    vkeys = ukeys[vorder]
    vinit = init[vorder]
    nv = len(vkeys)
    ptr = 0
    heap = []
    cnt_new = {}
    banned = set()
    tokpos = {}
    t0 = time.time()

    def is_old(k):
        return (k >> 32) < V0 and (k & M32) < V0

    def cur(k):
        if is_old(k):
            return int(cnt_old[np.searchsorted(ukeys, k)])
        return cnt_new.get(k, 0)

    def select():
        nonlocal ptr
        while True:
            while heap:
                c, k = heap[0]
                cc = cur(k)
                if k in banned or -c != cc:
                    heapq.heappop(heap)
                    if k not in banned and cc > 0 and is_old(k):
                        heapq.heappush(heap, (-cc, k))
                    continue
                break
            while ptr < nv:
                k = int(vkeys[ptr])
                if k in banned:
                    ptr += 1
                    continue
                cc = int(cnt_old[vorder[ptr]])
                if cc != int(vinit[ptr]):
                    if cc > 0:
                        heapq.heappush(heap, (-cc, k))
                    ptr += 1
                    continue
                break
            cand = []
            if heap:
                cand.append(heap[0])
            if ptr < nv:
                cand.append((-int(vinit[ptr]), int(vkeys[ptr])))
            if not cand:
                return None, 0
            c, k = min(cand)
            if not R.allowed(k >> 32, k & M32):
                banned.add(k)
                continue
            return k, -c

    def positions(a, b):
        if a < V0 and b < V0:
            i = int(np.searchsorted(ukeys, (a << 32) | b))
            P = pos_sorted[starts[i]:ends[i]]
        else:
            la = sum(len(x) for x in tokpos[a]) if a >= V0 else None
            lb = sum(len(x) for x in tokpos[b]) if b >= V0 else None
            if lb is not None and (la is None or lb <= la):
                L = np.concatenate(tokpos[b])
                L = L[ids[L] == b]
                tokpos[b] = [L]
                P = prv[L]
                P = P[P >= 0]
                P = P[ids[P] == a]
            else:
                L = np.concatenate(tokpos[a])
                L = L[ids[L] == a]
                tokpos[a] = [L]
                nx = nxt[L]
                m = nx >= 0
                P = L[m][ids[nx[m]] == b]
            P = np.unique(P)
        P = P[ids[P] == a]
        nq = nxt[P]
        m = nq >= 0
        P = P[m]
        P = P[ids[nq[m]] == b]
        if a == b and len(P) > 1:
            chain = np.zeros(len(P), dtype=bool)
            chain[1:] = nxt[P[:-1]] == P[1:]
            idx = np.arange(len(P))
            run_start = np.maximum.accumulate(np.where(chain, 0, idx))
            P = P[(idx - run_start) % 2 == 0]
        return P

    def pair_keys(X):
        X = X[X >= 0]
        X = np.unique(X)
        X = X[ids[X] >= 0]
        nX = nxt[X]
        m = nX >= 0
        X, nX = X[m], nX[m]
        m = ids[nX] >= 0
        X, nX = X[m], nX[m]
        return (ids[X].astype(np.int64) << 32) | ids[nX].astype(np.int64), w[X]

    while len(merges) < n_merges:
        k, c = select()
        if k is None or c < min_count:
            break
        a, b = k >> 32, k & M32
        P = positions(a, b)
        Q = nxt[P]
        kR, wR = pair_keys(np.concatenate([prv[P], P, Q]))
        new = R.add(a, b)
        ids[P] = new
        ids[Q] = -2
        nq = nxt[Q]
        nxt[P] = nq
        m = nq >= 0
        prv[nq[m]] = P[m]
        kA, wA = pair_keys(np.concatenate([prv[P], P]))
        K = np.concatenate([kR, kA])
        W = np.concatenate([-wR, wA])
        uk, inv = np.unique(K, return_inverse=True)
        d = np.rint(np.bincount(inv, weights=W, minlength=len(uk))).astype(np.int64)
        nz = d != 0
        uk, d = uk[nz], d[nz]
        old = ((uk >> 32) < V0) & ((uk & M32) < V0)
        if old.any():
            ix = np.searchsorted(ukeys, uk[old])
            assert (ukeys[ix] == uk[old]).all() and (d[old] <= 0).all(), "old pair gained count"
            cnt_old[ix] += d[old]
        for kk, dd in zip(uk[~old].tolist(), d[~old].tolist()):
            v = cnt_new.get(kk, 0) + dd
            if v > 0:
                cnt_new[kk] = v
                if kk not in banned:
                    heapq.heappush(heap, (-v, kk))
            else:
                cnt_new.pop(kk, None)
        tokpos[new] = [P.copy()]
        merges.append((a, b, c))
        if progress and len(merges) % every == 0:
            progress(dict(merges=len(merges), last_count=c, heap=len(heap), new_pairs=len(cnt_new),
                          seconds=round(time.time() - t0, 1)))
    return merges, R


# ------------------------------------------------------------------------------------------- driver
def train(stage1_dir, chunks_path, t, vocab, out_dir, max_words=4, min_count=2, chunks=None):
    import json
    import numpy as np
    tj = json.load(open(os.path.join(stage1_dir, "tokenizer.json"), encoding="utf-8"))
    tj_t = truncate_stage1(tj, t)
    if chunks is None:
        chunks = load_chunks(chunks_path)
    keys, counts = chunks
    t0 = time.time()
    ids, w, n_tok = encode_chunks(keys, counts, tj_t)
    t_enc = time.time() - t0
    tb = stage1_token_bytes(tj_t)
    log(stage2="encoded", t=t, distinct_chunks=len(keys), positions=len(ids), stage1_tokens_in_sample=n_tok,
        seconds=round(t_enc, 1))
    t1 = time.time()
    merges, R = fast_bpe(ids, w, tb, vocab - t, max_words=max_words, min_count=min_count,
                         progress=lambda d: log(stage2="progress", t=t, **d))
    t_bpe = time.time() - t1
    if t + len(merges) != vocab:
        raise SystemExit(f"stage 2 at t={t} stopped at {t + len(merges)} pieces, not {vocab} (sample too small)")
    tbl = [bytes_to_bl(x) for x in R.tb]
    out = dict(t=t, vocab=vocab, max_words=max_words, min_count=min_count,
               merges=[[tbl[a], tbl[b]] for a, b, _ in merges], new_tokens=tbl[t:], counts=[c for _, _, c in merges],
               stats=dict(distinct_chunks=len(keys), chunk_occurrences=int(np.sum(counts)), positions=int(len(ids)),
                          stage1_tokens_in_sample=n_tok, encode_seconds=round(t_enc, 1), bpe_seconds=round(t_bpe, 1),
                          superword_merges=sum(1 for x in tbl[t:] if b" " in bl_to_bytes(x).lstrip(b" ")),
                          words_hist=dict(Counter(R.nw[t:]))))
    os.makedirs(out_dir, exist_ok=True)
    dump(out, os.path.join(out_dir, "stage2.json"))
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count")
    c.add_argument("--sample", required=True)
    c.add_argument("--frac", type=float, default=1.0)
    c.add_argument("--seed", type=int, default=20261113)
    c.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--stage1", required=True)
    t.add_argument("--chunks", required=True)
    t.add_argument("--t", type=int, required=True)
    t.add_argument("--vocab", type=int, default=65536)
    t.add_argument("--max-words", type=int, default=4)
    t.add_argument("--min-count", type=int, default=2)
    t.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "count":
        from train_stage1 import iter_sample
        t0 = time.time()
        cnt, nb = count_chunks(iter_sample(a.sample, frac=a.frac, seed=a.seed, parts=False))
        save_chunks(cnt, a.out)
        log(chunks=len(cnt), bytes=nb, seconds=round(time.time() - t0, 1))
    else:
        out = train(a.stage1, a.chunks, a.t, a.vocab, a.out, a.max_words, a.min_count)
        log(stage2=out["stats"])


if __name__ == "__main__":
    main()
