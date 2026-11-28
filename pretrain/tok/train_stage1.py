"""Stage 1: ordinary byte-level BPE with Hugging Face `tokenizers`, plus the text sample both stages train on.

  python tok/train_stage1.py sample --corpus CORPUS_DIR --out SAMPLE_DIR --gb 3 --seed 20261113
  python tok/train_stage1.py train  --sample SAMPLE_DIR --out TOK_DIR --vocab 65536

Sample: CORPUS_DIR is a local copy of the diet dataset (data/shard_*.parquet with a `text` column; the last shard
is validation and is never sampled). Every training shard gives the same fraction of its rows (a seeded draw per
shard and row group), so the sample spreads evenly over shards and, because the shards are shuffled across
sources, keeps each source at its diet share; per-source bytes are reported from _meta/shard_*.src.npy when
present. Documents are cut at --doc-cap characters (default 20,000) so very long PDFs do not dominate.
Train: byte-level alphabet (all 256 bytes), pre-tokenizer P1 (common.py: every digit its own piece, marks count as
letters), the 26 FORMAT v0 reserved pieces as special tokens (ids 0-25; they are split out of the text before
the trainer sees it, so no merge is learned from their spelling), no normalizer (round trip must be exact),
--vocab counts the specials. Output: TOK_DIR/tokenizer.json (standard HF file) and TOK_DIR/stage1_meta.json.
"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESERVED, split_reserved, make_pretok, dump, log, cpus  # noqa: E402


def _shard_job(args):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    i, path, frac, seed, doc_cap, out_dir, src_path, src_names = args
    pf = pq.ParquetFile(path)
    src = np.load(src_path) if src_path and os.path.exists(src_path) else None
    rng = np.random.default_rng([seed, i])
    keep, row0, per_src, nbytes, ndocs, cut = [], 0, {}, 0, 0, 0
    for g in range(pf.num_row_groups):
        col = pf.read_row_group(g, columns=["text"]).column(0).to_pylist()
        m = rng.random(len(col)) < frac
        for j in np.nonzero(m)[0]:
            t = col[j]
            if not isinstance(t, str) or not t:
                continue
            if len(t) > doc_cap:
                t, cut = t[:doc_cap], cut + 1
            keep.append(t)
            b = len(t.encode("utf-8"))
            nbytes += b
            ndocs += 1
            if src is not None and row0 + j < len(src):
                name = src_names[int(src[row0 + j])] if src_names and int(src[row0 + j]) < len(src_names) else str(int(src[row0 + j]))
                per_src[name] = per_src.get(name, 0) + b
        row0 += len(col)
    out = os.path.join(out_dir, f"sample_{i:05d}.parquet")
    pq.write_table(pa.table({"text": keep}), out + ".tmp", compression="zstd", row_group_size=2000)
    os.replace(out + ".tmp", out)
    return dict(shard=os.path.basename(path), docs=ndocs, bytes=nbytes, per_source=per_src, docs_cut=cut)


def draw_sample(corpus, out_dir, gb, seed, doc_cap=20000, workers=None):
    import json
    import pyarrow.parquet as pq
    from multiprocessing import Pool
    shards = sorted(glob.glob(os.path.join(corpus, "data", "shard_*.parquet")))
    if len(shards) < 2:
        raise SystemExit(f"CORPUS MISSING: need >= 2 data/shard_*.parquet under {corpus} (train + validation), found "
                         f"{len(shards)}; the diet build (rc-data0) has not uploaded udgamlabs/rc-diet-v0 yet")
    train = shards[:-1]
    total = 0
    for p in train:
        md = pq.ParquetFile(p).metadata
        ci = md.schema.names.index("text")
        total += sum(md.row_group(g).column(ci).total_uncompressed_size for g in range(md.num_row_groups))
    frac = min(1.0, gb * 1e9 / max(1, total))
    names = None
    mf = os.path.join(corpus, "manifest.json")
    if os.path.exists(mf):
        try:
            names = json.load(open(mf)).get("source_ids")
        except Exception:
            names = None
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(i, p, frac, seed, doc_cap, out_dir, os.path.join(corpus, "_meta", os.path.basename(p).replace(".parquet", ".src.npy")),
             names) for i, p in enumerate(train)]
    t0 = time.time()
    with Pool(min(len(jobs), workers or cpus())) as pool:
        res = pool.map(_shard_job, jobs)
    per_src = {}
    for r in res:
        for k, v in r["per_source"].items():
            per_src[k] = per_src.get(k, 0) + v
    nb = sum(r["bytes"] for r in res)
    meta = dict(corpus=corpus, train_shards=len(train), validation_shard_excluded=os.path.basename(shards[-1]),
                corpus_text_bytes_est=total, target_bytes=int(gb * 1e9), fraction=round(frac, 6), seed=seed, doc_cap=doc_cap,
                bytes=nb, docs=sum(r["docs"] for r in res), docs_cut=sum(r["docs_cut"] for r in res),
                per_source_share={k: round(v / max(1, nb), 4) for k, v in sorted(per_src.items())},
                seconds=round(time.time() - t0, 1))
    dump(meta, os.path.join(out_dir, "sample_meta.json"))
    return meta


def iter_sample(sample_dir, frac=1.0, seed=0, parts=True):
    """Texts of the sample (split at reserved pieces when parts=True); frac < 1 keeps a seeded subset of documents."""
    import numpy as np
    import pyarrow.parquet as pq
    for i, p in enumerate(sorted(glob.glob(os.path.join(sample_dir, "sample_*.parquet")))):
        rng = np.random.default_rng([seed, 7, i])
        pf = pq.ParquetFile(p)
        for g in range(pf.num_row_groups):
            col = pf.read_row_group(g, columns=["text"]).column(0).to_pylist()
            m = rng.random(len(col)) < frac if frac < 1.0 else None
            for j, t in enumerate(col):
                if m is not None and not m[j]:
                    continue
                if parts:
                    yield from split_reserved(t)
                else:
                    yield t


def train(sample_dir, out_dir, vocab, min_frequency=2, texts=None):
    from tokenizers import Tokenizer, AddedToken, decoders, models, pre_tokenizers, trainers
    tk = Tokenizer(models.BPE(unk_token=None, byte_fallback=False, ignore_merges=False))
    tk.normalizer = None
    tk.pre_tokenizer = make_pretok("P1")
    tk.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    tr = trainers.BpeTrainer(vocab_size=vocab, min_frequency=min_frequency, show_progress=False,
                             special_tokens=[AddedToken(r, special=True, normalized=False) for r in RESERVED],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    t0 = time.time()
    it = texts if texts is not None else iter_sample(sample_dir)
    tk.train_from_iterator(it, tr)
    secs = time.time() - t0
    os.makedirs(out_dir, exist_ok=True)
    tk.save(os.path.join(out_dir, "tokenizer.json"))
    n = tk.get_vocab_size(with_added_tokens=True)
    ids = [tk.token_to_id(r) for r in RESERVED]
    meta = dict(kind="stage1-bpe", vocab_size=n, vocab_target=vocab, min_frequency=min_frequency, pretokenizer="P1",
                reserved_ids=dict(zip(RESERVED, ids)), seconds=round(secs, 1), sample=sample_dir)
    dump(meta, os.path.join(out_dir, "stage1_meta.json"))
    if n != vocab:
        raise SystemExit(f"stage 1 reached {n} pieces, not {vocab}: sample too small or min_frequency too high")
    if ids != list(range(len(RESERVED))):
        raise SystemExit(f"reserved ids are not 0..{len(RESERVED) - 1}: {ids}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--corpus", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--gb", type=float, default=3.0)
    s.add_argument("--seed", type=int, default=20261113)
    s.add_argument("--doc-cap", type=int, default=20000)
    t = sub.add_parser("train")
    t.add_argument("--sample", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--vocab", type=int, default=65536)
    t.add_argument("--min-frequency", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "sample":
        log(sample=draw_sample(a.corpus, a.out, a.gb, a.seed, a.doc_cap))
    else:
        log(stage1=train(a.sample, a.out, a.vocab, a.min_frequency))


if __name__ == "__main__":
    main()
