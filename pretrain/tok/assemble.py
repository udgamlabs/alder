"""Assemble a final tokenizer directory and verify it.

  python tok/assemble.py t1 --stage1 S1_DIR --out T1_DIR [--heldout DIR]
  python tok/assemble.py t2 --stage1 S1_DIR --stage2 S2_DIR --out T2_DIR [--heldout DIR]

Output: OUT/tokenizer.json, a standard Hugging Face file that the stock `tokenizers` library loads and runs
unchanged: BPE model (ignore_merges false, no byte fallback, no unk) with the stage-1 merges cut at t followed by
the superword merges, pre-tokenizer P2 (T2) or P1 (T1) = Split(regex, isolated) + ByteLevel(no prefix space, no
regex), ByteLevel decoder, no normalizer, no post-processor, the 26 reserved pieces as special added tokens at
ids 0-25. Why the stock library is exact here: HF BPE applies, inside each pre-token, the lowest-rank merge first
(leftmost on ties), which for merge lists built in order is the same as applying merges one by one in order; and
P2 chunks are joins of P1 pieces at places no stage-1 merge can cross (common.py), so stage-1 merges act on a
chunk exactly as on its P1 pieces. verify() checks this on real text instead of trusting the argument.

verify(): (1) vocabulary size exact; (2) every reserved piece encodes to exactly one id, alone and inside text;
(3) digits: every piece whose bytes hold a digit is that single digit character; (4) decode(encode(x)) == x on
every held-out row and on a list of awkward strings (tabs, CRLF, emoji with joiners, Sinhala, Devanagari, Tamil,
Arabic, CJK, combining marks, zero-width and odd spaces, control bytes, the metaspace and byte-level marker
characters, reserved pieces in text); (5) T2 only: on a sample of held-out text, the assembled encoding equals
the stage-1 encoding (P1, cut at t) followed by the superword merges applied in order inside each P2 chunk, and no
stage-1 piece crosses a chunk edge. Writes OUT/verify.json.
"""
import argparse
import json
import os

import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (RESERVED, pretok_json, make_pretok, split_reserved, bl_to_bytes, is_digit_char, dump, log,  # noqa: E402
                    token_raw_bytes)
from superword import truncate_stage1  # noqa: E402

ODD = [
    "Tab\tseparated\tvalues\r\nCRLF line\r\nlast\r",
    "emoji 👍🏽 family 👨‍👩‍👧 flag 🇮🇳 keycap 1️⃣ face 😀",
    "Sinhala: ශ්‍රී ලංකාව සිංහල භාෂාව",
    "Hindi: हिन्दी में 123 और ४५६ लिखा है।",
    "Tamil: தமிழ் நாடு; Bengali: বাংলা ভাষা; Telugu: తెలుగు",
    "Arabic: العربية ١٢٣ ← right to left",
    "CJK: 你好，世界。日本語のテキスト、한국어",
    "combining: é ä Z̵̶ ộ",
    "zero width: a​b‌c‍d﻿e⁠f",
    "odd spaces: x y　z w   v",
    "line sep para end\x0bvt\x0cff\x85nel",
    "control \x00\x01\x1f\x7f bytes",
    "metaspace ▁ char and Ġ char and Ċ char",
    "  leading and trailing spaces  ",
    "\n\n\nnewlines only\n\n",
    "code:\n\tdef f(x):\n\t\treturn x  # ok\n    if x == 10_000: pass\n",
    "mixed <|user|>special<|end|> inside",
    "<|bos|><|user|>What is 12*3?<|end|>\n<|assistant|>36<|end|>",
    "unknown <|r99|> and <|bos| broken <||> pieces",
    "\U0001F600\U0010FFFF private use  \U000e0041",
    "math ½ ² ∑ x₁ Ⅻ ³⁄₄ 10⁻³",
    "accented naïve café façade Ångström",
    "a.,b x  y '  ' \"\" ... !!! ?!",
    "x" * 300 + " " + "the " * 200,
]


def _merges(tj):
    return [m.split(" ") if isinstance(m, str) else list(m) for m in tj["model"]["merges"]]


def _base(tj, which):
    tj = json.loads(json.dumps(tj))
    tj["normalizer"] = None
    tj["post_processor"] = None
    tj["pre_tokenizer"] = pretok_json(which)
    tj["decoder"] = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    tj["truncation"] = None
    tj["padding"] = None
    m = tj["model"]
    m.update(dropout=None, unk_token=None, continuing_subword_prefix=None, end_of_word_suffix=None, fuse_unk=False,
             byte_fallback=False, ignore_merges=False)
    m["merges"] = _merges(tj)
    return tj


def build_t1(stage1_dir, out):
    tj = _base(json.load(open(os.path.join(stage1_dir, "tokenizer.json"), encoding="utf-8")), "P1")
    os.makedirs(out, exist_ok=True)
    dump(tj, os.path.join(out, "tokenizer.json"))
    return dict(kind="T1-bpe", vocab=len(tj["model"]["vocab"]), merges=len(tj["model"]["merges"]))


def build_t2(stage1_dir, stage2_dir, out):
    tj = json.load(open(os.path.join(stage1_dir, "tokenizer.json"), encoding="utf-8"))
    s2 = json.load(open(os.path.join(stage2_dir, "stage2.json"), encoding="utf-8"))
    t = s2["t"]
    tj = _base(truncate_stage1(tj, t), "P2")
    v = tj["model"]["vocab"]
    for i, s in enumerate(s2["new_tokens"]):
        assert s not in v, f"duplicate piece {s!r}"
        v[s] = t + i
    tj["model"]["merges"] = tj["model"]["merges"] + [list(m) for m in s2["merges"]]
    os.makedirs(out, exist_ok=True)
    dump(tj, os.path.join(out, "tokenizer.json"))
    return dict(kind="T2-superword", t=t, vocab=len(v), merges=len(tj["model"]["merges"]), superword_merges=len(s2["merges"]))


def _apply(ids, rank):
    """Apply merges in rank order: repeatedly merge every left-to-right occurrence of the lowest-rank pair."""
    ids = list(ids)
    while len(ids) > 1:
        best = None
        for i in range(len(ids) - 1):
            r = rank.get((ids[i], ids[i + 1]))
            if r is not None and (best is None or r[0] < best[0]):
                best = r + ((ids[i], ids[i + 1]),)
        if best is None:
            break
        _, new, (a, b) = best
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                out.append(new)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def verify(tok_dir, heldout=None, expect_vocab=None, stage1_dir=None, t=None, equiv_bytes=2_000_000, extra_texts=None):
    """heldout: {name: [texts]}. Returns the report dict (also written to tok_dir/verify.json)."""
    from tokenizers import Tokenizer
    t0 = time.time()
    path = os.path.join(tok_dir, "tokenizer.json")
    tk = Tokenizer.from_file(path)
    tj = json.load(open(path, encoding="utf-8"))
    rep = {"tokenizer": tok_dir, "checks": {}, "problems": []}
    n = tk.get_vocab_size(with_added_tokens=True)
    rep["vocab_size"] = n
    if expect_vocab is not None and n != expect_vocab:
        rep["problems"].append(f"vocab size {n} != {expect_vocab}")
    rep["checks"]["vocab_exact"] = expect_vocab is None or n == expect_vocab
    # reserved pieces
    bad = []
    for r in RESERVED:
        i = tk.token_to_id(r)
        a = tk.encode(r, add_special_tokens=False).ids
        b = tk.encode("x" + r + "y z", add_special_tokens=False).ids
        if i is None or a != [i] or b.count(i) != 1 or tk.decode(b, skip_special_tokens=False) != "x" + r + "y z":
            bad.append(r)
    rep["checks"]["reserved_single"] = not bad
    if bad:
        rep["problems"].append(f"reserved pieces not single: {bad}")
    # digits
    raw, kind, special = token_raw_bytes(tj)
    dbad = []
    for i, b in enumerate(raw):
        if b is None:
            continue
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:
            if any(0x30 <= x <= 0x39 for x in b) and len(b) > 1:
                dbad.append(i)
            continue
        if len(s) > 1 and any(is_digit_char(c) for c in s):
            dbad.append(i)
    rep["checks"]["digits_single"] = not dbad
    rep["digit_pieces_bad"] = [raw[i].decode("utf-8", "replace") for i in dbad[:20]]
    if dbad:
        rep["problems"].append(f"{len(dbad)} pieces join a digit with something else, e.g. {rep['digit_pieces_bad'][:5]}")
    # round trip
    rt = {}
    sets = dict(heldout or {})
    sets["odd_strings"] = ODD + list(extra_texts or [])
    for name, texts in sets.items():
        fails, nb = [], 0
        for k in range(0, len(texts), 2000):
            batch = texts[k:k + 2000]
            enc = tk.encode_batch(batch, add_special_tokens=False)
            dec = tk.decode_batch([e.ids for e in enc], skip_special_tokens=False)
            for x, y in zip(batch, dec):
                nb += len(x.encode("utf-8"))
                if x != y:
                    fails.append(repr(x[:80]))
        rt[name] = dict(rows=len(texts), mb=round(nb / 1e6, 3), failures=len(fails), examples=fails[:3])
        if fails:
            rep["problems"].append(f"round trip failed on {len(fails)} of {len(texts)} rows of {name}")
    rep["round_trip"] = rt
    rep["checks"]["round_trip_exact"] = all(v["failures"] == 0 for v in rt.values())
    # equivalence (T2)
    if stage1_dir and t:
        rep["equivalence"] = equivalence(tk, tj, stage1_dir, t, sets, equiv_bytes)
        rep["checks"]["equivalence"] = rep["equivalence"]["mismatches"] == 0 and rep["equivalence"]["straddles"] == 0
        if not rep["checks"]["equivalence"]:
            rep["problems"].append(f"equivalence: {rep['equivalence']['mismatches']} mismatching parts, "
                                   f"{rep['equivalence']['straddles']} stage-1 pieces crossing a chunk edge")
    rep["ok"] = not rep["problems"]
    rep["seconds"] = round(time.time() - t0, 1)
    dump(rep, os.path.join(tok_dir, "verify.json"))
    return rep


def equivalence(tk, tj, stage1_dir, t, sets, max_bytes):
    from tokenizers import Tokenizer
    s1j = _base(truncate_stage1(json.load(open(os.path.join(stage1_dir, "tokenizer.json"), encoding="utf-8")), t), "P1")
    s1 = Tokenizer.from_str(json.dumps(s1j))
    v = tj["model"]["vocab"]
    merges = _merges(tj)[len(s1j["model"]["merges"]):]
    rank = {(v[a], v[b]): (r, v[a + b]) for r, (a, b) in enumerate(merges)}
    s1len = {i: len(bl_to_bytes(s)) for s, i in s1j["model"]["vocab"].items() if s not in RESERVED}
    p2 = make_pretok("P2")
    parts, nb = [], 0
    for name, texts in sets.items():
        budget = max_bytes if name != "odd_strings" else 10 ** 9
        used = 0
        for x in texts:
            for p in split_reserved(x):
                parts.append(p)
                used += len(p.encode("utf-8"))
            if used >= budget:
                break
        nb += used
    mism, straddle, ex = 0, 0, []
    for p in parts:
        ids1 = s1.encode(p, add_special_tokens=False).ids
        chunks = [len(bl_to_bytes(c)) for c, _ in p2.pre_tokenize_str(p)]
        out, j, ok = [], 0, True
        for clen in chunks:
            grp, got = [], 0
            while got < clen and j < len(ids1):
                grp.append(ids1[j])
                got += s1len[ids1[j]]
                j += 1
            if got != clen:
                ok = False
                break
            out.extend(_apply(grp, rank))
        if not ok:
            straddle += 1
            if len(ex) < 3:
                ex.append(("straddle", p[:80]))
            continue
        fin = tk.encode(p, add_special_tokens=False).ids
        if fin != out:
            mism += 1
            if len(ex) < 3:
                ex.append(("mismatch", p[:80]))
    return dict(parts=len(parts), mb=round(nb / 1e6, 3), mismatches=mism, straddles=straddle, examples=ex)


def load_heldout(d, max_mb=None):
    """{web, code, worked: [texts]} from DIR/{web,code,worked}.parquet (optionally the first max_mb of each)."""
    import pyarrow.parquet as pq
    out = {}
    for k in ("web", "code", "worked"):
        p = os.path.join(d, f"{k}.parquet")
        if not os.path.exists(p):
            continue
        texts, nb = [], 0
        for x in pq.read_table(p, columns=["text"]).column(0).to_pylist():
            if not isinstance(x, str):
                continue
            texts.append(x)
            nb += len(x.encode("utf-8"))
            if max_mb and nb >= max_mb * 1e6:
                break
        out[k] = texts
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["t1", "t2"])
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--stage2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--heldout")
    ap.add_argument("--vocab", type=int, default=65536)
    a = ap.parse_args()
    if a.arm == "t1":
        info = build_t1(a.stage1, a.out)
        t = None
    else:
        info = build_t2(a.stage1, a.stage2, a.out)
        t = info["t"]
    ho = load_heldout(a.heldout) if a.heldout else {}
    rep = verify(a.out, ho, a.vocab, a.stage1 if t else None, t)
    log(built=info, ok=rep["ok"], problems=rep["problems"])
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
