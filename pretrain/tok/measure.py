"""Measures for any tokenizer directory (tokenizer.json): ours (byte-level) or the lab's tokenizer_v1 (metaspace +
byte fallback).

  python tok/measure.py --tok T0=DIR --tok T1=DIR --tok T2=DIR --heldout HELDOUT_DIR --practice FILE.jsonl \
      --out measures.json --md measures.md

Per tokenizer: vocabulary size; characters and bytes per piece on held-out web, code and worked text and on a
sample of practice conversations (reserved pieces count as one piece each for our tokenizers; tokenizer_v1 spells
them out, as it would in training); pieces per typical short answer (assistant answers under 60 characters in the
worked held-out set, encoded alone); share of the vocabulary and of encoded pieces that are superwords (a piece
with a space after a non-space byte, i.e. spanning a word boundary) and the 50 most frequent superwords in the
held-out encodings; digits check (pieces holding a digit plus anything else); round trip on all sets; encoding
speed in MB/s on one thread (one `encode` call per document); embedding table size at width 512 and 2048 (one
table, bf16; double it for untied input and output tables).
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import token_raw_bytes, is_superword, is_digit_char, dump  # noqa: E402

ANS = re.compile(r"<\|assistant\|>(.*?)<\|end\|>", re.S)


def short_answers(worked, limit=60):
    out = []
    for x in worked:
        for m in ANS.finditer(x):
            s = m.group(1).strip()
            if s and len(s) < limit and "<|" not in s:
                out.append(s)
    return out


def measure(name, tok_dir, sets, speed_mb=2.0, top=50):
    from tokenizers import Tokenizer
    path = os.path.join(tok_dir, "tokenizer.json")
    tk = Tokenizer.from_file(path)
    tj = json.load(open(path, encoding="utf-8"))
    raw, kind, special = token_raw_bytes(tj)
    V = tk.get_vocab_size(with_added_tokens=True)
    sw_vocab = [i for i, b in enumerate(raw) if b is not None and is_superword(b)]
    r = dict(name=name, dir=tok_dir, kind=kind, vocab_size=V, specials=len(special),
             superword_share_of_vocab=round(len(sw_vocab) / V, 4), sets={})
    sw_use = Counter()
    tot_pieces = sw_pieces = 0
    digit_bad = 0
    for sname, texts in sets.items():
        if not texts:
            continue
        pieces = nchar = nbyte = fails = 0
        for k in range(0, len(texts), 2000):
            batch = texts[k:k + 2000]
            enc = tk.encode_batch(batch, add_special_tokens=False)
            dec = tk.decode_batch([e.ids for e in enc], skip_special_tokens=False)
            for x, e, y in zip(batch, enc, dec):
                pieces += len(e.ids)
                nchar += len(x)
                nbyte += len(x.encode("utf-8"))
                fails += x != y
                for i in e.ids:
                    b = raw[i] if i < len(raw) else None
                    if b is not None and is_superword(b):
                        sw_use[i] += 1
                        sw_pieces += 1
        tot_pieces += pieces
        r["sets"][sname] = dict(docs=len(texts), mb=round(nbyte / 1e6, 3), pieces=pieces,
                                chars_per_piece=round(nchar / max(1, pieces), 3),
                                bytes_per_piece=round(nbyte / max(1, pieces), 3), round_trip_failures=fails)
    for i, b in enumerate(raw):
        if b is None:
            continue
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(s) > 1 and any(is_digit_char(c) for c in s):
            digit_bad += 1
    r["pieces_joining_digits"] = digit_bad
    r["superword_share_of_pieces"] = round(sw_pieces / max(1, tot_pieces), 4)
    r["top_superwords"] = [[raw[i].decode("utf-8", "replace"), c] for i, c in sw_use.most_common(top)]
    ans = short_answers(sets.get("worked", []))
    if ans:
        enc = tk.encode_batch(ans, add_special_tokens=False)
        r["short_answers"] = dict(n=len(ans), pieces_per_answer=round(sum(len(e.ids) for e in enc) / len(ans), 3),
                                  chars_per_answer=round(sum(map(len, ans)) / len(ans), 2))
    sp = [x for x in (sets.get("web") or next(iter(sets.values()), []))]
    use, nb = [], 0
    for x in sp:
        use.append(x)
        nb += len(x.encode("utf-8"))
        if nb >= speed_mb * 1e6:
            break
    t0 = time.perf_counter()
    for x in use:
        tk.encode(x, add_special_tokens=False)
    dt = time.perf_counter() - t0
    r["speed_mb_per_s_one_thread"] = round(nb / 1e6 / max(dt, 1e-9), 2)
    r["speed_text_mb"] = round(nb / 1e6, 3)
    r["embedding"] = {str(d): dict(params_m=round(V * d / 1e6, 2), mb_bf16=round(V * d * 2 / 1e6, 1)) for d in (512, 2048)}
    return r


def to_md(results):
    names = [r["name"] for r in results]
    rows = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]

    def row(label, f):
        rows.append(f"| {label} | " + " | ".join(str(f(r)) for r in results) + " |")
    row("vocabulary", lambda r: f"{r['vocab_size']:,}")
    for s in ("web", "code", "worked", "practice"):
        if any(s in r["sets"] for r in results):
            row(f"chars / piece, {s}", lambda r, s=s: r["sets"].get(s, {}).get("chars_per_piece", "-"))
            row(f"bytes / piece, {s}", lambda r, s=s: r["sets"].get(s, {}).get("bytes_per_piece", "-"))
    row("pieces per short answer (<60 chars)", lambda r: r.get("short_answers", {}).get("pieces_per_answer", "-"))
    row("superwords, share of vocabulary", lambda r: f"{100 * r['superword_share_of_vocab']:.1f}%")
    row("superwords, share of pieces used", lambda r: f"{100 * r['superword_share_of_pieces']:.1f}%")
    row("pieces joining a digit with more", lambda r: r["pieces_joining_digits"])
    row("round-trip failures (all sets)", lambda r: sum(v["round_trip_failures"] for v in r["sets"].values()))
    row("encode MB/s, one thread", lambda r: r["speed_mb_per_s_one_thread"])
    row("embedding table at 512 (M params / MB bf16)", lambda r: f"{r['embedding']['512']['params_m']} / {r['embedding']['512']['mb_bf16']}")
    row("embedding table at 2048 (M params / MB bf16)", lambda r: f"{r['embedding']['2048']['params_m']} / {r['embedding']['2048']['mb_bf16']}")
    md = "\n".join(rows) + "\n"
    for r in results:
        if r["top_superwords"]:
            md += f"\n{r['name']} top superwords: " + ", ".join(f"`{s!r}` {c}" for s, c in r["top_superwords"][:50]) + "\n"
    return md


def load_practice(path, n=None):
    out = []
    if path and os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                out.append(json.loads(line)["text"])
            except Exception:
                continue
            if n and len(out) >= n:
                break
    return out


def main():
    from assemble import load_heldout
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--heldout-mb", type=float, default=None)
    ap.add_argument("--practice")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md")
    a = ap.parse_args()
    sets = load_heldout(a.heldout, a.heldout_mb)
    pr = load_practice(a.practice)
    if pr:
        sets["practice"] = pr
    res = [measure(*x.split("=", 1), sets) for x in a.tok]
    dump(res, a.out)
    md = to_md(res)
    if a.md:
        open(a.md, "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
