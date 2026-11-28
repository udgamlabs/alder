"""Shared pieces for the reasoning-core tokenizers (thread 12, batch B1 arms T1 and T2).

Reserved pieces come from FORMAT.md v0. Two pre-tokenizers, both HF `Split` regexes (Oniguruma) followed by a
byte-level mapping:

P1 (stage 1, ordinary BPE; GPT-4/Llama-3 style with one change and one addition):
  - every digit is its own piece (`\\p{N}`, never grouped), so no merge can ever touch a digit;
  - combining marks (\\p{M}) count as letters, so Indic and accented text is not cut at every vowel sign.
P2 (stage 2 and the final superword tokenizer): the same pieces, except that runs of "word-like" P1 pieces are
  joined into one chunk where (and only where) no stage-1 merge can cross the join:
    - before a single ASCII space that starts the next word or punctuation run (" the", " (");
    - between a letter/mark and a following punctuation piece ("dog" + "'s", "mat" + ".", "f" + "(x").
  Chunks never contain digits, newlines, tabs or other whitespace except single spaces between words, and never
  a reserved piece (those are split out before any pre-tokenizer).
Why exactly these joins: inside a P1 piece a space is never preceded by a non-space character, and a letter is never
followed by punctuation. So no stage-1 merge (A, B) can have A ending in such a character and B starting with such a
character; stage-1 BPE run on a P2 chunk therefore gives exactly the concatenation of stage-1 BPE on its P1 pieces,
and "assembled encode" == "stage-1 encode, then the superword merges inside each chunk" (checked in assemble.py).
Joins that would break this (punctuation followed by a letter, ".," + "b"; anything after whitespace) stay split.
"""
import json
import os
import sys
import time
import unicodedata

RESERVED = ["<|bos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|call|>", "<|result|>", "<|quote|>",
            "<|cannot|>", "<|ask|>", "<|end|>"] + [f"<|r{i}|>" for i in range(16)]
BOS = "<|bos|>"

_L = r"\p{L}\p{M}"
_NW = r"[^\s\p{L}\p{N}\p{M}]"          # punctuation / symbols: not whitespace, letter, digit or mark
_CONTR = r"'(?i:[sdmt]|ll|ve|re)"
P1_REGEX = (rf"{_CONTR}|[^\r\n\p{{L}}\p{{N}}\p{{M}}]?[{_L}]+|\p{{N}}| ?{_NW}+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_START = rf"(?:{_CONTR}|[^\r\n\p{{L}}\p{{N}}\p{{M}}]?[{_L}]++| ?{_NW}++(?![\r\n]))"
_CONT = rf"(?: [{_L}]++| {_NW}++(?![\r\n])|(?<=[{_L}])(?:{_CONTR}|{_NW}[{_L}]++|{_NW}++(?![\r\n])))"
P2_REGEX = rf"{_START}{_CONT}*+|\p{{N}}| ?{_NW}+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def bytes_to_unicode():
    """GPT-2 byte -> printable char table (the one HF ByteLevel uses)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


B2U = bytes_to_unicode()
U2B = {v: k for k, v in B2U.items()}


def bl_to_bytes(s):
    """Byte-level vocab string -> raw bytes."""
    return bytes(U2B[c] for c in s)


def bytes_to_bl(b):
    return "".join(B2U[x] for x in b)


def pretok_json(which):
    """HF pre_tokenizer JSON for P1 or P2 (Split isolated + byte-level mapping, no prefix space, no regex)."""
    rx = P1_REGEX if which == "P1" else P2_REGEX
    return {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": rx}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]}


def make_pretok(which):
    from tokenizers import Regex, pre_tokenizers as pt
    rx = P1_REGEX if which == "P1" else P2_REGEX
    return pt.Sequence([pt.Split(Regex(rx), "isolated"),
                        pt.ByteLevel(add_prefix_space=False, use_regex=False, trim_offsets=False)])


_RES_SPLIT = None


def split_reserved(text):
    """Text parts between reserved pieces (the pieces themselves dropped): what the BPE trainers see."""
    global _RES_SPLIT
    if _RES_SPLIT is None:
        import re
        _RES_SPLIT = re.compile("|".join(re.escape(r) for r in RESERVED))
    return [p for p in _RES_SPLIT.split(text) if p]


def is_digit_char(c):
    return unicodedata.category(c) == "Nd" or unicodedata.category(c).startswith("N")


def token_raw_bytes(tok_json):
    """Raw bytes of every vocab id (None for added/special tokens) for byte-level and for metaspace+byte-fallback
    tokenizers (tokenizer_v1). Returns (list, kind)."""
    model = tok_json["model"]
    vocab = model["vocab"]
    n = max(vocab.values()) + 1
    for t in tok_json.get("added_tokens", []):
        n = max(n, t["id"] + 1)
    out = [None] * n
    special = {t["id"] for t in tok_json.get("added_tokens", [])}
    dec = json.dumps(tok_json.get("decoder") or {})
    kind = "bytelevel" if '"ByteLevel"' in dec else "metaspace"
    for s, i in vocab.items():
        if i in special:
            continue
        if kind == "bytelevel":
            out[i] = bl_to_bytes(s)
        elif len(s) == 6 and s.startswith("<0x") and s.endswith(">"):
            out[i] = bytes([int(s[3:5], 16)])
        else:
            out[i] = s.replace("▁", " ").encode("utf-8")
    return out, kind, special


def n_words(b):
    """Words in a byte string = maximal runs of non-space bytes (space = 0x20 only)."""
    w, prev_space = 0, True
    for x in b:
        if x == 0x20:
            prev_space = True
        else:
            if prev_space:
                w += 1
            prev_space = False
    return w


def is_superword(b):
    """A piece that spans a word boundary: a space preceded (anywhere earlier) by a non-space byte."""
    seen = False
    for x in b:
        if x != 0x20:
            seen = True
        elif seen:
            return True
    return False


def log(**kw):
    print(json.dumps({"t": time.strftime("%H:%M:%S"), **kw}, ensure_ascii=False, default=str), flush=True)


def dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def cpus():
    return int(os.environ.get("KIT_CPUS") or os.cpu_count() or 4)


def mem_gb():
    """(total, available) GB from /proc/meminfo (cgroup limit if smaller); None on macOS."""
    try:
        info = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        tot, av = info["MemTotal"] / 1e6, info.get("MemAvailable", info["MemFree"]) / 1e6
        for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            if os.path.exists(p):
                v = open(p).read().strip()
                if v.isdigit() and int(v) / 1e9 < tot:
                    tot = int(v) / 1e9
                    av = min(av, tot)
        return round(tot, 1), round(av, 1)
    except Exception:
        return None, None


if __name__ == "__main__":
    print(P1_REGEX)
    print(P2_REGEX)
    sys.exit(0)
