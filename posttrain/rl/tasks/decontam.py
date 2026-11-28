"""13-word-overlap decontamination of RL task prompts against everything we measure Alder on.

Index sources (all read-only):
  - open-answer tapes v1 and v2: the scored items (seed 9001, 500 a probe) and the worked-example pools (seed 4242, 24 a
    probe), regenerated with the frozen generators in reasoning-core/tapes (tapes.probes.make_suite, tapes.suite_v2);
  - tapes v3: jobs/aldereval1/rc/items_v3.jsonl and examples_v3.json (the frozen files scored on 23 Nov);
  - the five-subject panel: every text of jobs/aldereval1/panel/*.parquet (12 files);
  - the lab's public-benchmark index data/decontam/index_13gram_v3.npz (MMLU, ARC, HellaSwag, GSM8K test, PIQA,
    WinoGrande, OpenBookQA, CommonsenseQA, IFEval, BFCL, MATH-500), built by jobs/databuild1/decontam.py.
Hashing is that file's exactly (lower-case \\w+ words, crc32 per word, position-weighted sum mod 2^64; tested equal),
so one item can be checked against both indexes.

Rule for an RL prompt (all its message texts joined): DROP on any 13-gram shared with a tape item, a tape example or a
panel text (the strictest rule: prompts are short); DROP on 2 or more 13-grams shared with the lab's benchmark index
(its own short-document rule). Grams that occur in 3 or more distinct tape items are tape templates (rules text,
system prompts) and are not indexed, as in the lab's builder. Also DROP when the normalised user question equals a
tape item's text exactly.
"""
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

N = 13
_WORD = re.compile(r"\w+")
_rng = np.random.default_rng(0x5EED13)
MULT = (_rng.integers(1, 2**63 - 1, size=N, dtype=np.int64).astype(np.uint64) * np.uint64(2) + np.uint64(1))
COMMON_ITEMS = 3


def words(text):
    return _WORD.findall(text.lower())


def ngram_hashes(text, n=N):
    w = words(text)
    if len(w) < n:
        return np.empty(0, dtype=np.uint64)
    wh = np.fromiter((zlib.crc32(x.encode()) for x in w), dtype=np.uint64, count=len(w))
    m = len(w) - n + 1
    g = wh[0:m] * MULT[0]
    for j in range(1, n):
        g = g + wh[j:j + m] * MULT[j]
    return g


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from strings(v)


def norm(t):
    return " ".join(words(t))


class TapeIndex:
    def __init__(self, core, panel_dir=None, lab_index=None, log=print):
        core = Path(core)
        sys.path.insert(0, str(core))
        self.counts = {}
        texts = []                          # (source, item key, text)
        from tapes.probes import make_suite
        from tapes.suite_v2 import SUITE_V2
        for name, suite in (("v1", None), ("v2", SUITE_V2)):
            for seed, n, what in ((9001, 500, "items"), (4242, 24, "examples")):
                for probe, its in make_suite(seed, n, suite).items():
                    for it in its:
                        texts += [(f"tapes_{name}_{what}", f"{name}:{it['id']}", s) for s in strings(it)]
        rc = core / "jobs/aldereval1/rc"
        for line in (rc / "items_v3.jsonl").read_text().split("\n"):
            if not line.strip():
                continue
            it = json.loads(line)
            texts += [("tapes_v3_items", f"v3:{it['id']}", s) for s in strings(it)]
        ex = json.loads((rc / "examples_v3.json").read_text())
        for k, it in enumerate(ex["items"] if isinstance(ex["items"], list) else
                               [x for v in ex["items"].values() for x in (v if isinstance(v, list) else [v])]):
            texts += [("tapes_v3_examples", f"v3ex:{k}", s) for s in strings(it)]
        if panel_dir:
            import pyarrow.parquet as pq
            for f in sorted(Path(panel_dir).glob("*.parquet")):
                t = pq.read_table(f)
                col = "text" if "text" in t.column_names else t.column_names[0]
                for k, s in enumerate(t.column(col).to_pylist()):
                    texts.append(("panel", f"panel:{f.stem}:{k}", s or ""))
        self.exact = {norm(s) for src, _, s in texts if src.startswith("tapes") and len(words(s)) >= 5}
        keys, items, srcs = [], [], []
        names = sorted({s for s, _, _ in texts})
        for src, key, s in texts:
            g = np.unique(ngram_hashes(s))
            if g.size:
                keys.append(g)
                items.append(np.full(g.size, zlib.crc32(key.encode()), dtype=np.uint64))
                srcs.append(np.full(g.size, names.index(src), dtype=np.uint8))
            self.counts[src] = self.counts.get(src, 0) + 1
        k, it, sr = np.concatenate(keys), np.concatenate(items), np.concatenate(srcs)
        order = np.lexsort((it, k))
        k, it, sr = k[order], it[order], sr[order]
        first_pair = np.ones(k.size, bool)
        first_pair[1:] = (k[1:] != k[:-1]) | (it[1:] != it[:-1])
        k, sr = k[first_pair], sr[first_pair]
        uk, first, cnt = np.unique(k, return_index=True, return_counts=True)
        src_of = sr[first]
        templ = (cnt >= COMMON_ITEMS) & np.isin(src_of, [names.index(s) for s in names if s.startswith("tapes")])
        self.keys, self.src = uk[~templ], src_of[~templ]
        self.names = names
        self.template_grams = int(templ.sum())
        self.lab = None
        if lab_index and Path(lab_index).exists():
            z = np.load(lab_index)
            self.lab = (z["keys"], list(z["names"]))
        log(f"decontam index: {self.keys.size:,} grams from {self.counts}; {self.template_grams:,} template grams left "
            f"out; lab index {'loaded' if self.lab else 'MISSING'}")

    def check(self, text, user_texts=()):
        """(drop, reasons)."""
        reasons = []
        g = np.unique(ngram_hashes(text))
        if g.size:
            pos = np.searchsorted(self.keys, g)
            pos[pos >= self.keys.size] = 0
            hit = self.keys[pos] == g
            if hit.any():
                srcs = sorted({self.names[s] for s in self.src[pos[hit]]})
                reasons.append(f"{int(hit.sum())} shared 13-grams with {srcs}")
            if self.lab is not None:
                lk = self.lab[0]
                p2 = np.searchsorted(lk, g)
                p2[p2 >= lk.size] = 0
                h2 = int((lk[p2] == g).sum())
                if h2 >= 2:
                    reasons.append(f"{h2} shared 13-grams with the lab benchmark index")
        for u in user_texts:
            if norm(u) in self.exact:
                reasons.append("user text equals a tape text")
        return bool(reasons), reasons
