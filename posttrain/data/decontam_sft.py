"""Decontamination for the SFT rows (contract section 2), 13-word n-grams with the lab's normalisation.

Normalisation and hashing are the lab's (`udgam/decontam.py`: lowercase, \\w+ words, crc32 per word, position-
weighted 64-bit sum per 13-gram), imported from that file (staged copy on the rented machine), so every index in
the lab is comparable.

Three indexes, three rules (a row's text = every message's content and thinking, joined):
1. TAPES (built here, fresh): the open-answer tapes v1/v2 (the frozen suite: seed 9001, n 500, which v2 kept
   unchanged; and the few-shot pool: seed 4242, 24 per probe, from which the v1 and v2 examples are taken), v3
   (`jobs/aldereval1/rc/items_v3.jsonl`, 5,800 items, sha256 pinned in tapes/FROZEN_V3.json, and
   `examples_v3.json`). Item messages only, as the pretraining build did (shared scoring instructions left out).
   Rule: drop on ANY shared 13-gram; tape items shorter than 13 words are matched exactly, line by line.
2. PANEL (built here, fresh): the five-subject panel's 12 parquet files in `jobs/main-trunk/panel/`, minus
   template grams (13-grams found in 3 or more panel documents: shared tool-prompt or licence boilerplate).
   Rule: drop on >= 2 shared 13-grams (one shared 13-gram with a long web page is a quotation, not the page).
3. BENCHMARKS (the lab's prebuilt indexes): `data/decontam/index_13gram_v3.npz` (MMLU, ARC, HellaSwag, GSM8K, PIQA,
   WinoGrande, OpenBookQA, CommonsenseQA, IFEval, BFCL, MATH-500) and `reasoning-core/data/_cache/decontam_extra.npz`
   (MATH test, DROP, BoolQ, MBPP, HumanEval). Rule: the lab's (>= 2 grams for rows up to 1,500 words, else >= 3).
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

_ROLE_PREFIX = re.compile(r"(?m)^(?:System|User|Assistant|Tool(?: call| result)?):\s*")


def load_exclude_ids(path):
    """Load panel_v2/EXCLUDE_IDS.tsv (repo, doc_id, sha256) -> {repo: set(doc_ids)}."""
    p = Path(path) if path else None
    if not p or not p.exists():
        return {}
    out = {}
    with p.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            parts = line.rstrip("\r\n").split("\t")
            if i == 0 and parts and parts[0] == "repo":
                continue
            if len(parts) >= 2 and parts[0] and parts[1]:
                out.setdefault(parts[0], set()).add(parts[1])
    return out


def _lab(decontam_dir):
    if str(decontam_dir) not in sys.path:
        sys.path.insert(0, str(decontam_dir))
    import decontam  # the lab's module (udgam/decontam.py)
    return decontam


class Built:
    def __init__(self, keys, src, names, short=()):
        order = np.argsort(keys, kind="stable")
        self.keys, self.src, self.names = keys[order], src[order], list(names)
        self.short = set(short)

    def hit_grams(self, grams):
        if grams.size == 0 or self.keys.size == 0:
            return np.empty(0, np.uint64), []
        pos = np.searchsorted(self.keys, grams)
        pos[pos >= self.keys.size] = 0
        m = self.keys[pos] == grams
        if not m.any():
            return np.empty(0, np.uint64), []
        mg = np.unique(grams[m])
        srcs = sorted({self.names[s] for s in self.src[np.searchsorted(self.keys, mg)]})
        return mg, srcs


def build_tapes(rc, decontam_dir):
    """rc = reasoning-core/ (with tapes/ and the v3 items); returns (Built, stats)."""
    dc = _lab(decontam_dir)
    if str(rc) not in sys.path:
        sys.path.insert(0, str(rc))
    from tapes.plain import to_chat
    from tapes.probes import make_suite

    texts = {"tapes_v1v2": [], "tapes_shots": [], "tapes_v3": [], "tapes_v3_shots": []}
    for seed, n, name in ((9001, 500, "tapes_v1v2"), (4242, 24, "tapes_shots")):
        for group in make_suite(seed, n).values():
            for row in group:
                texts[name].append(" ".join(m["content"] for m in to_chat(row["prompt"])[1]))
    items = Path(rc) / "jobs/aldereval1/rc/items_v3.jsonl"
    pin = json.loads((Path(rc) / "tapes/FROZEN_V3.json").read_text())
    digest = hashlib.sha256(items.read_bytes()).hexdigest()
    if pin["items_v3.jsonl"] != digest:
        raise ValueError("v3 items differ from the frozen hash")
    with items.open() as f:
        for line in f:
            texts["tapes_v3"].append(" ".join(m["content"] for m in json.loads(line)["messages"]))
    ex = json.loads((Path(rc) / "jobs/aldereval1/rc/examples_v3.json").read_text())

    def strings(o):
        if isinstance(o, str):
            yield o
        elif isinstance(o, dict):
            for v in o.values():
                yield from strings(v)
        elif isinstance(o, list):
            for v in o:
                yield from strings(v)

    for s in strings(ex):
        if len(s.split()) >= 5:
            texts["tapes_v3_shots"].append(s)
    names = list(texts)
    keys, src, short, stats = [], [], set(), {}
    for i, name in enumerate(names):
        k0 = len(keys)
        for t in texts[name]:
            g, L = dc.ngram_hashes(t)
            if g.size:
                keys.extend(g.tolist())
                src.extend([i] * g.size)
            else:
                w = " ".join(dc.words(t))
                if w:
                    short.add(w)
        stats[name] = {"texts": len(texts[name]), "grams": len(keys) - k0}
    stats["short_items"] = len(short)
    stats["v3_items_sha256"] = digest
    b = Built(np.array(keys, np.uint64), np.array(src, np.uint8), names, short)
    return b, stats


def build_panel(panel_dir, decontam_dir, common_docs=3):
    """Template grams (in >= `common_docs` distinct panel documents, e.g. a tool-calling system prompt shared by
    every glaive row) are removed, as the lab's builder does for eval items: they mark a format, not a document."""
    import pyarrow.parquet as pq

    dc = _lab(decontam_dir)
    files = sorted(Path(panel_dir).glob("*.parquet"))
    keys, src, names, stats = [], [], [], {}
    for i, p in enumerate(files):
        names.append("panel:" + p.stem)
        n0 = len(keys)
        t = pq.read_table(p, columns=["text"]).column("text").to_pylist()
        for text in t:
            t_raw = text or ""
            g1, _ = dc.ngram_hashes(t_raw)
            t_stripped = _ROLE_PREFIX.sub("", t_raw)
            if t_stripped != t_raw:
                g2, _ = dc.ngram_hashes(t_stripped)
                g = np.unique(np.concatenate([g1, g2])) if (g1.size or g2.size) else g1
            else:
                g = np.unique(g1)
            keys.extend(g.tolist())
            src.extend([i] * g.size)
        stats[p.stem] = {"docs": len(t), "grams": len(keys) - n0,
                         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    keys = np.array(keys, np.uint64)
    src = np.array(src, np.uint8)
    u, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    keep = cnt[inv] < common_docs
    stats["_template_grams_removed"] = int((cnt >= common_docs).sum())
    # one entry per remaining gram
    k2, first = np.unique(keys[keep], return_index=True)
    return Built(k2, src[keep][first], names), stats


def load_npz(path):
    z = np.load(path)
    return Built(z["keys"], z["src"], z["names"])


class Checker:
    def __init__(self, tapes, panel, benches, decontam_dir):
        self.dc = _lab(decontam_dir)
        self.tapes, self.panel, self.benches = tapes, panel, benches

    def check(self, row):
        """None when clean, else (index name, sources matched)."""
        text = "\n".join(str(m.get("content") or "") + "\n" + str(m.get("thinking") or "")
                         for m in row["messages"])
        g, L = self.dc.ngram_hashes(text)
        if g.size:
            g = np.unique(g)
            mg, srcs = self.tapes.hit_grams(g)
            if mg.size >= 1:
                return "tapes", srcs
            mg, srcs = self.panel.hit_grams(g)
            if mg.size >= 2:
                return "panel", srcs
            need = 2 if L <= 1500 else 3
            for b in self.benches:
                mg, srcs = b.hit_grams(g)
                if mg.size >= need:
                    return "benchmarks", srcs
        if self.tapes.short:
            for m in row["messages"]:
                if m["role"] != "user":
                    continue
                for line in (m.get("content") or "").splitlines():
                    if len(line) < 300 and " ".join(self.dc.words(line)) in self.tapes.short:
                        return "tapes", ["short_item_exact"]
        return None
