"""Local tests for tok/ on a few MB of made-up mixed text (written here; not training data).

  python tok/test_tok.py [--work DIR] [--mb 3]

1. P2 chunks are joins of P1 pieces at safe places only (random strings + the odd-string list).
2. stage 1 at a small vocabulary (4,096) on the fake corpus sample.
3. fast stage 2 == exact reference stage 2 (same merge list) on several small inputs, incl. repeats and ties.
4. stage 2 on the sample (t = 3,500 -> 4,096), assemble T1 and T2, all verifications.
5. measure T0 (tokenizer_v1), T1, T2.
6. export for the trainer + load through nanochat's UdgamTokenizer.
make_fake_corpus() also builds the directory layout of udgamlabs/rc-diet-v0 for the job's local run.
"""
import argparse
import itertools
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import P1_REGEX, P2_REGEX, RESERVED, dump  # noqa: E402

FUNC = "the of and to in a is that for it as with was on be by at this which from or an are not have has but".split()
SYL = ["ka", "ro", "mi", "tel", "san", "dor", "vi", "lu", "qen", "bra", "sto", "pha", "ni", "gel", "tor", "ex", "um",
       "ri", "zo", "an", "ber", "cal", "dim", "fu"]
HINDI = "भारत भाषा हिन्दी पानी किताब विद्यालय सरकार मौसम बाज़ार परिवार".split()
SOURCES = ["dclm_edu", "fineweb_edu", "stack_edu", "openmath", "reasoning_core"]


def _words(rng, n=3000):
    ws = set()
    while len(ws) < n:
        ws.add("".join(rng.choice(SYL) for _ in range(rng.randint(1, 4))))
    return sorted(ws)


def _zipf(rng, items, s=1.1):
    w = [1 / (i + 1) ** s for i in range(len(items))]
    return lambda k=1: rng.choices(items, w, k=k)


def make_text(rng, kind, words):
    pick = _zipf(rng, words)
    if kind == "web":
        out = []
        for _ in range(rng.randint(3, 12)):
            s = []
            for _ in range(rng.randint(5, 18)):
                s.append(rng.choice(FUNC) if rng.random() < 0.45 else pick()[0])
            sent = " ".join(s)
            sent = sent[0].upper() + sent[1:]
            if rng.random() < 0.2:
                sent += f" in {rng.randint(1800, 2030)}"
            if rng.random() < 0.1:
                sent += " (" + " ".join(pick(2)) + ")"
            if rng.random() < 0.05:
                sent += " " + " ".join(rng.sample(HINDI, 3)) + "।"
            out.append(sent + rng.choice([".", ".", ".", "?", "!", ";"]))
        return " ".join(out) + ("\n\n" if rng.random() < 0.5 else "\r\n")
    if kind == "code":
        f, v = pick()[0], pick()[0]
        body = [f"def {f}({v}, n={rng.randint(0, 99)}):", f"\t\"\"\"Return the {rng.choice(FUNC)} {pick()[0]}.\"\"\"",
                f"\tif {v} > {rng.randint(0, 999)}:", f"\t\treturn {v} * {rng.randint(2, 9)}  # {pick()[0]} {pick()[0]}",
                f"    total = sum([{v}, {rng.randint(0, 50)}, n])", "    return total", ""]
        return "\n".join(body)
    a, b = rng.randint(2, 999), rng.randint(2, 99)
    q = f"What is {a} + {b}? The {pick()[0]} of the {pick()[0]} has {a} {pick()[0]}."
    ans = f"{a} + {b} = {a + b}. The answer is {a + b}."
    if rng.random() < 0.3:
        return f"<|user|>{q}<|end|>\n<|assistant|>{a + b}<|end|>"
    if rng.random() < 0.1:
        return f"<|user|>{q}<|end|>\n<|assistant|><|cannot|>the passage does not say<|end|>"
    return f"<|user|>{q}<|end|>\n<|assistant|>First add them. {ans}<|end|>"


def make_fake_corpus(root, mb=3.0, seed=1, heldout_mb=0.3):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = random.Random(seed)
    words = _words(rng)
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    os.makedirs(os.path.join(root, "heldout"), exist_ok=True)
    os.makedirs(os.path.join(root, "_meta"), exist_ok=True)
    kinds = {"dclm_edu": "web", "fineweb_edu": "web", "stack_edu": "code", "openmath": "worked", "reasoning_core": "worked"}
    for s in range(5):
        texts, src, nb = [], [], 0
        target = mb * 1e6 / 4 if s < 4 else 0.1e6
        while nb < target:
            si = rng.randrange(len(SOURCES))
            t = make_text(rng, kinds[SOURCES[si]], words)
            texts.append(t)
            src.append(si)
            nb += len(t.encode())
        name = f"shard_{s:05d}.parquet"
        pq.write_table(pa.table({"text": texts}), os.path.join(root, "data", name), row_group_size=500)
        np.save(os.path.join(root, "_meta", name.replace(".parquet", ".src.npy")), np.array(src, dtype=np.uint8))
    for k in ("web", "code", "worked"):
        texts, nb = [], 0
        while nb < heldout_mb * 1e6:
            t = make_text(rng, k, words)
            texts.append(t)
            nb += len(t.encode())
        pq.write_table(pa.table({"text": texts, "sub": ["fake"] * len(texts)}), os.path.join(root, "heldout", f"{k}.parquet"))
    dump({"source_ids": SOURCES, "fake": True}, os.path.join(root, "manifest.json"))
    return root


# --------------------------------------------------------------------------------------------- tests
def test_pretok_safety(n=3000):
    from tokenizers import Regex, pre_tokenizers as pt
    from assemble import ODD
    s1 = pt.Split(Regex(P1_REGEX), "isolated")
    s2 = pt.Split(Regex(P2_REGEX), "isolated")
    rng = random.Random(5)
    alphabet = list("ab cd\t\n\r.,'()-_é́ह्ि5 9 　:;\"!?") + ["'s", "'ll", " the", "\r\n", "  "]
    cases = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40))) for _ in range(n)] + ODD
    bad = []
    inside = set()
    for t in cases:
        for p, _ in s1.pre_tokenize_str(t):
            for x, y in zip(p, p[1:]):
                inside.add((x, y))
    for t in cases:
        a = [p for p, _ in s1.pre_tokenize_str(t)]
        b = [p for p, _ in s2.pre_tokenize_str(t)]
        c1 = set(itertools.accumulate(map(len, a)))
        c2 = set(itertools.accumulate(map(len, b)))
        if "".join(b) != t or not c2 <= c1:
            bad.append(("not a coarsening", t))
            continue
        for cut in c1 - c2:                       # joins P2 made: must be safe
            x, y = t[cut - 1], t[cut]
            if (x, y) in inside or y.isdigit() or x.isspace() or y in "\r\n\t":
                bad.append(("unsafe join", t, cut))
        for p in b:
            if any(ch.isdigit() for ch in p) and len(p) > 1:
                bad.append(("digit in chunk", p))
    return dict(cases=len(cases), problems=bad[:5], n_problems=len(bad))


def test_fast_vs_reference():
    from superword import fast_bpe, reference_bpe
    import numpy as np
    rng = random.Random(11)
    out = []
    # (a) hand cases: runs of one piece (overlaps), ties, cross-merge chains
    base = [b"a", b"b", b" ", b"c", b" a", b" b", b"x", b"!"]
    cases = [
        ([([0, 0, 0, 0, 0], 3), ([0, 0, 0], 2), ([0, 1, 0, 1, 0, 1], 1)], 6, 4),
        ([([4, 5, 4, 5], 2), ([0, 5, 7], 2), ([6, 4, 5, 4, 5, 4], 1)], 8, 2),
        ([([1, 1, 1, 1], 1), ([0, 1, 0, 1], 1), ([3, 3, 4, 4], 1)], 10, 4),
    ]
    for _ in range(25):                          # (b) random small corpora with many ties and repeats
        nw = rng.randint(2, 40)
        cases.append(([([rng.randrange(len(base)) for _ in range(rng.randint(1, 12))], rng.randint(1, 5)) for _ in range(nw)],
                      rng.randint(5, 40), rng.choice([1, 2, 4])))
    for words, nm, mw in cases:
        ref, _ = reference_bpe(words, base, nm, max_words=mw, min_count=2)
        ids, w = [], []
        for ws, wt in words:
            ids += ws + [-1]
            w += [wt] * len(ws) + [0]
        fast, _ = fast_bpe(np.array(ids), np.array(w), base, nm, max_words=mw, min_count=2)
        out.append(ref == fast)
    return dict(cases=len(out), identical=sum(out))


def test_fast_vs_reference_real(stage1_dir, chunks, t, n_merges=300, max_words=4, limit=3000):
    """Same comparison on real chunks of the sample (the first `limit` distinct chunks)."""
    from superword import truncate_stage1, encode_chunks, stage1_token_bytes, fast_bpe, reference_bpe
    import numpy as np
    tj = json.load(open(os.path.join(stage1_dir, "tokenizer.json"), encoding="utf-8"))
    tj_t = truncate_stage1(tj, t)
    keys, counts = chunks
    ids, w, _ = encode_chunks(keys[:limit], counts[:limit], tj_t)
    tb = stage1_token_bytes(tj_t)
    words, cur, cw = [], [], 0
    for i, x in zip(ids.tolist(), w.tolist()):
        if i < 0:
            words.append((cur, cw))
            cur = []
        else:
            cur.append(i)
            cw = x
    t0 = time.time()
    ref, _ = reference_bpe(words, tb, n_merges, max_words=max_words)
    tr = time.time() - t0
    t0 = time.time()
    fast, _ = fast_bpe(ids, w, tb, n_merges, max_words=max_words)
    tf = time.time() - t0
    first_diff = next((i for i, (x, y) in enumerate(zip(ref, fast)) if x != y), None)
    return dict(positions=int(len(ids)), merges_ref=len(ref), merges_fast=len(fast), identical=ref == fast,
                first_difference=first_diff, seconds_reference=round(tr, 2), seconds_fast=round(tf, 2))


def run_all(work, mb=3.0):
    import shutil
    import train_stage1 as S1
    import superword as S2
    import assemble as A
    import measure as M
    import export_for_trainer as E
    os.makedirs(work, exist_ok=True)
    R = {}
    t0 = time.time()
    R["pretok_safety"] = test_pretok_safety()
    print("pretok", R["pretok_safety"], flush=True)
    R["fast_vs_reference_small"] = test_fast_vs_reference()
    print("fast vs ref (small)", R["fast_vs_reference_small"], flush=True)
    corpus = make_fake_corpus(os.path.join(work, "corpus"), mb=mb)
    sample = os.path.join(work, "sample")
    R["sample"] = S1.draw_sample(corpus, sample, gb=mb * 0.8 / 1000, seed=3, workers=2)
    print("sample", {k: R["sample"][k] for k in ("bytes", "docs", "per_source_share")}, flush=True)
    s1 = os.path.join(work, "stage1")
    R["stage1"] = S1.train(sample, s1, 4096)
    print("stage1", R["stage1"]["seconds"], "s", flush=True)
    cnt, nb = S2.count_chunks(S1.iter_sample(sample, parts=False), workers=2)
    chunks = (list(cnt.keys()), [cnt[k] for k in cnt])
    R["chunks"] = dict(distinct=len(cnt), bytes=nb)
    R["fast_vs_reference_real"] = test_fast_vs_reference_real(s1, chunks, 3500, n_merges=596)
    R["fast_vs_reference_real_w2"] = test_fast_vs_reference_real(s1, chunks, 3000, n_merges=400, max_words=2, limit=6000)
    print("fast vs ref (real)", R["fast_vs_reference_real"], R["fast_vs_reference_real_w2"], flush=True)
    s2 = os.path.join(work, "stage2_t3500")
    st = S2.train(s1, None, 3500, 4096, s2, chunks=chunks)
    R["stage2"] = st["stats"]
    t1d, t2d = os.path.join(work, "T1"), os.path.join(work, "T2")
    A.build_t1(s1, t1d)
    A.build_t2(s1, s2, t2d)
    ho = A.load_heldout(os.path.join(corpus, "heldout"))
    R["verify_T1"] = A.verify(t1d, ho, 4096)
    R["verify_T2"] = A.verify(t2d, ho, 4096, s1, 3500)
    print("verify T1", R["verify_T1"]["ok"], R["verify_T1"]["problems"], flush=True)
    print("verify T2", R["verify_T2"]["ok"], R["verify_T2"]["problems"], R["verify_T2"].get("equivalence"), flush=True)
    t0dir = os.path.normpath(os.path.join(HERE, "..", "..", "artifacts", "tokenizer_v1"))
    sets = dict(ho)
    pr = os.path.join(HERE, "..", "jobs", "rc-tok0", "practice_sample.jsonl")
    if os.path.exists(pr):
        sets["practice"] = M.load_practice(pr, 300)
    res = [M.measure("T0", t0dir, sets), M.measure("T1", t1d, sets), M.measure("T2", t2d, sets)]
    R["measure"] = res
    md = M.to_md(res)
    open(os.path.join(work, "measures.md"), "w").write(md)
    print(md, flush=True)
    R["export"] = {}
    for name, d in (("T0", t0dir), ("T1", t1d), ("T2", t2d)):
        out = os.path.join(work, "trainer", name)
        meta, tb = E.export(d, out)
        sample_txt = ho["worked"][:50] + ho["code"][:20]
        meta["trainer_check"] = E.trainer_check(out, tb, sample=sample_txt)
        R["export"][name] = {k: meta[k] for k in ("renamed", "bos_id", "eos_id", "trainer_check")}
        print("export", name, json.dumps(R["export"][name]["trainer_check"]), flush=True)
    R["seconds"] = round(time.time() - t0, 1)
    dump(R, os.path.join(work, "test_report.json"))
    ok = (R["pretok_safety"]["n_problems"] == 0 and R["fast_vs_reference_small"]["identical"] == R["fast_vs_reference_small"]["cases"]
          and R["fast_vs_reference_real"]["identical"] and R["fast_vs_reference_real_w2"]["identical"] and R["verify_T1"]["ok"] and R["verify_T2"]["ok"]
          and all(not v["trainer_check"]["problems"] for v in R["export"].values()))
    print("TESTS", "PASS" if ok else "FAIL", f"({R['seconds']} s)")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "tok_test"))
    ap.add_argument("--mb", type=float, default=3.0)
    a = ap.parse_args()
    sys.exit(0 if run_all(a.work, a.mb) else 1)
