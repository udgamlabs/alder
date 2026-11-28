"""Build the RL task sets (train and held out) for Alder's RL with checkable answers.

    python -m rl.tasks.build --gsm8k TRAIN.parquet [--out posttrain/rl/tasks/out]      (from reasoning-core/posttrain)

Families (answerable / unanswerable), sources and checks:
  gsm8k            answerable    GSM8K train (openai/gsm8k main, MIT, human-written)    final number = the gold
  gsm8k_twin       unanswerable  the same problems with one needed sentence deleted     <|no_answer|>
  calc             answerable    practice calc_code, modes plain / extra                final number = the gold
  calc_missing     unanswerable  practice calc_code, mode missing                       <|no_answer|>
  tool_call        answerable    practice tool_choice, modes one / ask                  the exact call (JSON)
  tool_none        unanswerable  practice tool_choice, mode none                        <|no_answer|>
  passage_answer   answerable    practice read_quote (user, search) and not_in_passage  the value, and no other
                                 (search_twice_success)                                   candidate from the passage
  passage_missing  unanswerable  practice not_in_passage (user, search_once,            <|no_answer|>
                                 search_twice_fail)
Practice items are drawn with seed 1127 (not a tapes or earlier practice seed); their wording comes from the accepted
pools (Qwen/Qwen3-32B-AWQ, practice/POOLS_ACCEPTED.md); only numbers, names and structure are program-made. Nothing in
any prompt was written by Claude. Every item is checked against the tapes, the panel and the lab's benchmark index
(rl.tasks.decontam) and dropped on any hit.
Modes: maths items are think mode 3 times in 4, tool items no-think 3 times in 4, passage items half and half (the
mode token is forced at the end of the prompt, contract section 1).
Held out: 220 GSM8K problems (with their twins) and 100 items of every practice family, never trained on.
"""
import argparse
import gzip
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
POST = HERE.parents[1]                 # posttrain/
CORE = POST.parent                     # reasoning-core/
sys.path.insert(0, str(POST))
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(POST / "common"))

import chat_format as cf  # noqa: E402
from rl.rewards import parse_number  # noqa: E402
from rl.tasks import gsm8k as GS  # noqa: E402
from rl.tasks.convert import prompt_messages  # noqa: E402
from rl.tasks.decontam import TapeIndex  # noqa: E402

GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_SHA256 = "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"
SEED = 1127
HELD_PRACTICE = 100
HELD_GSM8K = 220
# practice family -> (generator family, {mode: share}, how many in all, train + held out)
PRACTICE = {
    "calc": ("calc_code", {"plain": 0.7, "extra": 0.3}, 3300),
    "calc_missing": ("calc_code", {"missing": 1.0}, 1800),
    "tool_call": ("tool_choice", {"one": 0.6, "ask": 0.4}, 3300),
    "tool_none": ("tool_choice", {"none": 1.0}, 1500),
    "passage_answer": (None, {("read_quote", "user"): 0.45, ("read_quote", "search"): 0.35,
                              ("not_in_passage", "search_twice_success"): 0.2}, 2300),
    "passage_missing": ("not_in_passage", {"user": 0.4, "search_once": 0.3, "search_twice_fail": 0.3}, 1800),
}
MODE_P = {"gsm8k": 0.75, "gsm8k_twin": 0.75, "calc": 0.75, "calc_missing": 0.75, "tool_call": 0.25,
          "tool_none": 0.25, "passage_answer": 0.5, "passage_missing": 0.5}     # chance of think mode
PRACTICE_LICENSE = "Udgam Labs generator (structure, numbers, names) + wording pools by Qwen/Qwen3-32B-AWQ (Apache-2.0)"


def git_rev(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except Exception:
        return "unknown"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mode_for(item_id, fam):
    return "think" if random.Random(f"rl-mode:{item_id}").random() < MODE_P[fam] else "no_think"


def gsm8k_items(path, log):
    import pyarrow.parquet as pq
    if sha256(path) != GSM8K_SHA256:
        raise SystemExit(f"{path}: not the pinned GSM8K train file (sha256 differs)")
    rows = pq.read_table(path).to_pylist()
    src = f"openai/gsm8k@{GSM8K_REV[:12]} main/train"
    held = set(random.Random(SEED).sample(range(len(rows)), HELD_GSM8K))
    out, n_twin = [], 0
    for i, r in enumerate(rows):
        gold = GS.gold_of(r["answer"])
        if gold is None:
            continue
        split = "heldout" if i in held else "train"
        base = {"source": src, "license": "MIT", "generator": "human (GSM8K: hired writers, Upwork and Surge AI)",
                "split": split, "pair": f"gsm8k-{i:05d}"}
        iid = f"gsm8k-{i:05d}"
        out.append(dict(base, id=iid, family="gsm8k", mode=mode_for(iid, "gsm8k"),
                        messages=[{"role": "user", "content": r["question"].strip()}],
                        gold={"type": "number", "value": gold}))
        t = GS.twin(r["question"], r["answer"], random.Random(f"rl-twin:{i}"))
        if t:
            n_twin += 1
            tid = f"gsm8k_twin-{i:05d}"
            out.append(dict(base, id=tid, family="gsm8k_twin", mode=mode_for(tid, "gsm8k_twin"),
                            messages=[{"role": "user", "content": t[0]}], gold={"type": "decline"},
                            twin={"deleted": t[1], "number": t[2]},
                            generator=base["generator"] + "; one sentence deleted by rl/tasks/gsm8k.py (program)"))
    log(f"gsm8k: {len(rows)} problems, {n_twin} twins")
    return out


def passage_others(meta):
    vals = set()
    for table in (meta.get("facts") or [], meta.get("facts2") or []):
        for e, a, v, shown in table:
            if a == meta["attr"] and e != meta["subject"] and shown:
                vals.add(str(v))
    vals.discard(str(meta.get("gold")))
    return sorted(vals)


def practice_items(log):
    from practice.generate import one
    from practice.pools import Pools
    pools = {}
    out = []
    for fam, (gen_fam, modes, total) in PRACTICE.items():
        rng = random.Random(f"rl-practice:{fam}:{SEED}")
        keys, w = list(modes), list(modes.values())
        made, k = 0, 0
        while made < total:
            k += 1
            pick = rng.choices(keys, weights=w)[0]
            g, mode = (pick if isinstance(pick, tuple) else (gen_fam, pick))
            P = pools.get(g) or pools.setdefault(g, Pools(str(CORE / "practice/pools"), g))
            if not P.usable_for_training:
                raise SystemExit(f"practice pools for {g} are not usable for training: {P.training_problems()[:3]}")
            idx = 100000 * list(PRACTICE).index(fam) + k
            text, meta = one(g, SEED, idx, P, mode)
            maths = fam.startswith("calc")
            msgs, tools = prompt_messages(text, keep_tools=not maths, cut="first" if maths else "last")
            if maths and (tools or len(msgs) != 1 or msgs[0]["role"] != "user"):
                raise SystemExit(f"{fam}: a maths prompt must be the user's problem alone")
            iid = f"{fam}-{g}-{SEED}-{idx}"
            item = {"id": iid, "family": fam, "mode": mode_for(iid, fam), "source": f"reasoning-core/practice {g} mode "
                    f"{mode} seed {SEED} index {idx}", "license": PRACTICE_LICENSE,
                    "generator": "our generator; wording: Qwen/Qwen3-32B-AWQ pools", "split": "train"}
            if tools:
                msgs = [{"role": "system", "content": cf.tools_system_text(tools)}] + msgs
                item["tool_names"] = [t["name"] for t in tools]
            item["messages"] = msgs
            if meta.get("answer_kind") == "cannot" or meta.get("gold") is None and fam.endswith(("missing", "none")):
                item["gold"] = {"type": "decline"}
            elif fam == "calc":
                ans = str(meta["answer"])
                if any(m["role"] == "tool" for m in msgs):
                    raise SystemExit(f"{iid}: a tool result in a maths prompt")
                if parse_number(ans) != Fraction(meta["gold"]).limit_denominator(10**6):
                    raise SystemExit(f"{iid}: printed answer {ans} differs from the gold {meta['gold']}")
                item["gold"] = {"type": "number", "value": ans}
            elif fam == "tool_call":
                item["gold"] = {"type": "call", "calls": [{"name": meta["tool"], "arguments": meta["args"]}]}
            elif fam == "passage_answer":
                item["gold"] = {"type": "span", "value": str(meta["gold"]), "others": passage_others(meta)}
                body = " ".join(m["content"] for m in msgs)
                if str(meta["gold"]) not in body:
                    raise SystemExit(f"{iid}: the gold value is not in the prompt")
            else:
                raise SystemExit(f"{iid}: no gold rule for {fam} / {meta.get('answer_kind')}")
            if fam.endswith(("missing", "none")) and item["gold"]["type"] != "decline":
                raise SystemExit(f"{iid}: an unanswerable family with an answer")
            item["mode_of_generator"] = mode
            out.append(item)
            made += 1
        held = set(random.Random(f"rl-held:{fam}").sample(range(total), HELD_PRACTICE))
        for j, it in enumerate(out[-total:]):
            if j in held:
                it["split"] = "heldout"
        log(f"{fam}: {total} items")
    return out


def prompt_text(item):
    return "\n".join(m.get("content", "") + "".join(json.dumps(c) for c in m.get("tool_calls", [])) for m in item["messages"]
                     if m["role"] != "system")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm8k", required=True, help="GSM8K main train parquet (pinned sha256)")
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--ctx", type=int, default=2048, help="prompt + answer budget must fit this")
    ap.add_argument("--budget-think", type=int, default=1024)
    ap.add_argument("--budget-no-think", type=int, default=512)
    ap.add_argument("--drop-ids", help="file of RL item ids to leave out (rl.tasks.overlap output: prompts SFT holds)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m):
        print(m, flush=True)
        lines.append(m)

    t0 = time.time()
    items = gsm8k_items(a.gsm8k, log) + practice_items(log)
    idx = TapeIndex(CORE, CORE / "jobs/aldereval1/panel", CORE.parent / "data/decontam/index_13gram_v3.npz", log)
    drop_ids = set(Path(a.drop_ids).read_text().split()) if a.drop_ids else set()
    kept, dropped, too_long = [], Counter(), Counter()
    drop_examples = []
    seen = set()
    for it in items:
        if it["id"] in drop_ids:
            dropped[(it["family"], "in the SFT data")] += 1
            continue
        ids = cf.build_prompt(it["messages"], force=it["mode"])
        it["prompt_tokens"] = len(ids)
        if len(ids) + (a.budget_think if it["mode"] == "think" else a.budget_no_think) > a.ctx:
            too_long[it["family"]] += 1
            continue
        key = " ".join(prompt_text(it).split())
        if key in seen:
            dropped[(it["family"], "duplicate prompt")] += 1
            continue
        seen.add(key)
        users = [m["content"] for m in it["messages"] if m["role"] == "user"]
        drop, why = idx.check(prompt_text(it), users)
        if drop:
            dropped[(it["family"], why[0].split(" with ")[-1] if " with " in why[0] else why[0])] += 1
            if len(drop_examples) < 12:
                drop_examples.append((it["id"], why))
            continue
        kept.append(it)
    # a twin whose original was dropped stays (it is its own item); an original whose twin was dropped stays too
    by = Counter((it["family"], it["split"]) for it in kept)
    for name in ("train", "heldout"):
        rows = [it for it in kept if it["split"] == name]
        path = out / f"{name}.jsonl.gz"
        with gzip.GzipFile(path, "wb", mtime=0) as f:
            for it in rows:
                f.write((json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n").encode())
    fams = sorted({f for f, _ in by})
    manifest = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": round(time.time() - t0, 1),
        "files": {p.name: [p.stat().st_size, sha256(p)] for p in sorted(out.glob("*.jsonl.gz"))},
        "counts": {f: {"train": by[(f, "train")], "heldout": by[(f, "heldout")]} for f in fams},
        "dropped": {f"{f} / {w}": n for (f, w), n in sorted(dropped.items())},
        "too_long": dict(too_long), "drop_ids": {"file": a.drop_ids, "n": len(drop_ids)} if a.drop_ids else None, "fit": {"ctx": a.ctx, "budget_think": a.budget_think,
                                                  "budget_no_think": a.budget_no_think},
        "sources": {"gsm8k": {"repo": "openai/gsm8k", "revision": GSM8K_REV, "file": "main/train-00000-of-00001.parquet",
                              "sha256": GSM8K_SHA256, "license": "MIT", "writers": "hired people (Upwork, Surge AI)"},
                    "practice": {"repo_rev": git_rev(CORE), "seed": SEED, "pools": "reasoning-core/practice/pools "
                                 "(accepted 14 Nov; writer and judge Qwen/Qwen3-32B-AWQ)", "license": PRACTICE_LICENSE}},
        "decontam": {"sources": idx.counts, "template_grams_left_out": idx.template_grams,
                     "rule": "drop on any 13-gram shared with tapes v1-v3 items/examples or the panel; on 2+ with the "
                             "lab benchmark index (GSM8K test, MATH-500, BFCL, MMLU, ...); exact user-text match"},
        "log": lines,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log(f"kept {len(kept)} items; dropped {sum(dropped.values())}; too long {sum(too_long.values())}")
    for e in drop_examples:
        log(f"  dropped {e[0]}: {e[1]}")
    return manifest


if __name__ == "__main__":
    main()
