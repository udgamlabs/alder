"""Build Alder's SFT data v1 (contract section 2). Same code at sample scale (local tests) and full scale (kit job).

    python build.py --scale sample --out OUT --work WORK            # minutes, < 0.3 GB of downloads
    python build.py --scale full   --out OUT --work WORK --workers N # the launch-kit job jobs/sftdata1

Pipeline: units of every source -> workers (read, convert, length rule with the real tokenizer, row checks,
secret scan, decontamination) -> candidate files -> one assembler (exact and near-duplicate removal in a fixed
order, validation split by prompt, bucket quotas from mix.py with spills, deterministic shuffle) -> zstd JSONL
shards -> re-read and re-check every written row -> manifest.json.
"""

import argparse
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mix  # noqa: E402
from fmt import validate  # noqa: E402

VAL_SHARE = 0.015
COLLECT_MARGIN = 1.5
SHARD_ROWS = 20000
SOURCE_ORDER = ["practice", "twins", "oasst2", "nemo_math", "ocr", "nemo_stem", "agentic", "toucan"]   # dolly left out (26 Nov)
SOURCE_BUCKETS = {
    "nemo_math": ["math_think", "math_nothink"], "ocr": ["code_think", "code_nothink"],
    "nemo_stem": ["science_think", "science_nothink"], "oasst2": ["chat_human"], "dolly": ["chat_dolly"], "agentic": ["tools_agentic_think", "tools_agentic_nothink"],
    "toucan": ["tools_toucan"], "practice": ["practice"], "twins": ["decline_twins"],
}
# Sample scale: how many units of each public source (row groups / byte ranges / API pages).
SAMPLE_UNITS = {"nemo_math": 2, "nemo_stem": 1, "ocr": 1, "agentic": 2, "toucan": 1, "oasst2": 1, "dolly": 1}
PRACTICE_TOKENS_PER_ROW = 410  # [MEASURED, sftdata1-pf: 403.1 tok/row across practice]
TWINS_TOKENS_PER_PAIR = 940    # [MEASURED, sftdata1-pf: 471.4 tok/row x 2 rows per twin pair]


# ---------------------------------------------------------------- worker side
_W = {}


def _init_worker(cfg):
    sys.path.insert(0, str(HERE))
    import decontam_sft as D

    w = Path(cfg["work"])
    tapes = D.load_npz(w / "index_tapes.npz")
    tapes.short = set(json.loads((w / "index_tapes_short.json").read_text()))
    panel = D.load_npz(w / "index_panel.npz")
    benches = [D.load_npz(p) for p in cfg["bench_indexes"]]
    _W["checker"] = D.Checker(tapes, panel, benches, cfg["decontam_dir"])
    _W["exclude_ids"] = D.load_exclude_ids(cfg.get("exclude_ids_path"))
    _W["cfg"] = cfg


def _group_key(row, source_key):
    if source_key in ("practice", "twins"):
        return row["id"]
    for m in row["messages"]:
        if m["role"] == "user":
            return hashlib.sha1((source_key + "\x1f" + m["content"]).encode()).hexdigest()[:16]
    return row["id"]


def _dedup_text(row, how):
    if how == "exact_only":
        return None
    if how == "full":
        return "\n".join(m.get("content") or "" for m in row["messages"])
    for m in row["messages"]:
        if m["role"] == "user":
            return m["content"]
    return ""


def process_unit(uid, unit):
    import filters
    import sources

    cfg = _W["cfg"]
    s = unit["source"]
    st = {"uid": uid, "source": s, "records": 0, "records_with_rows": 0, "drops": collections.Counter(),
          "decontam": collections.Counter(), "decontam_srcs": collections.Counter(),
          "secret": collections.Counter(), "invalid": collections.Counter(),
          "cand_rows": collections.Counter(), "cand_tokens": collections.Counter(), "cand_kind": collections.Counter(),
          "mode_attempts": collections.Counter(), "uniq_bg": {}, "t0": time.time()}
    out = Path(cfg["work"]) / "cand" / f"{uid:05d}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    checker = _W["checker"]
    exclude_ids = _W["exclude_ids"]
    fam = unit.get("family")
    dedup_bg = s not in ("practice", "twins", "oasst2")
    with out.open("w", encoding="utf-8") as f:
        for rows, drops, how in sources.read_unit(unit, cfg["sample"], cfg["work"], cfg["practice_parent"],
                                                  cfg["pools"], exclude_ids=exclude_ids):
            st["records"] += 1
            st["drops"].update(drops)
            kept = 0
            # Decline twins share one group key across both halves so a twin pair never splits across train/val.
            pair_key = ("twin:" + min(r["id"] for r in rows)) if (s == "twins" and rows) else None
            for row in rows:
                prob = validate(row)
                if prob:
                    st["invalid"][prob[0][:60]] += 1
                    continue
                sec = filters.secret_hit(row)
                if sec:
                    st["secret"][sec] += 1
                    continue
                hit = checker.check(row)
                if hit:
                    st["decontam"][hit[0]] += 1
                    for x in hit[1]:
                        st["decontam_srcs"][x] += 1
                    continue
                b = mix.bucket(row, s)
                g = pair_key if pair_key is not None else _group_key(row, s)
                bg = f"{b}\x1f{g}"
                if dedup_bg and bg in st["uniq_bg"]:
                    st["drops"]["unit_dup_prompt"] += 1
                    continue
                st["uniq_bg"][bg] = st["uniq_bg"].get(bg, 0) + row["tokens"]
                f.write(json.dumps({"b": b, "g": g, "d": _dedup_text(row, how), "fam": fam, "row": row},
                                   ensure_ascii=False) + "\n")
                st["cand_rows"][b] += 1
                st["cand_tokens"][b] += row["tokens"]
                for t in ("trace_full", "trace_from_solution"):
                    if t in row["tags"]:
                        st["cand_kind"][t] += 1
                kept += 1
            st["records_with_rows"] += bool(kept)
    st["secs"] = time.time() - st.pop("t0")
    return {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in st.items()}


# ---------------------------------------------------------------- main side
def _kit(*args):
    if os.environ.get("KIT_RUN") and shutil.which("kit"):
        subprocess.run(["kit", *args], check=False)


def build_indexes(cfg, rc, panel_dir):
    import numpy as np

    import decontam_sft as D

    w = Path(cfg["work"])
    tapes, tstats = D.build_tapes(rc, cfg["decontam_dir"])
    np.savez(w / "index_tapes.npz", keys=tapes.keys, src=tapes.src, names=tapes.names)
    (w / "index_tapes_short.json").write_text(json.dumps(sorted(tapes.short)))
    panel, pstats = D.build_panel(panel_dir, cfg["decontam_dir"])
    np.savez(w / "index_panel.npz", keys=panel.keys, src=panel.src, names=panel.names)
    bstats = {}
    for p in cfg["bench_indexes"]:
        z = np.load(p)
        bstats[Path(p).name] = {"sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest(),
                                "grams": int(z["keys"].size), "sets": [str(x) for x in z["names"]]}
    return {"tapes": tstats, "panel": pstats, "benchmarks": bstats}


def unit_lists(sample, target):
    import sources

    q = mix.quotas(target)
    k = SAMPLE_UNITS if sample else {}
    return {
        "practice": sources.practice_units(sample, q["practice"]),
        "twins": sources.twin_units(q["decline_twins"]),
        "oasst2": sources.oasst_units(sample),
        "nemo_math": sources.nemo_units("math", k.get("nemo_math", 0)),
        "ocr": sources.ocr_units(k.get("ocr", 0)),
        "nemo_stem": sources.nemo_units("stem", k.get("nemo_stem", 0)),
        "dolly": sources.dolly_units(sample),
        "agentic": sources.agentic_units(k.get("agentic", 0)),
        "toucan": sources.toucan_units(k.get("toucan", 0)),
    }


def run_workers(cfg, units, target, workers):
    """Submit units per source while that source's buckets have less than COLLECT_MARGIN x their quota in
    unique-prompt candidate tokens (near-duplicates and the validation split are removed later)."""
    q = mix.quotas(target)
    need = {b: COLLECT_MARGIN * v for b, v in q.items()}
    have = collections.Counter()
    seen_bg = set()
    queues = {s: list(enumerate(units[s])) for s in SOURCE_ORDER}
    uid_of, stats, inflight = {}, [], {}
    next_uid = 0
    per_unit = {}  # source -> recent average new unique tokens per unit, for in-flight estimates
    unit_yields = collections.defaultdict(list)
    t_beat = 0

    def hungry(s):
        est = collections.Counter(have)
        n_in = sum(1 for (src, _) in inflight.values() if src == s)
        avg = per_unit.get(s)
        for b in SOURCE_BUCKETS[s]:
            if avg is not None:
                est[b] += n_in * avg.get(b, 0)
        return cfg["sample"] or s in ("practice", "twins") or any(est[b] < need[b] for b in SOURCE_BUCKETS[s])

    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        while True:
            for s in SOURCE_ORDER:
                while queues[s] and len(inflight) < workers * 2 and hungry(s):
                    if per_unit.get(s) is None and any(src == s for src, _ in inflight.values()):
                        break  # first unit of a source still running: wait for its yield
                    idx, u = queues[s].pop(0)
                    uid = next_uid
                    next_uid += 1
                    uid_of[uid] = (s, idx, u)
                    inflight[pool.submit(process_unit, uid, u)] = (s, uid)
            if not inflight:
                break
            done, _ = wait(list(inflight), timeout=60, return_when=FIRST_COMPLETED)
            for fut in done:
                s, uid = inflight.pop(fut)
                st = fut.result()
                st["unit"] = uid_of[uid][2]
                uniq_bg = st.pop("uniq_bg", {})
                new_tok = collections.Counter()
                for bg, tok in uniq_bg.items():
                    if bg not in seen_bg:
                        seen_bg.add(bg)
                        b = bg.split("\x1f", 1)[0]
                        new_tok[b] += tok
                stats.append(st)
                have.update(new_tok)
                unit_yields[s].append(new_tok)
                recent = unit_yields[s][-8:]
                avg = collections.Counter()
                for x in recent:
                    avg.update(x)
                per_unit[s] = {b: v / len(recent) for b, v in avg.items()} or {"_": 0}
                print(f"[{time.strftime('%H:%M:%S')}] unit {uid} {s} records {st['records']} "
                      f"cand {sum(st['cand_tokens'].values()):,} new_uniq {sum(new_tok.values()):,} tok in {st['secs']:.0f}s",
                      flush=True)
            if time.time() - t_beat > 60:
                _kit("beat", str(len(stats)))
                t_beat = time.time()
    return sorted(stats, key=lambda x: x["uid"]), dict(have)


class ZstdWriter:
    def __init__(self, path):
        exe = None
        kh = os.environ.get("KIT_HOME", "/kit")
        for c in (os.path.join(kh, "onbox", "zstd"), shutil.which("zstd")):
            if c and os.path.exists(c) and os.access(c, os.X_OK):
                exe = c
                break
        if not exe:
            raise RuntimeError("no zstd binary (the kit ships one at $KIT_HOME/onbox/zstd)")
        self.p = subprocess.Popen([exe, "-q", "-10", "-f", "-o", str(path)], stdin=subprocess.PIPE)

    def write(self, line):
        self.p.stdin.write(line.encode("utf-8"))

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("zstd failed")


def read_zst(path):
    exe = None
    kh = os.environ.get("KIT_HOME", "/kit")
    for c in (os.path.join(kh, "onbox", "zstd"), shutil.which("zstd")):
        if c and os.path.exists(c):
            exe = c
            break
    out = subprocess.run([exe, "-q", "-d", "-c", str(path)], check=True, capture_output=True).stdout
    # split on "\n" only: str.splitlines() also breaks at U+2028, U+2029 and U+0085, which the shards may hold raw
    # (json.dumps(..., ensure_ascii=False)); one such row would crash this final re-check (independent review, 26 Nov)
    for line in out.decode("utf-8").split("\n"):
        if line:
            yield json.loads(line)


def _pick_groups(items, quota, picked):
    """Deterministically shuffle groups by hash(g) and pick whole groups until train tokens reach quota."""
    by_g = collections.defaultdict(list)
    for item in items:
        by_g[item[4]].append(item)
    ordered = sorted(by_g.items(), key=lambda kv: (hashlib.sha1(("pick\x1f" + kv[0]).encode()).digest(), kv[0]))
    got = 0
    for _, grp in ordered:
        if got >= quota:
            break
        for uid, ln, t, v, _, _ in grp:
            if (uid, ln) in picked:
                continue
            picked[(uid, ln)] = v
            if not v:
                got += t
    return got


def _pick_by_family(items, quota, shares, picked):
    """Allocate `quota` across families proportionally to `shares`, spilling any family shortfall within the bucket."""
    by_fam = collections.defaultdict(list)
    for item in items:
        by_fam[item[5]].append(item)
    avail = {fam: sum(t for _, _, t, v, _, _ in by_fam.get(fam, ()) if not v) for fam in shares}
    rem_q = quota
    rem_fams = list(shares)
    fq = {}
    while rem_fams and rem_q > 0:
        wsum = sum(shares[f] for f in rem_fams)
        if wsum <= 0:
            break
        capped = False
        for fam in list(rem_fams):
            want = int(rem_q * shares[fam] / wsum)
            if avail[fam] <= want:
                fq[fam] = avail[fam]
                rem_q -= avail[fam]
                rem_fams.remove(fam)
                capped = True
        if not capped:
            for i, fam in enumerate(rem_fams):
                fq[fam] = rem_q - sum(fq[f] for f in rem_fams[:i]) if i == len(rem_fams) - 1 else int(rem_q * shares[fam] / wsum)
            break
    taken_fam = {}
    for fam in shares:
        taken_fam[fam] = _pick_groups(by_fam.get(fam, ()), fq.get(fam, 0), picked)
    return sum(taken_fam.values()), taken_fam


def assemble(cfg, stats, target, out):
    import filters
    from adapters import practice as P

    w = Path(cfg["work"])
    q = mix.quotas(target)
    dd = filters.Dedup()
    seen_ids = set()
    survivors = collections.defaultdict(list)  # bucket -> [(uid, line_no, tokens, val, group, fam)]
    dup = collections.Counter()
    order = sorted(stats, key=lambda x: (SOURCE_ORDER.index(x["source"]), x["uid"]))
    for st in order:
        p = w / "cand" / f"{st['uid']:05d}.jsonl"
        with p.open(encoding="utf-8") as f:
            for ln, line in enumerate(f):
                c = json.loads(line)
                rid = c["row"]["id"]
                if rid in seen_ids:
                    dup[(st["source"], "id")] += 1
                    continue
                if c["d"] is None:
                    why = dd_exact(dd, c["row"])
                else:
                    why = dd.seen(c["row"], c["d"])
                if why:
                    dup[(st["source"], why)] += 1
                    continue
                seen_ids.add(rid)
                val = int(hashlib.sha1(("val\x1f" + c["g"]).encode()).hexdigest()[:8], 16) / 2 ** 32 < VAL_SHARE
                survivors[c["b"]].append((st["uid"], ln, c["row"]["tokens"], val, c["g"], c.get("fam")))
    avail = {b: sum(t for _, _, t, v, _, _ in survivors[b] if not v) for b in mix.BUCKETS}
    final_q = dict(q)
    spills = {}
    changed = True
    while changed:
        changed = False
        for b, (_, spill) in mix.BUCKETS.items():
            short = final_q[b] - avail[b]
            if short > 0 and spill:
                final_q[b] -= short
                final_q[spill] += short
                spills[f"{b}->{spill}"] = spills.get(f"{b}->{spill}", 0) + short
                changed = True
    picked = {}
    taken = collections.Counter()
    taken_practice_families = {}
    taken_twin_families = {}
    for b, lst in survivors.items():
        if b == "practice":
            taken[b], taken_practice_families = _pick_by_family(lst, final_q[b], P.FAMILY_SHARES, picked)
        elif b == "decline_twins":
            twin_shares = {fam: 1.0 / len(P.TWINS) for fam in P.TWINS}
            taken[b], taken_twin_families = _pick_by_family(lst, final_q[b], twin_shares, picked)
        else:
            taken[b] = _pick_groups(lst, final_q[b], picked)
    # write: rows ordered by a hash of their id (a fixed shuffle across buckets)
    rows = {"train": [], "val": []}
    for st in order:
        p = w / "cand" / f"{st['uid']:05d}.jsonl"
        with p.open(encoding="utf-8") as f:
            for ln, line in enumerate(f):
                if (st["uid"], ln) in picked:
                    r = json.loads(line)["row"]
                    rows["val" if picked[(st["uid"], ln)] else "train"].append(r)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for split, lst in rows.items():
        lst.sort(key=lambda r: hashlib.sha1(("order\x1f" + r["id"]).encode()).digest())
        for i in range(0, max(1, len(lst)), SHARD_ROWS):
            name = f"{split}-{i // SHARD_ROWS:05d}.jsonl.zst"
            zw = ZstdWriter(out / name)
            for r in lst[i:i + SHARD_ROWS]:
                zw.write(json.dumps(r, ensure_ascii=False) + "\n")
            zw.close()
            files.append(name)
    return files, {"duplicates": {f"{a}:{b}": n for (a, b), n in dup.items()}, "available_train_tokens": avail,
                   "quota_train_tokens": q, "final_quota_train_tokens": final_q, "spills": spills,
                   "taken_train_tokens": dict(taken), "taken_practice_families": taken_practice_families,
                   "taken_twin_families": taken_twin_families}


def dd_exact(dd, row):
    import filters

    full = hashlib.sha1((row["mode"] + "\x1f" + filters.row_text(row)).encode()).digest()[:12]
    if full in dd.exact:
        return "exact"
    dd.exact.add(full)
    return None


def verify_and_count(out, files):
    """Re-read every shard: schema, rendered length (recounted), ids unique; totals by tag, mode, source."""
    by = {k: collections.defaultdict(lambda: [0, 0]) for k in ("tag", "mode", "source", "license", "generator",
                                                              "split", "bucket_source")}
    ids, problems, n = set(), collections.Counter(), 0
    longest = 0
    files_meta = {}
    for name in files:
        p = out / name
        split = name.split("-")[0]
        file_rows = 0
        for r in read_zst(p):
            n += 1
            file_rows += 1
            pr = validate(r)
            if pr:
                problems[pr[0][:60]] += 1
            if r["id"] in ids:
                problems["duplicate id"] += 1
            ids.add(r["id"])
            t = r["tokens"]
            longest = max(longest, t)
            for k, v in (("mode", r["mode"]), ("source", r["source"].split(":")[0]), ("license", r["license"]),
                         ("generator", r["generator"]), ("split", split)):
                by[k][v][0] += 1
                by[k][v][1] += t
            for tag in r["tags"]:
                by["tag"][tag][0] += 1
                by["tag"][tag][1] += t
        files_meta[name] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                            "rows": file_rows, "split": split}
    tables = {k: {a: {"rows": b[0], "tokens": b[1]} for a, b in sorted(v.items())} for k, v in by.items()
              if k != "bucket_source"}
    return {"rows": n, "problems": dict(problems), "max_tokens": longest, "files": files_meta, **tables}


def git_commit():
    if (HERE / "COMMIT").exists():
        return (HERE / "COMMIT").read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return os.environ.get("SFTDATA_COMMIT", "unknown")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["sample", "full"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--target-tokens", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--rc", default=str(HERE.parents[1]), help="reasoning-core/ (tapes, items, practice)")
    ap.add_argument("--panel-dir", default=None)
    ap.add_argument("--decontam-dir", default=str(HERE.parents[2] / "udgam"))
    ap.add_argument("--bench-index", action="append", default=None)
    a = ap.parse_args(argv)
    sample = a.scale == "sample"
    rc = Path(a.rc)
    target = a.target_tokens or (300_000 if sample else mix.TARGET_TOKENS)
    workers = a.workers or (2 if sample else max(1, int(os.environ.get("KIT_CPUS", os.cpu_count() or 2)) - 1))
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    for d in ("cand",):
        if (work / d).exists():
            raise SystemExit(f"{work / d} exists: use an empty work folder")
    benches = a.bench_index or [str(HERE.parents[2] / "data/decontam/index_13gram_v3.npz"),
                                str(rc / "data/_cache/decontam_extra.npz")]
    cfg = {"work": str(work), "sample": sample, "practice_parent": str(rc), "pools": str(rc / "practice/pools"),
           "decontam_dir": a.decontam_dir, "bench_indexes": benches,
           "exclude_ids_path": str(rc / "data/panel_v2/EXCLUDE_IDS.tsv")}
    t0 = time.time()
    _kit("phase", "indexes", "--stall-min", "20")
    index_stats = build_indexes(cfg, rc, a.panel_dir or rc / "jobs/main-trunk/panel")
    print(f"indexes built in {time.time() - t0:.0f}s", flush=True)
    units = unit_lists(sample, target)
    _kit("phase", "collect", "--stall-min", "30")
    t1 = time.time()
    stats, have = run_workers(cfg, units, target, workers)
    t2 = time.time()
    _kit("phase", "assemble", "--stall-min", "40")
    files, asm = assemble(cfg, stats, target, out)
    t3 = time.time()
    counts = verify_and_count(out, files)
    t4 = time.time()
    per_source = collections.defaultdict(lambda: collections.Counter())
    for st in stats:
        ps = per_source[st["source"]]
        ps["units"] += 1
        ps["records"] += st["records"]
        ps["records_with_rows"] += st["records_with_rows"]
        for k in ("drops", "decontam", "secret", "invalid", "cand_rows", "cand_tokens", "cand_kind"):
            for x, v in st[k].items():
                ps[f"{k}:{x}"] += v
    length_loss = {}
    for s_, ps in per_source.items():
        def n(pfx):
            return sum(v for k, v in ps.items() if k.startswith("drops:") and pfx in k)
        full_len = sum(v for k, v in ps.items() if k.startswith("drops:trace_full_"))
        full_kept = ps.get("cand_kind:trace_full", 0)
        long_any = n("over_2048") + n("length_prefilter")
        kept = sum(v for k, v in ps.items() if k.startswith("cand_rows:"))
        length_loss[s_] = {
            "candidate_rows_kept": kept, "rows_dropped_by_2048_any_kind": long_any,
            "full_trace_fits": full_kept, "full_trace_too_long": full_len,
            "full_trace_fit_share": round(full_kept / (full_kept + full_len), 4) if full_kept + full_len else None,
            "no_think_too_long": n("nothink_over_2048") + n("nothink_length_prefilter"),
            "solution_split_rows": ps.get("cand_kind:trace_from_solution", 0)}
    decontam_total = collections.Counter()
    decontam_srcs = collections.Counter()
    for st in stats:
        decontam_total.update(st["decontam"])
        decontam_srcs.update(st["decontam_srcs"])
    manifest = {
        "name": "alder-sft-data-v1", "contract": "posttrain/CONTRACT.md v1 (26 Nov 2026)", "scale": a.scale,
        "code_commit": git_commit(), "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_train_tokens": target, "workers": workers,
        "format": {"tokenizer": "gpt2-ctl16", "max_tokens": 2048, "rendered_with": "posttrain/common/chat_format.py (the shared "
                   "renderer; sha256 in format.chat_format_sha256)",
                   "chat_format_sha256": hashlib.sha256(Path(__import__("fmt").CF.__file__).read_bytes()).hexdigest(),
                   "shards": "JSONL, zstd level 10, one conversation per line", "val_share": VAL_SHARE},
        "rows": counts["rows"], "train_tokens": counts["split"].get("train", {}).get("tokens", 0),
        "val_tokens": counts["split"].get("val", {}).get("tokens", 0),
        "files": counts["files"], "check": {"problems": counts["problems"], "max_tokens": counts["max_tokens"],
                                            "ok": not counts["problems"] and counts["max_tokens"] <= 2048},
        "by_mode": counts["mode"], "by_tag": counts["tag"], "by_source": counts["source"],
        "licenses": counts["license"], "generators": counts["generator"], "by_split": counts["split"],
        "mixture": asm, "length_rule": length_loss,
        "decontamination": {"method": "13-word n-grams, lab normalisation (udgam/decontam.py); tapes: any shared "
                            "gram or exact short item; panel: >= 2 grams; benchmarks: lab rule (>= 2 grams up to "
                            "1,500 words, else >= 3)", "indexes": index_stats, "rows_removed": dict(decontam_total),
                            "matched_sets": dict(decontam_srcs)},
        "secret_scan": {"patterns": sorted(__import__("filters").SECRET_PATTERNS), "rows_dropped": dict(sum(
            (collections.Counter({k.split(":", 1)[1]: v for k, v in ps.items() if k.startswith("secret:")})
             for ps in per_source.values()), collections.Counter())),
            "action": "row dropped; matched text never printed or stored"},
        "per_source": {s: dict(ps) for s, ps in per_source.items()},
        "units": [{"uid": st["uid"], "source": st["source"], "unit": st["unit"], "records": st["records"],
                   "secs": round(st["secs"], 1)} for st in stats],
        "seconds": {"indexes": round(t1 - t0), "collect": round(t2 - t1), "assemble": round(t3 - t2),
                    "verify": round(t4 - t3)},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({"rows": manifest["rows"], "train_tokens": manifest["train_tokens"],
                      "check": manifest["check"]}, indent=1))
    return manifest


if __name__ == "__main__":
    main()
