"""Tapes v3 in Alder's CHAT format (26 Nov 2026), for SFT checkpoints of the frozen trainer's GPT. Generation only;
scoring is the frozen tape scorer, unchanged (rivals.alder_score noexec on the GPU machine, rivals.score_v3 in the PC
sandbox), run on the two readings this writes.

    python -m run_chat_v3 --items items_v3.jsonl --examples examples_v3.json --ckpt GEN_DIR --step 600 \
        --mode no_think --batch 16 --n 500 --n-fresh 300 --out OUT          # (cwd = rc/, eval/ on PYTHONPATH)
    python -m run_chat_v3 ... --mode think --think-budget 512 ...

The same items, worked examples, limits and rules as the base check (jobs/aldereval1) and as Laghu's and Gargi's
chat-format runs (rivals/udgam_hf.py laghu_chat / gargi_chat):
- system turn = the tape's own rules + its 3 worked examples (run_rival_v3.system_with, unchanged); user turn(s) = the
  item's messages; earlier assistant turns of an item are rendered as no-think answers (they have no thinking);
- rendered by posttrain/common/chat_format.build_prompt with the mode forced (<|think|> or <|think_off|>);
- the base runs' shot-dropping rule: worked examples dropped from the end until the prompt fits 2,048 minus the reply
  limit (256 new tokens, 400 on code_write) minus 1 (room for </think>); a 0-example prompt still too long keeps its
  end and is marked truncated. Both modes therefore see the same prompts but for the mode token;
- think mode: thinking budget per item = min(--think-budget, what is left of 2,048); see chatgen.py;
- greedy; replies stop as chatgen.py says;
- tool_steps runs its frozen loop (tapes/v3/tool_steps.Episode: backend, faults, 8 turns, judging) in chat form. Two
  episode sets run side by side, one per reading: WITH the mapping a native <|tool_call|> is executed and its result
  comes back as a tool block (<|im_start|>tool\\n<|tool_response|>{json}</tool_response><|im_end|>); a call written as
  the tape's text line (CALL {...}) is executed in both sets and its result comes back as the tape's user turn
  ("Result of the call:\\n{json}"), exactly as Laghu and Gargi got it. WITHOUT the mapping a native call is not a call,
  so the episode ends there. Identical prompts of the two sets are generated once. Earlier answers go back into the
  conversation as generated (thinking included); if a conversation would not fit, earlier thinking is emptied before
  any worked example is dropped.
Writes OUT/chat_3shot.jsonl (everything: ids, readable text, both readings, stop reasons), OUT/mapped/outputs_3shot.jsonl
and OUT/unmapped/outputs_3shot.jsonl (the scorer's input form), OUT/summary.json. Resume: every finished batch is
appended to OUT/part_<tape>.jsonl, tool_steps saves its episodes after every round; the two readings are rebuilt from
chat_3shot.jsonl. No model-written code runs here.
"""
import argparse
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(os.path.dirname(_HERE), "common")
for p in (_HERE, _COMMON):
    if p not in sys.path:
        sys.path.insert(0, p)

import chat_format as C  # noqa: E402
import chatgen as G  # noqa: E402
import mapping as M  # noqa: E402

CTX = 2048
READINGS = ("mapped", "unmapped")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def enc_text(s):
    return C.encoding().encode_ordinary(s)


def base_prompt(item, ex, k, mode, messages=None):
    from rivals.run_rival_v3 import system_with
    msgs = [{"role": "system", "content": system_with(item, ex, k)}] + list(messages or item["messages"])
    return C.build_prompt(msgs, force=mode)


def fit(item, ex, shots, mode, reply_max, tail=(), tail_stripped=None):
    """(ids, examples used, truncated, history thinking emptied) for one model turn."""
    limit = CTX - reply_max - 1
    for k in range(shots, -1, -1):
        base = base_prompt(item, ex, k, mode)
        for strip, t in ((False, tail), (True, tail_stripped)):
            if strip and (tail_stripped is None or list(tail_stripped) == list(tail)):
                continue
            ids = base + list(t)
            if len(ids) <= limit:
                return ids, k, 0, int(strip)
    ids = base + list(tail_stripped if tail_stripped is not None else tail)
    return ids[-limit:], 0, 1, int(tail_stripped is not None)


def test_cap(n):
    """CPU tests only (ALDEREVAL_CPU_TEST=1 with ALDER_TEST_MAX_NEW): fewer new tokens. Never set on a GPU run."""
    cap = os.environ.get("ALDER_TEST_MAX_NEW") if os.environ.get("ALDEREVAL_CPU_TEST") == "1" else None
    return min(n, int(cap)) if cap else n


def think_budget(mode, prompt_len, reply_max, cap):
    if mode != "think":
        return None
    return max(0, min(cap, CTX - prompt_len - 1 - reply_max))


def record(item, row, mode, k, trunc):
    out = row.out
    r = M.read_reply(out["ids"], mode)
    return {"id": item["id"], "tape": item["tape"], "kind": item["kind"], "mode": mode, "shots": k,
            "prompt_tokens": len(row.prompt), "truncated": trunc, "think_budget": row.think_budget,
            "stop": out["stop"], "think_tokens": out["think_tokens"], "forced_close": out["forced_close"],
            "reply_tokens": out["reply_tokens"], "ids": out["ids"], "text": M.visible(out["ids"]),
            "mapped": r["mapped"], "unmapped": r["unmapped"], "info": r["info"]}


def run_group(gen, items, ex, shots, mode, cap, reply_max, batch, part):
    rows, used, trunc = [], [], []
    for it in items:
        ids, k, t, _ = fit(it, ex, shots, mode, reply_max)
        rows.append(G.Row(ids, test_cap(reply_max), think_budget(mode, len(ids), reply_max, test_cap(cap))))
        used.append(k)
        trunc.append(t)
    saved = {}
    if os.path.exists(part):
        good = []
        for line in open(part, encoding="utf-8"):
            try:
                b = json.loads(line)
            except ValueError:
                continue
            if len(b.get("items", [])) == len(b.get("idx", [None])):
                good.append(b)
                saved.update({i: r for i, r in zip(b["idx"], b["items"])})
        with open(part, "w", encoding="utf-8") as f:
            for b in good:
                f.write(json.dumps(b, ensure_ascii=False) + "\n")
        log("resume", part, len(saved))

    def on_batch(s, idx, rs, sec):
        recs = [record(items[i], rows[i], mode, used[i], trunc[i]) for i in idx]
        b = {"s": s, "idx": idx, "items": recs, "seconds": round(sec, 2), "peak_gb": peak_gb()}
        with open(part, "a", encoding="utf-8") as f:
            f.write(json.dumps(b, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        saved.update(dict(zip(idx, recs)))
        log(os.path.basename(part), len(saved), "/", len(items))

    gen.run(rows, batch, on_batch=on_batch, done=set(saved))
    return [saved[i] for i in range(len(items))]


def peak_gb():
    import torch
    return round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0


# ------------------------------------------------------------------ tool_steps
def _cont(mode, result, native):
    """ids after a generated answer that made a call: close the answer, give the result, open the next answer."""
    nl = enc_text("\n")
    if native:
        return [C.IM_END] + nl + C.tool_results_continuation([result], force=mode)
    return ([C.IM_END] + nl + [C.IM_START] + enc_text("user\nResult of the call:\n" + result) + [C.IM_END] + nl
            + [C.IM_START] + enc_text("assistant\n") + [C.THINK if mode == "think" else C.THINK_OFF])


class Ep:
    """One tool_steps episode in one reading: the frozen Episode (backend, calls, faults, final) plus the chat history."""

    def __init__(self, item, reading):
        from tapes.v3 import tool_steps
        self.e = tool_steps.Episode(item)
        self.item, self.reading = item, reading
        self.segs = []          # [{"out": generator out, "cont": ids}]
        self.turns = []         # per model turn: shots, prompt tokens, truncated, thinking emptied, stop, think tokens
        self.gen = []           # per model turn: the record of what was generated (ids, text, both readings)

    def tails(self):
        full, stripped = [], []
        for s in self.segs:
            full += G.history_ids(s["out"]) + s["cont"]
            stripped += G.history_ids(s["out"], strip_thinking=True) + s["cont"]
        return full, stripped

    def dump(self):
        e = self.e
        return {"messages": e.messages, "replies": e.replies, "calls": e.calls, "faults": e.faults, "state": e.state,
                "done": e.done, "final": e.final, "segs": self.segs, "turns": self.turns, "gen": self.gen}

    def load(self, s):
        e = self.e
        e.messages, e.replies, e.calls, e.faults, e.state, e.done, e.final = (
            s["messages"], s["replies"], s["calls"], s["faults"], s["state"], s["done"], s["final"])
        self.segs, self.turns, self.gen = s["segs"], s["turns"], s["gen"]


def run_tool_steps(gen, items, ex, shots, mode, cap, batch, state_path):
    reply_max = 256
    eps = {(it["id"], rd): Ep(it, rd) for it in items for rd in READINGS}
    rnd = 0
    if os.path.exists(state_path):
        st = json.load(open(state_path))
        for key, s in st["episodes"].items():
            iid, rd = key.rsplit("|", 1)
            eps[(iid, rd)].load(s)
        rnd = st["round"]
        log("tool_steps resume, round", rnd)
    while True:
        active = [k for k, ep in eps.items() if not ep.e.done]
        if not active:
            break
        rnd += 1
        uniq, rows, plan = {}, [], {}
        for key in active:
            ep = eps[key]
            full, stripped = ep.tails()
            ids, k, t, strip = fit(ep.item, ex, shots, mode, reply_max, full, stripped if mode == "think" else None)
            tk = tuple(ids)
            if tk not in uniq:
                uniq[tk] = len(rows)
                rows.append(G.Row(ids, test_cap(reply_max), think_budget(mode, len(ids), reply_max, test_cap(cap)),
                                  stop_at_call=True))
            plan[key] = (uniq[tk], k, t, strip)
        gen.run(rows, batch)
        for key in active:
            ep = eps[key]
            j, k, t, strip = plan[key]
            row = rows[j]
            out = row.out
            r = M.read_reply(out["ids"], mode)
            n_calls = len(ep.e.calls)
            ep.e.step(r[key[1]])
            ep.turns.append({"shots": k, "prompt_tokens": len(row.prompt), "truncated": t, "thinking_emptied": strip,
                             "think_budget": row.think_budget, "stop": out["stop"], "think_tokens": out["think_tokens"],
                             "forced_close": out["forced_close"], "reply_tokens": out["reply_tokens"],
                             "shared": sum(1 for v in plan.values() if v[0] == j) > 1})
            ep.gen.append({"ids": out["ids"], "text": M.visible(out["ids"]), "mapped": r["mapped"],
                           "unmapped": r["unmapped"], "info": r["info"]})
            if len(ep.e.calls) > n_calls and not ep.e.done:
                native = key[1] == "mapped" and r["info"]["first_call"] == "native"
                ep.segs.append({"out": out, "cont": _cont(mode, json.dumps(ep.e.calls[-1]["result"]), native),
                                "native": native})
        tmp = state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"round": rnd, "episodes": {f"{i}|{rd}": ep.dump() for (i, rd), ep in eps.items()}}, f)
        os.replace(tmp, state_path)
        log("tool_steps round", rnd, "active", len(active), "generated", len(rows))
    recs = []
    for it in items:
        one = {"id": it["id"], "tape": "tool_steps", "kind": it["kind"], "mode": mode}
        for rd in READINGS:
            ep = eps[(it["id"], rd)]
            one[rd] = {"episode": ep.e.record(), "turns": ep.turns, "gen": ep.gen,
                       "native_results": sum(1 for s in ep.segs if s.get("native"))}
        recs.append(one)
    return recs


# ------------------------------------------------------------------ the two readings for the scorer
def scorer_rows(rec, reading):
    """One outputs_3shot.jsonl row of the frozen scorer's form (rivals.run_rival_v3)."""
    if rec["tape"] == "tool_steps":
        x = rec[reading]
        return {"id": rec["id"], "tape": "tool_steps", "kind": rec["kind"], "episode": x["episode"],
                "shots": [t["shots"] for t in x["turns"]], "prompt_tokens": [t["prompt_tokens"] for t in x["turns"]],
                "truncated": sum(t["truncated"] for t in x["turns"])}
    return {"id": rec["id"], "tape": rec["tape"], "kind": rec["kind"], "raw": rec[reading], "shots": rec["shots"],
            "prompt_tokens": rec["prompt_tokens"], "truncated": rec["truncated"]}


def load_records(path):
    rows = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            rows[r["id"]] = r
    return rows


def write_readings(out, recs_in_order):
    for rd in READINGS:
        d = os.path.join(out, rd)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "outputs_3shot.jsonl")
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            for r in recs_in_order:
                f.write(json.dumps(scorer_rows(r, rd), ensure_ascii=False) + "\n")
        os.replace(p + ".tmp", p)


def chat_stats(recs):
    """What the answers looked like, per tape: thinking, stops, native pieces, protocol lines."""
    by = {}
    for r in recs:
        turns = [dict(t, info=g["info"]) for rd in ("mapped",) for t, g in zip(r[rd]["turns"], r[rd]["gen"])] \
            if r["tape"] == "tool_steps" else [dict(r)]
        by.setdefault(r["tape"], []).extend(turns)
    out = {}
    for t, xs in by.items():
        n = len(xs)
        th = [x["think_tokens"] for x in xs if x.get("think_tokens") is not None]
        stops = {}
        for x in xs:
            stops[x["stop"]] = stops.get(x["stop"], 0) + 1
        out[t] = {"answers": n, "stops": stops,
                  "mean_think_tokens": sum(th) / len(th) if th else None,
                  "thinking_cut_by_budget": sum(bool(x.get("forced_close")) for x in xs),
                  "mean_reply_tokens": sum(x["reply_tokens"] for x in xs) / n,
                  "native_calls": sum(x["info"]["native_calls"] for x in xs),
                  "bad_native_calls": sum(x["info"]["bad_native_calls"] for x in xs),
                  "no_answer": sum(bool(x["info"]["no_answer"]) for x in xs),
                  "stray_control_tokens": sum(len(x["info"]["stray"]) for x in xs),
                  "empty_reply": sum(x["info"]["reply_tokens"] == 0 for x in xs),
                  "fewer_than_3_examples": sum(x.get("shots", 3) < 3 for x in xs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--examples", required=True)
    ap.add_argument("--ckpt", required=True, help="generation folder with model_<step>.pt and meta_<step>.json")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--mode", required=True, choices=C.MODES)
    ap.add_argument("--think-budget", type=int, default=512)
    ap.add_argument("--settings", type=int, default=3, choices=[0, 3])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--n-fresh", type=int, default=300)
    ap.add_argument("--tapes", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mem-frac", type=float, default=0.92)
    a = ap.parse_args()
    from rivals import alder_native as A
    from rivals.run_rival_v3 import check_frozen
    from tapes.v3.suite import MAX_NEW, NEW, TAPES
    import torch
    fz = check_frozen(a.items, a.examples)
    dev = A.device()
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    os.makedirs(a.out, exist_ok=True)
    items = [json.loads(line) for line in open(a.items, encoding="utf-8")]
    ex = json.load(open(a.examples, encoding="utf-8"))
    by = {}
    for it in items:
        by.setdefault(it["tape"], []).append(it)
    want = TAPES if a.tapes == "all" else a.tapes.split(",")
    t0 = time.time()
    gpt, cfg, meta = A.load_gpt(a.ckpt, a.step, dev)
    gen = G.ChatGen(gpt, dev)
    log("loaded", a.label or a.ckpt, round(time.time() - t0, 1), "s")
    sp = os.path.join(a.out, "summary.json")
    S = json.load(open(sp)) if os.path.exists(sp) else {}
    S.update({"label": a.label, "ckpt": os.path.basename(a.ckpt.rstrip("/")), "step": a.step, "mode": a.mode,
              "think_budget": a.think_budget if a.mode == "think" else None, "shots": a.settings, "ctx": CTX,
              "batch": a.batch, "n": a.n, "n_fresh": a.n_fresh, "frozen_v3": fz.get("frozen"),
              "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else dev, "versions": {"torch": torch.__version__},
              "chat_format_sha256": _sha(C.__file__), "mapping_sha256": _sha(M.__file__)})
    S.setdefault("tapes", {})
    cp = os.path.join(a.out, "chat_3shot.jsonl")
    done = load_records(cp)
    with open(cp, "w", encoding="utf-8") as f:          # drop a torn last line, keep the rest
        for r in done.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    order = [it["id"] for t in TAPES for it in by[t][:a.n if t in NEW else a.n_fresh]]
    write_readings(a.out, [done[i] for i in order if i in done])
    for t in want:
        its = by[t][:a.n if t in NEW else a.n_fresh]
        if all(it["id"] in done for it in its):
            continue
        tt = time.time()
        if t == "tool_steps":
            recs = run_tool_steps(gen, its, ex, a.settings, a.mode, a.think_budget, a.batch,
                                  os.path.join(a.out, "tool_steps.state.json"))
        else:
            recs = run_group(gen, its, ex, a.settings, a.mode, a.think_budget, MAX_NEW.get(t, 256), a.batch,
                             os.path.join(a.out, f"part_{t}.jsonl"))
        with open(cp, "a", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        done.update({r["id"]: r for r in recs})
        write_readings(a.out, [done[i] for i in order if i in done])
        S["tapes"][t] = {"n": len(its), "seconds": round(time.time() - tt, 1)}
        S["chat_stats"] = chat_stats(list(done.values()))
        S["oom_splits"] = G.SPLITS
        _dump(sp, S)
        log("DONE tape", t, S["tapes"][t])
    S["chat_stats"] = chat_stats(list(done.values()))
    S["wall_s"] = round(time.time() - t0, 1)
    _dump(sp, S)
    log("ALL DONE", S["wall_s"])


def _sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _dump(p, obj):
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()
