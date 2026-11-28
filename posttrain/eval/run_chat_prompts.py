"""Alder in its chat format on the founder's reading prompts (chat_prompts.json), from one saved state (26 Nov 2026).

    python -m run_chat_prompts --ckpt GEN_DIR --step 600 --label "SFT 600" --prompts chat_prompts.json --out OUT
        writes OUT/chat_prompts.json and OUT/CHAT.md

Every prompt in both modes (thinking off; thinking on, budget from the file), once greedy and once sampled
(temperature, top-k, seed + prompt number, from the file). Rendered by chat_format.build_prompt with the mode forced;
stops at <|im_end|> (or </tool_call>: the call is shown, no tool is run). No stop strings: these are not tapes.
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


def show_messages(msgs):
    L = []
    for m in msgs:
        body = m.get("content") or ""
        if m.get("tool_calls"):
            body += "".join(f"\n<|tool_call|>{C.tool_call_json(c)}</tool_call>" for c in m["tool_calls"])
        L.append(f"**{m['role']}**:\n~~~text\n{body.strip()}\n~~~")
    return L


def markdown(doc):
    s = doc["settings"]
    L = [f"# {doc['label']}: what it says in its chat format", "",
         "Each prompt is a conversation rendered in Alder's chat format (posttrain/CONTRACT.md section 1). The model "
         "answered twice per mode: **greedy** (always the most likely next piece) and **sampled** (one random draw, "
         f"temperature {s['temperature']}, top {s['top_k']}). **Thinking off** forces <|think_off|>; **thinking on** "
         f"forces <|think|> with up to {s['think_budget']} thinking tokens (\"cut\" = the budget ended the thinking). Up "
         f"to {s['reply_max']} reply tokens. Control tokens are shown by name. Nothing was picked or edited. [MEASURED]",
         ""]
    sub = None
    for it in doc["items"]:
        if it["subject"] != sub:
            sub = it["subject"]
            L += [f"## {sub.replace('_', ' ').capitalize()}", ""]
        L += [f"### {it['id']}", "", *show_messages(it["messages"]), "",
              f"*A good answer:* {it['what_a_good_answer_does']}", ""]
        for mode in ("no_think", "think"):
            for kind in ("greedy", "sampled"):
                a = it["answers"][mode][kind]
                tag = f"{'Thinking on' if mode == 'think' else 'Thinking off'}, {kind}"
                note = []
                if mode == "think":
                    note.append(f"{a['think_tokens']} thinking tokens" + (", cut" if a["forced_close"] else ""))
                note.append(f"stop: {a['stop']}")
                L += [f"**{tag}** ({'; '.join(note)}):"]
                if mode == "think" and a["thinking"] is not None:
                    L += ["<details><summary>thinking</summary>", "", "~~~text", a["thinking"].replace("~~~", "~ ~ ~"),
                          "~~~", "</details>", ""]
                L += ["~~~text", a["reply_visible"].replace("~~~", "~ ~ ~"), "~~~", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reply-max", type=int, default=0)
    ap.add_argument("--think-budget", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    import torch
    from rivals import alder_native as A
    P = json.load(open(a.prompts, encoding="utf-8"))
    s = dict(P["settings"])
    if a.reply_max:
        s["reply_max"] = a.reply_max
    if a.think_budget >= 0:
        s["think_budget"] = a.think_budget
    items = P["items"][:a.limit] if a.limit else P["items"]
    dev = A.device()
    t0 = time.time()
    gpt, cfg, _ = A.load_gpt(a.ckpt, a.step, dev)
    gen = G.ChatGen(gpt, dev)
    res = {}
    for mode in C.MODES:
        for kind in ("greedy", "sampled"):
            rows = []
            for i, it in enumerate(items):
                ids = C.build_prompt(it["messages"], force=mode)
                tb = min(s["think_budget"], 2048 - len(ids) - 1 - s["reply_max"]) if mode == "think" else None
                if tb is not None and tb < 0:
                    raise SystemExit(f"{it['id']}: prompt too long for 2,048 tokens")
                rows.append(G.Row(ids, s["reply_max"], tb, stop_at_call=True, stop_strings=False,
                                  sample=(s["temperature"], s["top_k"], s["seed"] + i) if kind == "sampled" else None))
            gen.run(rows, a.batch)
            res[(mode, kind)] = rows
            print(f"chat prompts {a.label} {mode} {kind}: {len(items)} done at {time.time() - t0:.0f} s", flush=True)
    out_items = []
    for i, it in enumerate(items):
        ans = {m: {} for m in C.MODES}
        for (mode, kind), rows in res.items():
            o = rows[i].out
            r = M.read_reply(o["ids"], mode)
            _, reply_ids, _ = M.split(o["ids"], mode)
            ans[mode][kind] = {"stop": o["stop"], "think_tokens": o["think_tokens"], "forced_close": o["forced_close"],
                               "reply_tokens": o["reply_tokens"], "thinking": r["thinking"],
                               "reply_visible": C.describe(reply_ids), "mapped": r["mapped"], "info": r["info"],
                               "ids": o["ids"], "prompt_tokens": len(rows[i].prompt)}
        out_items.append(dict(it, answers=ans))
    doc = {"label": a.label, "ckpt": os.path.basename(a.ckpt.rstrip("/")), "step": a.step, "settings": s,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else dev, "items": out_items}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "CHAT.md"), "w", encoding="utf-8") as f:
        f.write(markdown(doc))
    p = os.path.join(a.out, "chat_prompts.json")          # last: its presence means this state is done
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()
