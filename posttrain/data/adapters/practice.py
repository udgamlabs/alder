"""Our own practice programs (reasoning-core/practice, pools written by Qwen3-32B-AWQ, Apache-2.0), converted from
FORMAT v0 to the contract format, and the decline-example builder.

Conversion (no new words are written here: every sentence comes from the generators and their pools):
  TOOLS: [...] -> 'Tools:' + one {"name", "description", "parameters"} per line (args -> JSON-schema properties,
                  every argument required, as the generators treat them)
  <|call|>{"tool", "args"}  -> tool_calls [{"name", "arguments"}]
  <|result|>...             -> a tool message
  <|cannot|>reason          -> no_answer: true, content = reason
  <|ask|>question           -> the question as the reply (a clarifying question is ordinary text)
  <|quote|>span             -> the span on its own line in double quotes after the answer (<|cite|> is unused in v1)
Think rows: the working lines the program wrote ("8 * 21 = 168", "I'll run the code to confirm it.") before the
first call or answer of a turn move into `thinking`; turns without working get empty thinking.

Seeds: SFT uses its own seed (SEED below), different from every pretraining lane seed, so the conversations are new
draws (templates are shared with pretraining stage S3, which held these families at 4%).

Decline builder (`decline_twins`): for the families that have an unanswerable mode, the same (seed, index) is drawn
in the answerable mode and in the unanswerable mode. The generators choose the mode first and draw everything else
from the same random stream, so the twins share names and numbers and differ in the missing fact: calc_code
plain/missing (a needed quantity is absent), not_in_passage (the asked fact is absent; its answerable twin is
read_quote-like 'search_twice_success'), tool_choice one/none (no offered tool fits). Never built from the tapes.
"""

import json
import re
import sys
from pathlib import Path

from .common import finish, make_row

GEN = "udgam practice v0 programs (wording pools: Qwen/Qwen3-32B-AWQ, Apache-2.0)"
LICENSE = "Udgam Labs own data (program-generated)"
SEED = 26112601
PIECE = re.compile(r"<\|(bos|system|user|assistant|result|call|quote|cannot|ask|end)\|>")

FAMILY_SHARES = {  # SFT shares (README's v0 first guess, tilted towards tools and declines)
    "calc_code": 0.20, "read_quote": 0.10, "not_in_passage": 0.12, "tool_choice": 0.18, "state_turns": 0.08,
    "pushback": 0.08, "planted": 0.06, "ask_clarify": 0.08, "notes": 0.10,
}
TWINS = {"calc_code": ("plain", "missing"), "not_in_passage": ("search_twice_success", "search_twice_fail"),
         "tool_choice": ("one", "none")}
WORK_LINE = re.compile(r"^\s*[-\d.()+*/ =,]+$")


def _practice_import(practice_parent):
    if str(practice_parent) not in sys.path:
        sys.path.insert(0, str(practice_parent))
    from practice import generate  # noqa: F401
    from practice.pools import Pools
    return generate, Pools


def parse_v0(text):
    """FORMAT v0 text -> contract messages. Raises ValueError on anything unexpected."""
    toks = PIECE.split(text)
    # PIECE.split gives [text, name, text, name, ...]
    seq = []
    it = iter(toks)
    seq.append(("text", next(it)))
    for name in it:
        seq.append(("piece", name))
        seq.append(("text", next(it, "")))
    msgs, i, cur = [], 0, None

    def need_text(j):
        if seq[j][0] != "text":
            raise ValueError("expected text")
        return seq[j][1]

    while i < len(seq):
        kind, val = seq[i]
        if kind == "text":
            if val.strip():
                if cur is None:
                    raise ValueError(f"stray text {val[:40]!r}")
                cur["content"] += val
            i += 1
            continue
        if val == "bos":
            i += 1
            continue
        if val in ("system", "user", "result"):
            body = need_text(i + 1)
            if seq[i + 2] != ("piece", "end"):
                raise ValueError("unclosed block")
            if val == "system":
                msgs.append({"role": "system", "content": _tools_v0(body)})
            elif val == "user":
                msgs.append({"role": "user", "content": body.strip()})
            else:
                msgs.append({"role": "tool", "content": body.strip()})
            cur = None
            i += 3
            continue
        if val == "assistant":
            cur = {"role": "assistant", "content": ""}
            msgs.append(cur)
            i += 1
            continue
        if val in ("call", "quote", "cannot", "ask"):
            if cur is None:
                raise ValueError("marker outside assistant")
            body = need_text(i + 1)
            if seq[i + 2] != ("piece", "end"):
                raise ValueError("unclosed marker")
            if val == "call":
                c = json.loads(body)
                cur.setdefault("tool_calls", []).append({"name": c["tool"], "arguments": c["args"]})
            elif val == "quote":
                cur["content"] = cur["content"].rstrip() + f'\n"{body.strip()}"'
            elif val == "cannot":
                if cur["content"].strip():
                    raise ValueError("text before cannot")
                cur["content"] = body.strip()
                cur["no_answer"] = True
            else:
                cur["content"] = cur["content"].rstrip() + ("\n" if cur["content"].strip() else "") + body.strip()
            i += 3
            continue
        if val == "end":  # closes the assistant turn
            if cur is not None:
                cur["content"] = cur["content"].strip()
            cur = None
            i += 1
            continue
        raise ValueError(f"unknown piece {val}")
    return msgs


def _tools_v0(body):
    body = body.strip()
    if not body.startswith("TOOLS:"):
        return body
    tools = json.loads(body[len("TOOLS:"):].strip())
    lines = []
    for t in tools:
        args = t.get("args") or {}
        params = {"type": "object", "properties": args, "required": list(args)}
        lines.append(json.dumps({"name": t["name"], "description": t.get("description") or "",
                                 "parameters": params}, ensure_ascii=False))
    return "Tools:\n" + "\n".join(lines)


def to_think(msgs):
    out = []
    for m in msgs:
        if m["role"] != "assistant":
            out.append(m)
            continue
        m = dict(m)
        if m.get("no_answer"):
            m["thinking"] = ""
            out.append(m)
            continue
        lines = m["content"].split("\n")
        k = 0
        if m.get("tool_calls"):
            k = len(lines)  # everything before the call is working
        else:
            while k < len(lines) - 1 and WORK_LINE.match(lines[k]):
                k += 1
        m["thinking"] = "\n".join(lines[:k]).strip()
        m["content"] = "\n".join(lines[k:]).strip()
        if not m["content"] and not m.get("tool_calls"):
            m["content"], m["thinking"] = m["thinking"], ""
        out.append(m)
    return out


def tags_for(family, msgs):
    t = {"practice", f"practice_{family}"}
    if family in ("calc_code", "state_turns", "pushback", "ask_clarify"):
        t.add("math")
    if family in ("read_quote", "not_in_passage", "planted"):
        t.add("reading")
    if any(m.get("tool_calls") for m in msgs):
        t.add("tools")
    if any(m.get("no_answer") for m in msgs):
        t.add("decline")
    if family == "ask_clarify" or (family == "tool_choice" and any(
            m["role"] == "assistant" and not m.get("tool_calls") and not m.get("no_answer") for m in msgs[:-1])):
        t.add("clarify")
    return sorted(t)


def rows_from(family, seed, index, text, mode_choice):
    msgs = parse_v0(text)
    out, drops = [], []
    modes = [mode_choice]
    for mode in modes:
        if mode == "think":
            m2 = to_think(msgs)
            if not any((m.get("thinking") or "").strip() for m in m2 if m["role"] == "assistant"):
                mode = "no_think"
                m2 = msgs
        else:
            m2 = msgs
        r = make_row(f"udgam/practice@v0:{family}:seed{seed}", LICENSE, GEN, mode, m2, tags_for(family, msgs),
                     f"{family}:{seed}:{index}")
        r, why = finish(r)
        (out.append(r) if r else drops.append(why))
    return out, drops


def mode_for(family, index, think_share=0.3):
    import hashlib
    x = int(hashlib.sha1(f"mode:{family}:{index}".encode()).hexdigest()[:8], 16) / 2 ** 32
    return "think" if x < think_share else "no_think"


def generate_rows(practice_parent, pools_dir, family, start, n, seed=SEED, forced_mode=None):
    """Yield (rows, drops) for n practice conversations of one family."""
    generate, Pools = _practice_import(practice_parent)
    P = Pools(str(pools_dir), family)
    if not P.usable_for_training:
        raise RuntimeError(f"practice pools for {family} not usable for training")
    for i in range(start, start + n):
        text, meta = generate.one(family, seed, i, P, mode=forced_mode)
        try:
            yield rows_from(family, seed, i if forced_mode is None else f"{i}:{forced_mode}", text,
                            mode_for(family, i))
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            yield [], [f"parse_error:{type(e).__name__}"]


def decline_twins(practice_parent, pools_dir, family, start, n, seed=SEED + 1):
    """Answerable and unanswerable twins drawn from the same (seed, index)."""
    generate, Pools = _practice_import(practice_parent)
    P = Pools(str(pools_dir), family)
    if not P.usable_for_training:
        raise RuntimeError(f"practice pools for {family} not usable for training")
    ok_mode, no_mode = TWINS[family]
    for i in range(start, start + n):
        rows, drops = [], []
        mode = mode_for(family, i)
        for fm in (ok_mode, no_mode):
            text, meta = generate.one(family, seed, i, P, mode=fm)
            try:
                rr, dd = rows_from(family, seed, f"{i}:twin:{fm}", text, mode)
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                rr, dd = [], [f"parse_error:{type(e).__name__}"]
            for r in rr:
                r["tags"] = sorted(set(r["tags"]) | {"twin"})
            rows += rr
            drops += dd
        yield rows, drops


PRACTICE_PARENT = Path(__file__).resolve().parents[3]  # reasoning-core/ (practice/ lives there)
