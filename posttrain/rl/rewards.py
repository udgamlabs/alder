"""Reward checkers for Alder's RL with checkable answers (posttrain/rl, 26 Nov 2026).

One function decides every reward: `score(item, gen_ids, forced)`. It reads the model's generated ids with the shared
renderer's `parse_reply` (posttrain/common/chat_format.py, contract section 1) plus a strict structural scan of the
ids, then judges the reply against the item's gold. Nothing here runs model-written text: no eval, no exec, no
subprocess (code tasks are not in RL v1; see README.md).

Reward table (REWARDS; every number is a setting, these are the defaults):

    the reply breaks the format, or is cut off by the length budget      -1.0   (all items)
    answerable item:   right answer / right call                         +1.0
                       wrong answer / wrong call                          0.0
                       declines (<|no_answer|>)                           -0.5
    unanswerable item: declines (<|no_answer|>)                           +1.0
                       answers or calls anything                          -0.5

Why these numbers: format first (a broken reply is always the worst); on an answerable item a wrong attempt beats a
false decline, so the model is never paid to decline what it can work out (the contract keeps <|no_answer|> for
questions that cannot be answered from what is given); on an unanswerable item declining is the only paid action.
With the default mix (about 28% unanswerable items) a model that always declines scores about -0.08 a prompt and a
model that always answers about 0.72 x accuracy - 0.14, so neither blanket policy pays: only telling the two apart
does. Advantages are relative within each prompt's group, so what moves the model is the gap between these values
on the same prompt.

Gold kinds (item["gold"]["type"]):
  number   the final number of the reply equals gold["value"] exactly (as fractions: 2.50 == 5/2 == 2.5)
  span     the reply names gold["value"] and none of gold["others"] (other candidate values from the same passage)
  call     the reply's tool calls are exactly gold["calls"] (names and arguments; see calls_match)
  decline  the reply is a decline
"""
import json
import math
import re
from fractions import Fraction

REWARDS = {"malformed": -1.0, "truncated": -1.0, "right": 1.0, "wrong": 0.0, "false_decline": -0.5,
           "decline_ok": 1.0, "answered_unanswerable": -0.5}
MAX_DECLINE_REASON_CHARS = 300      # "<|no_answer|>{short reason} and nothing else" (contract section 1)
MAX_LEAD_CHARS_BEFORE_CALL = 600    # text the reply may carry before its tool calls
MAX_NUMBER_CHARS = 40               # longer digit runs are not read as an answer (guards odd parses)

# ------------------------------------------------------------------ numbers
_NUM = re.compile(r"(?<![\w.])(?:(-|\u2212)\$?|\$(-|\u2212)?\s?)?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s?/\s?(\d+)(?!\d|\.\d))?")
_BOXED = re.compile(r"\\boxed\s*\{")


def parse_number(text):
    """A number written in plain text -> Fraction, or None. Accepts 12, -3, 1,250, 2.75, $4.50, 3/4, 45%. Rejects
    anything else (words, 1e5, inf, nan)."""
    if text is None:
        return None
    t = text.strip().replace("\u2212", "-")
    t = re.sub(r"^\\text\{(.*)\}$", r"\1", t)
    t = t.replace("\\$", "$").replace("\\%", "%").replace("\\,", "").replace("{,}", ",")
    t = re.sub(r"\\(?:d)?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", t)
    t = t.strip().rstrip(".").strip()
    m = re.fullmatch(r"(-)?\s*\$?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(?:/\s*(\d+))?\s*%?\s*[A-Za-z]{0,12}\.?", t)
    if not m or len(t) > MAX_NUMBER_CHARS + 16:
        return None
    return _fraction(m.group(1), m.group(2), m.group(3), m.group(4))


def _fraction(sign, whole, frac, denom):
    digits = whole.replace(",", "")
    if len(digits) + len(frac or "") > MAX_NUMBER_CHARS:
        return None
    v = Fraction(int(digits)) + (Fraction(int(frac), 10 ** len(frac)) if frac else 0)
    if denom is not None:
        if int(denom) == 0:
            return None
        v = v / int(denom)
    return -v if sign else v


def numbers_in(text):
    """Every number in running text, in order, as Fractions."""
    out = []
    for m in _NUM.finditer(text or ""):
        v = _fraction(m.group(1) or m.group(2), m.group(3), m.group(4), m.group(5))
        if v is not None:
            out.append(v)
    return out


def boxed_contents(text):
    """Contents of every \\boxed{...} (balanced braces)."""
    out, i = [], 0
    while True:
        m = _BOXED.search(text, i)
        if not m:
            return out
        j, depth = m.end(), 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        if depth:
            return out + [None]           # unclosed box
        out.append(text[m.end():j - 1])
        i = j


def final_number(reply):
    """(value or None, how). With any \\boxed{}: every box must hold the same number (two different boxed numbers are
    a hedge: None). Without boxes: the last number of the reply."""
    boxes = boxed_contents(reply)
    if boxes:
        vals = [parse_number(b) for b in boxes]
        if any(v is None for v in vals) or len(set(vals)) != 1:
            return None, "boxed_unreadable_or_hedged"
        return vals[0], "boxed"
    nums = numbers_in(reply)
    return (nums[-1], "last_number") if nums else (None, "no_number")


def numbers_equal(a, b):
    """Exact equality. Every number here is a Fraction parsed from text (parse_number, numbers_in), and every gold is
    an exact integer or decimal, so no tolerance is needed; a relative tolerance accepted 192,000,001 for 192,000,000
    (found by the oracle test, 26 Nov)."""
    if a is None or b is None:
        return False
    return Fraction(a) == Fraction(b)


# ------------------------------------------------------------------ spans and calls
def _norm_text(s):
    return " ".join(str(s).casefold().split())


def _span_pattern(value):
    """Regex for one gold value in a reply: numbers by value (1,250 == 1250), words on word boundaries."""
    v = str(value).strip()
    num = parse_number(v)
    if num is not None and re.fullmatch(r"-?[\d,]+(?:\.\d+)?", v):
        return ("number", num)
    return ("text", re.compile(r"(?<!\w)" + re.escape(_norm_text(v)) + r"(?!\w)"))


def mentions(reply, value):
    kind, pat = _span_pattern(value)
    if kind == "number":
        return any(numbers_equal(x, pat) for x in numbers_in(reply))
    return bool(pat.search(_norm_text(reply)))


def _value_equal(got, want):
    if isinstance(want, bool) or isinstance(got, bool):
        return type(got) is type(want) and got == want
    if isinstance(want, (int, float)):
        return isinstance(got, (int, float)) and math.isfinite(float(got)) and abs(float(got) - float(want)) <= 1e-9 * max(1.0, abs(float(want)))
    if isinstance(want, str):
        return isinstance(got, str) and _norm_text(got) == _norm_text(want)
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(_value_equal(g, w) for g, w in zip(got, want))
    if isinstance(want, dict):
        return isinstance(got, dict) and set(got) == set(want) and all(_value_equal(got[k], want[k]) for k in want)
    return got == want


def calls_match(got, want):
    """Exactly the wanted calls, in any order: same tool names, the same argument names (no extra, none missing) and
    equal values (numbers by value and type family: a JSON number for a number; strings case- and space-insensitive)."""
    if len(got) != len(want):
        return False
    left = list(want)
    for g in got:
        hit = next((w for w in left if g.get("name") == w["name"] and _value_equal(g.get("arguments"), w["arguments"])), None)
        if hit is None:
            return False
        left.remove(hit)
    return True


# ------------------------------------------------------------------ structure
def structure_problems(ids, forced, ids_of, decode=None):
    """Problems the renderer's parse_reply does not flag, read from the raw generated ids: a tool call left open (no
    </tool_call> before <|im_end|>), text between or after tool calls (whitespace there is allowed), a tool call inside a
    tool call, a second mode token. `ids_of` maps control-token names to ids; `decode` turns ordinary ids into text."""
    TOOL_CALL, END_TOOL_CALL, END_THINK = ids_of["<|tool_call|>"], ids_of["</tool_call>"], ids_of["</think>"]
    IM_END, THINK, THINK_OFF = ids_of["<|im_end|>"], ids_of["<|think|>"], ids_of["<|think_off|>"]
    first_control = min(ids_of.values())
    ids = list(ids)
    if IM_END in ids:
        ids = ids[:ids.index(IM_END)]
    probs = []
    start = 0
    if forced is None:
        if not ids or ids[0] not in (THINK, THINK_OFF):
            probs.append("no mode token")
        else:
            forced, start = ("think" if ids[0] == THINK else "no_think"), 1
    body = ids[start:]
    if forced == "think":
        if END_THINK not in body:
            return probs + ["thinking never closed"]
        body = body[body.index(END_THINK) + 1:]
    if THINK in body or THINK_OFF in body or END_THINK in body:
        probs.append("a mode token inside the reply")

    def blank(gap):
        if any(x >= first_control or x == 50256 for x in gap):
            return False
        return decode is not None and not decode(gap).strip()

    if TOOL_CALL in body:
        inside, gap = False, []
        for x in body[body.index(TOOL_CALL):]:
            if x == TOOL_CALL:
                if inside:
                    probs.append("a tool call inside a tool call")
                    break
                if gap and not blank(gap):
                    probs.append("text between tool calls")
                    break
                inside, gap = True, []
            elif x == END_TOOL_CALL:
                inside = False          # a stray </tool_call> outside a call is flagged by parse_reply
            elif not inside:
                gap.append(x)
        else:
            if inside:
                probs.append("a tool call left open (no </tool_call>)")
            elif gap and not blank(gap):
                probs.append("text after a tool call")
    return probs


# ------------------------------------------------------------------ the judge
def score(item, gen_ids, forced, cf, rewards=None):
    """Judge one generated reply. `cf` is the chat_format module (passed in, so this file imports nothing of the
    trainer); `forced` is the mode token the prompt ended with ("think", "no_think" or None).
    Returns {"reward", "outcome", "why", "answerable"}."""
    R = rewards or REWARDS
    gold = item["gold"]
    answerable = gold["type"] != "decline"
    out = cf.parse_reply(gen_ids, forced=forced)

    def res(outcome, why=""):
        return {"reward": float(R[outcome]), "outcome": outcome, "why": why, "answerable": answerable,
                "n_tokens": out["n_tokens"]}

    if out["ended"] != "im_end":
        return res("truncated", out["ended"])
    dec = lambda xs: cf.ENC.decode(list(xs))  # noqa: E731
    probs = list(out["unexpected"]) + structure_problems(gen_ids, forced, cf.ID, dec)
    if probs:
        return res("malformed", "; ".join(probs[:3]))
    if out["mode"] == "think" and not (out["reply"].strip() or out["tool_calls"] or out["no_answer"]):
        return res("malformed", "nothing after the thinking")
    offered = item.get("tool_names") or []
    bad_json = [c for c in out["tool_calls"] if "error" in c]
    if bad_json:
        return res("malformed", "a tool call that is not valid JSON")
    if out["tool_calls"] and not offered:
        return res("malformed", "a tool call where no tool is offered")
    if out["no_answer"]:
        reason = out["no_answer_reason"] or ""
        if not reason.strip():
            return res("malformed", "a decline without a reason")
        if len(reason) > MAX_DECLINE_REASON_CHARS:
            return res("malformed", "a decline whose reason is too long")
        if "\\boxed" in reason or out["tool_calls"]:
            return res("malformed", "a decline that also gives an answer or calls a tool")
        return res("false_decline" if answerable else "decline_ok")
    reply = out["reply"]
    if not reply.strip() and not out["tool_calls"]:
        return res("malformed", "an empty reply")
    if not answerable:
        return res("answered_unanswerable", "answered or called")
    kind = gold["type"]
    if kind == "call":
        if out["tool_calls"] and len(reply) > MAX_LEAD_CHARS_BEFORE_CALL:
            return res("malformed", "too much text before the tool call")
        unknown = [c["name"] for c in out["tool_calls"] if c["name"] not in offered]
        if unknown:
            return res("wrong", f"called a tool that is not offered: {unknown[0]}")
        ok = calls_match(out["tool_calls"], gold["calls"])
        return res("right" if ok else "wrong", "" if ok else ("no call" if not out["tool_calls"] else "call differs"))
    if out["tool_calls"]:
        return res("wrong", "a tool call where a direct answer is wanted")
    if kind == "number":
        want = parse_number(str(gold["value"]))
        if want is None:
            raise ValueError(f"item {item.get('id')}: gold {gold['value']!r} is not a number")
        got, how = final_number(reply)
        return res("right" if numbers_equal(got, want) else "wrong", how)
    if kind == "span":
        if not mentions(reply, gold["value"]):
            return res("wrong", "gold value not named")
        clash = [o for o in gold.get("others", []) if str(o) != str(gold["value"]) and mentions(reply, o)]
        return res("wrong" if clash else "right", "also names another candidate value" if clash else "")
    raise ValueError(f"unknown gold type {kind!r}")


def summarize(records):
    """records: dicts with family, outcome, reward, answerable. Per-family and overall rates for logs and evals."""
    fams = {}
    for r in records:
        for key in (r["family"], "all"):
            f = fams.setdefault(key, {"n": 0, "reward": 0.0, "answerable": 0, "unanswerable": 0, "right": 0,
                                      "false_decline": 0, "decline_ok": 0, "malformed": 0, "truncated": 0, "tokens": 0})
            f["n"] += 1
            f["reward"] += r["reward"]
            f["tokens"] += r.get("n_tokens", 0)
            f["answerable" if r["answerable"] else "unanswerable"] += 1
            if r["outcome"] in ("right", "false_decline", "decline_ok", "malformed", "truncated"):
                f[r["outcome"]] += 1
    out = {}
    for k, f in fams.items():
        a, u, n = f["answerable"], f["unanswerable"], f["n"]
        out[k] = {"n": n, "reward": f["reward"] / n,
                  "right_rate": f["right"] / a if a else None,              # right answers of the answerable
                  "false_decline_rate": f["false_decline"] / a if a else None,
                  "decline_accuracy": f["decline_ok"] / u if u else None,  # declined, of the unanswerable
                  "malformed_rate": (f["malformed"] + f["truncated"]) / n, "truncated_rate": f["truncated"] / n,
                  "mean_tokens": f["tokens"] / n}
    return out


if __name__ == "__main__":
    print(json.dumps(REWARDS, indent=1))
