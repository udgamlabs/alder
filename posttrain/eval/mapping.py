"""The open-answer test mapping (posttrain/CONTRACT.md section 1, evaluation only): what a chat-format reply of Alder
says, written in the tapes' own reply protocol so the frozen tape reader (tapes/v3/common.py Reading) can judge it.

    from mapping import read_reply
    r = read_reply(generated_ids, forced="no_think")     # ids after the prompt (the prompt ended with the mode token)
    r["mapped"]      # what the tapes score WITH the mapping
    r["unmapped"]    # what the tapes score WITHOUT the mapping

The mapping, exactly:
- thinking (between <|think|> and </think>) is dropped before scoring, in both readings: it is not part of the reply;
- WITH the mapping, in the order the pieces appear in the reply:
    <|no_answer|>{reason}                      -> a line  "CANNOT: {reason}"          (reason = text up to the next
                                                  control token or the end)
    <|tool_call|>{"name": N, "arguments": A}</tool_call>
                                               -> a line  'CALL {"tool": N, "args": A}'   (the tape's call line)
  a call body that is valid JSON with the tape's own keys {"tool", "args"} is passed through as written; a body that is
  not valid JSON becomes "CALL " + body as written, which the tape reader then treats as a malformed call;
- WITHOUT the mapping: every control token is removed and the text between them is kept as written (so a decline's
  reason and a call's JSON are plain text, and neither is read as a decline or a call);
- any other control token inside the reply (<|im_start|>, <|think|> again, <|cite|>, reserved ids, ...) is removed in
  both readings and counted in `stray`.
Text before <|no_answer|> is kept (the tape reader decides what a reply that hedges is worth); it is counted in
`text_before_no_answer`. Plain-text protocol lines the model writes itself (CANNOT:, CALL, Answer:) stay as written in
both readings. Never copy this protocol into training data (contract section 1).

This file imports only chat_format (posttrain/common) and json, so the RL helper can reuse it for reward checks.
"""
import json
import os
import re
import sys

_COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

import chat_format as C  # noqa: E402

_TEXT_CALL = re.compile(r"\bCALL\s*:?\s*\{")
_NAMES = {v: k for k, v in C.ID.items()}
_NAMES[C.BOS] = "<|endoftext|>"


def call_line(body):
    """The tape call line for the text between <|tool_call|> and </tool_call>. Returns (line, ok)."""
    try:
        obj = json.loads(body)
    except ValueError:
        return "CALL " + body.strip(), False
    if isinstance(obj, dict) and isinstance(obj.get("name"), str):
        args = obj.get("arguments", {})
        return "CALL " + json.dumps({"tool": obj["name"], "args": args}, ensure_ascii=False), isinstance(args, dict)
    if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
        return "CALL " + json.dumps(obj, ensure_ascii=False), isinstance(obj.get("args", {}), dict)
    return "CALL " + body.strip(), False


def split(ids, forced):
    """(thinking ids or None, reply ids, info). `ids` = generated ids after the prompt, cut at the first <|im_end|>
    (the stop) if it is there. forced = the mode token the prompt ended with ("think", "no_think" or None)."""
    ids = list(ids)
    ended = "length"
    if C.IM_END in ids:
        ids = ids[:ids.index(C.IM_END)]
        ended = "im_end"
    elif ids and ids[-1] == C.END_TOOL_CALL:
        ended = "tool_call"
    mode, i = forced, 0
    if forced is None and ids and ids[0] in (C.THINK, C.THINK_OFF):
        mode, i = ("think" if ids[0] == C.THINK else "no_think"), 1
    think = None
    closed = None
    if mode == "think":
        if C.END_THINK in ids[i:]:
            j = ids.index(C.END_THINK, i)
            think, i, closed = ids[i:j], j + 1, True
        else:
            think, i, closed = ids[i:], len(ids), False
    return think, ids[i:], {"mode": mode, "ended": ended, "think_closed": closed}


def read_reply(ids, forced):
    """Both readings of one generated answer, and what was in it."""
    dec = C.encoding().decode
    think, reply, info = split(ids, forced)
    mapped, plain = [], []          # lists of strings
    run = []                        # ordinary ids of the current text run
    calls, bad_calls, stray, no_answer, before_na = [], 0, [], False, False
    first_call = None               # "native" | "text": which kind of call comes first in the reply
    state = "text"                  # "text" | "call" | "reason"
    body = []

    def flush_text():
        nonlocal first_call
        if run:
            s = dec(run)
            if first_call is None and _TEXT_CALL.search(s):
                first_call = "text"
            mapped.append(s)
            plain.append(s)
            run.clear()

    for x in reply:
        ordinary = x < C.FIRST_CONTROL and x != C.BOS
        if state == "call":
            if x == C.END_TOOL_CALL:
                s = dec(body)
                line, ok = call_line(s)
                calls.append(s)
                bad_calls += not ok
                mapped.append(("\n" if mapped and not mapped[-1].endswith("\n") else "") + line + "\n")
                plain.append(s)
                body, state = [], "text"
            elif ordinary:
                body.append(x)
            else:
                stray.append(_NAMES.get(x, str(x)))
            continue
        if ordinary:
            run.append(x)
            continue
        if x == C.TOOL_CALL:
            flush_text()
            if state == "reason":
                state = "text"
            if first_call is None:
                first_call = "native"
            state, body = "call", []
        elif x == C.NO_ANSWER:
            flush_text()
            if any(p.strip() for p in plain):
                before_na = True
            no_answer = True
            mapped.append(("\n" if mapped and not mapped[-1].endswith("\n") else "") + "CANNOT: ")
            state = "reason"
        else:
            stray.append(_NAMES.get(x, str(x)))
    flush_text()
    if state == "call":                       # cut by the length limit inside a call
        s = dec(body)
        line, ok = call_line(s)
        calls.append(s)
        bad_calls += 1
        mapped.append(("\n" if mapped and not mapped[-1].endswith("\n") else "") + line)
        plain.append(s)
    info.update(think_tokens=None if think is None else len(think), reply_tokens=len(reply), native_calls=len(calls),
                bad_native_calls=bad_calls, no_answer=no_answer, text_before_no_answer=before_na, stray=stray,
                first_call=first_call)
    return {"mapped": "".join(mapped), "unmapped": "".join(plain),
            "thinking": None if think is None else dec([t for t in think if t < C.FIRST_CONTROL and t != C.BOS]),
            "info": info}


def visible(ids):
    """The generated ids as readable text, control tokens by name (for the saved records and the founder's file)."""
    return C.describe(list(ids))


_SPECIAL = re.compile("(" + "|".join(re.escape(t) for t in C.CONTROL_TOKENS) + ")")


def read_text(text, forced):
    """read_reply for a decoded string in which control tokens appear as their names (for example from describe() or
    an RL log). Ordinary text that spells a control token's name would be misread here; read_reply on ids never is."""
    ids = []
    enc = C.encoding()
    for part in _SPECIAL.split(text or ""):
        if not part:
            continue
        ids += [C.ID[part]] if part in C.ID else enc.encode_ordinary(part)
    return read_reply(ids, forced)
