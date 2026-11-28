"""Contract section 1 (chat format) and section 2 (row schema) for the data build.

Rendering and token counts come ONLY from the shared renderer `posttrain/common/chat_format.py` (owned by the
SFT-trainer helper; contract section 5: "switch to the shared module when it exists"). The staged job carries a copy
in `code/_shared/`. This file adds the data build's own row checks (schema keys, licence and generator present,
no control tokens spelled in text, length) on top of the shared renderer's checks.
"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(HERE / "tiktoken_cache"))


CONTROL_TOKENS = ["<|im_start|>", "<|im_end|>", "<|think|>", "</think>", "<|think_off|>", "<|tool_call|>",
                  "</tool_call>", "<|tool_response|>", "</tool_response>", "<|cite|>", "</cite>", "<|no_answer|>",
                  "<|reserved_0|>", "<|reserved_1|>", "<|reserved_2|>", "<|reserved_3|>"]
MAX_TOKENS = 2048
ROLES = ("system", "user", "assistant", "tool")
MODES = ("think", "no_think")
ROW_KEYS = ("id", "source", "license", "generator", "mode", "messages", "tags", "tokens")


for _p in (HERE.parent / "common", HERE / "_shared"):
    if (_p / "chat_format.py").exists():
        sys.path.insert(0, str(_p))
        break
import chat_format as CF  # noqa: E402

USING_SHARED = True
assert CF.CONTROL_TOKENS == CONTROL_TOKENS and CF.MAX_TOKENS == MAX_TOKENS


def enc():
    return CF.encoding()


def S(tok):
    return CF.ID[tok]


def T(text):
    return CF.encoding().encode_ordinary(text)


BOS = CF.BOS


def render_local(messages, mode):
    """(ids, mask) from the shared renderer (name kept for the tests)."""
    return CF.render_messages(messages, mode)


def render_ids(row_or_messages, mode=None):
    if isinstance(row_or_messages, dict):
        return CF.render_messages(row_or_messages["messages"], row_or_messages["mode"])[0]
    return CF.render_messages(row_or_messages, mode)[0]


def n_tokens(messages, mode):
    """Rendered length with BOS; raises chat_format.FormatError on a conversation the format does not allow."""
    return len(CF.render_messages(messages, mode)[0])


def validate(row):
    """List of problems (empty when the row meets contract section 2)."""
    p = []
    for k in ROW_KEYS:
        if k not in row:
            p.append(f"missing {k}")
    if p:
        return p
    if row["mode"] not in MODES:
        p.append("bad mode")
    for k in ("id", "source", "license", "generator"):
        if not isinstance(row[k], str) or not row[k].strip():
            p.append(f"empty {k}")
    msgs = row["messages"]
    if not msgs or not any(m.get("role") == "assistant" for m in msgs):
        p.append("no assistant message")
    if msgs and msgs[-1].get("role") != "assistant":
        p.append("last message is not the assistant")
    for i, m in enumerate(msgs):
        r = m.get("role")
        if r not in ROLES:
            p.append(f"bad role {r}")
            continue
        if r == "system" and i != 0:
            p.append("system not first")
        if r != "assistant" and any(k in m for k in ("thinking", "tool_calls", "no_answer")):
            p.append("assistant-only field on another role")
        if r == "assistant":
            if "thinking" in m and row["mode"] != "think":
                p.append("thinking in no_think row")
            if m.get("no_answer") and m.get("tool_calls"):
                p.append("no_answer with tool calls")
            if m.get("no_answer") and not (m.get("content") or "").strip():
                p.append("no_answer without a reason")
            for c in m.get("tool_calls") or []:
                if set(c) != {"name", "arguments"} or not isinstance(c["arguments"], dict):
                    p.append("bad tool call")
            if not (m.get("content") or "").strip() and not m.get("tool_calls") and not m.get("no_answer"):
                p.append("empty assistant message")
        if r == "tool" and (i == 0 or msgs[i - 1].get("role") not in ("assistant", "tool")):
            p.append("tool result not after an assistant call")
        text = " ".join(str(m.get(k) or "") for k in ("content", "thinking"))
        for t in CONTROL_TOKENS + ["<|endoftext|>"]:
            if t in text:
                p.append("control token spelled in text")
                break
    if not isinstance(row["tags"], list) or not row["tags"]:
        p.append("no tags")
    try:
        n = len(CF.render_row(row, max_tokens=0)[0])
    except CF.FormatError as e:
        return p + [f"shared renderer: {str(e)[:80]}"]
    if n != row["tokens"]:
        p.append(f"tokens {row['tokens']} != rendered {n}")
    if n > MAX_TOKENS:
        p.append("over 2,048 tokens")
    return p
