"""nvidia/Nemotron-Post-Training-Dataset-v1 (CC-BY-4.0): math and stem splits.

Per row: `license` (read, must be CC BY 4.0), `generator` (through the rule table: DeepSeek-R1-0528 MIT and
Qwen3-235B-A22B Apache-2.0 pass), `reasoning` on/off. Dropped: the code split (every prompt is '-': the card asks
users to fetch prompts from the original sets), rows with an empty or '-' user turn, chat rows whose
metadata.source is lmsys-chat-1m (its own licence; the whole chat split is lmsys-sourced at this revision
[MEASURED 26 Nov, all 8 files], so the chat split gives nothing), system turns that only switch thinking. The stem
split is multiple choice throughout [MEASURED, 300/300 rows in files 0, 330 and 600].

Think rows, two kinds (tag says which):
- `trace_full`: the model's own reasoning as `thinking`, when the whole row fits 2,048 tokens (rare for maths:
  0 of 2,000 sampled rows [MEASURED]; about 30% for stem).
- `trace_from_solution`: when the trace does not fit, the model's written solution is split at its last paragraph:
  the working paragraphs become `thinking`, the last paragraph (the conclusion, usually with the boxed answer) the
  reply. Every word is still the generator's; nothing is added.
Each prompt goes to one mode by a hash of its text (55% think), except that a prompt whose full trace fits also gets
its no_think version (the same prompt in both modes teaches what the mode token does).
Files are read from the END of each split: stage S3 of pretraining read prefixes of these splits (with the
reasoning removed), so reading backwards avoids most rows the base has already seen [ESTIMATE].
"""

import json
import re

from .common import allowed_generator, finish, first_user, make_row, split_think

REPO = "nvidia/Nemotron-Post-Training-Dataset-v1"
REV = "74e23eb6f830fef4a9e96a92f6f6262214cbb9a8"
LICENSE = "CC-BY-4.0"
SPLITS = {"math": ["math"], "stem": ["science"]}
THINK_SHARE = 0.55
MAX_CONCLUSION_CHARS = 500
MIN_WORKING_CHARS = 150
THINK_SWITCH = re.compile(r"^\s*(detailed thinking (on|off)|/no_think|/think)\s*$", re.I)
MCQ = re.compile(r"(^|\n)\s*\(?[A-J][\).:]\s+\S.*\n\s*\(?[B-J][\).:]\s", re.S)
MIN_REPLY_CHARS = 120  # a no_think reply must carry short working, not just the answer


def file_prefix(split):
    return f"data/{split}-"


def convert(rec, split):
    """Candidate rows (think and/or no_think) from one record, plus drop reasons."""
    drops = []
    if (rec.get("license") or "").replace("-", " ").upper() != "CC BY 4.0":
        return [], ["licence_other"]
    gen = rec.get("generator") or ""
    if not allowed_generator(gen):
        return [], ["generator_barred"]
    meta = {}
    try:
        meta = json.loads(rec.get("metadata") or "{}")
    except Exception:
        pass
    if "lmsys" in str(meta.get("source", "")).lower():
        return [], ["lmsys_source"]
    msgs = []
    for m in rec["messages"]:
        role, content = m["role"], m.get("content") or ""
        if m.get("tool_calls") not in (None, [], "[]"):
            return [], ["tool_calls_in_split"]
        if role == "system":
            if THINK_SWITCH.match(content) or not content.strip():
                continue
        if role not in ("system", "user", "assistant"):
            return [], ["role_other"]
        msgs.append({"role": role, "content": content})
    user = first_user(msgs).strip()
    if not user or user == "-":
        return [], ["prompt_redacted"]
    if not msgs or msgs[-1]["role"] != "assistant":
        return [], ["no_final_assistant"]
    think_msgs, plain_msgs, has_trace = [], [], True
    for m in msgs:
        if m["role"] != "assistant":
            think_msgs.append(dict(m))
            plain_msgs.append(dict(m))
            continue
        thinking, reply = split_think(m["content"])
        if reply is None or not reply:
            return [], ["malformed_think"]
        if not thinking:
            has_trace = False
        think_msgs.append({"role": "assistant", "content": reply, "thinking": thinking or ""})
        plain_msgs.append({"role": "assistant", "content": reply})
    tags = SPLITS[split]
    mcq = split == "stem" and bool(MCQ.search(user))
    tags = tags + (["mcq"] if mcq else ["open_answer"])
    key = rec.get("uuid") or user
    source = f"{REPO}@{REV[:8]}:{split}"
    return choose_modes(source, LICENSE, gen, msgs, think_msgs, plain_msgs, has_trace and rec.get("reasoning") == "on",
                        tags, key, user, drops)


def solution_split(reply):
    """(working, conclusion) split at the last paragraph, or None."""
    paras = [p for p in reply.strip().split("\n\n") if p.strip()]
    if len(paras) < 2:
        return None
    working, last = "\n\n".join(paras[:-1]).strip(), paras[-1].strip()
    if len(last) > MAX_CONCLUSION_CHARS or len(working) < MIN_WORKING_CHARS:
        return None
    return working, last


def think_hash(user):
    import hashlib
    return int(hashlib.sha1(("mode\x1f" + user).encode()).hexdigest()[:8], 16) / 2 ** 32


def choose_modes(source, lic, gen, msgs, think_msgs, plain_msgs, has_trace, tags, key, user, drops,
                 min_reply=MIN_REPLY_CHARS, splitter=None):
    splitter = splitter or solution_split
    rows = []
    single = sum(m["role"] == "assistant" for m in msgs) == 1
    full = None
    if has_trace:
        full, why = finish(make_row(source, lic, gen, "think", think_msgs, tags + ["trace_full"], key))
        if not full:
            drops.append(f"trace_full_{why}")
    want_think = think_hash(user) < THINK_SHARE
    if full:
        rows.append(full)
    elif want_think and single:
        sp = splitter(plain_msgs[-1]["content"])
        if sp:
            m2 = [dict(m) for m in plain_msgs[:-1]] + [{"role": "assistant", "content": sp[1], "thinking": sp[0]}]
            r, why = finish(make_row(source, lic, gen, "think", m2, tags + ["trace_from_solution"], key))
            if r:
                rows.append(r)
            else:
                drops.append(f"split_{why}")
        else:
            drops.append("no_split")
    if full or not want_think or not rows:
        if len(plain_msgs[-1]["content"]) >= min_reply:
            r, why = finish(make_row(source, lic, gen, "no_think", plain_msgs, tags, key))
            (rows.append(r) if r else drops.append(f"nothink_{why}"))
        else:
            drops.append("reply_too_short_for_no_think")
    return rows, drops
