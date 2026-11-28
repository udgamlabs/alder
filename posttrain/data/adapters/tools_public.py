"""Public tool-call sets, converted to the native format (tools in the system message, calls, tool results, reply).

- nvidia/Nemotron-Agentic-v1 `tool_calling.jsonl` (CC-BY-4.0; Qwen3-235B-A22B Thinking/Instruct-2507 per the
  card; per-row `license` read). `interactive_agent.jsonl` is BARRED (gpt-oss rows; ledger). The assistant's
  `reasoning_content` becomes `thinking` in think rows. The file is read from its END (pretraining S3 read a
  prefix of it).
- Agent-Ark/Toucan-1.5M, config `Qwen3` only (Apache-2.0; Qwen3-32B). `OSS` is BARRED, `Kimi-K2` CHECK (not used).
  Rows with the dataset's own response-quality overall_score below 4 are dropped. Files are read from the end.

Placeholder secrets that some tool rows carry as arguments (e.g. "YOUR_API_KEY") are left as they are: they are
not secrets; the secret scan looks for real key shapes.
"""

import json
import re

from .common import allowed_generator, finish, first_user, make_row, split_think, tools_system

THINK_SWITCH = re.compile(r"^\s*(detailed thinking (on|off)|/no_think|/think)\s*$", re.I)

AGENTIC = dict(repo="nvidia/Nemotron-Agentic-v1", rev="650d590978ca35c8f1ecea2faf136e5fac421b62",
               path="data/tool_calling.jsonl", license="CC-BY-4.0",
               generator="Qwen3-235B-A22B-Thinking/Instruct-2507 (dataset card)")
TOUCAN = dict(repo="Agent-Ark/Toucan-1.5M", rev="0df3cf37f2abefb380370cfb02eabea2a35ae782", prefix="Qwen3/",
              license="Apache-2.0", generator="Qwen3-32B (Toucan Qwen3 config)")


def _args(a):
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except Exception:
            return None
    return a if isinstance(a, dict) else None


def _tool_defs(tools):
    out = []
    for t in tools or []:
        f = t.get("function", t)
        if not f.get("name"):
            return None
        out.append({"name": f["name"], "description": (f.get("description") or "").strip(),
                    "parameters": f.get("parameters") or {}})
    return out


def _merge_assistants(msgs):
    """Consecutive assistant messages (text, then a call) become one assistant block."""
    out = []
    for m in msgs:
        if out and m["role"] == "assistant" and out[-1]["role"] == "assistant" and not out[-1].get("tool_calls"):
            prev = out[-1]
            prev["content"] = "\n\n".join(x for x in (prev["content"], m["content"]) if x)
            if m.get("thinking"):
                prev["thinking"] = "\n\n".join(x for x in (prev.get("thinking") or "", m["thinking"]) if x)
            if m.get("tool_calls"):
                prev["tool_calls"] = m["tool_calls"]
            continue
        out.append(m)
    return out


def _finish_pair(source, lic, gen, msgs, tags, key, has_trace):
    if not msgs or msgs[-1]["role"] != "assistant" or msgs[-1].get("tool_calls"):
        return [], ["no_final_reply"]
    if not any(m.get("tool_calls") for m in msgs):
        tags = [t for t in tags if t != "tools"] + ["no_tool_needed"]
    cands = [make_row(source, lic, gen, "no_think", msgs, tags, key)]
    if has_trace:
        cands.append(make_row(source, lic, gen, "think", msgs, tags, key))
    rows, drops = [], []
    for r in cands:
        r, why = finish(r)
        (rows.append(r) if r else drops.append(why))
    return rows, drops


def convert_agentic(rec):
    lic = (rec.get("license") or "").lower().replace(" ", "-")
    if lic not in ("cc-by-4.0", "cc-by-4"):
        return [], ["licence_other"]
    tools = _tool_defs(rec.get("tools"))
    if tools is None:
        return [], ["bad_tools"]
    msgs, has_trace = [], False
    sys_text = ""
    for m in rec["messages"]:
        role = m["role"]
        content = m.get("content") or ""
        if role == "system":
            lines = [ln for ln in content.splitlines() if not THINK_SWITCH.match(ln)]
            sys_text = "\n".join(lines).strip()
            continue
        if role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                f = c.get("function", c)
                a = _args(f.get("arguments"))
                if a is None or not f.get("name"):
                    return [], ["bad_call"]
                calls.append({"name": f["name"], "arguments": a})
            thinking, reply = split_think(content)
            if reply is None:
                return [], ["malformed_think"]
            rc = (m.get("reasoning_content") or thinking or "").strip()
            has_trace = has_trace or bool(rc)
            am = {"role": "assistant", "content": reply, "thinking": rc}
            if calls:
                am["tool_calls"] = calls
            msgs.append(am)
        elif role == "tool":
            msgs.append({"role": "tool", "content": content if isinstance(content, str) else json.dumps(content)})
        elif role == "user":
            msgs.append({"role": "user", "content": content})
        else:
            return [], ["role_other"]
    msgs = _merge_assistants(msgs)
    if tools:
        msgs.insert(0, {"role": "system", "content": tools_system(tools, sys_text)})
    elif sys_text.strip():
        msgs.insert(0, {"role": "system", "content": sys_text})
    source = f"{AGENTIC['repo']}@{AGENTIC['rev'][:8]}:tool_calling"
    key = rec.get("uuid") or first_user(msgs) or json.dumps(msgs[:2], sort_keys=True, ensure_ascii=False)
    return _finish_pair(source, "CC-BY-4.0", AGENTIC["generator"], msgs, ["tools"], key, has_trace)


def convert_toucan(rec):
    try:
        q = json.loads(rec.get("response_quality_assessment") or "{}")
        score = float(q.get("overall_score", 0))
    except Exception:
        score = 0
    if score < 4:
        return [], ["toucan_quality_below_4"]
    try:
        raw = json.loads(rec["messages"])
        tools = _tool_defs(json.loads(rec.get("available_tools") or "[]"))
    except Exception:
        return [], ["bad_json"]
    if tools is None:
        return [], ["bad_tools"]
    msgs, has_trace = [], False
    for m in raw:
        role, content = m["role"], m.get("content") or ""
        if role == "system":
            continue  # Hermes-style tool prompt; rebuilt from available_tools in the native format
        if role == "assistant":
            thinking, reply = split_think(content)
            if reply is None:
                return [], ["malformed_think"]
            has_trace = has_trace or bool(thinking)
            am = {"role": "assistant", "content": reply, "thinking": thinking or ""}
            fc = m.get("function_call")
            calls = [fc] if fc else [c.get("function", c) for c in m.get("tool_calls") or []]
            if calls:
                cc = []
                for c in calls:
                    a = _args(c.get("arguments"))
                    if a is None or not c.get("name"):
                        return [], ["bad_call"]
                    cc.append({"name": c["name"], "arguments": a})
                am["tool_calls"] = cc
            msgs.append(am)
        elif role in ("function", "tool"):
            msgs.append({"role": "tool", "content": content})
        elif role == "user":
            msgs.append({"role": "user", "content": content})
        else:
            return [], ["role_other"]
    msgs = _merge_assistants(msgs)
    if tools:
        msgs.insert(0, {"role": "system", "content": tools_system(tools)})
    # Toucan's thinking is rare (about 1% of assistant turns); think rows only when every reply has some.
    has_trace = has_trace and all(m.get("thinking") for m in msgs if m["role"] == "assistant")
    source = f"{TOUCAN['repo']}@{TOUCAN['rev'][:8]}:Qwen3:{rec.get('subset_name')}"
    key = rec.get("uuid") or first_user(msgs) or json.dumps(msgs[:2], sort_keys=True, ensure_ascii=False)
    return _finish_pair(source, TOUCAN["license"], TOUCAN["generator"], msgs, ["tools"], key,
                        has_trace)


assert allowed_generator("Qwen3-235B-A22B") and allowed_generator("Qwen3-32B")
