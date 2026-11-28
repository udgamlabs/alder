"""Shared pieces for the source adapters: the generator rule table, think splitting, tool cards, row making."""

import hashlib
import json
import re

from fmt import CF, CONTROL_TOKENS, MAX_TOKENS, n_tokens

# ---------------------------------------------------------------- who may have written the assistant text
# First match wins; no match means BARRED (DATA_LEDGER.md: "no match means not allowed").
GENERATOR_RULES = [
    (r"gpt|openai|\bo[134]\b|o[134]-|chatgpt|davinci", False),          # OpenAI, incl. gpt-oss
    (r"claude|anthropic", False),
    (r"gemini|gemma|bard|palm", False),                                  # Google
    (r"grok|xai", False),
    (r"cursor|composer", False),
    (r"llama|nemotron", False),                                          # Llama licence (Nemotron = Llama-based)
    (r"deepseek-?v2|deepseek-coder|deepseek-prover|deepseek-v3$|deepseek-v3-base", False),  # DeepSeek licence
    (r"qwen2\.5-(72b|3b)|qwen-?72b|qwen1|qwen-max|qwen-plus|qwen-turbo", False),  # Qwen licence or API-only
    (r"^deepseek-r1|deepseek-r1-0528|deepseek-v3-0324|deepseek-v3\.[12]", True),   # MIT
    (r"^qwen3|qwq-32b|^qwen/qwen3", True),                                # Apache-2.0
    (r"^human$|^people", True),
    (r"^udgam ", True),                                                  # our generators
]


def allowed_generator(name):
    n = (name or "").strip().lower()
    if not n:
        return False
    for pat, ok in GENERATOR_RULES:
        if re.search(pat, n):
            return ok
    return False


# ---------------------------------------------------------------- text helpers
THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.S)


def split_think(text):
    """('thinking', 'reply') from '<think>...</think>reply'; (None, text) when there is no think block."""
    text = text or ""
    m = THINK_RE.match(text)
    if not m:
        if "<think>" in text or "</think>" in text:
            return None, None  # malformed: unusable
        return None, text.strip()
    return m.group(1).strip(), text[m.end():].strip()


def has_control(text):
    return any(t in (text or "") for t in CONTROL_TOKENS + ["<|endoftext|>", "<think>", "</think>",
                                                            "<tool_call>", "</tool_call>"])


def tools_system(tools, prefix=""):
    """Contract section 1: 'Tools:' then one JSON object per line: name, description, parameters."""
    lines = []
    for t in tools:
        lines.append(json.dumps({"name": t["name"], "description": t.get("description") or "",
                                 "parameters": t.get("parameters") or {}}, ensure_ascii=False))
    body = "Tools:\n" + "\n".join(lines)
    return (prefix.strip() + "\n\n" + body) if prefix and prefix.strip() else body


def h(*parts):
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode()).hexdigest()


def first_user(messages):
    for m in messages:
        if m["role"] == "user":
            return m["content"]
    return ""


def make_row(source, license, generator, mode, messages, tags, key):
    """Row with rendered token count; None when it cannot be valid (length is checked by the builder)."""
    if mode == "no_think":
        messages = [{k: v for k, v in m.items() if k != "thinking"} for m in messages]
    tags = sorted(set(tags) | ({"multi_turn"} if sum(m["role"] == "user" for m in messages) > 1 else set()))
    row = {"id": h(source, key, mode)[:20], "source": source, "license": license, "generator": generator,
           "mode": mode, "messages": messages, "tags": tags, "tokens": 0}
    return row


# chars per token for GPT-2 is >= ~2.2 even on dense LaTeX or code; rows longer than this can be skipped before
# tokenizing (exact count afterwards). Measured on the sample build (manifest.length_prefilter).
CHAR_PREFILTER = MAX_TOKENS * 7


def chars(messages):
    return sum(len(m.get("content") or "") + len(m.get("thinking") or "") +
               sum(len(json.dumps(c)) for c in m.get("tool_calls") or []) for m in messages)


def finish(row):
    """Count tokens (exact) unless the row is obviously too long; returns (row, reason_or_None)."""
    if chars(row["messages"]) > CHAR_PREFILTER:
        return None, "length_prefilter"
    for m in row["messages"]:
        if has_control(m.get("content")) or has_control(m.get("thinking")):
            return None, "control_text"
    try:
        row["tokens"] = n_tokens(row["messages"], row["mode"])
    except CF.FormatError:
        return None, "format_error"
    if row["tokens"] > MAX_TOKENS:
        return None, "over_2048"
    return row, None
