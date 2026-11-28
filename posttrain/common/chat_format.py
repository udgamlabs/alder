"""Alder's chat format (posttrain/CONTRACT.md sections 1 and 2): one data row -> token ids + loss mask; prompts for
inference; generated ids -> {thinking, reply, tool_calls, no_answer}. The one shared renderer: the SFT trainer, the data
build, the chat evaluation and RL all import this file.

    from chat_format import render_row, build_prompt, parse_reply, ENC, ID
    ids, mask = render_row(row)                       # training: mask[i] = 1 where token i is trained
    ids = build_prompt(messages, force="think")       # inference: ends with <|im_start|>assistant\\n<|think|>
    out = parse_reply(generated_ids)                  # what the model said

Tokenizer `gpt2-ctl16`: tiktoken "gpt2" (ids 0..50,256, BOS = <|endoftext|> = 50,256) plus the 16 control tokens of
the frozen trainer (jobs/main-trunk/trainer/nanochat/tokenizer.py CONTROL_TOKENS) at 50,257..50,272. Needs the GPT-2
BPE files: set TIKTOKEN_CACHE_DIR to a staged copy (jobs/*/tiktoken) on machines without network.

How a conversation becomes ids (exact). The rendered conversation is a sequence of pieces: control tokens and text.
Adjacent text pieces are joined and every text run between two control tokens is encoded as ONE string with
encode_ordinary (so text can never produce a control token, and the ids equal what a Hugging Face tokenizer gives for
the same string with the control tokens marked special: tested). Roles:

    BOS
    <|im_start|> "system\\n" {system} <|im_end|> "\\n"
    <|im_start|> "user\\n" {user} <|im_end|> "\\n"
    <|im_start|> "assistant\\n" ANSWER <|im_end|> "\\n"
    <|im_start|> "tool\\n" <|tool_response|> {result} </tool_response> <|im_end|> "\\n"

    ANSWER = <|think|> {thinking} </think> REPLY      (think mode)
           | <|think_off|> REPLY                      (no-think mode)
    REPLY  = {content} then, in order, <|tool_call|>{"name": ..., "arguments": {...}}</tool_call> for each tool call
           | <|no_answer|> {content}                  (a decline: the short reason, nothing else)

Loss mask: 1 on every token after `<|im_start|>assistant\\n` up to and including that block's <|im_end|>, in every
assistant block; 0 elsewhere (BOS, system, user, tool, role headers, the newline after <|im_end|>).

Choices this file makes where the contract leaves room (reported to the coordinator, 26 Nov):
- Tool-call JSON is json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) with the default separators
  ", " and ": " (one line), i.e. exactly the contract's example `{"name": "...", "arguments": {...}}`.
- An assistant message's `content` comes before its tool calls; a message may have calls and no content.
- In a think-mode row every assistant message must carry a `thinking` string (it may be ""); a no-think row must not
  carry non-empty thinking. In build_prompt (history for inference) a message is think-mode when it has `thinking`.
"""
import json
import os
from functools import lru_cache

CONTROL_TOKENS = ["<|im_start|>", "<|im_end|>", "<|think|>", "</think>", "<|think_off|>", "<|tool_call|>", "</tool_call>",
                  "<|tool_response|>", "</tool_response>", "<|cite|>", "</cite>", "<|no_answer|>",
                  "<|reserved_0|>", "<|reserved_1|>", "<|reserved_2|>", "<|reserved_3|>"]
BOS = 50256
FIRST_CONTROL = 50257
ID = {t: FIRST_CONTROL + i for i, t in enumerate(CONTROL_TOKENS)}
IM_START, IM_END = ID["<|im_start|>"], ID["<|im_end|>"]
THINK, END_THINK, THINK_OFF = ID["<|think|>"], ID["</think>"], ID["<|think_off|>"]
TOOL_CALL, END_TOOL_CALL = ID["<|tool_call|>"], ID["</tool_call>"]
TOOL_RESPONSE, END_TOOL_RESPONSE = ID["<|tool_response|>"], ID["</tool_response>"]
NO_ANSWER = ID["<|no_answer|>"]
VOCAB = FIRST_CONTROL + len(CONTROL_TOKENS)           # 50,273 real ids (the model pads its table to 50,304)
ROLES = ("system", "user", "assistant", "tool")
MODES = ("think", "no_think")
MAX_TOKENS = 2048                                     # contract section 2: rendered length with BOS


class FormatError(ValueError):
    """A row or message that does not follow CONTRACT.md section 2."""


@lru_cache(maxsize=1)
def encoding():
    """The gpt2-ctl16 encoding, built exactly as the frozen trainer builds it (tokenizer.py get_tiktoken_encoding)."""
    import tiktoken
    base = tiktoken.get_encoding("gpt2")
    if base.n_vocab != FIRST_CONTROL or base.eot_token != BOS:
        raise RuntimeError(f"unexpected GPT-2 encoding: n_vocab {base.n_vocab}, eot {base.eot_token}")
    special = dict(base._special_tokens)
    special.update({t: base.n_vocab + i for i, t in enumerate(CONTROL_TOKENS)})
    return tiktoken.Encoding(name="gpt2_ctl16", pat_str=base._pat_str, mergeable_ranks=base._mergeable_ranks,
                             special_tokens=special)


class _Enc:
    """Lazy handle so `import chat_format` needs no BPE files until something is encoded."""

    def __getattr__(self, name):
        return getattr(encoding(), name)


ENC = _Enc()


# ------------------------------------------------------------------ pieces -> ids
def _encode(pieces):
    """pieces: list of (kind, value, trained) with kind "ctl" (value = token string) or "text". Returns ids, mask.
    Adjacent text pieces are joined before encoding; a joined run must not mix trained and untrained text."""
    enc = encoding()
    ids, mask = [], []
    run, run_trained = [], None

    def flush():
        nonlocal run, run_trained
        if run:
            toks = enc.encode_ordinary("".join(run))
            ids.extend(toks)
            mask.extend([run_trained] * len(toks))
        run, run_trained = [], None

    for kind, value, trained in pieces:
        if kind == "text":
            if value == "":
                continue
            if run and run_trained != trained:
                raise AssertionError("internal: a text run mixes trained and untrained pieces")
            run.append(value)
            run_trained = trained
        else:
            flush()
            ids.append(BOS if value == "BOS" else ID[value])
            mask.append(trained)
    flush()
    return ids, [int(m) for m in mask]


def tool_call_json(call):
    """The exact text between <|tool_call|> and </tool_call>."""
    if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not call["name"]:
        raise FormatError(f"a tool call needs a non-empty string name: {call!r}")
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        raise FormatError(f"tool call arguments must be a JSON object: {call!r}")
    extra = set(call) - {"name", "arguments"}
    if extra:
        raise FormatError(f"tool call has keys other than name and arguments: {sorted(extra)}")
    return json.dumps({"name": call["name"], "arguments": args}, ensure_ascii=False)


def tools_system_text(tools, text=""):
    """System-message text offering tools (contract section 1): `Tools:` then one JSON object per line. Optional
    preceding text is separated by one blank line (this helper's convention)."""
    lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    return (text + "\n\n" if text else "") + "Tools:\n" + lines


def _answer_pieces(msg, mode, trained):
    content = msg.get("content", "")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise FormatError("assistant content must be a string")
    calls = msg.get("tool_calls") or []
    if not isinstance(calls, list):
        raise FormatError("tool_calls must be a list")
    p = []
    if mode == "think":
        thinking = msg.get("thinking")
        if not isinstance(thinking, str):
            raise FormatError("a think-mode assistant message needs a `thinking` string")
        p += [("ctl", "<|think|>", trained), ("text", thinking, trained), ("ctl", "</think>", trained)]
    else:
        if msg.get("thinking"):
            raise FormatError("a no-think assistant message carries thinking")
        p.append(("ctl", "<|think_off|>", trained))
    if msg.get("no_answer"):
        if calls:
            raise FormatError("a decline (no_answer) cannot also call tools")
        if not content.strip():
            raise FormatError("a decline (no_answer) needs a short reason in content")
        p += [("ctl", "<|no_answer|>", trained), ("text", content, trained)]
        return p
    if not content and not calls:
        raise FormatError("an assistant message needs content, tool calls or no_answer")
    p.append(("text", content, trained))
    for c in calls:
        p += [("ctl", "<|tool_call|>", trained), ("text", tool_call_json(c), trained), ("ctl", "</tool_call>", trained)]
    return p


def _message_pieces(msg, mode, train_assistant=True):
    role = msg.get("role")
    if role not in ROLES:
        raise FormatError(f"unknown role {role!r}")
    if role != "assistant":
        for k in ("thinking", "tool_calls", "no_answer"):
            if msg.get(k):
                raise FormatError(f"a {role} message carries `{k}`")
        content = msg.get("content")
        if not isinstance(content, str):
            raise FormatError(f"{role} content must be a string")
    if role == "tool":
        return [("ctl", "<|im_start|>", False), ("text", "tool\n", False), ("ctl", "<|tool_response|>", False),
                ("text", content, False), ("ctl", "</tool_response>", False), ("ctl", "<|im_end|>", False),
                ("text", "\n", False)]
    if role == "assistant":
        t = bool(train_assistant)
        return ([("ctl", "<|im_start|>", False), ("text", "assistant\n", False)] + _answer_pieces(msg, mode, t)
                + [("ctl", "<|im_end|>", t), ("text", "\n", False)])
    return [("ctl", "<|im_start|>", False), ("text", f"{role}\n", False), ("text", content, False),
            ("ctl", "<|im_end|>", False), ("text", "\n", False)]


def _check_order(messages):
    if not messages:
        raise FormatError("no messages")
    roles = [m.get("role") for m in messages]
    if "system" in roles[1:]:
        raise FormatError("a system message may only come first")
    body = roles[1:] if roles[0] == "system" else roles
    if not body or body[0] != "user":
        raise FormatError("the conversation must start with a user message (after an optional system message)")
    for i, (a, b) in enumerate(zip(body, body[1:])):
        if b == "tool" and a not in ("assistant", "tool"):
            raise FormatError(f"tool message {i + 1} does not follow an assistant tool call")
        if b == "assistant" and a == "assistant":
            raise FormatError("two assistant messages in a row")


def render_messages(messages, mode, train=True):
    """BOS + every message. `mode` ("think" / "no_think") applies to every assistant message. Returns ids, mask."""
    if mode not in MODES:
        raise FormatError(f"mode must be one of {MODES}, not {mode!r}")
    _check_order(messages)
    tool_ok = False
    for m in messages:
        if m.get("role") == "tool" and not tool_ok:
            raise FormatError("a tool message must follow an assistant message with tool calls")
        if m.get("role") == "assistant":
            tool_ok = bool(m.get("tool_calls"))
        elif m.get("role") != "tool":
            tool_ok = False
    pieces = [("ctl", "BOS", False)]
    for m in messages:
        pieces += _message_pieces(m, mode, train)
    return _encode(pieces)


def render_row(row, max_tokens=MAX_TOKENS, check_tokens=False):
    """One SFT data row (contract section 2) -> (ids, mask). Raises FormatError on a row that breaks the contract, on a
    row longer than max_tokens (dropped, never cut) and on a row with nothing to train."""
    if row.get("mode") not in MODES:
        raise FormatError(f"row {row.get('id')!r}: mode must be think or no_think")
    msgs = row.get("messages")
    if not isinstance(msgs, list):
        raise FormatError(f"row {row.get('id')!r}: messages must be a list")
    if not any(m.get("role") == "assistant" for m in msgs):
        raise FormatError(f"row {row.get('id')!r}: no assistant message")
    if msgs[-1].get("role") != "assistant":
        raise FormatError(f"row {row.get('id')!r}: the last message must be the assistant's")
    try:
        ids, mask = render_messages(msgs, row["mode"])
    except FormatError as exc:
        raise FormatError(f"row {row.get('id')!r}: {exc}") from None
    if max_tokens and len(ids) > max_tokens:
        raise FormatError(f"row {row.get('id')!r}: {len(ids)} tokens, more than {max_tokens}")
    if check_tokens and row.get("tokens") is not None and row["tokens"] != len(ids):
        raise FormatError(f"row {row.get('id')!r}: tokens field {row['tokens']} but renders to {len(ids)}")
    return ids, mask


# ------------------------------------------------------------------ inference
def build_prompt(messages, force=None):
    """ids for generation: BOS + the conversation so far (must end with a user or tool message) + <|im_start|>
    "assistant\\n", then optionally the forced mode token (force="think" -> <|think|>, "no_think" -> <|think_off|>).
    History assistant messages render in think mode when they carry `thinking`, else in no-think mode."""
    if force not in (None, "think", "no_think"):
        raise FormatError("force must be None, 'think' or 'no_think'")
    if not messages or messages[-1].get("role") not in ("user", "tool"):
        raise FormatError("a prompt must end with a user or tool message")
    _check_order(messages)
    pieces = [("ctl", "BOS", False)]
    for m in messages:
        mode = "think" if (m.get("role") == "assistant" and isinstance(m.get("thinking"), str)) else "no_think"
        pieces += _message_pieces(m, mode, False)
    pieces += [("ctl", "<|im_start|>", False), ("text", "assistant\n", False)]
    if force:
        pieces.append(("ctl", "<|think|>" if force == "think" else "<|think_off|>", False))
    return _encode(pieces)[0]


def tool_results_continuation(results, force=None):
    """ids to append after a generated assistant block that ended with <|im_end|> after tool calls: one tool block per
    result string, then the next `<|im_start|>assistant\\n` (+ forced mode token). If generation was stopped at
    </tool_call>, append [IM_END] + ENC.encode_ordinary("\\n") first (as the trained format has it)."""
    pieces = []
    for r in results:
        pieces += _message_pieces({"role": "tool", "content": r}, "no_think")
    pieces += [("ctl", "<|im_start|>", False), ("text", "assistant\n", False)]
    if force:
        pieces.append(("ctl", "<|think|>" if force == "think" else "<|think_off|>", False))
    return _encode(pieces)[0]


STOP_IDS = (IM_END,)                 # always stop here; END_TOOL_CALL too when running tools call by call


def parse_reply(ids, forced=None):
    """Generated ids (after the prompt) -> dict. `forced` = the mode token the prompt already ended with (None, "think",
    "no_think"), so the first generated token is then the answer's text, not a mode token.

    Returns {mode, thinking, thinking_closed, reply, tool_calls, no_answer, no_answer_reason, ended, unexpected,
    n_tokens}:
      mode       "think" | "no_think" | None (no mode token)      ended  "im_end" | "tool_call" | "length"
      thinking   text after <|think|>, up to </think> if there is one (None in no-think mode or without <|think|>)
      thinking_closed  True if </think> was generated, False if a think-mode reply never closed its thinking (then
                 `thinking` holds everything and `reply` is ""), None outside think mode (added 26 Nov, after an audit)
      reply      the reply's plain text (tool calls removed; for a decline, the reason)
      tool_calls [{"name", "arguments"}] or {"raw", "error"} for a call that is not valid JSON
      unexpected control tokens found where the format does not allow them (names, in order)"""
    enc = encoding()
    ids = list(ids)
    out = dict(mode=forced, thinking=None, thinking_closed=None, reply="", tool_calls=[], no_answer=False,
               no_answer_reason=None, ended="length", unexpected=[], n_tokens=len(ids))
    if IM_END in ids:
        ids = ids[:ids.index(IM_END)]
        out["ended"] = "im_end"
    elif ids and ids[-1] == END_TOOL_CALL:
        out["ended"] = "tool_call"
    dec = lambda xs: enc.decode([x for x in xs if x < FIRST_CONTROL and x != BOS])   # noqa: E731
    name = {v: k for k, v in ID.items()}
    i = 0
    if forced is None and ids and ids[0] in (THINK, THINK_OFF):
        out["mode"] = "think" if ids[0] == THINK else "no_think"
        i = 1
    if out["mode"] == "think":
        if END_THINK in ids[i:]:
            j = ids.index(END_THINK, i)
            thought, i = ids[i:j], j + 1
            out["thinking_closed"] = True
        else:
            thought, i = ids[i:], len(ids)
            out["thinking_closed"] = False
        out["unexpected"] += [name.get(x, str(x)) for x in thought if x >= FIRST_CONTROL or x == BOS]
        out["thinking"] = dec(thought)
    text, calls, cur = [], [], None
    rest = ids[i:]
    k = 0
    while k < len(rest):
        x = rest[k]
        if cur is not None:
            if x == END_TOOL_CALL:
                calls.append(cur)
                cur = None
            elif x >= FIRST_CONTROL or x == BOS:
                out["unexpected"].append(name.get(x, str(x)))
            else:
                cur.append(x)
        elif x == TOOL_CALL:
            cur = []
        elif x == NO_ANSWER and not out["no_answer"]:
            out["no_answer"] = True
            text.append(None)                  # marks where the reason starts
        elif x >= FIRST_CONTROL or x == BOS:
            out["unexpected"].append(name.get(x, str(x)))
        else:
            text.append(x)
        k += 1
    if cur is not None:                         # an unfinished call (never closed with </tool_call>)
        out["unexpected"].append("unclosed <|tool_call|>")
        calls.append(cur)
    for c in calls:
        raw = dec(c)
        try:
            obj = json.loads(raw)
            if not (isinstance(obj, dict) and isinstance(obj.get("name"), str)):
                raise ValueError("not an object with a name")
            out["tool_calls"].append({"name": obj["name"], "arguments": obj.get("arguments", {})})
        except ValueError as exc:
            out["tool_calls"].append({"raw": raw, "error": str(exc)})
    if out["no_answer"] and out["tool_calls"]:
        out["unexpected"].append("<|tool_call|> with <|no_answer|>")
    if out["no_answer"]:
        cut = text.index(None)
        before, after = text[:cut], text[cut + 1:]
        out["no_answer_reason"] = dec(after).strip()
        if dec(before).strip():
            out["unexpected"].append("text before <|no_answer|>")
        out["reply"] = out["no_answer_reason"]
    else:
        out["reply"] = dec(text)
    return out


def describe(ids, mask=None):
    """Readable rendering for logs and tests: control tokens by name, trained spans in [[ ]] when a mask is given."""
    enc = encoding()
    name = {v: k for k, v in ID.items()}
    name[BOS] = "<BOS>"
    mask = mask if mask is not None else [0] * len(ids)
    groups = []                                    # [trained, [ids]] runs of the same mask value
    for x, m in zip(ids, mask):
        if groups and groups[-1][0] == m:
            groups[-1][1].append(x)
        else:
            groups.append([m, [x]])
    out = []
    for m, xs in groups:
        s, run = [], []
        for x in xs:
            if x in name:
                if run:
                    s.append(enc.decode(run))
                    run = []
                s.append(name[x])
            else:
                run.append(x)
        if run:
            s.append(enc.decode(run))
        s = "".join(s)
        out.append(f"[[{s}]]" if m else s)
    return "".join(out)


if __name__ == "__main__":
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", os.path.join(os.path.dirname(__file__), "../../jobs/main-trunk/tiktoken"))
    row = {"id": "demo", "mode": "think", "messages": [
        {"role": "user", "content": "What is 2 + 3?"},
        {"role": "assistant", "thinking": "2 + 3 = 5.", "content": "5"}]}
    ids, mask = render_row(row)
    print(ids)
    print(describe(ids, mask))
