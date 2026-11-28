"""Practice-program conversations (FORMAT v0, reasoning-core/practice) -> RL task items in Alder's chat format.

Only the part BEFORE the final assistant turn becomes the prompt; the final turn is replaced by a checkable gold taken
from the generator's own record (meta), never from its wording. Mapping (contract section 1):

    <|system|>TOOLS: [...]<|end|>         -> system message "Tools:" + one JSON object per line (name, description,
                                             parameters as a JSON-schema object; every argument required)
    <|user|>text<|end|>                   -> user message
    <|assistant|>lead<|call|>{tool,args}  -> assistant message: content = lead, tool_calls = [{name, arguments}]
    <|assistant|><|ask|>question          -> assistant message: content = question
    <|result|>text<|end|>                 -> tool message
"""
import json
import re

PIECE = re.compile(r"(<\|[a-z0-9_]+\|>)")


def tools_from_v0(tools):
    out = []
    for t in tools:
        props = {a: {"type": s["type"], "description": s["description"]} for a, s in t.get("args", {}).items()}
        out.append({"name": t["name"], "description": t["description"],
                    "parameters": {"type": "object", "properties": props, "required": list(props)}})
    return out


ROLE = re.compile(r"<\|(system|user|assistant|result)\|>")


def split_v0(text):
    """FORMAT v0 text -> list of (role, body). Role pieces occur only at the start of a turn (the practice format check
    guarantees it), so the text is cut at them; each body loses its closing <|end|> (and the second <|end|> that
    closes a cannot, ask or quote turn)."""
    if not text.startswith("<|bos|>"):
        raise ValueError("not a FORMAT v0 conversation")
    marks = list(ROLE.finditer(text))
    turns = []
    for k, m in enumerate(marks):
        end = marks[k + 1].start() if k + 1 < len(marks) else len(text)
        body = text[m.end():end].rstrip("\n")
        if not body.endswith("<|end|>"):
            raise ValueError(f"turn without <|end|>: {body[-40:]!r}")
        body = body[:-len("<|end|>")]
        role = m.group(1)
        if role == "assistant" and (body.startswith(("<|cannot|>", "<|ask|>")) or "<|quote|>" in body):
            body = body.removesuffix("<|end|>")
        turns.append((role, body))
    return turns


def assistant_message(body):
    if body.startswith("<|ask|>"):
        return {"role": "assistant", "content": body[len("<|ask|>"):]}
    if "<|call|>" in body:
        lead, _, js = body.partition("<|call|>")
        call = json.loads(js)
        return {"role": "assistant", "content": lead.strip(), "tool_calls": [{"name": call["tool"], "arguments": call["args"]}]}
    if PIECE.search(body):
        raise ValueError(f"history assistant turn not convertible: {body[:60]!r}")
    return {"role": "assistant", "content": body}


def prompt_messages(text, keep_tools=True, cut="last"):
    """Messages before the final assistant turn (cut="last") or before the first one (cut="first": the user's problem
    only, for maths items whose later turns hold the program's run call and its printed answer), and the tools."""
    turns = split_v0(text)
    asst = [k for k, (r, _) in enumerate(turns) if r == "assistant"]
    last = asst[-1] if cut == "last" else asst[0]
    msgs, tools = [], []
    for role, body in turns[:last]:
        if role == "system":
            if not body.startswith("TOOLS: "):
                raise ValueError("system turn without TOOLS")
            tools = tools_from_v0(json.loads(body[len("TOOLS: "):]))
        elif role == "user":
            msgs.append({"role": "user", "content": body})
        elif role == "result":
            msgs.append({"role": "tool", "content": body})
        else:
            msgs.append(assistant_message(body))
    used = {c["name"] for m in msgs for c in m.get("tool_calls", [])}
    if not keep_tools and not used:
        tools = []
    return msgs, tools
