"""OpenAssistant/oasst2 (Apache-2.0; every message written by people). Multi-turn chat in no_think mode.

From the message-level train parquet: English trees, messages not deleted, review_result true, not synthetic.
Each tree gives up to two threads: the path along the best-ranked assistant reply at every step, and (for trees
with a second-ranked first reply) the path that starts with that reply. The five-subject panel holds 1,550 English
oasst2 threads along the top-ranked replies (DATA_PLAN_V2.md:241), so the 13-gram check removes those.
"""

from .common import finish, make_row

REPO = "OpenAssistant/oasst2"
REV = "179dd21fc55192153d94adb0e0ce8f69e222bf75"  # same revision as the panel (DATA_PLAN_V2.md:81)
FILE = "data/train-00000-of-00001-88ba0162028a73fc.parquet"
COLS = ["message_id", "parent_id", "message_tree_id", "text", "role", "lang", "review_result", "deleted", "rank",
        "synthetic"]
MAX_TURNS = 8


def threads(records):
    by_parent, by_id = {}, {}
    for r in records:
        if r["deleted"] or r["review_result"] is False or r["synthetic"] or r["lang"] != "en":
            continue
        by_id[r["message_id"]] = r
        by_parent.setdefault(r["parent_id"], []).append(r)

    def ranked(children, role):
        c = [x for x in children if x["role"] == role]
        return sorted(c, key=lambda x: (x["rank"] if x["rank"] is not None else 99, x["message_id"]))

    def walk(node, first_reply):
        path = [node]
        reply = first_reply
        while reply is not None and len(path) < MAX_TURNS * 2:
            path.append(reply)
            nxt = ranked(by_parent.get(reply["message_id"], []), "prompter")
            if not nxt:
                break
            path.append(nxt[0])
            reps = ranked(by_parent.get(nxt[0]["message_id"], []), "assistant")
            reply = reps[0] if reps else None
        while path and path[-1]["role"] != "assistant":
            path.pop()
        return path

    for root in by_parent.get(None, []):
        if root["role"] != "prompter":
            continue
        firsts = ranked(by_parent.get(root["message_id"], []), "assistant")
        for k, first in enumerate(firsts[:2]):
            path = walk(root, first)
            if len(path) >= 2:
                yield root["message_tree_id"], k, path


def convert_tree(tree_id, k, path):
    msgs = [{"role": "user" if m["role"] == "prompter" else "assistant", "content": m["text"].strip()}
            for m in path]
    if any(not m["content"] for m in msgs):
        return [], ["empty_turn"]
    row = make_row(f"{REPO}@{REV[:8]}:train", "Apache-2.0", "human", "no_think", msgs, ["chat"], f"{tree_id}:{k}")
    row, why = finish(row)
    return ([row], []) if row else ([], [why])
