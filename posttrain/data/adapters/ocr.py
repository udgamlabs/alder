"""nvidia/OpenCodeReasoning split_0 (CC-BY-4.0; written by DeepSeek-R1 per the card; the rows do not name a
generator, so the card decides: ledger ALLOW, used in pretraining with the same rule). Per row `license`: rows
with '-' (Codeforces items with no stated licence, 6.7% of split_0) are dropped. Only the `train` split of the
source datasets. Think rows keep R1's reasoning when the whole row fits 2,048 tokens (`trace_full`); otherwise
(`trace_from_solution`) the explanation before the first code block is the thinking and the code the reply; no_think
rows are the explanation and code after the reasoning. Mode by prompt hash as in nemo_pt.choose_modes. Pretraining (S2/S3) used these rows with the reasoning removed, so the
no_think rows repeat text the base has seen [MEASURED: same source and rule, data/build_v2.py]; the think rows do not.
Files are read from the end of the split.
"""

from . import nemo_pt
from .common import split_think

REPO = "nvidia/OpenCodeReasoning"
REV = "20a1ca19c0d050fe9057fc08339d6b370ec1c67a"
GEN = "DeepSeek-R1 (dataset card)"
MIN_REPLY_CHARS = 120
MIN_EXPLANATION_CHARS = 100


def convert(rec):
    lic = (rec.get("license") or "").strip().lower()
    if lic in ("", "-"):
        return [], ["licence_unstated"]
    if (rec.get("split") or "train") != "train":
        return [], ["not_train_split"]
    q = (rec.get("input") or "").strip()
    if not q or q == "-":
        return [], ["prompt_missing"]
    thinking, reply = split_think(rec.get("output") or "")
    if not reply or reply is None:
        return [], ["malformed_think"]
    if "```" not in reply:
        return [], ["no_code_block"]
    source = f"{REPO}@{REV[:8]}:split_0:{rec.get('dataset')}"
    lic_name = "CC-BY-4.0" if lic == "cc-by-4.0" else f"CC-BY-4.0 collection; item licence {lic}"
    key = rec.get("id") or q
    msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]
    think_msgs = [msgs[0], {"role": "assistant", "content": reply, "thinking": thinking or ""}]
    return nemo_pt.choose_modes(source, lic_name, GEN, msgs, think_msgs, msgs, bool(thinking), ["code"], key, q, [],
                                min_reply=MIN_REPLY_CHARS, splitter=code_split)


def code_split(reply):
    """(explanation, code and what follows) split at the first code block, or None."""
    i = reply.find("```")
    if i < MIN_EXPLANATION_CHARS:
        return None
    return reply[:i].strip(), reply[i:].strip()
