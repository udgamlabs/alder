"""databricks/databricks-dolly-15k (CC-BY-SA-3.0 per its card; instructions and replies written by Databricks
employees, i.e. people). NEW SOURCE for this project (not yet in DATA_LEDGER.md): the coordinator should add it
(licence read from the card's metadata on 26 Nov 2026; share-alike as for Wikipedia, which the lab already uses).

Single-turn no_think chat. Rows with a `context` (closed QA, extraction, summarisation; passages mostly from
Wikipedia) put the passage in the user turn after the instruction, separated by a blank line (layout only, no
words added). Rows whose reply is under 20 characters are dropped (one-word answers teach little).
"""

from .common import finish, make_row

REPO = "databricks/databricks-dolly-15k"
REV = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
FILE = "databricks-dolly-15k.jsonl"
LICENSE = "CC-BY-SA-3.0"


def convert(rec, idx):
    ins = (rec.get("instruction") or "").strip()
    ctx = (rec.get("context") or "").strip()
    rep = (rec.get("response") or "").strip()
    if not ins or len(rep) < 20:
        return [], ["too_short"]
    user = ins + ("\n\n" + ctx if ctx else "")
    tags = ["chat", f"dolly_{rec.get('category', 'other')}"] + (["reading"] if ctx else [])
    row = make_row(f"{REPO}@{REV[:8]}", LICENSE, "human", "no_think",
                   [{"role": "user", "content": user}, {"role": "assistant", "content": rep}], tags, idx)
    row, why = finish(row)
    return ([row], []) if row else ([], [why])
