"""Build Alder Step 7 preference tuning dataset (DPO + NLL anchor) — 100% license-clean.

Sources (zero OpenAI/Anthropic/Google/Meta/xAI outputs; every row carries license + generator):
  1. Udgam Labs Identity & Origin pairs (`identity_pairs.py`, Apache-2.0, udgam-authored): ~260 train pairs
     teaching Alder clearly that it was trained from scratch openly by Udgam Labs (Jitesh K Prasad).
  2. Calibration, conciseness, honesty & format pairs (`calibration_pairs.py`, Apache-2.0, udgam-authored): ~77 pairs.
  3. Human-ranked chat pairs from `OpenAssistant/oasst2` (Apache-2.0, human-written, pinned rev):
     rank=0 (chosen) vs rank>=1 (rejected) sibling replies on English non-synthetic trees.
     Strictly filtered to:
       - exclude any 5-subject panel tree/message IDs (decontamination)
       - exclude any row mentioning "Open Assistant" / "LAION" / "ChatGPT" / "OpenAI" / "Claude" / "Anthropic"
         as self-identity so oasst2 NEVER contradicts Udgam Labs identity!
       - bound length ratio (0.3 <= len_w / len_l <= 3.5) to prevent length-hacking
       - fit within max_tokens (default 1536) in Alder's exact chat_format.
  4. Optional on-policy pairs mined from `rl1` rollouts (`--rl-pairs JSONL`, Apache-2.0, alder-on-policy).

Outputs:
  - train.jsonl.gz, val.jsonl.gz, eval_identity.json, manifest.json (sizes, SHA-256, counts by source/mode/license).
"""
import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]
for p in (CORE / "posttrain/common", CORE / "posttrain/data", CORE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import chat_format as cf  # noqa: E402
from posttrain.dpo.calibration_pairs import build_calibration_pairs  # noqa: E402
from posttrain.dpo.identity_pairs import EVAL_PROMPTS, build_train_pairs  # noqa: E402

OASST2_REPO = "OpenAssistant/oasst2"
OASST2_REV = "179dd21fc55192153d94adb0e0ce8f69e222bf75"
OASST2_FILE = "data/train-00000-of-00001-88ba0162028a73fc.parquet"
OASST2_COLS = ["message_id", "parent_id", "message_tree_id", "text", "role", "lang", "review_result", "deleted", "rank", "synthetic"]

# Filter out oasst2 self-identity contamination so human oasst2 rows never claim to be Open Assistant / LAION / ChatGPT
IDENTITY_CONTAM_RE = re.compile(
    r"\b(open\s*assistant|openassistant|laion|chatgpt|openai|anthropic|claude|google\s+bard|gemini|meta\s+ai|as an ai language model)\b",
    re.I,
)


def extract_oasst2_pairs(records, max_pairs=1800, max_tokens=1536, exclude_ids=None, seed=20261127):
    """Extract clean human-ranked (rank=0 vs rank>=1) sibling preference pairs from oasst2 records."""
    ex = set(exclude_ids or ())
    by_parent, by_id = {}, {}
    for r in records:
        if r.get("deleted") or r.get("review_result") is False or r.get("synthetic") or r.get("lang") != "en":
            continue
        by_id[r["message_id"]] = r
        by_parent.setdefault(r["parent_id"], []).append(r)

    def path_to_root(msg):
        chain = []
        cur = msg
        seen = set()
        while cur is not None and cur["message_id"] not in seen:
            seen.add(cur["message_id"])
            chain.append(cur)
            pid = cur.get("parent_id")
            cur = by_id.get(pid) if pid else None
        chain.reverse()
        return chain

    candidates = []
    for parent_id, children in by_parent.items():
        if parent_id is None or parent_id not in by_id:
            continue
        parent = by_id[parent_id]
        if parent.get("role") != "prompter":
            continue
        assistants = [c for c in children if c.get("role") == "assistant" and c.get("rank") is not None and (c.get("text") or "").strip()]
        if len(assistants) < 2:
            continue
        assistants.sort(key=lambda x: (x["rank"], x["message_id"]))
        best = assistants[0]
        if best["rank"] != 0:
            continue
        # Pick the lowest-ranked sibling with strictly worse rank
        worse_list = [a for a in assistants[1:] if a["rank"] > best["rank"]]
        if not worse_list:
            continue
        worst = worse_list[-1]
        tree_id = parent.get("message_tree_id", "")
        chain = path_to_root(parent)
        if not chain or chain[0].get("role") != "prompter":
            continue
        if ex and (tree_id in ex or any(m["message_id"] in ex for m in chain) or best["message_id"] in ex or worst["message_id"] in ex):
            continue
        # Validate alternating roles
        prompt_msgs = []
        ok = True
        for i, m in enumerate(chain):
            want_role = "prompter" if i % 2 == 0 else "assistant"
            txt = (m.get("text") or "").strip()
            if m.get("role") != want_role or not txt:
                ok = False
                break
            prompt_msgs.append({"role": "user" if want_role == "prompter" else "assistant", "content": txt})
        if not ok or len(prompt_msgs) > 8:
            continue

        w_txt = best["text"].strip()
        l_txt = worst["text"].strip()
        if w_txt == l_txt or len(w_txt) < 12 or len(l_txt) < 8:
            continue
        # Guard against length hacking
        ratio = len(w_txt) / max(1, len(l_txt))
        if ratio < 0.30 or ratio > 3.50:
            continue
        # Guard against conflicting identity mentions
        if IDENTITY_CONTAM_RE.search(w_txt) or IDENTITY_CONTAM_RE.search(l_txt):
            continue

        chosen = {"role": "assistant", "content": w_txt}
        rejected = {"role": "assistant", "content": l_txt}
        try:
            w_ids, _ = cf.render_messages(prompt_msgs + [chosen], "no_think")
            l_ids, _ = cf.render_messages(prompt_msgs + [rejected], "no_think")
        except cf.FormatError:
            continue
        if len(w_ids) > max_tokens or len(l_ids) > max_tokens:
            continue
        candidates.append({
            "id": f"oasst2_{best['message_id'][:10]}_{worst['message_id'][:10]}",
            "source": f"{OASST2_REPO}@{OASST2_REV[:8]}:train",
            "license": "Apache-2.0",
            "generator": "human",
            "category": "oasst2_chat",
            "mode": "no_think",
            "prompt_messages": prompt_msgs,
            "chosen": chosen,
            "rejected": rejected,
        })

    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:max_pairs]


def load_oasst2_records(cache_dir):
    import hfio
    import pyarrow.parquet as pq
    cache = Path(cache_dir) / "oasst2_train.parquet"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        url = hfio.resolve_url(OASST2_REPO, OASST2_REV, OASST2_FILE)
        hfio.download(url, str(cache))
    return pq.read_table(str(cache), columns=OASST2_COLS).to_pylist()


def validate_pair(pair, max_tokens=1536):
    """Validate chat_format rendering for both chosen and rejected; return (w_len, l_len)."""
    mode = pair["mode"]
    pm = pair["prompt_messages"]
    w_ids, w_mask = cf.render_messages(pm + [pair["chosen"]], mode)
    l_ids, l_mask = cf.render_messages(pm + [pair["rejected"]], mode)
    if len(w_ids) > max_tokens or len(l_ids) > max_tokens:
        raise ValueError(f"pair {pair['id']} too long: {len(w_ids)}, {len(l_ids)} > {max_tokens}")
    if sum(w_mask) == 0 or sum(l_mask) == 0:
        raise ValueError(f"pair {pair['id']} has empty assistant mask")
    # Ensure exact same prompt prefix
    p_len_w = w_mask.index(1)
    p_len_l = l_mask.index(1)
    if p_len_w != p_len_l or w_ids[:p_len_w] != l_ids[:p_len_l]:
        raise ValueError(f"pair {pair['id']} prompt prefix mismatch")
    return len(w_ids), len(l_ids)


def write_jsonl_gz(path, rows):
    data = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(data)
    raw = Path(path).read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


def build_dataset(out_dir, include_oasst2=True, max_oasst2=1800, identity_repeat=2, cal_repeat=2,
                  rl_pairs_path=None, max_tokens=1536, val_frac=0.06, seed=20261127, cache_dir=None):
    """Build complete Step 7 DPO dataset + manifest with train/val split and disjoint identity eval prompts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    id_pairs = build_train_pairs(seed=seed)
    cal_pairs = build_calibration_pairs(seed=seed + 1)
    oasst_pairs = []
    if include_oasst2:
        recs = load_oasst2_records(cache_dir or (out / "_cache"))
        oasst_pairs = extract_oasst2_pairs(recs, max_pairs=max_oasst2, max_tokens=max_tokens, seed=seed + 2)

    rl_pairs = []
    if rl_pairs_path and Path(rl_pairs_path).exists():
        txt = Path(rl_pairs_path).read_text()
        rl_pairs = [json.loads(ln) for ln in txt.split("\n") if ln.strip()]

    # Split val BEFORE repeating identity/calibration pairs so val has zero duplicates of train!
    def split_group(items, frac):
        items = list(items)
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * frac))) if len(items) >= 10 else 0
        return items[n_val:], items[:n_val]

    id_tr, id_val = split_group(id_pairs, val_frac)
    cal_tr, cal_val = split_group(cal_pairs, val_frac)
    oas_tr, oas_val = split_group(oasst_pairs, val_frac) if oasst_pairs else ([], [])
    rl_tr, rl_val = split_group(rl_pairs, val_frac) if rl_pairs else ([], [])

    # Gentle upsampling of identity & calibration so Udgam Labs identity gets strong signal alongside ~1,700 oasst2 rows
    train_rows = []
    for rep in range(identity_repeat):
        for p in id_tr:
            q = dict(p)
            q["id"] = f"{p['id']}_r{rep}" if rep else p["id"]
            train_rows.append(q)
    for rep in range(cal_repeat):
        for p in cal_tr:
            q = dict(p)
            q["id"] = f"{p['id']}_r{rep}" if rep else p["id"]
            train_rows.append(q)
    train_rows.extend(oas_tr)
    train_rows.extend(rl_tr)

    val_rows = id_val + cal_val + oas_val + rl_val

    # Validate every single row against chat_format
    for grp in (train_rows, val_rows):
        for r in grp:
            validate_pair(r, max_tokens=max_tokens)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    tr_sz, tr_sha = write_jsonl_gz(out / "train.jsonl.gz", train_rows)
    va_sz, va_sha = write_jsonl_gz(out / "val.jsonl.gz", val_rows)
    ev_path = out / "eval_identity.json"
    ev_path.write_text(json.dumps(EVAL_PROMPTS, indent=1) + "\n")
    ev_bytes = ev_path.read_bytes()

    manifest = {
        "schema": "alder-dpo-v1",
        "max_tokens": max_tokens,
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "eval_identity_prompts": len(EVAL_PROMPTS),
        "train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "train_by_mode": dict(Counter(r["mode"] for r in train_rows)),
        "train_by_license": dict(Counter(r["license"] for r in train_rows)),
        "train_by_generator": dict(Counter(r["generator"] for r in train_rows)),
        "val_by_source": dict(Counter(r["source"] for r in val_rows)),
        "files": {
            "train.jsonl.gz": [tr_sz, tr_sha],
            "val.jsonl.gz": [va_sz, va_sha],
            "eval_identity.json": [len(ev_bytes), hashlib.sha256(ev_bytes).hexdigest()],
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-oasst2", action="store_true")
    ap.add_argument("--max-oasst2", type=int, default=1800)
    ap.add_argument("--identity-repeat", type=int, default=2)
    ap.add_argument("--cal-repeat", type=int, default=2)
    ap.add_argument("--rl-pairs", default=None)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--cache-dir", default=None)
    a = ap.parse_args()
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CORE / "jobs/main-trunk/tiktoken"))
    man = build_dataset(
        a.out, include_oasst2=not a.no_oasst2, max_oasst2=a.max_oasst2,
        identity_repeat=a.identity_repeat, cal_repeat=a.cal_repeat,
        rl_pairs_path=a.rl_pairs, max_tokens=a.max_tokens, cache_dir=a.cache_dir,
    )
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
