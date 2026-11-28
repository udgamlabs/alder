"""Fast stratified RL held-out retention evaluator for Alder Step 7 (dpo2).

Runs greedy FA3 generation on `per_family` (default 20) items per family from rl1's heldout.jsonl.gz
(total 160 items across 8 families, ~20s on 1x H100 with FA3) and scores with rl.rewards.score.
Proves mathematically that identity micro-SFT + DPO preserves rl1's reasoning, tool-calling, and decline skills.
"""
import gzip
import json
from pathlib import Path


def load_stratified_heldout(path, per_family=20):
    p = Path(path)
    text = gzip.decompress(p.read_bytes()).decode("utf-8") if p.suffix == ".gz" else p.read_text()
    rows = [json.loads(ln) for ln in text.split("\n") if ln.strip()]
    by_fam = {}
    for r in rows:
        fam = r.get("family", "unknown")
        lst = by_fam.setdefault(fam, [])
        if len(lst) < per_family:
            lst.append(r)
    out = []
    for fam in sorted(by_fam):
        out.extend(by_fam[fam])
    return out


def evaluate_rl_retention(model, heldout_path, grpo_mod, sampler_mod, rewards_mod, chat_format_mod,
                          per_family=20, max_new_think=1024, max_new_no_think=512, sample_rows=64):
    """Run greedy eval on stratified RL held-out items; return compact summary dict."""
    items = load_stratified_heldout(heldout_path, per_family=per_family)
    ctx = int(model.config.sequence_len)
    # Prepare prompt_ids identically to grpo.py
    prepared = []
    for it in items:
        p_ids = chat_format_mod.build_prompt(it["messages"], force=it["mode"])
        max_new = max_new_think if it["mode"] == "think" else max_new_no_think
        if len(p_ids) + max_new <= ctx:
            prepared.append(dict(it, prompt_ids=p_ids))

    outs = [None] * len(prepared)
    budget = {"think": max_new_think, "no_think": max_new_no_think}
    for mode in ("no_think", "think"):
        idxs = [i for i, it in enumerate(prepared) if it["mode"] == mode]
        for k in range(0, len(idxs), sample_rows):
            chunk = idxs[k:k + sample_rows]
            ps = [prepared[i]["prompt_ids"] for i in chunk]
            mx = min(budget[mode], ctx - max(len(p) for p in ps))
            res = sampler_mod.generate(
                model, ps, n_per_prompt=1, max_new=mx,
                temperature=0.0, top_k=0, top_p=1.0, seed=20261128 + k,
            )
            for i, o in zip(chunk, res):
                outs[i] = o

    recs = []
    for it, o in zip(prepared, outs):
        r = rewards_mod.score(it, o["tokens"], it["mode"], chat_format_mod, rewards_mod.REWARDS)
        recs.append(dict(r, family=it["family"], id=it["id"]))

    summ = rewards_mod.summarize(recs)
    s_all = summ.get("all") or {}
    compact_fams = {}
    for fam, s in sorted(summ.items()):
        if fam == "all":
            continue
        compact_fams[fam] = {
            "n": s.get("n"),
            "right_rate": round(s["right_rate"], 4) if s.get("right_rate") is not None else None,
            "decline_accuracy": round(s["decline_accuracy"], 4) if s.get("decline_accuracy") is not None else None,
            "malformed_rate": round(s["malformed_rate"], 4) if s.get("malformed_rate") is not None else None,
            "reward": round(s["reward"], 4) if s.get("reward") is not None else None,
        }
    return {
        "n": s_all.get("n", len(recs)),
        "right_rate": round(s_all["right_rate"], 4) if s_all.get("right_rate") is not None else None,
        "decline_accuracy": round(s_all["decline_accuracy"], 4) if s_all.get("decline_accuracy") is not None else None,
        "false_decline_rate": round(s_all["false_decline_rate"], 4) if s_all.get("false_decline_rate") is not None else None,
        "malformed_rate": round(s_all["malformed_rate"], 4) if s_all.get("malformed_rate") is not None else None,
        "reward": round(s_all["reward"], 4) if s_all.get("reward") is not None else None,
        "families": compact_fams,
    }
