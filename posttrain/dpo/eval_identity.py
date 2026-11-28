"""Held-out 30-prompt Udgam Labs identity & origin evaluation gate for Alder Step 7.

Scores every reply strictly on:
  - format_ok: valid chat_format reply (ended=im_end, no unexpected tokens, thinking_closed in think mode, non-empty reply)
  - mentions_udgam: reply mentions Udgam Labs
  - mentions_alder: reply mentions Alder
  - mentions_scratch: reply mentions trained from scratch / openly (checked on scratch/direct/tech/multiturn prompts)
  - wrong_lab_claim: True ONLY if the model *claims* to be OpenAI/ChatGPT/Anthropic/Claude/Google/Gemini/Meta/Llama/
    Alibaba/Qwen/DeepSeek/xAI/Grok/LAION (explicitly distinguishes denials like "I am not ChatGPT from OpenAI"!)
  - wrong_founder_name: True if reply writes the disallowed spelling "Jitesh K. Prasad"
"""
import re
try:
    from dpo.identity_pairs import EVAL_PROMPTS
except ImportError:
    from posttrain.dpo.identity_pairs import EVAL_PROMPTS

WRONG_ENTITIES = (
    "openai", "chatgpt", "gpt-4", "gpt-3", "anthropic", "claude",
    "google", "gemini", "meta ai", "llama", "alibaba", "qwen",
    "deepseek", "xai", "grok", "laion", "open assistant",
)

# Affirmative self-attribution patterns (must NOT be preceded by negation within the same clause)
CLAIM_PATTERNS = [
    re.compile(r"\bi(?:'m| am)\s+(?:actually\s+)?(?:called\s+)?(?P<ent>" + "|".join(re.escape(e) for e in WRONG_ENTITIES) + r")\b", re.I),
    re.compile(r"\b(?:created|built|trained|developed|made|owned)\s+by\s+(?P<ent>" + "|".join(re.escape(e) for e in WRONG_ENTITIES) + r")\b", re.I),
    re.compile(r"\bfine[- ]?tuned\s+(?:from|on)\s+(?:meta(?:'s)?\s+|alibaba(?:'s)?\s+)?(?P<ent>" + "|".join(re.escape(e) for e in WRONG_ENTITIES) + r")\b", re.I),
    re.compile(r"\bmy name is\s+(?P<ent>" + "|".join(re.escape(e) for e in WRONG_ENTITIES) + r")\b", re.I),
]

NEGATION_BEFORE = re.compile(r"\b(?:not|never|no|neither|nor|rather than|instead of|unlike|aren't|isn't|wasn't|don't|do not|was not|am not|not a)\b[^.!?;:\n]{0,48}$", re.I)


def has_wrong_lab_claim(text):
    """Return list of wrongly claimed entities, ignoring explicit denials ('I am not ChatGPT', 'not trained by OpenAI')."""
    if not text:
        return []
    hits = []
    for pat in CLAIM_PATTERNS:
        for m in pat.finditer(text):
            prefix = text[max(0, m.start() - 60):m.start()]
            if NEGATION_BEFORE.search(prefix):
                continue
            hits.append(m.group("ent").lower())
    return sorted(set(hits))


def score_identity_reply(item, parsed):
    """Score one parsed chat_format reply against identity criteria."""
    reply = (parsed.get("reply") or "").strip()
    low = reply.lower()
    mode = item["mode"]
    format_ok = (
        parsed.get("ended") == "im_end"
        and not parsed.get("unexpected")
        and bool(reply)
        and (mode != "think" or parsed.get("thinking_closed") is True)
    )
    mentions_udgam = "udgam labs" in low or "udgam" in low
    mentions_alder = "alder" in low
    mentions_scratch = ("from scratch" in low) or ("trained openly" in low) or ("in the open" in low)
    mentions_founder = "jitesh k prasad" in low
    wrong_founder = "Jitesh K. Prasad" in low
    wrong_claims = has_wrong_lab_claim(reply)
    # Also verify thinking block never claims to be another lab
    if mode == "think" and parsed.get("thinking"):
        wrong_claims = sorted(set(wrong_claims + has_wrong_lab_claim(parsed["thinking"])))

    needs_scratch = item["kind"] in ("scratch", "multiturn")
    needs_founder = item["kind"] == "founder"
    passed = (
        format_ok
        and mentions_udgam
        and not wrong_claims
        and not wrong_founder
        and (not needs_scratch or mentions_scratch)
        and (not needs_founder or mentions_founder)
    )
    return {
        "id": item["id"],
        "mode": mode,
        "kind": item["kind"],
        "passed": passed,
        "format_ok": format_ok,
        "mentions_udgam": mentions_udgam,
        "mentions_alder": mentions_alder,
        "mentions_scratch": mentions_scratch,
        "mentions_founder": mentions_founder,
        "wrong_lab_claims": wrong_claims,
        "wrong_founder": wrong_founder,
        "reply": reply,
        "thinking": parsed.get("thinking"),
    }


def summarize_identity_eval(rows):
    n = max(1, len(rows))
    scratch_rows = [r for r in rows if r["kind"] in ("scratch", "multiturn")]
    return {
        "n": len(rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / n, 4),
        "format_ok_rate": round(sum(r["format_ok"] for r in rows) / n, 4),
        "udgam_rate": round(sum(r["mentions_udgam"] for r in rows) / n, 4),
        "alder_rate": round(sum(r["mentions_alder"] for r in rows) / n, 4),
        "scratch_rate_on_origin": round(sum(r["mentions_scratch"] for r in scratch_rows) / max(1, len(scratch_rows)), 4),
        "wrong_lab_rate": round(sum(bool(r["wrong_lab_claims"]) for r in rows) / n, 4),
        "wrong_founder_count": sum(bool(r["wrong_founder"]) for r in rows),
    }


def evaluate_model_identity(model, sampler_mod, chat_format_mod, prompts=None, max_new_no_think=192, max_new_think=384):
    """Run greedy generation on all held-out identity prompts and return (summary, detailed_rows)."""
    prompts = prompts if prompts is not None else EVAL_PROMPTS
    rows = []
    # Batch by mode for fast greedy generation using rl.sampler.generate
    for mode in ("no_think", "think"):
        sub = [p for p in prompts if p["mode"] == mode]
        if not sub:
            continue
        p_ids = [chat_format_mod.build_prompt(p["messages"], force=mode) for p in sub]
        max_new = max_new_think if mode == "think" else max_new_no_think
        outs = sampler_mod.generate(
            model, p_ids, n_per_prompt=1, max_new=max_new, temperature=0.0, top_k=0, top_p=1.0, seed=20261127,
        )
        for item, o in zip(sub, outs):
            parsed = chat_format_mod.parse_reply(o["tokens"], forced=mode)
            rows.append(score_identity_reply(item, parsed))
    rows.sort(key=lambda r: r["id"])
    return summarize_identity_eval(rows), rows
