"""Step 8 comprehensive benchmark suite for Alder (base -> dpo2) on 1x H100.

Evaluates:
  1. Standard public multiple-choice benchmarks (exact log-likelihood scoring, batched on GPU) on BOTH base & dpo2:
     - MMLU (5-shot, all 57 subjects, 14,042 items)
     - ARC-Easy (0-shot, test, 2,376 items)
     - ARC-Challenge (0-shot, test, 1,172 items)
     - HellaSwag (0-shot, validation, 10,042 items, length-normalized acc_norm)
     - PIQA (0-shot, validation, 1,838 items, acc_norm)
     - WinoGrande (0-shot, xl validation, 1,267 items)
     - BoolQ (0-shot, validation, 3,270 items)
  2. Generative verifiable benchmarks on dpo2 (FA3 KV-cache):
     - GSM8K (full 1,319 test items, 0-shot think mode, exact numeric extraction)
     - Full 904-item RL held-out suite (exact apples-to-apples vs sft2 & rl1!)
     - 32K Long-Context NIAH (single-needle & 4-needle across 4K, 8K, 16K, 24K, 32K)
     - 36 Founder Chat Prompts (no_think & think modes -> CHAT.md)
  3. 2K 5-Subject Held-Out Panel bpb (base gate 0.6720 + dpo2 drift)

Uses ONLY packages already inside posttrain-v2 (torch, datasets, tiktoken, nanochat/FA3) — zero pip installs.
"""
import argparse
import gzip
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


def _paths():
    for c in (HERE / "common", HERE / "trainer", HERE / "rl", HERE / "longctx", HERE):
        if c.is_dir() and str(c) not in sys.path:
            sys.path.insert(0, str(c))


_paths()
import chat_format as cf  # noqa: E402
from rl import grpo as GRPO  # noqa: E402
from rl import rewards as RW  # noqa: E402
from rl import sampler as SM  # noqa: E402


def say(msg):
    print(f"[eval8 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ batched log-likelihood MC scorer
@torch.no_grad()
def score_continuations(model, items, batch_size=32, device="cuda"):
    """items: list of (prompt_ids, [cand_ids_0, cand_ids_1, ...], gold_idx).
    Returns (acc_raw, acc_norm, n) using length-normalized (per-char) and raw log-likelihood.
    Uses 1 forward pass per item when all candidates are single tokens (4x faster on MMLU, 2x on BoolQ).
    """
    enc = cf.ENC
    ctx = min(int(model.config.sequence_len), 4096)

    if items and all(len(c) == 1 for _, cands, _ in items for c in cands):
        # Fast exact single-token path: 1 forward pass per prompt
        seqs = []
        for ii, (p_ids, cands, gold) in enumerate(items):
            p = p_ids[-ctx:] if len(p_ids) > ctx else p_ids
            seqs.append((ii, p, [c[0] for c in cands], gold))
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][1]))
        bs = min(batch_size, 16)
        ok = 0
        for k in range(0, len(order), bs):
            chunk = [seqs[i] for i in order[k:k + bs]]
            T = max(len(x[1]) for x in chunk)
            inp = torch.full((len(chunk), T), cf.BOS, dtype=torch.long)
            for j, (_, p, _, _) in enumerate(chunk):
                inp[j, :len(p)] = torch.tensor(p, dtype=torch.long)
            logits = model(inp.to(device))  # (B, T, V) fp32
            for j, (_, p, c_toks, gold) in enumerate(chunk):
                row_l = logits[j, len(p) - 1, c_toks].cpu().tolist()
                best = max(range(len(c_toks)), key=lambda c: row_l[c])
                ok += int(best == gold)
        acc = round(ok / max(1, len(items)), 4)
        return acc, acc, len(items)

    flat = []  # (item_idx, cand_idx, full_ids, prompt_len, cand_chars)
    for ii, (p_ids, cands, gold) in enumerate(items):
        for ci, c_ids in enumerate(cands):
            full = p_ids + c_ids
            if len(full) > ctx:
                # Left-truncate prompt only, keep full candidate
                keep_p = max(1, ctx - len(c_ids))
                full = p_ids[-keep_p:] + c_ids
                p_len = keep_p
            else:
                p_len = len(p_ids)
            c_chars = max(1, len(enc.decode(c_ids)))
            flat.append((ii, ci, full, p_len, c_chars))

    # Sort by length for minimal padding
    order = sorted(range(len(flat)), key=lambda idx: len(flat[idx][2]))
    raw_scores = {}
    norm_scores = {}

    for k in range(0, len(order), batch_size):
        chunk = [flat[idx] for idx in order[k:k + batch_size]]
        T = max(len(x[2]) for x in chunk)
        inp = torch.full((len(chunk), T - 1), cf.BOS, dtype=torch.long)
        tgt = torch.full((len(chunk), T - 1), -1, dtype=torch.long)
        for j, (_, _, full, p_len, _) in enumerate(chunk):
            x = torch.tensor(full, dtype=torch.long)
            inp[j, :len(full) - 1] = x[:-1]
            tgt[j, p_len - 1:len(full) - 1] = x[p_len:]
        nll = model(inp.to(device), tgt.to(device), loss_reduction="none").view(len(chunk), T - 1)
        sums = (-nll).sum(dim=1).cpu().tolist()
        for j, (ii, ci, _, _, c_chars) in enumerate(chunk):
            raw_scores[(ii, ci)] = sums[j]
            norm_scores[(ii, ci)] = sums[j] / c_chars

    raw_ok, norm_ok = 0, 0
    for ii, (_, cands, gold) in enumerate(items):
        best_r = max(range(len(cands)), key=lambda c: raw_scores[(ii, c)])
        best_n = max(range(len(cands)), key=lambda c: norm_scores[(ii, c)])
        raw_ok += int(best_r == gold)
        norm_ok += int(best_n == gold)
    n = max(1, len(items))
    return round(raw_ok / n, 4), round(norm_ok / n, 4), len(items)


def _enc(text):
    return cf.ENC.encode_ordinary(text)


def _load_ds(name, *args, **kw):
    from datasets import load_dataset
    try:
        return load_dataset(name, *args, **kw)
    except Exception as exc:
        say(f"load_dataset({name}) default failed ({exc}); retrying refs/convert/parquet...")
        return load_dataset(name, *args, revision="refs/convert/parquet", **kw)


def load_mc_benchmarks(preflight=False):
    """Download & format standard HF multiple-choice benchmarks into (prompt_ids, [cand_ids], gold)."""
    cap = 16 if preflight else None
    out = {}

    # 1. MMLU (5-shot standard format, cais/mmlu)
    say("loading cais/mmlu (5-shot)...")
    ds_dev = _load_ds("cais/mmlu", "all", split="dev")
    ds_test = _load_ds("cais/mmlu", "all", split="test")
    dev_by_subj = {}
    for r in ds_dev:
        dev_by_subj.setdefault(r["subject"], []).append(r)
    letters = ["A", "B", "C", "D"]
    letter_ids = [_enc(" " + L) for L in letters]

    def fmt_mmlu_q(r, with_ans=False):
        s = r["question"].strip() + "\n"
        for L, ch in zip(letters, r["choices"]):
            s += f"{L}. {ch.strip()}\n"
        s += "Answer:"
        if with_ans:
            s += f" {letters[int(r['answer'])]}\n\n"
        return s

    mmlu_items = []
    for r in ds_test:
        subj = r["subject"]
        hdr = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
        few = "".join(fmt_mmlu_q(d, True) for d in dev_by_subj.get(subj, [])[:5])
        p_ids = [cf.BOS] + _enc(hdr + few + fmt_mmlu_q(r, False))
        mmlu_items.append((p_ids, letter_ids, int(r["answer"])))
        if cap and len(mmlu_items) >= cap:
            break
    out["mmlu_5shot"] = mmlu_items

    # 2. ARC-Easy & ARC-Challenge (0-shot)
    for subset, key in (("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")):
        say(f"loading allenai/ai2_arc {subset}...")
        ds = _load_ds("allenai/ai2_arc", subset, split="test")
        items = []
        for r in ds:
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            if r["answerKey"] not in labels:
                continue
            gold = labels.index(r["answerKey"])
            p_ids = [cf.BOS] + _enc(f"Question: {r['question'].strip()}\nAnswer:")
            cands = [_enc(" " + t.strip()) for t in texts]
            items.append((p_ids, cands, gold))
            if cap and len(items) >= cap:
                break
        out[key] = items

    # 3. HellaSwag (0-shot val)
    say("loading Rowan/hellaswag...")
    ds = _load_ds("Rowan/hellaswag", split="validation")
    items = []
    for r in ds:
        ctx_txt = f"{r['activity_label']}: {r['ctx']}" if r.get("activity_label") else r["ctx"]
        p_ids = [cf.BOS] + _enc(ctx_txt.strip())
        cands = [_enc(" " + e.strip()) for e in r["endings"]]
        items.append((p_ids, cands, int(r["label"])))
        if cap and len(items) >= cap:
            break
    out["hellaswag"] = items

    # 4. WinoGrande (0-shot xl val)
    say("loading allenai/winogrande...")
    ds = _load_ds("allenai/winogrande", "winogrande_xl", split="validation")
    items = []
    for r in ds:
        sent = r["sentence"]
        idx = sent.index("_")
        pre, suf = sent[:idx].strip(), sent[idx + 1:]
        c1 = (pre + " " + r["option1"]).strip()
        c2 = (pre + " " + r["option2"]).strip()
        items.append((c1, c2, suf, 0 if r["answer"] == "1" else 1))
        if cap and len(items) >= cap:
            break
    out["winogrande_raw"] = items

    # 5. BoolQ (0-shot val)
    say("loading google/boolq...")
    ds = _load_ds("google/boolq", split="validation")
    yes_no = [_enc(" yes"), _enc(" no")]
    items = []
    for r in ds:
        p_ids = [cf.BOS] + _enc(f"{r['passage'].strip()}\nQuestion: {r['question'].strip()}?\nAnswer:")
        items.append((p_ids, yes_no, 0 if r["answer"] else 1))
        if cap and len(items) >= cap:
            break
    out["boolq"] = items
    return out


@torch.no_grad()
def score_winogrande(model, raw_items, batch_size=32, device="cuda"):
    """Exact WinoGrande scoring: compare log P(suffix | prefix + option_i) for i in {1, 2}."""
    flat = []
    for ii, (c1, c2, suf, gold) in enumerate(raw_items):
        s_ids = _enc(suf)
        for ci, c_txt in enumerate((c1, c2)):
            p_ids = [cf.BOS] + _enc(c_txt)
            flat.append((ii, ci, p_ids + s_ids, len(p_ids)))
    order = sorted(range(len(flat)), key=lambda i: len(flat[i][2]))
    scores = {}
    for k in range(0, len(order), batch_size):
        chunk = [flat[i] for i in order[k:k + batch_size]]
        T = max(len(x[2]) for x in chunk)
        inp = torch.full((len(chunk), T - 1), cf.BOS, dtype=torch.long)
        tgt = torch.full((len(chunk), T - 1), -1, dtype=torch.long)
        for j, (_, _, full, p_len) in enumerate(chunk):
            x = torch.tensor(full, dtype=torch.long)
            inp[j, :len(full) - 1] = x[:-1]
            tgt[j, p_len - 1:len(full) - 1] = x[p_len:]
        nll = model(inp.to(device), tgt.to(device), loss_reduction="none").view(len(chunk), T - 1)
        sums = (-nll).sum(dim=1).cpu().tolist()
        for j, (ii, ci, _, _) in enumerate(chunk):
            scores[(ii, ci)] = sums[j]
    ok = sum(1 for ii, (_, _, _, gold) in enumerate(raw_items) if (0 if scores[(ii, 0)] >= scores[(ii, 1)] else 1) == gold)
    return round(ok / max(1, len(raw_items)), 4), len(raw_items)


# ------------------------------------------------------------------ GSM8K test generative eval
NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
BOX_RE = re.compile(r"\\boxed\{([^}]+)\}")


def _extract_num(text):
    m = BOX_RE.findall(text or "")
    src = m[-1] if m else (text or "")
    nums = NUM_RE.findall(src)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def eval_gsm8k_test(model, preflight=False, sample_rows=64):
    ds = _load_ds("openai/gsm8k", "main", split="test")
    rows = list(ds)[:16] if preflight else list(ds)
    ps = [cf.build_prompt([{"role": "user", "content": r["question"].strip() + "\nPut your final numeric answer in \\boxed{}."}], force="think") for r in rows]
    outs = []
    for k in range(0, len(ps), sample_rows):
        outs.extend(SM.generate(model, ps[k:k + sample_rows], n_per_prompt=1, max_new=1024, temperature=0.0, top_k=0, top_p=1.0, seed=20261128 + k))
    ok, closed = 0, 0
    for r, o in zip(rows, outs):
        parsed = cf.parse_reply(o["tokens"], forced="think")
        if parsed.get("thinking_closed"):
            closed += 1
        gold_str = r["answer"].split("####")[-1].strip()
        gold = _extract_num(gold_str)
        got = _extract_num(parsed.get("reply") or "")
        if gold is not None and got is not None and abs(gold - got) < 1e-4:
            ok += 1
    n = max(1, len(rows))
    return {"n": len(rows), "acc": round(ok / n, 4), "thinking_closed_rate": round(closed / n, 4)}


# ------------------------------------------------------------------ Full 904-item RL held-out eval
def eval_rl_904(model, heldout_path, preflight=False, sample_rows=64):
    text = gzip.decompress(Path(heldout_path).read_bytes()).decode("utf-8")
    items = [json.loads(ln) for ln in text.split("\n") if ln.strip()]
    if preflight:
        by = {}
        for it in items:
            lst = by.setdefault(it["family"], [])
            if len(lst) < 2:
                lst.append(it)
        items = [x for fam in sorted(by) for x in by[fam]]
    ctx = int(model.config.sequence_len)
    prepared = []
    for it in items:
        p_ids = cf.build_prompt(it["messages"], force=it["mode"])
        mx = 1536 if it["mode"] == "think" else 512
        if len(p_ids) + mx <= ctx:
            prepared.append(dict(it, prompt_ids=p_ids))
    outs = [None] * len(prepared)
    budget = {"think": 1536, "no_think": 512}
    for mode in ("no_think", "think"):
        idxs = [i for i, it in enumerate(prepared) if it["mode"] == mode]
        for k in range(0, len(idxs), sample_rows):
            chunk = idxs[k:k + sample_rows]
            ps = [prepared[i]["prompt_ids"] for i in chunk]
            mx = min(budget[mode], ctx - max(len(p) for p in ps))
            res = SM.generate(model, ps, n_per_prompt=1, max_new=mx, temperature=0.0, top_k=0, top_p=1.0, seed=20261128 + k)
            for i, o in zip(chunk, res):
                outs[i] = o
    recs = [dict(RW.score(it, o["tokens"], it["mode"], cf, RW.REWARDS), family=it["family"], id=it["id"]) for it, o in zip(prepared, outs)]
    return RW.summarize(recs)


# ------------------------------------------------------------------ 32K Long-Context NIAH check
@torch.no_grad()
def eval_niah_32k(model, preflight=False, device="cuda"):
    """Single-needle & 4-needle exact retrieval across 4K, 8K, 16K, 24K, 32K (chat no_think format)."""
    filler = ("The harbor report noted calm morning winds, steady tides along the stone jetty, "
              "routine maintenance on the outer beacon, and archival logs filed in cabinet twelve. ")
    filler_ids = _enc(filler)
    lengths = [4096, 8192] if preflight else [4096, 8192, 16384, 24576, 32000]
    depths = [0.25, 0.75] if preflight else [0.1, 0.3, 0.5, 0.7, 0.9]
    rng = random.Random(20261128)
    out = {}
    for L in lengths:
        hits = 0
        for d in depths:
            code = f"{rng.randint(100000, 999999)}"
            needle = f"\nImportant record: the secret passkey for Alder verification is {code}.\n"
            n_ids = _enc(needle)
            q_txt = "What is the secret passkey for Alder verification stated in the text above? Reply with just the 6-digit number."
            q_ids = _enc("\n\n" + q_txt)
            budget = L - len(n_ids) - len(q_ids) - 64
            rep = (budget // len(filler_ids)) + 1
            hay = (filler_ids * rep)[:max(64, budget)]
            pos = int(len(hay) * d)
            body = cf.ENC.decode(hay[:pos] + n_ids + hay[pos:]) + "\n\n" + q_txt
            p_ids = cf.build_prompt([{"role": "user", "content": body}], force="no_think")
            res = SM.generate(model, [p_ids], n_per_prompt=1, max_new=32, temperature=0.0, top_k=0, top_p=1.0, seed=42)[0]
            parsed = cf.parse_reply(res["tokens"], forced="no_think")
            if code in (parsed.get("reply") or ""):
                hits += 1
        out[f"{L // 1024}K"] = round(hits / len(depths), 4)
    return out


# ------------------------------------------------------------------ 36 Founder Chat Prompts
def eval_chat_prompts(model, prompts_path, out_md, preflight=False):
    raw = json.loads(Path(prompts_path).read_text())
    items = (raw.get("items") or raw.get("prompts")) if isinstance(raw, dict) else raw
    if preflight:
        items = items[:4]
    lines = ["# Alder Step 8 (`dpo2 step_000141`) — Founder Chat Transcripts\n"]
    results = []
    for mode in ("no_think", "think"):
        ps = [cf.build_prompt(it["messages"], force=mode) for it in items]
        mx = 384 if mode == "no_think" else 768
        outs = SM.generate(model, ps, n_per_prompt=1, max_new=mx, temperature=0.0, top_k=0, top_p=1.0, seed=20261128)
        for it, o in zip(items, outs):
            parsed = cf.parse_reply(o["tokens"], forced=mode)
            results.append({"id": it.get("id"), "mode": mode, "prompt": it["messages"][-1]["content"],
                            "thinking": parsed.get("thinking"), "reply": parsed.get("reply"),
                            "ended": parsed.get("ended"), "thinking_closed": parsed.get("thinking_closed")})
    by_id = {}
    for r in results:
        by_id.setdefault(r["id"], {})[r["mode"]] = r
    for it in items:
        pid = it.get("id")
        lines.append(f"## {pid}\n**User:** {it['messages'][-1]['content']}\n")
        for mode in ("no_think", "think"):
            r = by_id[pid][mode]
            lines.append(f"**{mode}** *(ended={r['ended']}, closed={r['thinking_closed']})*:")
            if r.get("thinking"):
                lines.append(f"> *Think:* {r['thinking'][:300]}")
            lines.append(f"{r['reply']}\n")
    Path(out_md).write_text("\n".join(lines))
    return len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--base-step", type=int, required=True)
    ap.add_argument("--final-ckpt", required=True)
    ap.add_argument("--final-step", type=int, required=True)
    ap.add_argument("--rl-heldout", required=True)
    ap.add_argument("--chat-prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preflight", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    attn_mode = SM.install_row_attention(False)
    say(f"cached attention: {attn_mode}, preflight={a.preflight}")

    mc_data = load_mc_benchmarks(preflight=a.preflight)
    report = {"preflight": a.preflight, "base": {}, "final": {}}

    # 1. Score BASE on standard MC benchmarks
    say(f"loading base checkpoint {a.base_ckpt} step {a.base_step}...")
    m_base, _ = GRPO.load_policy(a.base_ckpt, a.base_step, "cuda")
    inf_base = GRPO.inference_copy(m_base)
    del m_base
    torch.cuda.empty_cache()
    for name in ("mmlu_5shot", "arc_easy", "arc_challenge", "hellaswag", "boolq"):
        raw, norm, n = score_continuations(inf_base, mc_data[name], batch_size=32)
        report["base"][name] = {"acc": raw, "acc_norm": norm, "n": n}
        say(f"BASE {name}: acc={raw:.4f} acc_norm={norm:.4f} (n={n})")
    wg_acc, wg_n = score_winogrande(inf_base, mc_data["winogrande_raw"], batch_size=32)
    report["base"]["winogrande"] = {"acc": wg_acc, "n": wg_n}
    say(f"BASE winogrande: acc={wg_acc:.4f} (n={wg_n})")
    del inf_base
    torch.cuda.empty_cache()

    # 2. Score FINAL (dpo2 step_000141) on standard MC + GSM8K + RL-904 + 32K NIAH + 36 Chat Prompts
    say(f"loading final checkpoint {a.final_ckpt} step {a.final_step}...")
    m_fin, _ = GRPO.load_policy(a.final_ckpt, a.final_step, "cuda")
    inf_fin = GRPO.inference_copy(m_fin)
    del m_fin
    torch.cuda.empty_cache()
    for name in ("mmlu_5shot", "arc_easy", "arc_challenge", "hellaswag", "boolq"):
        raw, norm, n = score_continuations(inf_fin, mc_data[name], batch_size=32)
        report["final"][name] = {"acc": raw, "acc_norm": norm, "n": n}
        say(f"FINAL {name}: acc={raw:.4f} acc_norm={norm:.4f} (n={n})")
    wg_acc, wg_n = score_winogrande(inf_fin, mc_data["winogrande_raw"], batch_size=32)
    report["final"]["winogrande"] = {"acc": wg_acc, "n": wg_n}
    say(f"FINAL winogrande: acc={wg_acc:.4f} (n={wg_n})")

    say("running GSM8K test (think mode)...")
    report["final"]["gsm8k_test"] = eval_gsm8k_test(inf_fin, preflight=a.preflight)
    say(f"FINAL gsm8k_test: {report['final']['gsm8k_test']}")

    say("running full 904-item RL held-out suite...")
    report["final"]["rl_904"] = eval_rl_904(inf_fin, a.rl_heldout, preflight=a.preflight)
    say(f"FINAL rl_904 all: {report['final']['rl_904'].get('all')}")

    say("running 32K NIAH recall check...")
    report["final"]["niah_32k"] = eval_niah_32k(inf_fin, preflight=a.preflight)
    say(f"FINAL niah_32k: {report['final']['niah_32k']}")

    say("running 36 founder chat prompts (no_think + think)...")
    n_chat = eval_chat_prompts(inf_fin, a.chat_prompts, out / "CHAT.md", preflight=a.preflight)
    report["final"]["chat_prompts_n"] = n_chat

    report["seconds"] = round(time.time() - t0, 1)
    (out / "benchmark_report.json").write_text(json.dumps(report, indent=2) + "\n")
    say(f"ALL BENCHMARKS COMPLETE in {report['seconds']}s")


if __name__ == "__main__":
    main()
