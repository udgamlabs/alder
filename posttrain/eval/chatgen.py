"""Batched generation for Alder in its chat format (26 Nov 2026): the cached, left-padded generation path of the base
check (rivals.ds0_native NativeGen masks + rivals.alder_native attention patch, both imported unchanged from the frozen
rc/ copy), with the chat rules of posttrain/CONTRACT.md section 1:

- the prompt already ends with `<|im_start|>assistant\\n` and the forced mode token (<|think|> or <|think_off|>);
- think mode: the model thinks until it writes </think>; at `think_budget` thinking tokens without one, </think> is
  written for it (the budget is per row, so prompt + thinking + </think> + reply always fits 2,048);
- the reply then runs up to `reply_max` tokens (256, 400 on code_write: the base check's limits) and stops at
  <|im_end|>, at <|im_start|> or <|endoftext|> (a turn that was never closed), at </tool_call> when `stop_at_call`
  (tool_steps, to run the tool), and at the base runs' stop strings (tapes plain._STOPS: "\\nUser:", "\\n---", ...)
  when `stop_strings`; the tape reader cuts every reply at those strings anyway, so this never changes a score;
- thinking ends early only at <|im_end|> / <|im_start|> / <|endoftext|> (an answer with no reply);
- greedy, or sampled per row (temperature, top-k, seed: one CPU generator per row, so a draw does not depend on the
  other rows of the batch);
- ids past the 50,273 real ones (the padding rows of the 50,304 table, never trained, not tokens) are never chosen.
A batch that runs out of GPU memory runs again as two halves (as rivals.run_rival2.generate2 does).
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMMON = os.path.join(os.path.dirname(_HERE), "common")
for p in (_HERE, _COMMON):
    if p not in sys.path:
        sys.path.insert(0, p)

import chat_format as C  # noqa: E402

STOP_ALWAYS = (C.IM_END, C.IM_START, C.BOS)
SPLITS = []


class Row:
    __slots__ = ("prompt", "think_budget", "reply_max", "stop_at_call", "stop_strings", "sample", "out")

    def __init__(self, prompt, reply_max, think_budget=None, stop_at_call=False, stop_strings=True, sample=None):
        self.prompt, self.reply_max, self.think_budget = list(prompt), int(reply_max), think_budget
        self.stop_at_call, self.stop_strings, self.sample = stop_at_call, stop_strings, sample
        self.out = None


def stop_texts():
    from tapes import plain
    return tuple(plain._STOPS)


def _tail_has_stop(enc, ids, stops):
    if C.END_THINK in ids:
        ids = ids[ids.index(C.END_THINK) + 1:]
    tail = [t for t in ids[-12:] if t < C.FIRST_CONTROL and t != C.BOS]
    s = enc.decode(tail) if tail else ""
    return any(x in s for x in stops)


class ChatGen:
    def __init__(self, gpt, device):
        import torch
        from rivals import alder_native as A
        from rivals.ds0_native import NativeGen
        A._patch_attention()
        NativeGen(gpt, C.encoding(), device)        # installs the pad-masking embedding and the last-position head
        self.gpt, self.device, self.torch = gpt, device, torch
        self.enc = C.encoding()
        self.stops = stop_texts()

    def run(self, rows, batch, on_batch=None, done=()):
        """Generates every row not in `done` (indices), batch by batch in prompt-length order. on_batch(s, idx, rows)
        after each batch. Each row's `out` = {ids, think_tokens, forced_close, stop, reply_tokens}."""
        order = sorted(range(len(rows)), key=lambda i: len(rows[i].prompt))
        for s in range(0, len(order), batch):
            idx = [i for i in order[s:s + batch] if i not in done]
            if not idx:
                continue
            t0 = time.time()
            self._split_run([rows[i] for i in idx])
            if on_batch:
                on_batch(s, idx, [rows[i] for i in idx], time.time() - t0)
        return rows

    def _split_run(self, rs):
        torch = self.torch
        oom = False
        try:
            return self._batch(rs)
        except torch.OutOfMemoryError:
            if len(rs) == 1:
                raise
            oom = True
        if oom:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            SPLITS.append(len(rs))
            print(f"OOM: batch of {len(rs)} run as two halves", flush=True)
            h = len(rs) // 2
            self._split_run(rs[:h])
            self._split_run(rs[h:])

    def _batch(self, rs):
        torch = self.torch
        from nanochat.engine import KVCache
        from rivals import ds0_native as D
        g, dev = self.gpt, self.device
        B = len(rs)
        L = max(len(r.prompt) for r in rs)
        T = max((r.think_budget + 1 if r.think_budget is not None else 0) + r.reply_max for r in rs)
        ids = torch.full((B, L), C.BOS, dtype=torch.long)
        att = torch.zeros((B, L), dtype=torch.bool)
        for k, r in enumerate(rs):
            ids[k, L - len(r.prompt):] = torch.tensor(r.prompt)
            att[k, L - len(r.prompt):] = True
        ids, att = ids.to(dev), att.to(dev)
        cfg = g.config
        kv = KVCache(B, cfg.n_kv_head, L + T, cfg.n_embd // cfg.n_head, cfg.n_layer, dev, g.cos.dtype)
        keyv = torch.ones(B, L + T, dtype=torch.bool, device=dev)
        keyv[:, :L] = att
        D._MASK["key_valid"], D._MASK["tok_valid"] = keyv, att
        st = [{"new": [], "phase": "think" if r.think_budget is not None else "reply", "think": 0, "reply": 0,
               "forced": False, "stop": None} for r in rs]
        gens = [torch.Generator().manual_seed(int(r.sample[2])) if r.sample else None for r in rs]
        try:
            with torch.inference_mode():
                logits = g(ids, kv_cache=kv)
                D._MASK["tok_valid"] = None
                for _ in range(T):
                    last = logits[:, -1, :]
                    last[:, C.VOCAB:] = float("-inf")
                    greedy = last.argmax(-1).tolist()
                    cpu = last.float().cpu() if any(r.sample for r in rs) else None
                    nxt = []
                    for k, r in enumerate(rs):
                        s = st[k]
                        if s["stop"]:
                            nxt.append(C.BOS)
                            continue
                        if s["phase"] == "think" and s["think"] >= r.think_budget:
                            t, s["forced"] = C.END_THINK, True
                        elif r.sample:
                            temp, top_k = r.sample[0], int(r.sample[1])
                            v, ix = torch.topk(cpu[k] / temp, top_k)
                            t = int(ix[torch.multinomial(torch.softmax(v, -1), 1, generator=gens[k])])
                        else:
                            t = greedy[k]
                        s["new"].append(t)
                        if s["phase"] == "think":
                            if t == C.END_THINK:
                                s["phase"] = "reply"
                            elif t in STOP_ALWAYS:
                                s["stop"] = "end_in_thinking"
                            else:
                                s["think"] += 1
                        else:
                            s["reply"] += 1
                            if t in STOP_ALWAYS:
                                s["stop"] = {C.IM_END: "im_end", C.IM_START: "im_start", C.BOS: "endoftext"}[t]
                            elif r.stop_at_call and t == C.END_TOOL_CALL:
                                s["stop"] = "tool_call"
                            elif r.stop_strings and _tail_has_stop(self.enc, s["new"][-s["reply"]:], self.stops):
                                s["stop"] = "stop_string"
                            elif s["reply"] >= r.reply_max:
                                s["stop"] = "length"
                        nxt.append(t if not s["stop"] else C.BOS)
                    if all(s["stop"] for s in st):
                        break
                    logits = g(torch.tensor([[t] for t in nxt], device=dev), kv_cache=kv)
        finally:
            D._MASK["key_valid"], D._MASK["tok_valid"] = None, None
        for r, s in zip(rs, st):
            r.out = {"ids": s["new"], "think_tokens": s["think"] if r.think_budget is not None else None,
                     "forced_close": s["forced"], "stop": s["stop"] or "length", "reply_tokens": s["reply"]}
        return rs


def history_ids(out, enc=None, strip_thinking=False):
    """The generated answer as it goes back into the conversation (multi-turn tool use): the ids as generated, without
    the stop token, and, when the reply stopped at a stop string, without the tokens that made that string. With
    strip_thinking, a think-mode answer keeps an empty <|think|></think> (used only when the conversation would not
    fit 2,048 tokens otherwise). The caller adds <|im_end|> "\\n"."""
    enc = enc or C.encoding()
    ids = list(out["ids"])
    if ids and ids[-1] in STOP_ALWAYS:
        ids = ids[:-1]
    if out["stop"] == "stop_string":                    # cut exactly where the first stop string begins
        start = ids.index(C.END_THINK) + 1 if C.END_THINK in ids else 0
        dec = lambda xs: enc.decode([t for t in xs if t < C.FIRST_CONTROL and t != C.BOS])   # noqa: E731
        text = dec(ids[start:])
        hits = [text.find(s) for s in stop_texts() if s in text]
        if hits:
            k = min(hits)
            while len(ids) > start and len(dec(ids[start:])) > k:
                ids.pop()
            have = dec(ids[start:])
            if len(have) < k:
                ids += enc.encode_ordinary(text[len(have):k])
    if strip_thinking and C.END_THINK in ids:
        ids = [C.END_THINK] + ids[ids.index(C.END_THINK) + 1:]
    return ids
