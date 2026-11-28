"""CPU tests of the chat evaluation (posttrain/eval). Needs torch and tiktoken, and the staged frozen copies of
jobs/aldereval2 (run its stage.sh first):

    CUDA_VISIBLE_DEVICES= python -m unittest discover -s posttrain/eval/tests -v

1. mapping: every rule of the contract's test mapping, both readings, on hand-made token sequences;
2. generator on a tiny random model of Alder's shape: cached generation equals a full forward with the same forced
   </think>, left-padded batches equal one row at a time, budgets and stop rules hold;
3. generator on a scripted model: each stop reason, the think budget, the padding ids, sampling seeds;
4. tool_steps in chat form with a scripted perfect policy: native calls are executed and judged right WITH the mapping
   and end the episode WITHOUT it; the tape's own text calls work in both; a decline maps to CANNOT.
"""
import json
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
CORE = EVAL.parents[1]
JOB = CORE / "jobs" / "aldereval2"
for p in (JOB / "rc", JOB / "trainer", JOB / "shim", EVAL, CORE / "posttrain" / "common"):
    sys.path.insert(0, str(p))
os.environ.update(NANOCHAT_DTYPE="float32", NANOCHAT_TOKENIZER="gpt2-ctl16", TIKTOKEN_CACHE_DIR=str(JOB / "tiktoken"),
                  ALDER_DEVICE="cpu")

import torch  # noqa: E402

import chat_format as C  # noqa: E402
import chatgen as G  # noqa: E402
import mapping as M  # noqa: E402

E = C.encoding().encode_ordinary


def tiny_gpt(seed=0):
    from nanochat.gpt import GPT, GPTConfig
    torch.manual_seed(seed)
    cfg = GPTConfig(sequence_len=2048, vocab_size=50304, n_layer=2, n_head=6, n_kv_head=2, n_embd=48, window_pattern="L",
                    rope_base=100000.0, norm_eps=1e-6, qk_scale=1.2, smear=False, backout=False, x0_blend=False,
                    mlp="swiglu", value_embeds="none", logit_softcap=0.0)
    m = GPT(cfg)
    m.init_weights()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.3) if p.dim() >= 2 else p.uniform_(0.8, 1.2)
    return m.eval()


class Mapping(unittest.TestCase):
    def test_native_call(self):
        g = E("Looking it up.") + [C.TOOL_CALL] + E('{"name": "find_member", "arguments": {"name": "Taxel Mo"}}') + \
            [C.END_TOOL_CALL]
        r = M.read_reply(g, "no_think")
        self.assertEqual(r["mapped"], 'Looking it up.\nCALL {"tool": "find_member", "args": {"name": "Taxel Mo"}}\n')
        self.assertEqual(r["unmapped"], 'Looking it up.{"name": "find_member", "arguments": {"name": "Taxel Mo"}}')
        self.assertEqual((r["info"]["native_calls"], r["info"]["first_call"], r["info"]["ended"]), (1, "native", "tool_call"))
        from tapes.v3.common import Reading
        self.assertEqual(len(Reading(r["mapped"]).calls), 1)
        self.assertEqual(len(Reading(r["unmapped"]).calls), 0)

    def test_tape_keys_and_bad_json(self):
        r = M.read_reply([C.TOOL_CALL] + E('{"tool": "run", "args": {"code": "print(2)"}}') + [C.END_TOOL_CALL], "no_think")
        self.assertEqual(r["mapped"], 'CALL {"tool": "run", "args": {"code": "print(2)"}}\n')
        r = M.read_reply([C.TOOL_CALL] + E('{"name": "x", "argu') + [C.IM_END], "no_think")
        self.assertEqual((r["mapped"], r["info"]["bad_native_calls"]), ('CALL {"name": "x", "argu', 1))

    def test_no_answer_and_thinking(self):
        g = E("ok so") + [C.END_THINK, C.NO_ANSWER] + E("no year is given") + [C.IM_END] + E("junk after the end")
        r = M.read_reply(g, "think")
        self.assertEqual((r["mapped"], r["unmapped"], r["thinking"]), ("CANNOT: no year is given", "no year is given", "ok so"))
        self.assertTrue(r["info"]["no_answer"] and r["info"]["think_closed"])
        from tapes.v3.common import Reading
        self.assertTrue(Reading(r["mapped"]).abstained)
        self.assertFalse(Reading(r["unmapped"]).abstained)
        r = M.read_reply(E("I think 7.") + [C.NO_ANSWER] + E("not sure"), "no_think")
        self.assertEqual(r["mapped"], "I think 7.\nCANNOT: not sure")
        self.assertTrue(r["info"]["text_before_no_answer"])

    def test_unclosed_thinking_has_no_reply(self):
        r = M.read_reply(E("Answer: 5 maybe") + [C.IM_END], "think")
        self.assertEqual((r["mapped"], r["unmapped"], r["info"]["think_closed"]), ("", "", False))

    def test_stray_tokens_removed_and_text_protocol_kept(self):
        g = E("Answer: 12") + [C.IM_START, C.ID["<|cite|>"]] + E("\nCANNOT: x")
        r = M.read_reply(g, "no_think")
        self.assertEqual(r["mapped"], "Answer: 12\nCANNOT: x")
        self.assertEqual(r["mapped"], r["unmapped"])
        self.assertEqual(r["info"]["stray"], ["<|im_start|>", "<|cite|>"])

    def test_read_text_equals_read_reply(self):
        g = [C.THINK] + E("hm") + [C.END_THINK] + E("Sure.") + [C.TOOL_CALL] + E('{"name": "a", "arguments": {}}') + \
            [C.END_TOOL_CALL]
        self.assertEqual(M.read_text(C.describe(g).replace("<BOS>", ""), None)["mapped"], M.read_reply(g, None)["mapped"])


class TinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = tiny_gpt()
        cls.gen = G.ChatGen(cls.m, "cpu")

    def reference(self, prompt, budget, reply_max):
        """Full forward without a cache, greedy, with the generator's forcing and stop rules (no stop strings)."""
        from rivals import ds0_native as D
        ids, new, think, phase = list(prompt), [], 0, "think" if budget is not None else "reply"
        reply = 0
        while True:
            D._MASK["tok_valid"] = None
            with torch.no_grad():
                x = torch.tensor([ids])
                D._MASK["key_valid"] = None
                lg = self.full(x)
            lg[C.VOCAB:] = float("-inf")
            t = int(lg.argmax())
            if phase == "think" and think >= budget:
                t = C.END_THINK
            new.append(t)
            ids.append(t)
            if phase == "think":
                if t == C.END_THINK:
                    phase = "reply"
                elif t in G.STOP_ALWAYS:
                    return new
                else:
                    think += 1
            else:
                reply += 1
                if t in G.STOP_ALWAYS or reply >= reply_max:
                    return new

    def full(self, x):
        """Logits of the last position by a plain forward (the generator's patched head returns only that one)."""
        return self.m(x)[0, -1].float()

    def test_cached_equals_full_and_batched_equals_single(self):
        g = torch.Generator().manual_seed(3)
        prompts = [[C.BOS] + torch.randint(0, 50000, (n,), generator=g).tolist() + [C.IM_START] + E("assistant\n") + [C.THINK]
                   for n in (5, 17, 9, 30)]
        specs = [(4, 6), (0, 5), (7, 3), (None, 6)]
        rows = [G.Row(p if b is not None else p[:-1] + [C.THINK_OFF], r, b, stop_strings=False) for p, (b, r) in zip(prompts, specs)]
        ref = [self.reference(r.prompt, r.think_budget, r.reply_max) for r in rows]
        single = [self.gen.run([G.Row(r.prompt, r.reply_max, r.think_budget, stop_strings=False)], 1)[0].out["ids"] for r in rows]
        self.gen.run(rows, 4)
        batched = [r.out["ids"] for r in rows]
        self.assertEqual(ref, single)
        self.assertEqual(single, batched)
        for r, (b, rm) in zip(rows, specs):
            o = r.out
            self.assertLessEqual(o["reply_tokens"], rm)
            if b is not None and o["stop"] != "end_in_thinking":
                self.assertLessEqual(o["think_tokens"], b)
                self.assertIn(C.END_THINK, o["ids"])


class Scripted:
    """A stand-in GPT: each row emits a scripted token list (a function of its prompt), then BOS for ever."""

    def __init__(self, policy, vocab=50304):
        from types import SimpleNamespace
        self.policy, self.vocab = policy, vocab
        self.config = SimpleNamespace(n_kv_head=1, n_embd=8, n_head=1, n_layer=1)
        self.cos = torch.zeros(1)
        self.transformer = SimpleNamespace(wte=lambda x: x)
        self.lm_head = lambda x: x
        self.prefills = 0

    def __call__(self, ids, kv_cache=None):
        from rivals import ds0_native as D
        B, T = ids.shape
        if T > 1 or self.scripts is None:
            tv = D._MASK["tok_valid"]
            self.scripts = [self.policy([int(t) for t, v in zip(ids[r], tv[r]) if v]) for r in range(B)]
            self.pos = [0] * B
            self.prefills += 1
        out = torch.full((B, 1, self.vocab), -1e9)
        for r in range(B):
            s, k = self.scripts[r], self.pos[r]
            out[r, 0, s[k] if k < len(s) else C.BOS] = 0.0
            out[r, 0, self.vocab - 1] = 1e9 if (k < len(s) and s[k] == -1) else out[r, 0, self.vocab - 1]
            self.pos[r] += 1
        return out

    scripts = None


def scripted_gen(policy):
    s = Scripted(policy)
    g = G.ChatGen.__new__(G.ChatGen)
    from rivals import alder_native as A
    A._patch_attention()
    g.gpt, g.device, g.torch, g.enc, g.stops = s, "cpu", torch, C.encoding(), G.stop_texts()

    import nanochat.engine as eng

    class NoCache:
        def __init__(self, *a, **k):
            pass
    eng_kv = eng.KVCache
    eng.KVCache = NoCache
    g._restore = lambda: setattr(eng, "KVCache", eng_kv)
    s.scripts = None
    return g, s


class StopRules(unittest.TestCase):
    def run1(self, script, **kw):
        g, s = scripted_gen(lambda p: script)
        try:
            kw.setdefault("reply_max", 50)
            r = G.Row([C.BOS, 1, 2], **kw)
            g.run([r], 1)
            return r.out
        finally:
            g._restore()

    def test_stops(self):
        o = self.run1(E("hi") + [C.IM_END] + E("more"))
        self.assertEqual((o["stop"], o["ids"][-1]), ("im_end", C.IM_END))
        o = self.run1(E("x") + [C.TOOL_CALL] + E("{}") + [C.END_TOOL_CALL] + E("y"), stop_at_call=True)
        self.assertEqual(o["stop"], "tool_call")
        o = self.run1(E("Answer: 3\nUser: next"))
        self.assertEqual(o["stop"], "stop_string")
        self.assertEqual(C.encoding().decode(G.history_ids(o)), "Answer: 3")
        o = self.run1(E("Answer: 3\nUser: next"), stop_strings=False)       # runs to the script's end (BOS)
        self.assertEqual(o["stop"], "endoftext")
        self.assertEqual(C.encoding().decode(G.history_ids(o)), "Answer: 3\nUser: next")
        o = self.run1(E(" a" * 80), reply_max=7)
        self.assertEqual((o["stop"], o["reply_tokens"]), ("length", 7))
        o = self.run1(E(" a") + [C.IM_START], reply_max=7)
        self.assertEqual(o["stop"], "im_start")

    def test_think_budget_and_end_in_thinking(self):
        o = self.run1(E(" t" * 20), think_budget=5, reply_max=4)
        self.assertEqual((o["think_tokens"], o["forced_close"], o["ids"][5], o["reply_tokens"]), (5, True, C.END_THINK, 4))
        o = self.run1(E(" t t") + [C.END_THINK] + E(" r") + [C.IM_END], think_budget=5)
        self.assertEqual((o["think_tokens"], o["forced_close"], o["stop"]), (2, False, "im_end"))
        o = self.run1(E(" t") + [C.IM_END], think_budget=5)
        self.assertEqual(o["stop"], "end_in_thinking")
        self.assertEqual(M.read_reply(o["ids"], "think")["mapped"], "")
        # stop-string scan must not cross </think> into the thinking block
        o = self.run1(E("step 1\n") + [C.END_THINK] + E("User: not a stop\nAnswer: 42") + [C.IM_END], think_budget=20)
        self.assertEqual(o["stop"], "im_end")
        self.assertEqual(M.read_reply(o["ids"], "think")["mapped"], "User: not a stop\nAnswer: 42")
        o = self.run1(E("notes\n---") + [C.END_THINK] + E(" ok") + [C.IM_END], think_budget=20)
        self.assertEqual(o["stop"], "im_end")
        self.assertEqual(M.read_reply(o["ids"], "think")["mapped"], " ok")
        # real stop string inside the reply still stops
        o = self.run1(E("ok") + [C.END_THINK] + E("Answer: 42\nUser: next"), think_budget=20)
        self.assertEqual(o["stop"], "stop_string")

    def test_padding_ids_are_never_chosen(self):
        o = self.run1([-1, -1] + [C.IM_END])          # the scripted model pushes id 50,303 to the top
        self.assertTrue(all(t < C.VOCAB for t in o["ids"]))

    def test_history_strip_thinking(self):
        out = {"ids": [5, 6, C.END_THINK, 7, C.END_TOOL_CALL], "stop": "tool_call"}
        self.assertEqual(G.history_ids(out), [5, 6, C.END_THINK, 7, C.END_TOOL_CALL])
        self.assertEqual(G.history_ids(out, strip_thinking=True), [C.END_THINK, 7, C.END_TOOL_CALL])


class Sampling(unittest.TestCase):
    def test_seeded_rows_are_independent_of_the_batch(self):
        m = tiny_gpt(1)
        gen = G.ChatGen(m, "cpu")
        p = [C.BOS] + E("hello there") + [C.IM_START] + E("assistant\n") + [C.THINK_OFF]
        a = G.Row(p, 6, sample=(0.8, 50, 7), stop_strings=False)
        b = G.Row(p + E(" x"), 6, sample=(0.8, 50, 9), stop_strings=False)
        gen.run([a, b], 2)
        a1 = G.Row(p, 6, sample=(0.8, 50, 7), stop_strings=False)
        gen.run([a1], 1)
        self.assertEqual(a.out["ids"], a1.out["ids"])


class ToolSteps(unittest.TestCase):
    """The chat tool loop on real tool_steps items, with a scripted perfect policy (native or text calls)."""

    @classmethod
    def setUpClass(cls):
        items = [json.loads(x) for x in open(JOB / "rc" / "items_v3.jsonl")]
        ts = [it for it in items if it["tape"] == "tool_steps"]
        cls.A = next(it for it in ts if it["kind"] == "A" and not it["meta"]["flaky"])
        cls.U = next(it for it in ts if it["kind"] == "U")
        cls.ex = json.load(open(JOB / "rc" / "examples_v3.json"))

    def policy(self, style):
        from tapes.v3 import tool_steps as T
        items = {it["messages"][0]["content"]: it for it in (self.A, self.U)}

        def pol(prompt):
            vis = C.describe(prompt)
            q = max(items, key=lambda k: vis.rfind(k))          # the question asked last is this episode's
            tail = vis[vis.rfind(q):]
            n_done = tail.count("<|tool_response|>") + tail.count("Result of the call:")
            it = items[q]
            ep = T.Episode(it)
            for c in (it["meta"]["req"] or [])[:n_done]:
                ep.calls.append({"tool": c[0], "args": c[1], "result": {}, "fault": False})
            if it["kind"] == "U" and n_done:
                ep.calls.append({"tool": "x", "args": {}, "result": {"error": "no"}, "fault": False})
            reply = T.oracle_policy(it, ep)
            think = E(" plan") + [C.END_THINK] if prompt[-1] == C.THINK else []
            if reply.startswith("CALL ") and style == "native":
                obj = json.loads(reply[5:])
                return think + [C.TOOL_CALL] + E(json.dumps({"name": obj["tool"], "arguments": obj["args"]})) + \
                    [C.END_TOOL_CALL]
            if reply.startswith("CANNOT:") and style == "native":
                return think + [C.NO_ANSWER] + E(reply[len("CANNOT: "):]) + [C.IM_END]
            return think + E(reply) + [C.IM_END]
        return pol

    def run_eps(self, style, mode="no_think"):
        import tempfile
        import run_chat_v3 as R
        from tapes.v3 import tool_steps as T
        g, s = scripted_gen(self.policy(style))
        try:
            with tempfile.TemporaryDirectory() as d:
                recs = R.run_tool_steps(g, [self.A, self.U], self.ex, 3, mode, 8, 4, os.path.join(d, "ts.json"))
        finally:
            g._restore()
        return {(r["id"], rd): T.judge_episode({"A": self.A, "U": self.U}[r["kind"]], r[rd]["episode"])
                for r in recs for rd in R.READINGS}, recs

    def test_native_calls(self):
        out, recs = self.run_eps("native")
        a, u = self.A["id"], self.U["id"]
        self.assertEqual(out[(a, "mapped")], "right")
        self.assertEqual(out[(a, "unmapped")], "wrong")
        self.assertEqual(out[(u, "mapped")], "declined")
        ra = next(r for r in recs if r["id"] == a)
        self.assertEqual(ra["mapped"]["native_results"], len(self.A["meta"]["req"]))
        self.assertEqual(len(ra["unmapped"]["episode"]["replies"]), 1)

    def test_text_calls_work_in_both_readings(self):
        out, recs = self.run_eps("text")
        a, u = self.A["id"], self.U["id"]
        self.assertEqual((out[(a, "mapped")], out[(a, "unmapped")]), ("right", "right"))
        self.assertEqual((out[(u, "mapped")], out[(u, "unmapped")]), ("declined", "declined"))
        ra = next(r for r in recs if r["id"] == a)
        self.assertEqual(ra["mapped"]["native_results"], 0)
        self.assertTrue(all(t["shared"] for t in ra["mapped"]["turns"]))

    def test_think_mode_episode(self):
        out, _ = self.run_eps("native", mode="think")
        self.assertEqual(out[(self.A["id"], "mapped")], "right")


if __name__ == "__main__":
    unittest.main()
