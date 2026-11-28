"""CPU tests of the SFT trainer on a tiny random model of Alder's exact code path (the frozen trainer's GPT, option-a
switches, gpt2-ctl16 vocabulary): render, mask, pack, schedule, control-row start, a real training run that must learn,
the loss through the training path, saves and reload, KV-cache generation, the panel gate and a stop request.

    cd reasoning-core/posttrain/sft && python -m unittest -v test_sft      (torch, tiktoken, numpy, pyarrow; ~1-2 min)

Uses the staged-from copy jobs/main-trunk/trainer and shim read-only (never edited) and jobs/main-trunk/tiktoken.
"""
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]
TRAINER, SHIM = CORE / "jobs/main-trunk/trainer", CORE / "jobs/main-trunk/shim"
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CORE / "jobs/main-trunk/tiktoken"))
os.environ.update(NANOCHAT_TOKENIZER="gpt2-ctl16", NANOCHAT_DTYPE="float32", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
for p in (str(SHIM), str(TRAINER), str(HERE.parent / "common"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.set_num_threads(2)
import chat_format as C  # noqa: E402
import data as D  # noqa: E402
import sft_train as S  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="sft-test-", dir=os.environ.get("SFT_TEST_TMP")))   # left in place (no deletes)
SEQ = 128
TOOLS = C.tools_system_text([{"name": "add", "description": "adds two numbers", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}}])


def make_rows(n, seed, prefix):
    """Small synthetic conversations of every kind the contract has: think, no-think, tool call, decline, multi-turn."""
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        a, b = rnd.randint(1, 9), rnd.randint(1, 9)
        k = i % 5
        if k == 0:
            r = dict(mode="think", tags=["math"], messages=[{"role": "user", "content": f"What is {a} plus {b}?"},
                     {"role": "assistant", "thinking": f"{a} + {b} = {a + b}.", "content": f"{a + b}"}])
        elif k == 1:
            r = dict(mode="no_think", tags=["math"], messages=[{"role": "user", "content": f"What is {a} times {b}?"},
                     {"role": "assistant", "content": f"{a * b}"}])
        elif k == 2:
            r = dict(mode="no_think", tags=["tools"], messages=[{"role": "system", "content": TOOLS},
                     {"role": "user", "content": f"Add {a} and {b} with the tool."},
                     {"role": "assistant", "content": "", "tool_calls": [{"name": "add", "arguments": {"a": a, "b": b}}]},
                     {"role": "tool", "content": str(a + b)}, {"role": "assistant", "content": f"It is {a + b}."}])
        elif k == 3:
            r = dict(mode="think", tags=["decline"], messages=[{"role": "user", "content": "What is my age?"},
                     {"role": "assistant", "thinking": "Not given.", "content": "Your age is not given.", "no_answer": True}])
        else:
            r = dict(mode="no_think", tags=["multi_turn", "chat"], messages=[{"role": "user", "content": f"I like {a}."},
                     {"role": "assistant", "content": "Noted."}, {"role": "user", "content": "What do I like?"},
                     {"role": "assistant", "content": f"You like {a}."}])
        r.update(id=f"{prefix}{i}", source="test", license="MIT", generator="ours")
        rows.append(r)
    return rows


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def tiny_base(d, step=12100, seed=0):
    """A 2-layer model with option-a's switches and the real vocabulary, saved like the base (fp32, gen folder)."""
    from dataclasses import asdict
    from nanochat.gpt import GPT, GPTConfig
    torch.manual_seed(seed)
    cfg = GPTConfig(sequence_len=2048, vocab_size=50273, n_layer=2, n_head=6, n_kv_head=2, n_embd=48, window_pattern="L",
                    rope_base=100000.0, norm_eps=1e-6, qk_scale=1.2, smear=False, backout=False, x0_blend=False, mlp="swiglu",
                    value_embeds="none", logit_softcap=0.0)
    m = GPT(cfg)
    m.init_weights()
    with torch.no_grad():
        m.lm_head.weight.normal_(0, 0.02)
        for b in m.transformer.h:
            b.attn.c_proj.weight.normal_(0, 0.02)
            b.mlp.c_proj.weight.normal_(0, 0.02)
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.float() for k, v in m.state_dict().items()}, d / f"model_{step:06d}.pt")
    (d / f"meta_{step:06d}.json").write_text(json.dumps(dict(step=step, model_config=asdict(cfg), norm_eps_in_force=1e-6,
                                                             user_config={"x": 1}, loop_state={}, val_bpb=1.0)))
    return d


def panel_dir(d):
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for name, texts in (("web_dclm", ["The cat sat on the mat. " * 5, "A short note about rivers."]),
                        ("code_stackv2_edu", ["def f(x):\n    return x + 1\n", "for i in range(3):\n    print(i)\n"])):
        pq.write_table(pa.table({"text": texts}), d / f"{name}.parquet")
    return d


def config(out, base, train, val, **kw):
    cfg = dict(out=str(out), base_dir=str(base), base_step=12100, train_files=[str(p) for p in train],
               val_files=[str(p) for p in val], seq=SEQ, device_batch=4, batch_tokens=8 * SEQ, peak=40.0,
               device="cpu", compile=False, evals=2, val_rows=8, milestones=[0.5], samples=str(HERE / "samples.json"),
               sample_limit=2, max_new=12, max_new_final_think=16, seed=3, warmup_min=2)
    cfg.update(kw)
    p = Path(out).with_suffix(".config.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg))
    return p


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = write_jsonl(TMP / "train.jsonl", make_rows(300, 1, "t"))
        cls.r = D.render_files([cls.train], SEQ)

    def test_render_matches_chat_format(self):
        rows = make_rows(300, 1, "t")
        self.assertEqual(len(self.r.lengths), 300)
        off = 0
        for row, n in zip(rows, self.r.lengths):
            ids, mask = C.render_row(row)
            self.assertEqual(self.r.ids[off:off + n].tolist(), ids)
            self.assertEqual(self.r.mask[off:off + n].tolist(), mask)
            off += n

    def test_pack_keeps_every_trained_token_once(self):
        p = D.pack(self.r, SEQ, seed=5)
        starts = np.r_[0, np.cumsum(self.r.lengths)[:-1]]
        want = sorted(int(self.r.ids[s + j]) for i, s in enumerate(starts) for j in range(1, self.r.lengths[i])
                      if self.r.mask[s + j])
        got = sorted(int(v) for v in p.y[p.y >= 0])
        self.assertEqual(got, want)
        self.assertEqual(int((p.y >= 0).sum()), int(self.r.mask.sum()))      # BOS is never trained, so nothing is lost
        self.assertGreater(p.fill, 0.8)
        # each conversation lies whole inside one row, starting with its BOS
        for k in range(len(p.x)):
            row = p.x[k]
            convs = sorted(set(p.conv[k][p.conv[k] >= 0].tolist()))
            for c in convs:
                s, n = starts[c], self.r.lengths[c]
                seq = self.r.ids[s:s + n].tolist()
                pos = [i for i in range(len(row) - n + 1) if row[i:i + n].tolist() == seq[:min(n, len(row) - i)]]
                self.assertTrue(pos, f"conversation {c} not whole in row {k}")

    def test_targets_are_next_tokens_under_the_mask(self):
        p = D.pack(self.r, SEQ, seed=5)
        trained = p.y >= 0
        nxt = np.concatenate([p.x[:, 1:], np.full((len(p.x), 1), -2)], axis=1)
        inner = trained[:, :-1]
        self.assertTrue(np.all(p.y[:, :-1][inner] == nxt[:, :-1][inner]))
        self.assertFalse(np.any(p.y == C.BOS))                               # a BOS is never a target

    def test_deterministic(self):
        a, b = D.pack(self.r, SEQ, seed=5), D.pack(self.r, SEQ, seed=5)
        self.assertTrue(np.array_equal(a.x, b.x) and np.array_equal(a.y, b.y))
        c = D.pack(self.r, SEQ, seed=6)
        self.assertFalse(np.array_equal(a.x, c.x))
        two = D.pack(self.r, SEQ, seed=5, epochs=2)
        self.assertEqual(int((two.y >= 0).sum()), 2 * int((a.y >= 0).sum()))

    def test_too_long_and_bad_rows_are_dropped_and_counted(self):
        rows = make_rows(10, 2, "x") + [dict(id="long", mode="no_think", messages=[{"role": "user", "content": "w " * 400},
                                                                                     {"role": "assistant", "content": "ok"}]),
                                        dict(id="bad", mode="think", messages=[{"role": "user", "content": "q"},
                                                                               {"role": "assistant", "content": "no thinking"}])]
        r = D.render_files([write_jsonl(TMP / "bad.jsonl", rows)], SEQ)
        self.assertEqual(len(r.lengths), 10)
        self.assertEqual(sum(r.dropped.values()), 2)
        self.assertEqual(r.dropped.get("longer than"), 1)

    def test_zstd_files(self):
        import shutil as sh
        exe = sh.which("zstd")
        if not exe:
            self.skipTest("no zstd binary on this machine")
        z = TMP / "train.jsonl.zst"
        subprocess.run([exe, "-q", "-f", str(self.train), "-o", str(z)], check=True)
        os.environ["SFT_ZSTD"] = exe
        r = D.render_files([z], SEQ, workers=2)
        self.assertTrue(np.array_equal(r.ids, self.r.ids))

    def test_line_separators_inside_strings(self):
        """json.dumps(ensure_ascii=False) writes U+2028, U+2029 and U+0085 raw; they must not split a row (review)."""
        rows = make_rows(3, 4, "ls")
        rows[0]["messages"][0]["content"] += " a\u2028b\u2029c\x85d"
        path = TMP / "ls.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        self.assertIn("\u2028", path.read_text(encoding="utf-8"))
        got = list(D.iter_rows(path))
        self.assertEqual(len(got), 3)
        self.assertEqual(got[0]["messages"][0]["content"], rows[0]["messages"][0]["content"])
        self.assertEqual(len(D.render_files([path], SEQ).lengths), 3)

    def test_think_policy(self):
        u = lambda t: {"role": "user", "content": t}                              # noqa: E731
        a = lambda t, th: {"role": "assistant", "content": t, "thinking": th}     # noqa: E731
        none = dict(id="n", mode="think", messages=[u("q1"), a("r1", ""), u("q2"), a("r2", " ")])
        mixed = dict(id="m", mode="think", messages=[u("q1"), a("r1", ""), u("q2"), a("r2", "real thought")])
        full = dict(id="f", mode="think", messages=[u("q1"), a("r1", "t1")])
        r, untrained, conv = D.think_policy(none)
        self.assertEqual((r["mode"], untrained, conv), ("no_think", (), True))
        self.assertTrue(all("thinking" not in m for m in r["messages"]))
        self.assertEqual(none["mode"], "think")                                  # the input row is left as it was
        plain = dict(id="n2", mode="no_think", messages=[u("q1"), {"role": "assistant", "content": "r1"}, u("q2"),
                                                          {"role": "assistant", "content": "r2"}])
        self.assertEqual(C.render_row(r), C.render_row(plain))
        r, untrained, conv = D.think_policy(mixed)
        self.assertEqual((r["mode"], untrained, conv), ("think", (0,), False))
        ids, mask = C.render_row(r)
        m2 = D.untrain_turns(mask, untrained, 2)
        first = mask.index(1)
        end = first
        while mask[end]:
            end += 1
        self.assertEqual(ids[first], C.THINK)                                    # block 1 starts with its mode token
        self.assertEqual(ids[end - 1], C.IM_END)                                 # and ends with its <|im_end|>
        self.assertEqual(sum(m2[first:end]), 0)
        self.assertEqual(m2[:first] + m2[end:], mask[:first] + mask[end:])       # block 2 trained exactly as before
        self.assertEqual(D.think_policy(full), (full, (), False))
        self.assertEqual(D.think_policy(dict(full, mode="no_think")), (dict(full, mode="no_think"), (), False))
        with self.assertRaises(C.FormatError):
            D.untrain_turns([0, 1, 1, 0, 1], (0,), 3)
        rd = D.render_files([write_jsonl(TMP / "policy.jsonl", [none, mixed, full])], SEQ)
        self.assertEqual(rd.policy, {"think rows without thinking trained as no_think": 1,
                                     "think rows with some empty thinking": 1, "empty-thinking turns left untrained": 1})
        self.assertEqual([m[1] for m in rd.meta], ["no_think", "think", "think"])
        self.assertEqual(D.stats(rd)["think_policy"], rd.policy)
        self.assertEqual(rd.dropped, {})

    def test_manifest_split_names(self):
        m = {"files": [{"name": n, "bytes": 1, "sha256": "d" * 64} for n in
                       ("sft/retrieval-000.jsonl", "sft/eval_style-000.jsonl", "sft/val-000.jsonl", "valid_1.jsonl.zst",
                        "sft/interval-3.jsonl")]}
        self.assertEqual([s for *_, s in D.manifest_files(m)], ["train", "train", "val", "val", "train"])

    def test_manifest(self):
        m = {"files": [{"name": "sft/train-000.jsonl.zst", "bytes": 10, "sha256": "a" * 64, "rows": 5},
                       {"name": "sft/val-000.jsonl.zst", "bytes": 10, "sha256": "b" * 64, "rows": 1},
                       {"name": "LICENSES.md", "bytes": 3, "sha256": "c" * 64}]}
        self.assertEqual([s for *_, s in D.manifest_files(m)], ["train", "val"])
        m2 = {"files": {"a.jsonl.zst": {"bytes": 1, "sha256": "d" * 64, "split": "validation"},
                        "b.jsonl.zst": {"bytes": 1, "sha256": "e" * 64, "split": "train"}}}
        self.assertEqual(sorted(s for *_, s in D.manifest_files(m2)), ["train", "val"])
        with self.assertRaises(ValueError):
            D.manifest_files({"files": [{"name": "a.jsonl", "bytes": 1, "sha256": "f" * 64}]})


class Schedule(unittest.TestCase):
    def test_plan_and_rates(self):
        cfg = dict(S.DEFAULTS)
        P = S.plan(cfg, 256 * 400 + 7)
        self.assertEqual((P["updates"], P["accum"], P["rows_per_update"]), (400, 32, 256))
        self.assertEqual((P["warmup"], P["warmdown"]), (20, 200))
        self.assertEqual(P["evals"][-1], 400)
        self.assertEqual(P["milestones"], [200])
        lr = [S.lr_multiplier(i, 400, 20, 200) for i in range(400)]
        self.assertAlmostEqual(lr[0], 1 / 20)
        self.assertEqual(lr[19], 1.0)
        self.assertEqual(lr[200], 1.0)
        self.assertAlmostEqual(lr[201], 199 / 200)
        self.assertAlmostEqual(lr[399], 1 / 200)
        self.assertTrue(all(a >= b for a, b in zip(lr[19:], lr[20:])))
        r = S.rates(0.3, 524288)
        self.assertAlmostEqual(r["matrix_lr"], 0.006)
        self.assertAlmostEqual(r["embedding_lr"], 0.09)
        r2 = S.rates(1.0, 2097152)                 # the base run's own batch: its production rates
        self.assertAlmostEqual(r2["matrix_lr"], 0.04)
        self.assertAlmostEqual(r2["embedding_lr"] * (2304 / 768) ** -0.5, 0.34641, places=5)
        self.assertEqual(S.momentum(0, 20, 0.85, 0.95), 0.85)
        self.assertEqual(S.momentum(25, 20, 0.85, 0.95), 0.95)
        with self.assertRaises(ValueError):
            S.plan(cfg, 100)
        pf = S.plan(dict(cfg, steps=2, evals=1), 600)
        self.assertEqual((pf["updates"], pf["evals"]), (2, [2]))

    def test_replan(self):
        cfg = dict(S.DEFAULTS)
        P = S.plan(cfg, 256 * 400)
        Q = S.replan(P, 20, 300, cfg)
        self.assertEqual((Q["updates"], Q["warmup"], Q["warmdown"], Q["replanned_from"]), (300, 20, 150, 400))
        self.assertEqual(Q["milestones"], [150])
        self.assertEqual(Q["evals"][-1], 300)
        self.assertTrue(all(e > 20 for e in Q["evals"]))
        lr = [S.lr_multiplier(i, 300, 20, 150) for i in range(300)]
        self.assertEqual(lr[19:151], [1.0] * 132)                    # still flat where the old plan was flat
        self.assertAlmostEqual(lr[-1], 1 / 150)
        R = S.replan(P, 20, 25, cfg)                                  # very short: decay starts at once
        self.assertEqual((R["updates"], R["warmdown"]), (25, 5))

    def test_step0_slow_eval_does_not_create_phantom_reserve(self):
        # Exact sft1-a1 scenario (27 Nov 2026): step 0 took 980.5s (uncompiled, all truncated) while post-warmup eval
        # took 44s. At step 14 of 274 with 8,730s remaining and 15.15s/step, reserve must NOT be ~7,260s!
        cfg = dict(S.DEFAULTS, evals=5, milestones=[0.5], panel_dir="/p", panel_end=True, save_final=True)
        P = S.plan(cfg, 256 * 274)
        res_step0 = {
            "panel": {"start": {"seconds": 126.0}},
            "evals": [{"step": 0, "seconds": 985.0, "samples_seconds": 980.5, "samples_tokens": 5632}],
        }
        r0 = S.estimate_reserve(res_step0, P, 14, cfg, n_long=6, long_new=1536, max_new=512)
        self.assertLess(r0, 1400.0)
        fit0 = int((8730.0 - r0) // 15.15)
        self.assertGreater(14 + fit0, 274)
        # Once a real post-warmup eval is recorded, estimate_reserve uses its exact measured speed.
        res_post = {
            "panel": {"start": {"seconds": 126.0}},
            "evals": [
                res_step0["evals"][0],
                {"step": 55, "seconds": 44.3, "samples_seconds": 40.0, "samples_tokens": 2000},
            ],
        }
        r1 = S.estimate_reserve(res_post, P, 55, cfg, n_long=6, long_new=1536, max_new=512)
        self.assertLess(r1, 1000.0)


class SampleChecks(unittest.TestCase):
    def check(self, gen, force, expect=None):
        p = dict(id="x", force=force, expect=expect or {})
        return S.check_sample(p, C.parse_reply(gen, forced=force))

    def test_format(self):
        o = C.ENC.encode_ordinary
        self.assertFalse(self.check(o("let me think") + [C.IM_END], "think")["format_ok"])       # never closed (audit)
        self.assertFalse(self.check(o("hmm") + [C.END_THINK, C.IM_END], "think")["format_ok"])   # closed, no answer
        self.assertTrue(self.check(o("hmm") + [C.END_THINK] + o("42") + [C.IM_END], "think")["format_ok"])
        self.assertFalse(self.check([C.IM_END], "no_think")["format_ok"])                       # empty reply
        self.assertFalse(self.check(o("4") + [C.IM_START] + o("2") + [C.IM_END], "no_think")["format_ok"])
        self.assertFalse(self.check(o("42"), "no_think")["format_ok"])                           # cut by length
        bad = [C.TOOL_CALL] + o('{"name": "f", "arguments": {') + [C.END_TOOL_CALL, C.IM_END]
        self.assertFalse(self.check(bad, "no_think")["format_ok"])
        good = [C.TOOL_CALL] + o('{"name": "f", "arguments": {}}') + [C.END_TOOL_CALL, C.IM_END]
        r = self.check(good, "no_think", {"tool": "f"})
        self.assertTrue(r["format_ok"] and r["content"]["tool"])
        self.assertTrue(self.check([C.NO_ANSWER] + o(" not given") + [C.IM_END], "no_think", {"no_answer": True})["format_ok"])
        self.assertFalse(self.check([C.NO_ANSWER, C.IM_END], "no_think")["format_ok"])          # a decline needs a reason
        free = S.check_sample(dict(id="x", force=None, expect={}), C.parse_reply(o("hi") + [C.IM_END]))
        self.assertFalse(free["format_ok"])                                                     # no mode token
        r = self.check(o("Sure.") + [C.IM_END], "no_think", {"no_tool": True})
        self.assertTrue(r["content"]["no_tool"])
        self.assertFalse(self.check([C.END_THINK] + o("42") + [C.IM_END], "think")["content"]["thought"])  # recorded only
        self.assertTrue(self.check(o("6 x 7") + [C.END_THINK] + o("42") + [C.IM_END], "think")["content"]["thought"])
        self.assertNotIn("thought", self.check(o("42") + [C.IM_END], "no_think")["content"])


class Run(unittest.TestCase):
    """One real training run (shared by the tests below), plus the gate and stop runs."""

    @classmethod
    def setUpClass(cls):
        cls.base = tiny_base(TMP / "ckpt/gen_012100_test")
        cls.train = write_jsonl(TMP / "run-train.jsonl", make_rows(1000, 7, "t"))
        cls.val = write_jsonl(TMP / "run-val.jsonl", make_rows(40, 8, "v"))
        cls.panel = panel_dir(TMP / "panel")
        cls.out = TMP / "run"
        cfg = config(cls.out, cls.base, [cls.train], [cls.val], panel_dir=str(cls.panel), max_steps=40, evals=4,
                     milestones=[0.5])
        t0 = time.time()
        S.main(["--config", str(cfg)])
        cls.seconds = time.time() - t0
        cls.result = json.loads((cls.out / "result.json").read_text())
        cls.losses = [json.loads(x) for x in (cls.out / "loss.jsonl").read_text().splitlines()]

    def test_complete_and_learned(self):
        r = self.result
        self.assertEqual(r["status"], "COMPLETE", r.get("why"))
        self.assertEqual(len(self.losses), 40)
        first, last = np.mean([x["loss"] for x in self.losses[:4]]), np.mean([x["loss"] for x in self.losses[-4:]])
        self.assertLess(last, 0.5 * first, f"train loss {first:.3f} -> {last:.3f}")
        v0, v1 = r["evals"][0]["val"]["loss"], r["evals"][-1]["val"]["loss"]
        self.assertLess(v1, 0.5 * v0, f"val loss {v0:.3f} -> {v1:.3f}")
        self.assertEqual([e["step"] for e in r["evals"]], [0, 10, 20, 30, 40])
        self.assertTrue(all(math.isfinite(x["loss"]) for x in self.losses))
        self.assertEqual(set(r["evals"][-1]["val"]["by"]) >= {"mode:think", "mode:no_think", "tag:math", "tag:tools"}, True)
        print(f"\n  tiny run: {self.seconds:.0f} s, train {first:.3f} -> {last:.3f}, val {v0:.3f} -> {v1:.3f}")

    def test_val_loss_split(self):
        for e in self.result["evals"]:
            v = e["val"]
            self.assertEqual(v["tokens"], v["tokens_text"] + v["tokens_control"])
            self.assertGreater(v["tokens_control"], 0)
            self.assertAlmostEqual(v["loss"] * v["tokens"], v["loss_text"] * v["tokens_text"] + v["loss_control"] *
                                   v["tokens_control"], delta=1e-6 * v["tokens"])
        v0 = self.result["evals"][0]["val"]
        self.assertGreater(v0["loss_control"], math.log(C.BOS) - 1)   # control targets start near ln 50,256 or above

    def test_final_evaluation_budget(self):
        last = json.loads((self.out / "samples/step_000040.json").read_text())
        self.assertEqual([(x["id"], x["max_new"]) for x in last], [("math_think", 16), ("math_nothink", 12)])
        first = json.loads((self.out / "samples/step_000000.json").read_text())
        self.assertEqual([x["max_new"] for x in first], [12, 12])
        ev = self.result["evals"][-1]
        self.assertEqual(ev["samples_truncated"], sum(x["truncated"] for x in last))
        self.assertEqual(ev["samples_tokens"], sum(x["n_new"] for x in last))

    def test_schedule_applied(self):
        P = self.result["data"]["plan"]
        for x in self.losses:
            self.assertAlmostEqual(x["lrm"], S.lr_multiplier(x["step"] - 1, 40, P["warmup"], P["warmdown"]))

    def test_first_loss_is_the_masked_mean(self):
        """The first update's logged loss = mean cross-entropy over exactly the trained targets of its rows, computed
        here independently from the saved base after the same control-row start."""
        cfg = json.loads(self.out.with_suffix(".config.json").read_text())
        cfg = dict(S.DEFAULTS, **cfg)
        tr = D.render_files(cfg["train_files"], SEQ)
        p = D.pack(tr, SEQ, cfg["seed"], 1, with_conv=False)
        P = S.plan(cfg, len(p.x))
        m, _ = S.load_base(self.base, 12100, torch.device("cpu"))
        S.init_control_rows(m, "gauss_mean", cfg["seed"])
        x = torch.from_numpy(p.x[:P["rows_per_update"]]).long()
        y = torch.from_numpy(p.y[:P["rows_per_update"]]).long()
        with torch.no_grad():
            logits = m(x)
            ce = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1), ignore_index=-1)
        self.assertAlmostEqual(self.losses[0]["loss"], float(ce), places=4)
        self.assertEqual(self.losses[0]["trained_tokens"], int((y >= 0).sum()))

    def test_control_rows(self):
        b, a = self.result["token_rows_before"], self.result["token_rows_after"]
        self.assertEqual(len(b["input"]["control"]), 16)
        self.assertEqual([c["token"] for c in b["input"]["control"]], C.CONTROL_TOKENS)
        m, _ = S.load_base(self.base, 12100, torch.device("cpu"))
        S.init_control_rows(m, "gauss_mean", 3)
        h = m.lm_head.weight
        self.assertTrue(torch.allclose(h[C.FIRST_CONTROL:C.VOCAB], h[:C.BOS].mean(0).expand(16, -1)))
        w = m.transformer.wte.weight[C.FIRST_CONTROL:C.VOCAB]
        self.assertGreater(float(torch.cdist(w, w).fill_diagonal_(1e9).min()), 0.1)       # 16 distinct inputs
        # untouched: ordinary rows and padding rows
        m0, _ = S.load_base(self.base, 12100, torch.device("cpu"))
        self.assertTrue(torch.equal(m.lm_head.weight[:C.FIRST_CONTROL], m0.lm_head.weight[:C.FIRST_CONTROL]))
        self.assertTrue(torch.equal(m.transformer.wte.weight[C.VOCAB:], m0.transformer.wte.weight[C.VOCAB:]))
        self.assertGreater(a["after_chat_prompt"]["control"][1]["logp"], -math.log(C.VOCAB) - 6)

    def test_saves_reload(self):
        saves = self.result["saves"]
        self.assertEqual([(s["step"], s["kind"]) for s in saves], [(20, "milestone"), (40, "final")])
        for s in saves:
            d = Path(s["dir"])
            rec = json.loads((d / "saved.json").read_text())
            for name, (size, sha) in rec["files"].items():
                self.assertEqual((d / name).stat().st_size, size)
                self.assertEqual(hashlib.sha256((d / name).read_bytes()).hexdigest(), sha)
            meta = json.loads((d / f"meta_{s['step']:06d}.json").read_text())
            self.assertEqual(meta["step"], s["step"])
            self.assertNotIn("loop_state", meta)
            self.assertEqual(meta["sft"]["kind"], s["kind"])
        # the final save reloads through the trainer's own loader and gives the final samples again
        d = Path(saves[-1]["dir"])
        m, _ = S.load_base(d, 40, torch.device("cpu"))
        from nanochat.checkpoint_manager import build_model
        b, _, _ = build_model(str(d), 40, torch.device("cpu"), "eval")
        xx = torch.arange(64).view(2, 32) * 771 % 50273
        with torch.no_grad():
            self.assertTrue(torch.equal(m(xx), b(xx)))
        spec = json.loads((HERE / "samples.json").read_text())
        spec["limit"] = 2
        again, _ = S.samples(m, spec, 12, 16)                     # the final evaluation's budgets
        logged = json.loads((self.out / "samples/step_000040.json").read_text())
        self.assertEqual([x["text"] for x in again], [x["text"] for x in logged])

    def test_trained_prompt_is_answered_in_format(self):
        d = Path(self.result["saves"][-1]["dir"])
        m, _ = S.load_base(d, 40, torch.device("cpu"))
        p = C.build_prompt([{"role": "user", "content": "What is 3 times 4?"}], force="no_think")
        r = C.parse_reply(S.generate(m, p, 10), forced="no_think")
        self.assertEqual(r["ended"], "im_end", r)
        self.assertEqual(r["unexpected"], [])

    def test_kv_cache_generation_equals_full_forward(self):
        m, _ = S.load_base(self.base, 12100, torch.device("cpu"))
        p = C.build_prompt([{"role": "user", "content": "Hello there"}], force="think")
        got = S.generate(m, p, 15, stop=())
        ids = list(p)
        with torch.no_grad():
            for _ in range(15):
                ids.append(int(m(torch.tensor([ids]))[0, -1].argmax()))
        self.assertEqual(got, ids[len(p):])

    def test_leak_check(self):
        lk = self.result["evals"][-1]["leak"]
        self.assertGreater(lk["pairs"], 10)
        self.assertAlmostEqual(lk["loss_after"] - lk["loss_alone"], lk["delta_loss"], places=6)
        self.assertTrue(math.isfinite(lk["delta_loss"]))          # (tool pairs do not fit 128-token test rows)
        # both halves score exactly b's trained targets: alone = the masked cross-entropy of b on its own; after =
        # the same targets inside the concatenation a + b
        m, _ = S.load_base(self.base, 12100, torch.device("cpu"))
        va = D.render_files([self.val], SEQ)
        st = np.r_[0, np.cumsum(va.lengths)]
        a_ids, b_ids = va.ids[st[1]:st[2]].astype("int64"), va.ids[st[0]:st[1]].astype("int64")
        b_msk = va.mask[st[0]:st[1]]

        def masked_ce(ids, msk):
            ids, msk = torch.tensor(ids), torch.tensor(msk.astype("int64"))
            y = torch.where(msk[1:] == 1, ids[1:], torch.tensor(-1))
            with torch.no_grad():
                ce = torch.nn.functional.cross_entropy(m(ids[:-1][None])[0].float(), y, ignore_index=-1, reduction="none")
            return ce[y >= 0]
        la, _ = S.pair_scores(m, None, b_ids, b_msk)
        self.assertTrue(torch.allclose(la, masked_ce(b_ids, b_msk), atol=1e-5))
        lb, _ = S.pair_scores(m, a_ids, b_ids, b_msk)
        both = masked_ce(np.concatenate([a_ids, b_ids]), np.concatenate([np.zeros(len(a_ids), np.uint8), b_msk]))
        self.assertTrue(torch.allclose(lb, both, atol=1e-5))
        self.assertEqual(len(la), int(b_msk.sum()))
        self.assertEqual(S.leak_check(m, va, 3, SEQ)["pairs"], 3)
        wide = S.leak_check(m, va, 8, 512)                          # room for a tool conversation in front
        self.assertEqual((wide["pairs"], wide["tool_pairs"]), (8, 8))
        self.assertLessEqual(wide["tool_leaks"], wide["tool_argmax_after"])

    def test_prefix_sample(self):
        s = json.loads((self.out / "samples/step_000040.json").read_text())
        self.assertEqual(len(s), 2)           # sample_limit 2 in this run; the prefix prompt is checked below
        spec = json.loads((HERE / "samples.json").read_text())
        p = next(x for x in spec["prompts"] if x.get("prefix_row"))
        m, _ = S.load_base(Path(self.result["saves"][-1]["dir"]), 40, torch.device("cpu"))
        out, _ = S.samples(m, {"prompts": [p]}, 8)
        self.assertEqual(out[0]["id"], "after_tool_conversation")
        self.assertIn("no_tool", out[0]["content"])

    def test_panel_recorded(self):
        pn = self.result["panel"]
        self.assertEqual(sorted(pn), ["end", "start", "step_20"])
        self.assertTrue(all(math.isfinite(v["mean_bpb"]) for v in pn.values()))


class GateAndStop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = tiny_base(TMP / "ckpt2/gen_012100_test", seed=1)
        cls.train = write_jsonl(TMP / "gs-train.jsonl", make_rows(300, 9, "t"))
        cls.val = write_jsonl(TMP / "gs-val.jsonl", make_rows(20, 10, "v"))
        cls.panel = panel_dir(TMP / "panel2")

    def test_gate_miss_is_invalid_and_trains_nothing(self):
        out = TMP / "gate"
        cfg = config(out, self.base, [self.train], [self.val], panel_dir=str(self.panel),
                     gate={"mean": 0.5, "tol": 0.001}, max_steps=5)
        S.main(["--config", str(cfg)])
        r = json.loads((out / "result.json").read_text())
        self.assertEqual(r["status"], "INVALID")
        self.assertFalse((out / "loss.jsonl").read_text().strip())
        self.assertEqual(r["saves"], [])

    def test_gate_pass_uses_the_measured_numbers(self):
        out = TMP / "gate-ok"
        first = config(out, self.base, [self.train], [self.val], panel_dir=str(self.panel), max_steps=1, evals=1,
                       milestones=[], sample_limit=1, panel_end=False, save_final=False)
        S.main(["--config", str(first)])
        rec = json.loads((out / "result.json").read_text())["panel"]["start"]
        out2 = TMP / "gate-ok2"
        cfg = config(out2, self.base, [self.train], [self.val], panel_dir=str(self.panel), max_steps=1, evals=1,
                     milestones=[], sample_limit=1, panel_end=False, save_final=False,
                     gate={"mean": rec["mean_bpb"], "prose": rec["groups"]["prose"], "code": rec["groups"]["code"], "tol": 0.001})
        S.main(["--config", str(cfg)])
        r = json.loads((out2 / "result.json").read_text())
        self.assertEqual(r["status"], "COMPLETE")
        self.assertTrue(all(x["ok"] for x in r["gate_rows"]))

    def test_deadline_replans_after_warmup(self):
        out = TMP / "deadline"
        cfg = config(out, self.base, [self.train], [self.val], max_steps=20, evals=2, milestones=[0.5], sample_limit=1,
                     deadline=time.time() - 1)
        S.main(["--config", str(cfg)])
        r = json.loads((out / "result.json").read_text())
        self.assertEqual(r["status"], "COMPLETE")
        self.assertEqual(r["updates_done"], 6)
        self.assertGreater(r["data"]["plan"]["replanned_from"], 6)
        ev = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
        self.assertIn("replan", [e["kind"] for e in ev])
        self.assertEqual([x["step"] for x in r["saves"]], [6])

    def test_stop_request_saves_and_stops(self):
        out = TMP / "stop"
        cfg = config(out, self.base, [self.train], [self.val], max_steps=30, evals=1, milestones=[], sample_limit=1)
        stop = out / "STOP"

        def watcher():
            while True:
                lp = out / "loss.jsonl"
                if lp.exists() and len(lp.read_text().splitlines()) >= 3:
                    stop.write_text("stop\n")
                    return
                time.sleep(0.05)
        threading.Thread(target=watcher, daemon=True).start()
        S.main(["--config", str(cfg)])
        r = json.loads((out / "result.json").read_text())
        self.assertEqual(r["status"], "STOPPED")
        self.assertEqual(len(r["saves"]), 1)
        s = r["saves"][0]
        self.assertEqual(s["kind"], "stop")
        self.assertTrue((Path(s["dir"]) / "saved.json").exists())
        self.assertLess(s["step"], 30)
        self.assertGreaterEqual(s["step"], 3)


if __name__ == "__main__":
    unittest.main()
