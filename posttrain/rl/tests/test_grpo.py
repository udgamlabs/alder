"""The RL loop on a tiny random model of Alder's code path (CPU, fp32): sampling, rewards, advantages, the clipped
update, KL, saves, reload, guards. Seconds to a minute.

    python -m unittest test_grpo -v            (from posttrain/rl/tests)
"""
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from helpers import cf, save_tiny, tiny_model
from rl import grpo as G
from rl import sampler as S


def items(n=12):
    out = []
    for i in range(n):
        fam = ["gsm8k", "tool_none", "calc"][i % 3]
        gold = {"type": "decline"} if fam == "tool_none" else {"type": "number", "value": str(i + 2)}
        out.append({"id": f"t{i}", "family": fam, "mode": "no_think" if fam == "tool_none" else "think",
                    "messages": [{"role": "user", "content": f"What is {i} + 2? Item {i}."}], "gold": gold,
                    **({"tool_names": ["book_table"]} if fam == "tool_none" else {})})
    return out


def small_cfg(**kw):
    base = dict(steps=4, prompts_per_step=4, samples_per_prompt=4, max_prompt=128, max_new_think=24, max_new_no_think=16,
                eval_max_new_think=8, eval_max_new_no_think=8, sample_rows=8, micro_tokens=200, eval_every=2,
                save_every=2, warmup_steps=1, lr=1e-3, kl_coef=0.01, guard_after=999,
                family_weights={"gsm8k": 1, "tool_none": 1, "calc": 1})
    base.update(kw)
    return G.RLConfig(**base)


class Pieces(unittest.TestCase):
    def test_advantages_and_informative_groups(self):
        recs = [{"reward": r} for r in (1, 0, 0, 1, -1, -1, -1, -1)]
        adv, keep = G.advantages(recs, 4)
        self.assertEqual(adv[:4], [0.5, -0.5, -0.5, 0.5])
        self.assertEqual(adv[4:], [0.0] * 4)
        self.assertEqual(keep, [True] * 4 + [False] * 4)

    def test_pack_covers_every_row_once_within_budget(self):
        rows = [{"ids": [0] * n, "n_prompt": 1, "blp": []} for n in (5, 50, 7, 300, 20, 20, 3)]
        mbs = G.pack(rows, 100)
        flat = sorted(i for m in mbs for i in m)
        self.assertEqual(flat, list(range(len(rows))))
        for m in mbs:
            if len(m) > 1:
                self.assertLessEqual(len(m) * max(len(rows[i]["ids"]) for i in m), 100)

    def test_targets_cover_only_the_answer(self):
        rows = [{"ids": [1, 2, 3, 4, 5], "n_prompt": 3, "blp": []}, {"ids": [1, 2, 9], "n_prompt": 2, "blp": []}]
        inp, tgt = G.batch_tensors(rows, [0, 1], "cpu")
        self.assertEqual(inp.tolist(), [[1, 2, 3, 4], [1, 2, cf.BOS, cf.BOS]])
        self.assertEqual(tgt.tolist(), [[-1, -1, 4, 5], [-1, 9, -1, -1]])

    def test_frozen_parameters_match_the_trainers_setup_optimizer(self):
        for kw in ({}, {"smear": True, "backout": True, "x0_blend": True}):
            a, b = tiny_model(0, **kw), tiny_model(0, **kw)
            b.setup_optimizer()
            G.trainable(a)
            self.assertEqual({n for n, p in a.named_parameters() if not p.requires_grad},
                             {n for n, p in b.named_parameters() if not p.requires_grad}, kw)

    def test_loss_sign_and_clipping(self):
        cfg = small_cfg()
        lp = torch.tensor([[-1.0, -2.0]], requires_grad=True)
        old = torch.tensor([[-1.0, -2.0]])
        mask = torch.ones(1, 2)
        loss, st = G.policy_loss(lp, old, None, torch.tensor([1.0]), mask, cfg, 2.0)
        loss.backward()
        self.assertTrue((lp.grad < 0).all())         # positive advantage: the loss falls as log-probs rise
        self.assertEqual(float(st["clipped"]), 0.0)
        lp2 = torch.tensor([[0.0, -2.0]], requires_grad=True)   # ratio e on the first token: above 1 + 0.28
        loss, st = G.policy_loss(lp2, old, None, torch.tensor([1.0]), mask, cfg, 2.0)
        loss.backward()
        self.assertEqual(float(lp2.grad[0, 0]), 0.0)  # clipped: no gradient through that token
        self.assertEqual(float(st["clipped"]), 1.0)

    def test_kl_is_zero_at_the_reference_and_positive_away(self):
        cfg = small_cfg()
        lp = torch.tensor([[-1.0, -2.0]])
        m = torch.ones(1, 2)
        _, st = G.policy_loss(lp, lp, lp, torch.tensor([0.0]), m, cfg, 1.0)
        self.assertAlmostEqual(float(st["kl_sum"]), 0.0, places=6)
        _, st = G.policy_loss(lp, lp, lp - 0.5, torch.tensor([0.0]), m, cfg, 1.0)
        self.assertGreater(float(st["kl_sum"]), 0.0)
        # Outlier token (ref - logp = 200) must clamp cleanly without fp32 overflow/NaN
        lp_out = torch.tensor([[-201.0, -2.0]], requires_grad=True)
        loss_out, st_out = G.policy_loss(lp_out, lp_out.detach(), torch.tensor([[-1.0, -2.0]]), torch.tensor([0.0]), m, cfg, 100.0, kl_norm=2.0)
        loss_out.backward()
        self.assertTrue(math.isfinite(float(loss_out)))
        self.assertTrue(math.isfinite(float(st_out["kl_sum"])))
        self.assertTrue(torch.isfinite(lp_out.grad).all())

    def test_guards(self):
        cfg = small_cfg(guard_after=0)
        base = {"all": {"right_rate": 0.4, "false_decline_rate": 0.05, "malformed_rate": 0.05, "decline_accuracy": 0.3}}
        ok = {"all": {"right_rate": 0.45, "false_decline_rate": 0.10, "malformed_rate": 0.02, "decline_accuracy": 0.6}}
        self.assertIsNone(G.guard(cfg, 30, base, ok, 0.05))
        self.assertIn("decline collapse", G.guard(cfg, 30, base, dict(all=dict(ok["all"], false_decline_rate=0.4)), 0.05))
        self.assertIn("format collapse", G.guard(cfg, 30, base, dict(all=dict(ok["all"], malformed_rate=0.4)), 0.05))
        self.assertIn("right answers fell", G.guard(cfg, 30, base, dict(all=dict(ok["all"], right_rate=0.2)), 0.05))
        self.assertIn("drift", G.guard(cfg, 30, base, ok, 2.0))


class Loop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.m = tiny_model(0, scale=0.05)
        save_tiny(self.m, self.dir / "start", 7, {"source": "test"})

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_saves_reloads_and_logs(self):
        cfg = small_cfg()
        res = G.run(cfg, self.dir / "start", 7, items(), items(6), self.dir / "out", "cpu", reward_override=lambda it, o: float(o["tokens"][0] % 2))
        self.assertEqual(res["verdict"], "COMPLETE")
        self.assertEqual(res["last_step"], 4)
        names = sorted(Path(p).name for p in res["saves"])
        self.assertEqual(names, ["step_000002", "step_000004"])          # step-numbered, periodic + final
        for p in res["saves"]:                                           # saved.json last, with sizes and SHA-256
            rec = json.loads((Path(p) / "saved.json").read_text())
            self.assertEqual(sorted(rec["files"]), [f"meta_{rec['step']:06d}.json", f"model_{rec['step']:06d}.pt"])
        log = [json.loads(x) for x in (self.dir / "out/train_log.jsonl").read_text().splitlines()]
        self.assertEqual(len(log), 4)
        for r in log:
            self.assertTrue(set(r["informative_by_family"]) <= {"gsm8k", "tool_none", "calc"})
            if r["rows_trained"]:
                self.assertLess(r["first_mb_ratio_dev"], 1e-5)                # on-policy first minibatch: ratio 1
                self.assertLess(r["behaviour_gap"], 1e-4)                     # sampler and trainer agree (fp32 CPU)
        ev = [json.loads(x) for x in (self.dir / "out/eval_log.jsonl").read_text().splitlines()]
        self.assertEqual([e["step"] for e in ev], [0, 2, 4])
        # the final save reloads to the exact weights the run ended with
        d = Path(res["final"])
        step = int(d.name.split("_")[1])
        m2, meta = G.load_policy(d, step, "cpu")
        self.assertEqual(meta["posttrain"]["stage"], "rl1")
        self.assertEqual(meta["source"], "test")                             # the start meta's fields are kept
        self.assertEqual(meta["start_step"], 7)
        x = torch.tensor([[50256, 10, 20, 30]])
        sd_final = torch.load(d / f"model_{step:06d}.pt")
        m3 = tiny_model(0)
        m3.load_state_dict(sd_final)
        self.assertTrue(torch.equal(m2(x), m3(x)))
        start = tiny_model(0, scale=0.05)
        self.assertFalse(torch.equal(m2(x), start(x)))                       # it did train

    def test_learning_signal_has_the_right_sign(self):
        """Toy reward: +1 when the first answer token is one fixed token X that the start model gives a few per cent.
        GRPO must raise P(X) at the start of the answer, averaged over the prompts."""
        cfg = small_cfg(steps=20, lr=3e-3, kl_coef=0.0, temperature=1.0, max_new_think=2, max_new_no_think=2,
                        eval_every=100, save_every=100, minibatches=1, samples_per_prompt=8)
        its = [dict(it, mode="think") for it in items(6)]
        m = tiny_model(0, scale=0.6)
        save_tiny(m, self.dir / "peaked", 3)
        prompts = [cf.build_prompt(it["messages"], force="think") for it in its]

        def p_first(model, X=None):
            with torch.no_grad():
                ps = [torch.softmax(model(torch.tensor([p]))[0, -1].float(), -1) for p in prompts]
            return sum(ps) / len(ps)

        p0 = p_first(m)
        X = int(torch.topk(p0, 6).indices[-1])         # the sixth most likely first token, on average over prompts
        res = G.run(cfg, self.dir / "peaked", 3, its, its[:2], self.dir / "out2", "cpu",
                    reward_override=lambda it, o: float(o["tokens"][0] == X))
        m2, _ = G.load_policy(Path(res["final"]), 20, "cpu")
        p1 = p_first(m2)
        self.assertGreater(float(p1[X]), 2 * float(p0[X]), (float(p0[X]), float(p1[X])))
        rewards = [json.loads(x)["reward"] for x in (self.dir / "out2/train_log.jsonl").read_text().splitlines()]
        self.assertGreater(sum(rewards[-5:]) / 5, sum(rewards[:5]) / 5)

    def test_deadline_stop_keeps_what_was_done(self):
        import os
        import time
        cfg = small_cfg(steps=50, stop_margin_s=0.0)
        os.environ["RL_DEADLINE"] = str(time.time() + 3)
        try:
            res = G.run(cfg, self.dir / "start", 7, items(), items(3), self.dir / "out3", "cpu",
                        reward_override=lambda it, o: float(len(o["tokens"]) % 2))
        finally:
            del os.environ["RL_DEADLINE"]
        self.assertEqual(res["verdict"], "PARTIAL")
        self.assertIn("deadline", res["why"])
        self.assertLess(res["last_step"], 50)
        if res["last_step"]:
            self.assertEqual(Path(res["final"]).name, f"step_{res['last_step']:06d}")

    def test_real_rewards_on_untrained_model_are_format_failures(self):
        """Without SFT a random model never closes its answer: every reward is the cut-off value, no group carries
        signal, nothing is trained (and the run still completes and logs it)."""
        cfg = small_cfg(steps=1, save_every=100, eval_every=100)
        res = G.run(cfg, self.dir / "start", 7, items(), items(3), self.dir / "out4", "cpu")
        log = json.loads((self.dir / "out4/train_log.jsonl").read_text().splitlines()[0])
        self.assertEqual(log["rows_trained"], 0)
        self.assertEqual(log["reward"], -1.0)
        self.assertEqual(res["verdict"], "COMPLETE")

    def test_load_policy_longctx_32k_checkpoint(self):
        """sft2 32K checkpoints (sequence_len=32768, rope_base=2M) must clamp rotary cache (no 327K bloat) and keep
        unlimited causal windows (-1, 0) on full-attention layers."""
        m = tiny_model(0)
        d = self.dir / "lc32k"
        save_tiny(m, d, 9)
        mp = d / "meta_000009.json"
        meta = json.loads(mp.read_text())
        meta["model_config"]["sequence_len"] = 32768
        meta["model_config"]["rope_base"] = 2_000_000.0
        mp.write_text(json.dumps(meta))
        m2, _ = G.load_policy(d, 9, "cpu")
        self.assertEqual(m2.rotary_seq_len, 32768)
        self.assertEqual(m2.cos.shape[1], 32768)
        self.assertEqual(m2.config.rope_base, 2_000_000.0)
        self.assertEqual(m2.window_sizes[-1], (-1, 0))


if __name__ == "__main__":
    unittest.main()
