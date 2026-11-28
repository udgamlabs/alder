"""The batched, cached sampler against the plain no-cache forward of the frozen GPT (CPU, fp32, tiny random models).

    python -m unittest test_sampler -v            (from posttrain/rl/tests)
"""
import unittest

import torch

from helpers import tiny_model
from rl import sampler as S

S.install_row_attention()          # CPU: per-row cached attention (on an H100 FA3 does this natively)


def reference(m, prompt, n, stop=()):
    """Greedy continuation by repeated full forwards without a cache, with the log-probability of each token."""
    ids, toks, lps = list(prompt), [], []
    with torch.no_grad():
        for _ in range(n):
            lg = m(torch.tensor([ids]))[0, -1].float()
            t = int(lg.argmax())
            toks.append(t)
            lps.append(float(torch.log_softmax(lg, -1)[t]))
            ids.append(t)
            if t in stop:
                break
    return toks, lps


def prompts(lengths, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [[50256] + torch.randint(0, 50256, (n - 1,), generator=g).tolist() for n in lengths]


class Sampler(unittest.TestCase):
    def check(self, m, ps, n_new, n_per=2, stop=(S.IM_END, S.BOS)):
        m.eval()
        out = S.generate(m, ps, n_per_prompt=n_per, max_new=n_new, temperature=0.0, stop_ids=stop)
        self.assertEqual(len(out), len(ps) * n_per)
        for r in out:
            want, wlp = reference(m, ps[r["prompt"]], n_new, stop)
            self.assertEqual(r["tokens"], want, f"row of prompt {r['prompt']}")
            self.assertTrue(torch.allclose(torch.tensor(r["logprobs"]), torch.tensor(wlp), atol=2e-4))
            self.assertEqual(r["ended"], "stop" if want and want[-1] in stop else "length")
        return out

    def test_greedy_matches_full_forward(self):
        self.check(tiny_model(0), prompts([5, 17, 9, 30, 2]), 12)

    def test_extras_and_sliding_window(self):
        # smear, backout, x0 blend, value embeddings, softcap, and a short-window layer (window 128 at length 256):
        # prompts up to 150 tokens plus 40 new ones cross the window
        m = tiny_model(3, smear=True, backout=True, x0_blend=True, value_embeds="alt", logit_softcap=15.0,
                       window_pattern="SL", n_layer=3)
        self.check(m, prompts([150, 3, 97, 131]), 40, n_per=1)

    def test_rows_that_stop_early_and_compaction(self):
        m = tiny_model(5)
        ps = prompts([7, 25, 12, 4, 19, 9])
        free = S.generate(m.eval(), ps, n_per_prompt=1, max_new=16, temperature=0.0, stop_ids=(S.IM_END,))
        stop = {free[0]["tokens"][2], free[3]["tokens"][5], free[4]["tokens"][1]}   # make three rows stop early
        out = self.check(m, ps, 16, n_per=1, stop=tuple(stop))
        self.assertTrue(sum(r["ended"] == "stop" for r in out) >= 3)

    def test_sampling_is_seeded_and_rows_differ(self):
        m = tiny_model(7).eval()
        ps = prompts([6, 11])
        a = S.generate(m, ps, n_per_prompt=4, max_new=10, temperature=1.0, seed=11)
        b = S.generate(m, ps, n_per_prompt=4, max_new=10, temperature=1.0, seed=11)
        c = S.generate(m, ps, n_per_prompt=4, max_new=10, temperature=1.0, seed=12)
        self.assertEqual([r["tokens"] for r in a], [r["tokens"] for r in b])
        self.assertNotEqual([r["tokens"] for r in a], [r["tokens"] for r in c])
        self.assertGreater(len({tuple(r["tokens"]) for r in a[:4]}), 1)
        # recorded log-probs are those of the full forward at the sampled tokens
        for r in a:
            ids = ps[r["prompt"]] + r["tokens"]
            with torch.no_grad():
                lp = torch.log_softmax(m(torch.tensor([ids]))[0].float(), -1)
            P = len(ps[r["prompt"]])
            want = [float(lp[P - 1 + i, t]) for i, t in enumerate(r["tokens"])]
            self.assertTrue(torch.allclose(torch.tensor(r["logprobs"]), torch.tensor(want), atol=2e-4))

    def test_length_budget(self):
        m = tiny_model(0).eval()
        with self.assertRaises(ValueError):
            S.generate(m, prompts([250]), max_new=10)


if __name__ == "__main__":
    unittest.main()
