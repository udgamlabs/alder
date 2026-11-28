"""Tests for the SFT data build. Run from reasoning-core/posttrain/data:

    ../../.venv/bin/python -m unittest tests.test_sample -v            # unit tests, seconds, no network
    SFTDATA_E2E=1 ../../.venv/bin/python -m unittest tests.test_sample -v   # + the sample build end to end
                                                                         # (about 1-2 minutes, ~0.5 GB download)
"""

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RC = HERE.parents[1]
sys.path.insert(0, str(HERE))

import fmt  # noqa: E402
import filters  # noqa: E402
from adapters import common, practice  # noqa: E402


class Format(unittest.TestCase):
    def test_control_tokens_match_frozen_trainer(self):
        src = (RC / "jobs/main-trunk/trainer/nanochat/tokenizer.py").read_text()
        block = src[src.index("CONTROL_TOKENS = ["):]
        block = block[: block.index("]") + 1]
        self.assertEqual(re.findall(r'"([^"]+)"', block), fmt.CONTROL_TOKENS)
        for i, t in enumerate(fmt.CONTROL_TOKENS):
            self.assertEqual(fmt.S(t), 50257 + i)

    def test_render_shape_and_mask(self):
        msgs = [{"role": "system", "content": "Tools:\n{}"}, {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok", "thinking": "t",
                 "tool_calls": [{"name": "f", "arguments": {"a": 1}}]},
                {"role": "tool", "content": "r"}, {"role": "assistant", "content": "done", "thinking": ""}]
        ids, mask = fmt.render_local(msgs, "think")
        self.assertEqual(ids[0], 50256)
        text = fmt.enc().decode(ids)
        self.assertEqual(text, "<|endoftext|><|im_start|>system\nTools:\n{}<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                         "<|im_start|>assistant\n<|think|>t</think>ok<|tool_call|>{\"name\": \"f\", \"arguments\": {\"a\": 1}}"
                         "</tool_call><|im_end|>\n<|im_start|>tool\n<|tool_response|>r</tool_response><|im_end|>\n"
                         "<|im_start|>assistant\n<|think|></think>done<|im_end|>\n")
        trained = fmt.enc().decode([i for i, m in zip(ids, mask) if m])
        self.assertEqual(trained, "<|think|>t</think>ok<|tool_call|>{\"name\": \"f\", \"arguments\": {\"a\": 1}}</tool_call>"
                         "<|im_end|><|think|></think>done<|im_end|>")
        ids2, _ = fmt.render_local([{"role": "user", "content": "q"},
                                    {"role": "assistant", "content": "cannot tell", "no_answer": True}], "no_think")
        self.assertIn("<|think_off|><|no_answer|>cannot tell<|im_end|>", fmt.enc().decode(ids2))

    def test_text_never_makes_control_tokens(self):
        ids = fmt.T("<|im_start|> <|no_answer|>")
        self.assertTrue(all(i < 50256 for i in ids))

    def test_validate_catches(self):
        r = common.make_row("s", "MIT", "human", "no_think",
                            [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], ["chat"], "k")
        r, _ = common.finish(r)
        self.assertEqual(fmt.validate(r), [])
        bad = dict(r, tokens=r["tokens"] + 1)
        self.assertTrue(fmt.validate(bad))
        long = common.make_row("s", "MIT", "human", "no_think", [{"role": "user", "content": "word " * 2500},
                                                                  {"role": "assistant", "content": "a"}], ["chat"], "k")
        self.assertEqual(common.finish(long)[1], "over_2048")


class Rules(unittest.TestCase):
    def test_generator_table(self):
        ok = ["DeepSeek-R1-0528", "DeepSeek-R1", "Qwen3-235B-A22B", "Qwen3-32B", "QwQ-32B", "human",
              "udgam practice v0 programs (wording pools: Qwen/Qwen3-32B-AWQ, Apache-2.0)"]
        bad = ["gpt-oss-120b", "GPT-4o", "o3-mini", "claude-3-opus", "gemini-2.5", "gemma-3", "Llama-3.3-70B",
               "Llama-3.1-Nemotron-Ultra", "grok-3", "DeepSeek-V2-Chat", "Qwen2.5-72B-Instruct", "", "mystery-model"]
        for g in ok:
            self.assertTrue(common.allowed_generator(g), g)
        for g in bad:
            self.assertFalse(common.allowed_generator(g), g)

    def test_secret_scan(self):
        key = "AKIA" + "ABCDEFGHIJKLMNOP"
        row = {"messages": [{"role": "user", "content": f"my key {key}"}]}
        self.assertEqual(filters.secret_hit(row), "aws_access_key")
        mail = "someone" + "@" + "mailhost.com"
        self.assertEqual(filters.secret_hit({"messages": [{"role": "user", "content": mail}]}), "email")
        self.assertIsNone(filters.secret_hit({"messages": [{"role": "user", "content": "api_key=YOUR_API_KEY"}]}))

    def test_dedup(self):
        d = filters.Dedup()
        r = {"mode": "no_think", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}
        p = "Find the least positive integer n such that the sum of squares up to n is divisible by 200 today."
        self.assertIsNone(d.seen(r, p))
        r2 = dict(r, messages=r["messages"][:1] + [{"role": "assistant", "content": "z"}])
        self.assertEqual(d.seen(r2, p + " Please."), "near")
        r3 = dict(r2, mode="think")
        self.assertIsNone(d.seen(r3, p))


class Practice(unittest.TestCase):
    def test_conversion_and_twins(self):
        pools = RC / "practice/pools"
        n = 0
        for fam in practice.FAMILY_SHARES:
            for rows, drops in practice.generate_rows(RC, pools, fam, 0, 25):
                self.assertEqual(drops, [])
                for r in rows:
                    self.assertEqual(fmt.validate(r), [], (fam, r["messages"]))
                    n += 1
        self.assertGreater(n, 200)
        declines = 0
        for fam in practice.TWINS:
            for rows, drops in practice.decline_twins(RC, pools, fam, 0, 10):
                self.assertEqual(len(rows), 2, drops)
                declines += sum(any(m.get("no_answer") for m in r["messages"]) for r in rows)
        self.assertGreaterEqual(declines, 25)
        # No empty-thinking think rows produced by practice/twins
        for fam in practice.FAMILY_SHARES:
            for rows, _ in practice.generate_rows(RC, pools, fam, 0, 15):
                for r in rows:
                    if r["mode"] == "think":
                        self.assertTrue(any((m.get("thinking") or "").strip() for m in r["messages"]
                                            if m["role"] == "assistant"), (fam, r["messages"]))

    def test_audit_regressions(self):
        import build
        import decontam_sft
        import sources
        from adapters import tools_public
        import pyarrow.parquet as pq

        # 1. Units interleave across all families and per-family quota keeps every family represented
        pu = sources.practice_units(False, 21_000_000, block=2000)
        self.assertEqual([u["family"] for u in pu[:len(practice.FAMILY_SHARES)]], list(practice.FAMILY_SHARES))
        items = []
        for idx, fam in enumerate(practice.FAMILY_SHARES):
            for k in range(20):
                items.append((idx, k, 400, False, f"{fam}:{k}", fam))
        picked = {}
        total, taken_fam = build._pick_by_family(items, 20000, practice.FAMILY_SHARES, picked)
        self.assertGreaterEqual(total, 19000)
        for fam in practice.FAMILY_SHARES:
            self.assertGreater(taken_fam[fam], 0, fam)

        # 2. Twin pairs stay whole under _pick_groups
        twin_items = [(0, 2 * i, 450, False, f"twin:{i}", "calc_code") for i in range(10)] + \
                     [(0, 2 * i + 1, 450, False, f"twin:{i}", "calc_code") for i in range(10)]
        tpicked = {}
        build._pick_groups(twin_items, 2000, tpicked)
        for i in range(10):
            self.assertEqual((0, 2 * i) in tpicked, (0, 2 * i + 1) in tpicked)

        # 3. tools_public cleanups: no_tool_needed != tools, empty toucan tools, THINK_SWITCH strip, uuid=None fallback
        rec_ag = {
            "license": "CC-BY-4.0",
            "tools": [{"name": "calc", "description": "calc", "parameters": {}}],
            "messages": [
                {"role": "system", "content": "detailed thinking on\nBe concise."},
                {"role": "user", "content": "Say hi"},
                {"role": "assistant", "content": "Hello there!"},
            ],
        }
        rows, drops = tools_public.convert_agentic(rec_ag)
        self.assertEqual(drops, [])
        self.assertEqual(len(rows), 1)
        self.assertNotIn("tools", rows[0]["tags"])
        self.assertIn("no_tool_needed", rows[0]["tags"])
        self.assertNotIn("detailed thinking on", rows[0]["messages"][0]["content"])
        rec_tc = {
            "response_quality_assessment": json.dumps({"overall_score": 5}),
            "available_tools": "[]",
            "subset_name": "test",
            "messages": json.dumps([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]),
        }
        rows_tc, drops_tc = tools_public.convert_toucan(rec_tc)
        self.assertEqual(drops_tc, [])
        self.assertEqual(rows_tc[0]["messages"][0]["role"], "user")
        self.assertNotIn("tools", rows_tc[0]["tags"])

        # 4. Panel decontamination catches 100% of dialogue_oasst2 panel rows even without User:/Assistant: prefixes
        panel_dir = RC / "jobs/main-trunk/panel"
        panel, _ = decontam_sft.build_panel(panel_dir, str(RC.parent / "udgam"))
        empty_tapes = decontam_sft.Built(decontam_sft.np.empty(0, decontam_sft.np.uint64),
                                         decontam_sft.np.empty(0, decontam_sft.np.uint8), [])
        ch = decontam_sft.Checker(empty_tapes, panel, [], str(RC.parent / "udgam"))
        oasst_texts = pq.read_table(panel_dir / "dialogue_oasst2.parquet", columns=["text"]).column("text").to_pylist()
        missed = 0
        for txt in oasst_texts:
            stripped = decontam_sft._ROLE_PREFIX.sub("", txt)
            if len(ch.dc.words(stripped)) >= 14 and ch.check({"messages": [{"role": "user", "content": stripped}]}) is None:
                missed += 1
        self.assertEqual(missed, 0, f"missed {missed} dialogue_oasst2 panel rows")
        ex = decontam_sft.load_exclude_ids(RC / "data/panel_v2/EXCLUDE_IDS.tsv")
        self.assertEqual(len(ex.get("OpenAssistant/oasst2", ())), 1550)
        self.assertEqual(len(ex.get("Agent-Ark/Toucan-1.5M", ())), 124)

        # 5. assemble() deduplicates colliding row ids cleanly
        with tempfile.TemporaryDirectory() as td:
            w, out = Path(td) / "w", Path(td) / "out"
            (w / "cand").mkdir(parents=True)
            r1 = common.make_row("s", "MIT", "human", "no_think",
                                 [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}], ["chat"], "k1")
            r1, _ = common.finish(r1)
            r2 = dict(r1, messages=[{"role": "user", "content": "q2 different"}, {"role": "assistant", "content": "a2"}])
            r2, _ = common.finish(r2)
            r2["id"] = r1["id"]
            with (w / "cand/00000.jsonl").open("w") as f:
                for r in (r1, r2):
                    f.write(json.dumps({"b": "chat_human", "g": r["id"], "d": None, "fam": None, "row": r}) + "\n")
            files, asm = build.assemble({"work": str(w)}, [{"uid": 0, "source": "oasst2"}], 10000, out)
            counts = build.verify_and_count(out, files)
            self.assertEqual(counts["problems"], {})
            self.assertEqual(counts["rows"], 1)
            self.assertEqual(asm["duplicates"].get("oasst2:id"), 1)


@unittest.skipUnless(os.environ.get("SFTDATA_E2E"), "set SFTDATA_E2E=1 for the end-to-end sample build")
class EndToEnd(unittest.TestCase):
    def test_sample_build(self):
        import build
        import decontam_sft

        with tempfile.TemporaryDirectory() as td:
            out, work = Path(td) / "out", Path(td) / "work"
            m = build.main(["--scale", "sample", "--out", str(out), "--work", str(work), "--workers", "2"])
            self.assertTrue(m["check"]["ok"], m["check"])
            self.assertGreater(m["rows"], 300)
            self.assertLessEqual(m["check"]["max_tokens"], 2048)
            for name, meta in m["files"].items():
                self.assertTrue((out / name).exists())
            self.assertTrue(any(n.startswith("val-") for n in m["files"]))
            rows = [r for name in m["files"] for r in build.read_zst(out / name)]
            for r in rows:
                self.assertTrue(r["license"] and r["generator"])
                self.assertTrue(common.allowed_generator(r["generator"]), r["generator"])
                self.assertEqual(fmt.validate(r), [])
            self.assertIn("decline", m["by_tag"])
            self.assertIn("tools", m["by_tag"])
            self.assertIn("think", m["by_mode"])
            self.assertGreater(sum(m["decontamination"]["rows_removed"].values()), 0)
            # a planted tape item is caught by the same checker the build used
            sys.path.insert(0, str(RC))
            item = json.loads((RC / "jobs/aldereval1/rc/items_v3.jsonl").open().readline())
            tapes = decontam_sft.load_npz(work / "index_tapes.npz")
            panel = decontam_sft.load_npz(work / "index_panel.npz")
            ch = decontam_sft.Checker(tapes, panel, [], str(RC.parent / "udgam"))
            planted = {"messages": item["messages"] + [{"role": "assistant", "content": "x"}]}
            self.assertEqual(ch.check(planted)[0], "tapes")
            print(json.dumps({"rows": m["rows"], "train_tokens": m["train_tokens"], "by_mode": m["by_mode"],
                              "decontam": m["decontamination"]["rows_removed"]}))


if __name__ == "__main__":
    unittest.main()
