"""The built task files (posttrain/rl/tasks/out) and the decontamination index.

    python -m unittest test_tasks -v            (from posttrain/rl/tests; needs the build output and pyarrow)
"""
import importlib.util
import json
import unittest

from helpers import CORE, RL, cf, ids
from rl import rewards as R
from rl.grpo import read_jsonl

OUT = RL / "tasks/out"
UNANSWERABLE = {"gsm8k_twin", "calc_missing", "tool_none", "passage_missing"}


def load():
    return read_jsonl(OUT / "train.jsonl.gz"), read_jsonl(OUT / "heldout.jsonl.gz")


def oracle_reply(it):
    """The right answer in the chat format (what a perfect model would write), as generated ids."""
    g = it["gold"]
    head = "Working.</think>" if it["mode"] == "think" else ""
    if g["type"] == "decline":
        return ids(head + "<|no_answer|>Something needed is not given.<|im_end|>")
    if g["type"] == "number":
        return ids(head + f"The answer is {g['value']}.<|im_end|>")
    if g["type"] == "span":
        return ids(head + f"It is {g['value']}.<|im_end|>")
    return ids(head + "".join("<|tool_call|>" + cf.tool_call_json(c) + "</tool_call>" for c in g["calls"]) + "<|im_end|>")


def wrong_reply(it):
    g = it["gold"]
    head = "Working.</think>" if it["mode"] == "think" else ""
    if g["type"] == "decline":
        return ids(head + "The answer is 12.<|im_end|>")
    if g["type"] == "number":
        return ids(head + f"The answer is {R.parse_number(g['value']) + 1}.<|im_end|>")
    if g["type"] == "span":
        other = (g.get("others") or ["nothing"])[0]
        return ids(head + f"It is {other}.<|im_end|>")
    c = json.loads(json.dumps(g["calls"][0]))
    k = sorted(c["arguments"])[0]
    c["arguments"][k] = "WRONG" if not isinstance(c["arguments"][k], str) else c["arguments"][k] + "X"
    return ids(head + "<|tool_call|>" + cf.tool_call_json(c) + "</tool_call><|im_end|>")


class Built(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.held = load()
        cls.all = cls.train + cls.held
        cls.manifest = json.loads((OUT / "manifest.json").read_text())

    def test_fields_licences_and_gold_kinds(self):
        for it in self.all:
            for k in ("id", "family", "mode", "messages", "gold", "source", "license", "generator", "split"):
                self.assertIn(k, it, it["id"])
            self.assertIn(it["mode"], ("think", "no_think"))
            self.assertEqual(it["gold"]["type"] == "decline", it["family"] in UNANSWERABLE, it["id"])
            self.assertNotIn("claude", (it["generator"] + it["license"]).lower())
            self.assertNotIn("openai model", it["generator"].lower())

    def test_ids_unique_and_splits_apart(self):
        idl = [it["id"] for it in self.all]
        self.assertEqual(len(idl), len(set(idl)))
        held_pairs = {it.get("pair") for it in self.held if it.get("pair")}
        self.assertFalse([it["id"] for it in self.train if it.get("pair") in held_pairs])   # a twin goes with its original
        key = lambda it: json.dumps(it["messages"], sort_keys=True)  # noqa: E731
        self.assertFalse({key(i) for i in self.train} & {key(i) for i in self.held})

    def test_prompts_fit_and_maths_prompts_hold_no_answer(self):
        for it in self.all:
            n = len(cf.build_prompt(it["messages"], force=it["mode"]))
            self.assertLessEqual(n + (1024 if it["mode"] == "think" else 512), 2048, it["id"])
            if it["family"] in ("gsm8k", "gsm8k_twin", "calc", "calc_missing"):
                self.assertEqual([m["role"] for m in it["messages"]], ["user"], it["id"])
            if it["gold"]["type"] == "span":
                body = " ".join(m["content"] for m in it["messages"])
                self.assertIn(it["gold"]["value"], body)
            if it["gold"]["type"] == "call":
                for c in it["gold"]["calls"]:
                    self.assertIn(c["name"], it["tool_names"])

    def test_every_item_is_solved_by_an_oracle_and_failed_by_a_wrong_reply(self):
        for it in self.all:
            forced = it["mode"]
            r = R.score(it, oracle_reply(it), forced, cf)
            self.assertEqual((r["outcome"], r["reward"]), ("right" if it["gold"]["type"] != "decline" else "decline_ok", 1.0),
                             (it["id"], r))
            w = R.score(it, wrong_reply(it), forced, cf)
            self.assertLess(w["reward"], 1.0, (it["id"], w))

    def test_counts_match_the_manifest(self):
        from collections import Counter
        c = Counter((it["family"], it["split"]) for it in self.all)
        for fam, v in self.manifest["counts"].items():
            self.assertEqual((c[(fam, "train")], c[(fam, "heldout")]), (v["train"], v["heldout"]))
        self.assertGreaterEqual(min(v["heldout"] for v in self.manifest["counts"].values()), 80)


class SftOverlap(unittest.TestCase):
    def test_overlap_finds_shared_prompts(self):
        from rl.tasks import overlap
        train, held = load()
        rl = train[:50]
        sft = [{"messages": [{"role": "user", "content": rl[3]["messages"][-1]["content"].upper()},   # same text
                             {"role": "assistant", "content": "x"}]},
               {"messages": [{"role": "user", "content": "Totally different words about nothing in particular here."}]}]
        long_user = next(it for it in rl if len(it["messages"][-1]["content"].split()) > 40)
        words = long_user["messages"][-1]["content"].split()
        sft.append({"messages": [{"role": "user", "content": "Intro. " + " ".join(words[:30]) + " end"}]})   # spans
        n, hits = overlap.check(rl, sft)
        ids = {h[0] for h in hits}
        self.assertEqual(n, 3)
        self.assertIn(rl[3]["id"], ids)
        self.assertIn(long_user["id"], ids)
        self.assertLess(len(ids), 10)


class Decontam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rl.tasks.decontam import TapeIndex
        cls.idx = TapeIndex(CORE, CORE / "jobs/aldereval1/panel", CORE.parent / "data/decontam/index_13gram_v3.npz",
                            log=lambda m: None)

    def test_hashing_equals_the_lab_builder(self):
        spec = importlib.util.spec_from_file_location("lab_decontam", CORE / "jobs/databuild1/decontam.py")
        lab = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lab)
        from rl.tasks import decontam as D
        t = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many?"
        self.assertTrue((lab.ngram_hashes(t)[0] == D.ngram_hashes(t)).all())

    def test_positive_controls(self):
        it = json.loads((CORE / "jobs/aldereval1/rc/items_v3.jsonl").read_text().split("\n")[0])
        self.assertTrue(self.idx.check(it["messages"][0]["content"])[0])
        import sys
        sys.path.insert(0, str(CORE))
        from tapes.probes import make_suite
        from rl.tasks.decontam import strings
        for name, its in make_suite(9001, 2).items():        # every v1 probe's first item, its own texts joined
            self.assertTrue(self.idx.check("\n".join(strings(its[0])))[0], name)
        self.assertFalse(self.idx.check("A short ordinary sentence about seventeen sheep grazing near a quiet river.")[0])

    def test_built_items_are_clean(self):
        train, held = load()
        for it in (train + held)[::25]:
            text = "\n".join(m.get("content", "") for m in it["messages"] if m["role"] != "system")
            self.assertFalse(self.idx.check(text)[0], it["id"])


if __name__ == "__main__":
    unittest.main()
