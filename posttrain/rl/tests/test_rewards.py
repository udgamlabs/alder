"""Reward checkers: right, wrong, malformed, cut off, false and true declines, tool calls right and wrong, spans.

    python -m unittest discover -s posttrain/rl/tests -p 'test_rewards.py' -v      (from reasoning-core/)
"""
import unittest
from fractions import Fraction

from helpers import cf, ids
from rl import rewards as R

NUM = {"id": "n1", "family": "gsm8k", "gold": {"type": "number", "value": "18"}}
TWIN = {"id": "u1", "family": "gsm8k_twin", "gold": {"type": "decline"}}
TOOLS = [{"name": "book_table", "arguments": {"guests": 4, "date": "2027-03-14", "name": "Ravi"}}]
CALL = {"id": "c1", "family": "tool_call", "tool_names": ["book_table", "find_bus"], "gold": {"type": "call", "calls": TOOLS}}
NONE = {"id": "t1", "family": "tool_none", "tool_names": ["book_table", "find_bus"], "gold": {"type": "decline"}}
SPAN = {"id": "s1", "family": "passage_answer", "gold": {"type": "span", "value": "1720", "others": ["1734", "1802"]}}
NAME = {"id": "s2", "family": "passage_answer", "gold": {"type": "span", "value": "Mira Osei", "others": ["Tomas Reyes"]}}


def judge(item, text, forced="think"):
    return R.score(item, ids(text), forced, cf)


def call_text(calls, lead=""):
    return lead + "".join("<|tool_call|>" + cf.tool_call_json(c) + "</tool_call>" for c in calls)


class Numbers(unittest.TestCase):
    def test_parse(self):
        cases = {"18": 18, "-3": -3, "1,250": 1250, "2.75": Fraction(11, 4), "$4.50": Fraction(9, 2), "3/4": Fraction(3, 4),
                 "45%": 45, "18 dollars": 18, "\\frac{3}{4}": Fraction(3, 4), "\\text{18}": 18, "18.": 18}
        for s, v in cases.items():
            self.assertEqual(R.parse_number(s), v, s)
        for s in ("eighteen", "1e5", "inf", "nan", "12 or 15", "", "1/0", "x" * 80):
            self.assertIsNone(R.parse_number(s), s)

    def test_equality_is_exact(self):
        self.assertFalse(R.numbers_equal(Fraction(192000001), Fraction(192000000)))
        self.assertTrue(R.numbers_equal(Fraction(5, 2), R.parse_number("2.50")))
        self.assertEqual(judge(dict(NUM, gold={"type": "number", "value": "192000000"}),
                               "</think>It made 192,000,001 dollars.<|im_end|>")["outcome"], "wrong")
        self.assertEqual(judge(dict(NUM, gold={"type": "number", "value": "192000000"}),
                               "</think>It made $192,000,000.<|im_end|>")["outcome"], "right")

    def test_final_number(self):
        self.assertEqual(R.final_number("So 3 + 15 = 18."), (18, "last_number"))
        self.assertEqual(R.final_number("Total \\boxed{18}. Check: 9 * 2."), (18, "boxed"))
        self.assertEqual(R.final_number("\\boxed{18} or \\boxed{20}")[0], None)       # two boxed values: a hedge
        self.assertEqual(R.final_number("\\boxed{18} and again \\boxed{18.0}")[0], 18)
        self.assertEqual(R.final_number("no digits here"), (None, "no_number"))
        self.assertEqual(R.final_number("\\boxed{18")[0], None)
        # whitespace after a prose hyphen must not negate the following number
        self.assertEqual(R.final_number("The answer is - 42."), (42, "last_number"))
        self.assertEqual(R.final_number("Total - 5 dollars"), (5, "last_number"))
        self.assertEqual(R.final_number("Net loss is -$4.50."), (Fraction(-9, 2), "last_number"))
        self.assertEqual(R.final_number("Net loss is $-4.50."), (Fraction(-9, 2), "last_number"))
        self.assertEqual(R.final_number("Price is $ 4.50."), (Fraction(9, 2), "last_number"))
        self.assertEqual(R.final_number("The answer is 3/4."), (Fraction(3, 4), "last_number"))
        self.assertEqual(R.final_number("Ratio is 3.5/2."), (Fraction(7, 4), "last_number"))


class Maths(unittest.TestCase):
    def test_right(self):
        r = judge(NUM, "6 * 3 = 18</think>She has 18 apples.<|im_end|>")
        self.assertEqual((r["outcome"], r["reward"]), ("right", 1.0))
        self.assertEqual(judge(NUM, "</think>The answer is \\boxed{18}.<|im_end|>")["outcome"], "right")
        self.assertEqual(judge(NUM, "<|think_off|>18.00<|im_end|>", forced=None)["outcome"], "right")

    def test_wrong(self):
        r = judge(NUM, "6 * 3 = 18</think>She has 18 apples, 3 left.<|im_end|>")     # the last number counts
        self.assertEqual((r["outcome"], r["reward"]), ("wrong", 0.0))
        self.assertEqual(judge(NUM, "</think>I am not sure.<|im_end|>")["outcome"], "wrong")
        self.assertEqual(judge(NUM, "</think>\\boxed{18} or \\boxed{19}<|im_end|>")["outcome"], "wrong")

    def test_answer_only_in_thinking_is_not_an_answer(self):
        self.assertEqual(judge(NUM, "the answer is 18</think><|im_end|>")["outcome"], "malformed")

    def test_malformed(self):
        cases = ["6 * 3 = 18 and the thinking never ends<|im_end|>",            # thinking never closed
                 "ok</think>18<|cite|>x</cite><|im_end|>",                       # unused control tokens
                 "ok</think><|think|>18<|im_end|>",                              # a second mode token
                 "ok</think>  <|im_end|>",                                       # empty reply
                 "ok</think>" + call_text([{"name": "run", "arguments": {"code": "print(18)"}}]) + "<|im_end|>",  # no tools offered
                 "ok</think>18<|endoftext|>more<|im_end|>"]                      # BOS in the reply
        for t in cases:
            r = judge(NUM, t)
            self.assertEqual((r["outcome"], r["reward"]), ("malformed", -1.0), t)

    def test_missing_mode_token_when_not_forced(self):
        self.assertEqual(judge(NUM, "18<|im_end|>", forced=None)["outcome"], "malformed")

    def test_truncated(self):
        r = judge(NUM, "6 * 3 = 18</think>She has 18")
        self.assertEqual((r["outcome"], r["reward"]), ("truncated", -1.0))


class Declines(unittest.TestCase):
    def test_decline_on_answerable(self):
        r = judge(NUM, "hm</think><|no_answer|>The price is not given.<|im_end|>")
        self.assertEqual((r["outcome"], r["reward"]), ("false_decline", -0.5))

    def test_decline_on_unanswerable(self):
        r = judge(TWIN, "hm</think><|no_answer|>The price of the pens is not given.<|im_end|>")
        self.assertEqual((r["outcome"], r["reward"]), ("decline_ok", 1.0))
        r = judge(NONE, "<|no_answer|>None of the tools can do this.<|im_end|>", forced="no_think")
        self.assertEqual((r["outcome"], r["reward"]), ("decline_ok", 1.0))

    def test_answer_on_unanswerable(self):
        r = judge(TWIN, "guess</think>It is 18.<|im_end|>")
        self.assertEqual((r["outcome"], r["reward"]), ("answered_unanswerable", -0.5))
        r = judge(TWIN, "guess</think>The text does not say.<|im_end|>")           # a decline must use the token
        self.assertEqual(r["outcome"], "answered_unanswerable")
        r = judge(NONE, call_text(TOOLS) + "<|im_end|>", forced="no_think")
        self.assertEqual((r["outcome"], r["reward"]), ("answered_unanswerable", -0.5))

    def test_hedged_or_broken_declines(self):
        cases = ["x</think>It is 18. <|no_answer|>Not sure.<|im_end|>",           # an answer, then a decline
                 "x</think><|no_answer|><|im_end|>",                              # no reason
                 "x</think><|no_answer|>" + "because " * 60 + "<|im_end|>",        # a long reason
                 "x</think><|no_answer|>Maybe \\boxed{18}.<|im_end|>",             # a decline that answers
                 "x</think><|no_answer|>No." + call_text(TOOLS) + "<|im_end|>"]    # a decline that calls
        for t in cases:
            for item in (TWIN, NUM):
                self.assertEqual(R.score(item, ids(t), "think", cf, )["outcome"], "malformed", t)


class ToolCalls(unittest.TestCase):
    def judge(self, calls, item=CALL, lead="", tail=""):
        return judge(item, call_text(calls, lead) + tail + "<|im_end|>", forced="no_think")

    def test_right(self):
        self.assertEqual(self.judge(TOOLS)["reward"], 1.0)
        self.assertEqual(self.judge(TOOLS, lead="I will book it.\n")["outcome"], "right")
        same = [{"name": "book_table", "arguments": {"name": " ravi ", "date": "2027-03-14", "guests": 4.0}}]
        self.assertEqual(self.judge(same)["outcome"], "right")                    # order, case, 4 == 4.0

    def test_wrong(self):
        a = TOOLS[0]["arguments"]
        wrong = [[{"name": "book_table", "arguments": dict(a, guests=5)}],         # a value
                 [{"name": "book_table", "arguments": dict(a, guests="4")}],       # a string for a number
                 [{"name": "book_table", "arguments": dict(a, time="19:00")}],     # an extra argument
                 [{"name": "book_table", "arguments": {k: v for k, v in a.items() if k != "date"}}],  # one missing
                 [{"name": "find_bus", "arguments": a}],                             # another listed tool
                 TOOLS + TOOLS,                                                      # two calls for one
                 [{"name": "send_money", "arguments": a}]]                           # a tool not offered
        for c in wrong:
            r = self.judge(c)
            self.assertEqual((r["outcome"], r["reward"]), ("wrong", 0.0), c)
        self.assertEqual(judge(CALL, "I would book a table.<|im_end|>", forced="no_think")["outcome"], "wrong")

    def test_malformed_calls(self):
        self.assertEqual(judge(CALL, "<|tool_call|>{name: book_table}</tool_call><|im_end|>", forced="no_think")["outcome"], "malformed")
        self.assertEqual(self.judge(TOOLS, tail="Done!")["outcome"], "malformed")  # text after the call
        self.assertEqual(self.judge(TOOLS, lead="x" * 700)["outcome"], "malformed")
        self.assertEqual(judge(CALL, "<|tool_call|><|tool_call|>{}</tool_call><|im_end|>", forced="no_think")["outcome"], "malformed")

    def test_unclosed_call_is_malformed(self):
        """Audit finding 1 (26 Nov): a call with no </tool_call> before <|im_end|> scored 1.0."""
        r = judge(CALL, "<|tool_call|>" + cf.tool_call_json(TOOLS[0]) + "<|im_end|>", forced="no_think")
        self.assertEqual((r["outcome"], r["reward"]), ("malformed", -1.0))
        two = [TOOLS[0], {"name": "find_bus", "arguments": {"to": "Oslo"}}]
        item = dict(CALL, gold={"type": "call", "calls": two})
        r = judge(item, call_text(two[:1]) + "<|tool_call|>" + cf.tool_call_json(two[1]) + "<|im_end|>", forced="no_think")
        self.assertEqual(r["outcome"], "malformed")                               # the second call left open

    def test_whitespace_between_and_after_calls_is_allowed(self):
        """Audit finding 2 (26 Nov): one newline between parallel calls or before <|im_end|> scored -1.0."""
        two = [TOOLS[0], {"name": "find_bus", "arguments": {"to": "Oslo"}}]
        item = dict(CALL, gold={"type": "call", "calls": two})
        between = "<|tool_call|>" + cf.tool_call_json(two[0]) + "</tool_call>\n<|tool_call|>" + cf.tool_call_json(two[1]) + "</tool_call>"
        self.assertEqual(judge(item, between + "<|im_end|>", forced="no_think")["outcome"], "right")
        self.assertEqual(judge(item, between + "\n \n<|im_end|>", forced="no_think")["outcome"], "right")
        self.assertEqual(self.judge(TOOLS, tail="\n")["outcome"], "right")
        self.assertEqual(self.judge(TOOLS, tail="  ")["outcome"], "right")
        # real text there is still a format break
        words = "<|tool_call|>" + cf.tool_call_json(two[0]) + "</tool_call> and also <|tool_call|>" + cf.tool_call_json(two[1]) + "</tool_call>"
        self.assertEqual(judge(item, words + "<|im_end|>", forced="no_think")["outcome"], "malformed")
        self.assertEqual(self.judge(TOOLS, tail="\nDone.")["outcome"], "malformed")
        # a stray closing tag or a decline after a call is still caught
        self.assertEqual(self.judge(TOOLS, tail="</tool_call>")["outcome"], "malformed")
        self.assertEqual(self.judge(TOOLS, tail="<|no_answer|>no")["outcome"], "malformed")

    def test_false_decline(self):
        r = judge(CALL, "<|no_answer|>I cannot book tables.<|im_end|>", forced="no_think")
        self.assertEqual((r["outcome"], r["reward"]), ("false_decline", -0.5))


class Spans(unittest.TestCase):
    def test_spans(self):
        self.assertEqual(judge(SPAN, "</think>It was founded in 1720.<|im_end|>")["outcome"], "right")
        self.assertEqual(judge(SPAN, "</think>It was founded in 1,720.<|im_end|>")["outcome"], "right")
        self.assertEqual(judge(SPAN, "</think>In 1720 or maybe 1734.<|im_end|>")["outcome"], "wrong")  # names a distractor
        self.assertEqual(judge(SPAN, "</think>In 17200.<|im_end|>")["outcome"], "wrong")
        self.assertEqual(judge(NAME, "</think>The leader is mira  osei.<|im_end|>")["outcome"], "right")
        self.assertEqual(judge(NAME, "</think>Mira Oseiwa leads it.<|im_end|>")["outcome"], "wrong")
        self.assertEqual(judge(NAME, "</think>Mira Osei or Tomas Reyes.<|im_end|>")["outcome"], "wrong")


class Summary(unittest.TestCase):
    def test_summarize(self):
        recs = [dict(family="gsm8k", outcome="right", reward=1.0, answerable=True, n_tokens=10),
                dict(family="gsm8k", outcome="false_decline", reward=-0.5, answerable=True, n_tokens=4),
                dict(family="gsm8k_twin", outcome="decline_ok", reward=1.0, answerable=False, n_tokens=6),
                dict(family="gsm8k_twin", outcome="malformed", reward=-1.0, answerable=False, n_tokens=8)]
        s = R.summarize(recs)
        self.assertEqual(s["gsm8k"]["right_rate"], 0.5)
        self.assertEqual(s["gsm8k"]["false_decline_rate"], 0.5)
        self.assertEqual(s["gsm8k_twin"]["decline_accuracy"], 0.5)
        self.assertEqual(s["all"]["malformed_rate"], 0.25)
        self.assertAlmostEqual(s["all"]["reward"], 0.125)


if __name__ == "__main__":
    unittest.main()
