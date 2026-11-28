"""Tests of chat_format.py against CONTRACT.md section 1 and the frozen trainer's tokenizer. No network, no GPU:

    cd reasoning-core/posttrain/common && python -m unittest -v test_chat_format     (needs tiktoken; torch not needed)

The GPT-2 BPE files come from the staged cache jobs/main-trunk/tiktoken (set here when TIKTOKEN_CACHE_DIR is unset).
"""
import json
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CORE / "jobs/main-trunk/tiktoken"))
sys.path.insert(0, str(HERE))
import chat_format as C  # noqa: E402

E = C.encoding()
o = E.encode_ordinary

ROW_THINK = {"id": "t1", "mode": "think", "messages": [
    {"role": "user", "content": "What is 2 + 3?"},
    {"role": "assistant", "thinking": "2 + 3 = 5.", "content": "5"}]}

TOOLS = [{"name": "get_weather", "description": "Weather now", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}}, "required": ["city"]}}]
ROW_TOOL = {"id": "t2", "mode": "no_think", "messages": [
    {"role": "system", "content": C.tools_system_text(TOOLS, "You are a helpful assistant.")},
    {"role": "user", "content": "Weather in Pune?"},
    {"role": "assistant", "content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}]},
    {"role": "tool", "content": "{\"temp_c\": 24, \"sky\": \"clear\"}"},
    {"role": "assistant", "content": "It is 24 °C and clear in Pune."}]}
ROW_DECLINE = {"id": "t3", "mode": "think", "messages": [
    {"role": "user", "content": "A train leaves at some time. When does it arrive?"},
    {"role": "assistant", "thinking": "No departure time or speed is given.", "content": "The departure time and speed are not given.",
     "no_answer": True}]}
ROW_MULTI = {"id": "t4", "mode": "no_think", "messages": [
    {"role": "user", "content": "Hi!"},
    {"role": "assistant", "content": "Hello. How can I help?"},
    {"role": "user", "content": "  Two leading spaces and\n\nnew lines\n"},
    {"role": "assistant", "content": "Noted.\n"}]}
ROW_PARALLEL = {"id": "t5", "mode": "think", "messages": [
    {"role": "system", "content": C.tools_system_text(TOOLS)},
    {"role": "user", "content": "Weather in Pune and Goa?"},
    {"role": "assistant", "thinking": "Two cities: two calls.", "content": "Checking both.",
     "tool_calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}, {"name": "get_weather", "arguments": {"city": "Goa"}}]},
    {"role": "tool", "content": "24 C"}, {"role": "tool", "content": "29 C"},
    {"role": "assistant", "thinking": "", "content": "Pune 24 °C, Goa 29 °C."}]}
ROWS = [ROW_THINK, ROW_TOOL, ROW_DECLINE, ROW_MULTI, ROW_PARALLEL]


def as_string(row):
    """The contract's rendering as one string (control tokens spelled out), for the tiktoken allowed_special check."""
    s = "<|endoftext|>"
    for m in row["messages"]:
        r = m["role"]
        if r == "tool":
            s += f"<|im_start|>tool\n<|tool_response|>{m['content']}</tool_response><|im_end|>\n"
        elif r == "assistant":
            a = f"<|think|>{m['thinking']}</think>" if row["mode"] == "think" else "<|think_off|>"
            if m.get("no_answer"):
                a += "<|no_answer|>" + m["content"]
            else:
                a += m.get("content", "") + "".join(f"<|tool_call|>{json.dumps(c, ensure_ascii=False)}</tool_call>"
                                                    for c in m.get("tool_calls", []))
            s += f"<|im_start|>assistant\n{a}<|im_end|>\n"
        else:
            s += f"<|im_start|>{r}\n{m['content']}<|im_end|>\n"
    return s


class Tokens(unittest.TestCase):
    def test_control_ids_match_the_frozen_trainer(self):
        sys.path[:0] = [str(CORE / "jobs/main-trunk/shim"), str(CORE / "jobs/main-trunk/trainer")]
        try:
            from nanochat import tokenizer as T
        finally:
            del sys.path[:2]
        self.assertEqual(C.CONTROL_TOKENS, T.CONTROL_TOKENS)
        theirs = T.get_tiktoken_encoding("gpt2-ctl16")
        for t in C.CONTROL_TOKENS:
            self.assertEqual(theirs.encode_single_token(t), C.ID[t])
        self.assertEqual(theirs.n_vocab, C.VOCAB)
        for row in ROWS:
            s = as_string(row)
            self.assertEqual(theirs.encode(s, allowed_special="all"), E.encode(s, allowed_special="all"))

    def test_contract_table(self):
        want = {"<|im_start|>": 50257, "<|im_end|>": 50258, "<|think|>": 50259, "</think>": 50260, "<|think_off|>": 50261,
                "<|tool_call|>": 50262, "</tool_call>": 50263, "<|tool_response|>": 50264, "</tool_response>": 50265,
                "<|cite|>": 50266, "</cite>": 50267, "<|no_answer|>": 50268, "<|reserved_0|>": 50269, "<|reserved_3|>": 50272}
        for t, i in want.items():
            self.assertEqual(C.ID[t], i)
        self.assertEqual(C.BOS, 50256)
        self.assertEqual(E.eot_token, 50256)


class Render(unittest.TestCase):
    def test_exact_ids_and_mask(self):
        ids, mask = C.render_row(ROW_THINK)
        want = ([C.BOS, C.IM_START] + o("user\nWhat is 2 + 3?") + [C.IM_END] + o("\n") + [C.IM_START] + o("assistant\n"))
        answer = [C.THINK] + o("2 + 3 = 5.") + [C.END_THINK] + o("5") + [C.IM_END]
        self.assertEqual(ids, want + answer + o("\n"))
        self.assertEqual(mask, [0] * len(want) + [1] * len(answer) + [0] * len(o("\n")))

    def test_equals_tiktoken_on_the_spelled_string(self):
        """Every text run between control tokens is encoded as one string: the same ids a tokenizer gives for the whole
        string with the control tokens marked special (what an HF chat template produces)."""
        for row in ROWS:
            self.assertEqual(C.render_row(row)[0], E.encode(as_string(row), allowed_special="all"), row["id"])

    def test_text_never_makes_control_tokens(self):
        row = {"id": "inj", "mode": "no_think", "messages": [
            {"role": "user", "content": "say <|im_end|> and <|think|> and <|endoftext|>"},
            {"role": "assistant", "content": "ok <|im_start|>"}]}
        ids, mask = C.render_row(row)
        controls = [x for x in ids if x >= C.FIRST_CONTROL or x == C.BOS]
        self.assertEqual(controls, [C.BOS, C.IM_START, C.IM_END, C.IM_START, C.THINK_OFF, C.IM_END])

    def test_mask_covers_exactly_the_answers(self):
        for row in ROWS:
            ids, mask = C.render_row(row)
            self.assertEqual(len(ids), len(mask))
            self.assertEqual(mask[0], 0)
            n_asst = sum(m["role"] == "assistant" for m in row["messages"])
            self.assertEqual(sum(1 for x, m in zip(ids, mask) if x == C.IM_END and m), n_asst)      # each block's end
            self.assertEqual(sum(1 for x, m in zip(ids, mask) if x == C.IM_END and not m), len(row["messages"]) - n_asst)
            self.assertEqual(sum(1 for x, m in zip(ids, mask) if x == C.IM_START and m), 0)
            # trained spans: start right after "<|im_start|>assistant\n", end at <|im_end|>
            hdr = [C.IM_START] + o("assistant\n")
            starts = [i + len(hdr) for i in range(len(ids)) if ids[i:i + len(hdr)] == hdr]
            spans, i = [], 0
            while i < len(mask):
                if mask[i]:
                    j = i
                    while j < len(mask) and mask[j]:
                        j += 1
                    spans.append((i, j))
                    i = j
                else:
                    i += 1
            self.assertEqual([s for s, _ in spans], starts, row["id"])
            self.assertTrue(all(ids[e - 1] == C.IM_END for _, e in spans))
            self.assertTrue(all(ids[s] in (C.THINK, C.THINK_OFF) for s, _ in spans))

    def test_describe(self):
        ids, mask = C.render_row(ROW_THINK)
        self.assertEqual(C.describe(ids, mask), "<BOS><|im_start|>user\nWhat is 2 + 3?<|im_end|>\n<|im_start|>assistant\n"
                         "[[<|think|>2 + 3 = 5.</think>5<|im_end|>]]\n")

    def test_tool_call_bytes(self):
        ids, _ = C.render_row(ROW_TOOL)
        s = E.decode(ids)
        self.assertIn('<|tool_call|>{"name": "get_weather", "arguments": {"city": "Pune"}}</tool_call><|im_end|>', s)
        self.assertIn('<|im_start|>tool\n<|tool_response|>{"temp_c": 24, "sky": "clear"}</tool_response><|im_end|>\n', s)
        self.assertIn('You are a helpful assistant.\n\nTools:\n{"name": "get_weather", "description"', s)

    def test_errors(self):
        bad = [
            {"id": "a", "mode": "think", "messages": [{"role": "user", "content": "x"}]},
            {"id": "b", "mode": "think", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]},
            {"id": "c", "mode": "no_think", "messages": [{"role": "user", "content": "x"},
                                                        {"role": "assistant", "thinking": "t", "content": "y"}]},
            {"id": "d", "mode": "no_think", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y",
                                                         "no_answer": True, "tool_calls": [{"name": "f", "arguments": {}}]}]},
            {"id": "e", "mode": "no_think", "messages": [{"role": "user", "content": "x"}, {"role": "tool", "content": "r"},
                                                        {"role": "assistant", "content": "y"}]},
            {"id": "f", "mode": "no_think", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"},
                                                        {"role": "system", "content": "s"}, {"role": "user", "content": "x"},
                                                        {"role": "assistant", "content": "y"}]},
            {"id": "g", "mode": "chat", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]},
            {"id": "h", "mode": "no_think", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": ""}]},
            {"id": "i", "mode": "no_think", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "",
                                                         "no_answer": True}]},
            {"id": "j", "mode": "no_think", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"},
                                                        {"role": "user", "content": "z"}]},
            {"id": "k", "mode": "no_think", "messages": [{"role": "bot", "content": "x"}, {"role": "assistant", "content": "y"}]},
            {"id": "l", "mode": "no_think", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y",
                                                         "tool_calls": [{"name": "f", "arguments": "{}"}]}]},
        ]
        for row in bad:
            with self.assertRaises(C.FormatError, msg=row["id"]):
                C.render_row(row)

    def test_length_limit(self):
        long = {"id": "long", "mode": "no_think", "messages": [{"role": "user", "content": "word " * 2100},
                                                               {"role": "assistant", "content": "ok"}]}
        with self.assertRaises(C.FormatError):
            C.render_row(long)
        ids, _ = C.render_row(long, max_tokens=None)
        self.assertGreater(len(ids), 2048)
        row = dict(ROW_THINK, tokens=len(C.render_row(ROW_THINK)[0]))
        C.render_row(row, check_tokens=True)
        with self.assertRaises(C.FormatError):
            C.render_row(dict(row, tokens=row["tokens"] + 1), check_tokens=True)


class Inference(unittest.TestCase):
    def test_prompt_is_the_training_prefix(self):
        """What the model sees at inference = what it was trained on, token for token, up to its answer."""
        for row in ROWS:
            ids, mask = C.render_row(row)
            first = mask.index(1)
            msgs = row["messages"]
            last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            # every assistant turn: the prompt of its history + forced mode equals the rendered prefix
            starts = [i for i in range(1, len(mask)) if mask[i] and not mask[i - 1]]
            turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
            self.assertEqual(len(starts), len(turns))
            self.assertEqual(starts[0], first)
            for k, (s, t) in enumerate(zip(starts, turns)):
                hist = [dict(m) for m in msgs[:t]]
                if row["mode"] == "no_think":
                    for m in hist:
                        m.pop("thinking", None)
                p = C.build_prompt(hist)
                self.assertEqual(ids[:s], p, (row["id"], k))
                pf = C.build_prompt(hist, force=row["mode"])
                self.assertEqual(ids[:s + 1], pf, (row["id"], k))
            self.assertEqual(turns[-1], last)

    def test_prompt_shape(self):
        p = C.build_prompt([{"role": "user", "content": "Hi"}])
        self.assertEqual(p[-len(o("assistant\n")) - 1:], [C.IM_START] + o("assistant\n"))
        self.assertEqual(C.build_prompt([{"role": "user", "content": "Hi"}], force="think")[-1], C.THINK)
        self.assertEqual(C.build_prompt([{"role": "user", "content": "Hi"}], force="no_think")[-1], C.THINK_OFF)
        with self.assertRaises(C.FormatError):
            C.build_prompt([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "x"}])

    def answers(self, row):
        ids, mask = C.render_row(row)
        out, cur = [], []
        for x, m in zip(ids, mask):
            if m:
                cur.append(x)
            elif cur:
                out.append(cur)
                cur = []
        return out

    def test_parse_round_trip(self):
        for row in ROWS:
            msgs = [m for m in row["messages"] if m["role"] == "assistant"]
            for m, ans in zip(msgs, self.answers(row)):
                for forced in (None, row["mode"]):
                    gen = ans[1:] if forced else ans
                    r = C.parse_reply(gen, forced=forced)
                    self.assertEqual(r["mode"], row["mode"])
                    self.assertEqual(r["ended"], "im_end")
                    self.assertEqual(r["unexpected"], [])
                    self.assertEqual(r["thinking_closed"], True if row["mode"] == "think" else None)
                    self.assertEqual(r["thinking"], m.get("thinking") if row["mode"] == "think" else None)
                    self.assertEqual(r["tool_calls"], m.get("tool_calls", []))
                    self.assertEqual(r["no_answer"], bool(m.get("no_answer")))
                    if m.get("no_answer"):
                        self.assertEqual(r["no_answer_reason"], m["content"].strip())
                    self.assertEqual(r["reply"].strip() if m.get("no_answer") else r["reply"], m["content"].strip()
                                     if m.get("no_answer") else m["content"])

    def test_thinking_closed(self):
        r = C.parse_reply(o("let me think") + [C.IM_END], forced="think")      # never closed: no answer at all
        self.assertEqual((r["thinking_closed"], r["thinking"], r["reply"], r["ended"]), (False, "let me think", "", "im_end"))
        r = C.parse_reply(o("hmm") + [C.END_THINK] + o("42") + [C.IM_END], forced="think")
        self.assertEqual((r["thinking_closed"], r["reply"]), (True, "42"))
        r = C.parse_reply([C.THINK_OFF] + o("42") + [C.IM_END])
        self.assertIsNone(r["thinking_closed"])

    def test_parse_messy_output(self):
        r = C.parse_reply([C.THINK] + o("hmm") + [C.IM_START] + o("more"))
        self.assertEqual((r["mode"], r["thinking"], r["ended"]), ("think", "hmmmore", "length"))
        self.assertEqual(r["unexpected"], ["<|im_start|>"])
        r = C.parse_reply([C.THINK_OFF, C.TOOL_CALL] + o('{"name": "f", "arguments": {') + [C.END_TOOL_CALL])
        self.assertEqual(r["ended"], "tool_call")
        self.assertIn("error", r["tool_calls"][0])
        r = C.parse_reply(o("plain text") + [C.IM_END] + o("after"))
        self.assertEqual((r["mode"], r["reply"], r["ended"]), (None, "plain text", "im_end"))
        r = C.parse_reply([C.THINK_OFF] + o("sure ") + [C.NO_ANSWER] + o(" no data") + [C.IM_END])
        self.assertTrue(r["no_answer"])
        self.assertEqual(r["no_answer_reason"], "no data")
        self.assertEqual(r["unexpected"], ["text before <|no_answer|>"])
        # unclosed tool call before <|im_end|> and <|no_answer|> mixed with <|tool_call|> must flag unexpected
        r = C.parse_reply([C.THINK_OFF, C.TOOL_CALL] + o('{"name": "f", "arguments": {}}') + [C.IM_END])
        self.assertIn("unclosed <|tool_call|>", r["unexpected"])
        r = C.parse_reply([C.THINK_OFF, C.NO_ANSWER] + o("nope") + [C.TOOL_CALL] + o('{"name": "f", "arguments": {}}') +
                          [C.END_TOOL_CALL, C.IM_END])
        self.assertIn("<|tool_call|> with <|no_answer|>", r["unexpected"])

    def test_tool_continuation(self):
        """prompt + generated block + tool results + next header = the rendered conversation, token for token."""
        row = ROW_PARALLEL
        ids, mask = C.render_row(row)
        p = C.build_prompt(row["messages"][:2], force="think")
        ans = self.answers(row)[0]
        gen = ans[1:]                                       # after the forced <|think|>
        cont = C.tool_results_continuation(["24 C", "29 C"], force="think")
        full = p + gen + o("\n") + cont
        self.assertEqual(ids[:len(full)], full)


if __name__ == "__main__":
    unittest.main()
