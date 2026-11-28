# Alder post-training: the shared contract (v1.2, 26 Nov 2026)

Owner: the $1,000-model thread (coordinator). Every helper builds against this file. Only the coordinator changes it;
a helper that finds a problem writes it in its report instead of working around it.

Founder's go, 26 Nov 2026 about 17:30 IST, in the $1,000-model thread: "please start right now ... You can use
multiple agents, but get to SFT today itself and we will do RL tomorrow" (route A of the readiness check:
`reasoning-core/docs/POSTTRAIN_READINESS_2026-11-26.md`): post-training starts from the finished base, in this order:
SFT, then RL with checkable answers, then a small preference step, then chat-format tests and export.

## 1. Tokens and the chat format (exact)

Tokenizer `gpt2-ctl16`: GPT-2 (`tiktoken` "gpt2", ids 0 to 50,256, BOS = `<|endoftext|>` = 50,256) plus 16 control
tokens at 50,257 to 50,272 in this order (source of truth: `jobs/main-trunk/trainer/nanochat/tokenizer.py:269-288`):

| id | token | id | token |
|---:|---|---:|---|
| 50,257 | `<|im_start|>` | 50,265 | `</tool_response>` |
| 50,258 | `<|im_end|>` | 50,266 | `<|cite|>` (unused in v1) |
| 50,259 | `<|think|>` | 50,267 | `</cite>` (unused in v1) |
| 50,260 | `</think>` | 50,268 | `<|no_answer|>` |
| 50,261 | `<|think_off|>` | 50,269 to 50,272 | `<|reserved_0|>` to `<|reserved_3|>` (unused) |
| 50,262 | `<|tool_call|>` | | |
| 50,263 | `</tool_call>` | | |
| 50,264 | `<|tool_response|>` | | |

Text is encoded with `encode_ordinary` (so text can never produce a control token); control tokens only with
`encode_special`. None of the 16 control tokens appeared in pretraining (readiness check, item 4): SFT teaches them.

A conversation renders as (`"\n"` is one newline; `{...}` is text):

```
BOS
<|im_start|>"system\n"{system}<|im_end|>"\n"                      (optional)
<|im_start|>"user\n"{user}<|im_end|>"\n"
<|im_start|>"assistant\n" ANSWER <|im_end|>"\n"
<|im_start|>"tool\n"<|tool_response|>{result}</tool_response><|im_end|>"\n"   (after a tool call)
... further user / assistant / tool blocks ...
```

`ANSWER` is one of:
- think mode: `<|think|>{thinking}</think>{reply}`
- no-think mode: `<|think_off|>{reply}`

`{reply}` is plain text, and may contain:
- one or more tool calls: `<|tool_call|>{"name": "...", "arguments": {...}}</tool_call>` (compact JSON);
- a decline, when the question cannot be answered from what is given: `<|no_answer|>{short reason}` and nothing else.

Tools on offer go in the system message as text: `Tools:` then one JSON object per line
(`{"name": ..., "description": ..., "parameters": {...}}`).

**What is trained (loss mask):** only assistant blocks: every token after `<|im_start|>assistant\n` up to and
including that block's `<|im_end|>`. System, user and tool blocks, and the newline after `<|im_end|>`, are not trained.

**Inference:** the prompt ends with `<|im_start|>assistant\n`; the caller may force `<|think|>` or `<|think_off|>` as
the first token to choose the mode. Stop at `<|im_end|>`, or at `</tool_call>` to run a tool and continue.
To continue after a tool call (v1.2): append `<|im_end|>` and `"\n"` after `</tool_call>` (training always has them
there), then the tool block `<|im_start|>"tool\n"<|tool_response|>{result}</tool_response><|im_end|>"\n"`, then
`<|im_start|>assistant\n`; `chat_format.tool_results_continuation` builds exactly this. Appending the tool block
straight after `</tool_call>` gives the model a context it was never trained on (independent review, 26 Nov).

**Open-answer test mapping (evaluation only, documented with every result):** `<|no_answer|>reason` is read as
`CANNOT: reason`; each `<|tool_call|>{...}</tool_call>` is read as the tape's call line; thinking is dropped before
scoring. Report scores with and without this mapping. Training data never copies the tapes' own reply protocol
(`CANNOT:`, `CALL`, `QUOTE`, `Answer:` lines): that would tilt the data toward our own test.

### 1a. Clarifications (v1.1, 26 Nov 2026 evening; taken from the shared renderer as built and tested)
- Tool-call JSON is written as `json.dumps` writes it by default: a space after `:` and after `,`
  (`{"name": "get_weather", "arguments": {"city": "Pune"}}`). "Compact" in section 1 means no newlines or indentation.
- In an assistant message, its text comes first, then its tool calls.
- In a think-mode row, every assistant message carries a `thinking` string (it may be empty).
- Tools in the system message: `Tools:` then one JSON object per line; any other system text comes before it,
  followed by one blank line.
- `parse_reply()` also returns `thinking_closed` (true only if `</think>` was seen); format checks must require it in
  think mode, plus a real answer (non-empty text, a valid tool call, or a decline with a reason).
- The renderer is `posttrain/common/chat_format.py`; its SHA-256 at this version is
  `57d5823c4a8a222b7af0ef3e4bf6dd9203140dc2ae98669161a1aa9966895728`. Jobs that pin it re-stage when it changes.

### 1b. Changes in v1.2 (26 Nov 2026, after the independent API review of the SFT code; the renderer is unchanged)
- Tool continuation spelled out under **Inference** above.
- **Think mode teaches real thinking.** Data rows may still carry empty `thinking` strings (section 1a), but the SFT
  reader (`posttrain/sft/data.py`, `think_policy`) trains a think-mode row with no thinking text in any assistant
  message as a no-think row, and in a think-mode row with some thinking leaves the empty-thinking assistant messages
  untrained (kept as context). In the data preflight 34% of think-mode assistant turns had empty thinking, all from
  our own practice and decline generators. RL and evaluation helpers: a think-mode reply with empty thinking is
  well formed but should not be rewarded for that; `sft_train.check_sample` records it as the content check `thought`.
- JSONL readers split rows on `"\n"` only: `str.splitlines()` also breaks at U+2028, U+2029 and U+0085, which
  `json.dumps(..., ensure_ascii=False)` writes raw inside strings.

### 1c. Changes in v1.3 (26 Nov 2026, after the end-to-end forensic audit)
- `parse_reply()` in `posttrain/common/chat_format.py` now records `"unclosed <|tool_call|>"` in `unexpected` when a
  tool call is not closed by `</tool_call>`, and `"<|tool_call|> with <|no_answer|>"` when a decline is combined with
  a tool call.
- Updated `posttrain/common/chat_format.py` SHA-256:
  `f7cc0d5f121b8cebd51fe9c7ac034d1efb1459c46734b38657af2c615a488d48`. All post-training jobs re-stage against this version.

## 2. SFT data rows

JSONL shards, zstd-compressed, one conversation per line:

```json
{"id": "...", "source": "dataset or generator, with revision", "license": "SPDX id or name",
 "generator": "who wrote the assistant text (model name, 'human' or our generator)",
 "mode": "think" | "no_think",
 "messages": [{"role": "system" | "user" | "assistant" | "tool", "content": "...",
               "thinking": "... (assistant, think mode only)",
               "tool_calls": [{"name": "...", "arguments": {...}}],
               "no_answer": true}],
 "tags": ["math", "code", "science", "tools", "chat", "decline", "multi_turn", ...],
 "tokens": 1234}
```

Rules:
- Rendered length (section 1, with BOS) at most 2,048 tokens. Longer conversations are dropped, never cut.
- Allowed writers of assistant text: humans; open models released under Apache-2.0 or MIT (Qwen, DeepSeek and others
  with such licences); our own generators. Barred: outputs of OpenAI, Anthropic, Google, xAI, Cursor or Llama-licence
  models, and any source whose terms forbid training. A licence and a generator on every row.
- Decontaminated against the open-answer tapes (v1 to v3 items) and the five-subject panel, with the method recorded.
- Secret scan before upload; nothing private in rows.
- A held-out validation split of 1 to 2 per cent.
- Output: private R2 under `launchkit/runs/sftdata1/save/a<N>/out/` with `manifest.json` (files, bytes, SHA-256,
  rows, rendered tokens by tag and by mode, licences, generators). Never public.

## 3. Checkpoints

- Start: the finished base, update 12,100:
  `launchkit/runs/main-branch-a/save/ckpt/gen_012100_18eaaf848ec18e219b9633570f0044fd/model_012100.pt` and
  `meta_012100.json` (sizes and SHA-256 in that folder's `ready.json`). Fresh optimizer.
- Every post-training run saves step-numbered weights through the kit to private R2 and private HF; nothing is pruned
  or overwritten (keep list). When private HF would pass the job's `hf_private_limit_gb`, the second copy goes to R2
  instead (founder, 24 Nov); never raise the limit silently.

## 4. Money and approvals

- Training money left: $450.14 of the $1,000 (route A: SFT about $25 to $45, RL $60 to $115, preference $10, the rest
  in reserve).
- Test runs: up to $40 outside the $1,000 (founder, 26 Nov). A run of $5 or less inside it may go under the standing
  rule once its config, objective and success test are written in its job folder. Anything above goes to the founder
  with the exact config, expected cost and ceiling.
- Helpers never approve or launch paid runs. The coordinator does, and logs each one in SPEND and the registry.

## 5. Folders, one owner each

| Folder | Owner |
|---|---|
| `posttrain/common/` (the chat renderer `chat_format.py` and its tests) | SFT trainer helper |
| `posttrain/sft/`, `jobs/sft1/` | SFT trainer helper |
| `posttrain/data/`, `jobs/sftdata1/` | SFT data helper |
| `posttrain/eval/`, `jobs/aldereval2/` | chat evaluation helper |
| `posttrain/rl/`, `jobs/rl1/` | RL helper |

Until `posttrain/common/chat_format.py` lands, write against section 1 exactly and switch to the shared module when it
exists. The frozen trainer `jobs/main-trunk/trainer/` is copied into job folders by their stage scripts and never
edited in place.

## 6. Timing (founder: SFT today, RL tomorrow)

SFT trainer and SFT data ready for a paid one-card preflight by about 21:30 IST on 26 Nov; the SFT run tonight; the
chat-format test of its result tomorrow morning; RL tomorrow.
