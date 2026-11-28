# posttrain/eval: Alder's chat-format evaluation (26 Nov 2026)

Owner: the chat evaluation helper (posttrain/CONTRACT.md section 5). Run by `jobs/aldereval2` (CONFIG.md, PLAN.md there).
Labels: [MEASURED] our runs; [ESTIMATE] projections; [EXPLORATION] options.

## What it measures
1. **The panel gate** on the finished base (update 12,100): the trainer's own bits-per-byte rule must give 0.6720 and the
   five subjects within 0.001 again, or nothing else counts (proves the loader, the code copy and the machine).
2. **Panel drift** of each SFT state (bits per byte on the same 12 held-out files; no gate). Chat tuning costs some
   bits per byte (Laghu chat +0.19, Gargi chat +0.08 over their bases [MEASURED 23 Nov]); a large rise is a warning sign.
3. **Tapes v3 in chat format**, the same 5,800 items, worked examples, limits and frozen scorer as the base check and as
   Laghu's and Gargi's chat runs: thinking off on every item, thinking on (512-token budget) on a fixed subset.
4. **36 chat prompts** for the founder to read (`chat_prompts.json`), both modes, greedy and sampled.
5. **Paired against the base** on the same items (`compare.py`): who got which item right, with a sign test.

## How a tape item becomes a chat (run_chat_v3.py)
```
BOS <|im_start|>system\n {tape rules + 3 worked examples} <|im_end|>\n     same text Laghu/Gargi chat got
    <|im_start|>user\n {the item's messages ...} <|im_end|>\n                earlier assistant turns: no-think answers
    <|im_start|>assistant\n <|think_off|>   or   <|think|>                   the mode is forced
                         model writes ... <|im_end|>
```
Rendered by `posttrain/common/chat_format.py` (the shared renderer). Reply limits as the base check: 256 new tokens
(400 on code_write); thinking has its own budget, cut by writing `</think>` for the model when it runs out, and always
small enough that prompt + thinking + reply fits 2,048. Greedy. tool_steps runs the frozen 8-turn loop with the tool
results returned as `<|im_start|>tool\n<|tool_response|>{json}</tool_response><|im_end|>` after a native call, or as the
tape's own "Result of the call:" user turn after a call written as the tape's text line.

## The mapping (mapping.py; contract section 1, evaluation only)
| The model writes | WITH the mapping, the scorer reads | WITHOUT the mapping |
|---|---|---|
| `<|think|>...</think>` | dropped | dropped |
| `<|no_answer|>reason` | `CANNOT: reason` (a decline) | `reason` (an answer) |
| `<|tool_call|>{"name": N, "arguments": A}</tool_call>` | `CALL {"tool": N, "args": A}` (a call) | the JSON as text |
| other control tokens | removed | removed |
| plain text, incl. its own `CANNOT:` / `CALL` / `Answer:` lines | as written | as written |

Both readings of every reply are saved and scored. `mapping.read_reply(ids, forced)` works on token ids (exact);
`mapping.read_text(text, forced)` on strings with control tokens spelled out (for RL logs). The RL helper may import
`mapping` and `chatgen` (they need only `chat_format`, torch and the frozen rc/ code); never copy the tapes' reply
protocol into training data.

## Files
`run_chat_v3.py` tapes runner · `chatgen.py` batched generation with the think budget and stops · `mapping.py` the
mapping · `run_chat_prompts.py` + `chat_prompts.json` the reading prompts · `compare.py` paired comparison ·
`plain_v3.py` an SFT state in the base check's plain form (optional arm) · `tests/test_chat.py` CPU tests.

## Tests (Mac, CPU, 26 Nov) [MEASURED]
`CUDA_VISIBLE_DEVICES= python -m unittest discover -s posttrain/eval/tests` after `sh jobs/aldereval2/stage.sh`:
15 of 15 pass (1 s). Mapping rules; cached generation = a full forward with the same forced `</think>`; left-padded
batch = one row at a time; every stop reason; the think budget; padding ids never chosen; seeded sampling independent
of the batch; tool_steps with a scripted perfect policy: native calls right WITH the mapping and ended WITHOUT it, text
calls right in both, a native decline read as CANNOT, think mode.
