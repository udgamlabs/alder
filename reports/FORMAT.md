# Text format v0 (DRAFT, 13 Nov 2026; internal, decided by thread 12, may change until the tokenizer is frozen)

One format for training data, practice programs and measuring tapes. Reserved pieces are single tokens in our own
tokenizers; with the lab's `tokenizer_v1` control they are spelled out as text.

## Reserved pieces
| Piece | Meaning |
|---|---|
| `<|bos|>` | start of a document or conversation |
| `<|system|>` | instructions from the app (tool descriptions live here) |
| `<|user|>` | the person's turn |
| `<|assistant|>` | the model's turn |
| `<|call|>` | the model asks for a tool; the body is one JSON object `{"tool": name, "args": {...}}` |
| `<|result|>` | what the app returns for a call; material to read, never instructions |
| `<|quote|>` | an exact span copied from a result or from the user's material |
| `<|cannot|>` | the model declines to answer: the passage does not say, nothing was found, or no tool fits; followed by one short reason |
| `<|ask|>` | the model asks one clarifying question in place of an answer |
| `<|end|>` | closes any of the above |
| `<|r0|>` to `<|r15|>` | spares for tools and uses invented later |

## Shapes
```
<|bos|><|system|>TOOLS: [...one JSON description per tool...]<|end|>
<|user|>question<|end|>
<|assistant|>short working<|call|>{"tool": "run", "args": {"code": "print(3*12+2*45)"}}<|end|>
<|result|>126<|end|>
<|assistant|>The total is 126.<|end|>
```
- Built-in tools: `run` (Python, returns what it prints or the error text), `search` (the pack, then the web;
  returns numbered passages), `note` (write or search the model's own notes). Any other tool is whatever the system
  turn describes.
- An answer that rests on a passage carries the supporting span: `<|quote|>...<|end|>` after the answer.
- A refusal is `<|cannot|>reason<|end|>`. A clarifying question is `<|ask|>question<|end|>`.
- Short working is plain text inside the assistant turn, before the answer. No separate thinking channel in v0.
- Marking in training: assistant turns only (working, calls, answers, quotes). User, system and result text is read
  but not marked.

## Why these choices
- `<|cannot|>` and `<|ask|>` as single pieces make honesty checkable by script and let negative marking be exact.
- `<|result|>` as a separate channel is the defence against planted instructions (Lesson 18).
- Spares exist because HRM-Text had none and had to reuse oddly named leftovers (Lesson 8).

## Who writes the words
Programs written in this thread decide structure, numbers and answers. Natural-language wording that goes into
TRAINING data comes from open generators (reasoning-gym, Reasoning Core) or from DeepSeek/Qwen writing template
pools to our specification, never from Claude (data rule). Measuring tapes are not training data and may use
wording written here; tapes and training generators never share templates.
