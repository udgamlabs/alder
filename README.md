# Alder-1.6B

A 1.59B-parameter open language model with a 32K context and tool calling.

[Model page](https://udgamlabs.com/models/alder) · [Hugging Face](https://huggingface.co/udgamlabs/alder-1.6b) · [Try it](https://udgamlabs.com/models/alder#try)

Alder was trained **from scratch in the open** by [Udgam Labs](https://udgamlabs.com) (founded by [Jitesh K Prasad](https://jiteshkprasad.com)). Everything for Alder — weights, all 41 intermediate checkpoints, GGUF & MLX quantisations, data-build pipelines, training/post-training/eval/export code, and full reports — is published openly under **Apache-2.0**.

**Want to reproduce Alder end-to-end (or resume from any stage)?** See **[`REPRODUCE.md`](REPRODUCE.md)**.

## Release Links
- **Model Page & In-Browser WebAssembly Runner:** https://udgamlabs.com/models/alder
- **Technical Report (HTML + PDF):** https://udgamlabs.com/research/alder
- **Release Blog Post:** https://udgamlabs.com/blog/alder
- **Live Build Record:** https://udgamlabs.com/live/alder
- **Final Instruct Model (`bf16` + `Q8_0`/`Q4_K_M`):** https://huggingface.co/udgamlabs/alder-1.6b
- **Finished Base Model (`step_012100`, 25.4B tokens):** https://huggingface.co/udgamlabs/alder-1.6b-base
- **GGUF Suite (`F16`, `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `Q3_K_M` + Ollama):** https://huggingface.co/udgamlabs/alder-1.6b-GGUF
- **Apple Silicon MLX (`8-bit` / `4-bit`):** [alder-1.6b-mlx-8bit](https://huggingface.co/udgamlabs/alder-1.6b-mlx-8bit) · [alder-1.6b-mlx-4bit](https://huggingface.co/udgamlabs/alder-1.6b-mlx-4bit)
- **All 41 Intermediate Checkpoints (33 Pre-training + 8 Post-training):** https://huggingface.co/udgamlabs/alder-1.6b-checkpoints

## Repository Layout
- `REPRODUCE.md` & `requirements.txt` — Step-by-step reproduction guide from random weights (or from any public checkpoint) through GGUF/MLX export.
- `pretrain/` — Alder `1.59B` export-clean GPT architecture & pre-training trainer (`nanochat`-derived), `gpt2-ctl16` tokenizer build, full 25.4B pre-training corpus builder (`pretrain/data/`), and `main-trunk` / `main-branch-a` configs & scripts.
- `posttrain/` — Complete post-training stack:
  - `common/` — Shared chat/thinking/tool/decline token contract (`chat_format.py`, `CONTRACT.md`)
  - `data/` — 143.8M-token permissive SFT corpus builder (`build.py`, `sources.py`, `MIX.md`, `decontam_sft.py`, `adapters/`)
  - `longctx/` — `8K → 32K → 64K` staged context extension + zero-leak `cu_seqlens` document masking (`DESIGN.md`, `build_lcdata.py`, `lc_train.py`, `build_sftdata2.py`, `sft2_train.py`)
  - `sft/` — 2K SFT baseline trainer (`sft_train.py`)
  - `rl/` — Dr. GRPO / DAPO verifiable reinforcement learning (`grpo.py`, `rewards.py`, `sampler.py`, `tasks/`)
  - `dpo/` — Two-stage micro-SFT + light DPO preference & identity alignment (`dpo_train.py`, `build_pairs.py`, `eval_identity.py`)
  - `eval/` — Chat evaluation prompt suite (`chat_prompts.json`)
  - `jobs/` — Exact per-stage `job.json`, `CONFIG.md`, `PLAN.md`, and run wrappers (`sftdata1`, `sft1`, `lcdata1`, `lc1`, `sftdata2`, `sft2`, `rl1`, `dpo1`, `dpo2`)
- `eval/` — Step 8 full benchmark suite (`eval_bench.py`, `run_bench.py`) plus measured outputs (`benchmark_report.json`, `CHAT.md`) and base rival checks (`ALDER_BASE_CHECK_2026-11-24.md`, `RIVALS_V3_2026-11-19.md`).
- `export/` — Lossless mathematical converter (`export_hf.py`) from Alder's `GPT` checkpoints to stock `Qwen3ForCausalLM` (`max_abs_logit_diff = 1.43e-4`, zero `trust_remote_code`), Ollama `Modelfile`, and all 6 HF model cards.
- `reports/` — Full transparent build briefs, data ledger, complete technical report (`TECHNICAL_REPORT.md`), and line-by-line compute spend ledger (`SPEND.md`).

## Quick Start
```bash
# Ollama (recommended 8-bit, 1.6 GB, ~79 tok/s on Apple Silicon)
ollama run hf.co/udgamlabs/alder-1.6b-GGUF:Q8_0

# llama.cpp
llama-cli -hf udgamlabs/alder-1.6b-GGUF:Q8_0

# Apple Silicon MLX (85.8 tok/s, 1.79 GB peak RAM)
pip install mlx-lm
python -m mlx_lm generate --model udgamlabs/alder-1.6b-mlx-8bit --prompt "Who are you and how were you trained?" --max-tokens 150 --temp 0.6
```
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_id = "udgamlabs/alder-1.6b"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
```

## Tool calling

Alder reads its tools from the **system message**, not from an API's `tools` field. The shipped chat template does
not render `tools` yet, so a standard OpenAI-style `tools` request reaches the model without any tools, and the model
may then answer from its own guesses. Use the format it was trained on:

1. **Offer tools in the system message:** the line `Tools:`, then one JSON object per line, each
   `{"name", "description", "parameters"}` (the inner `function` object of an OpenAI tool, with `parameters` as JSON Schema).
2. **Read calls from the reply:** each call is `<|tool_call|>{"name": "...", "arguments": {...}}</tool_call>`.
   Keep special tokens when decoding (`skip_special_tokens=False` in transformers), or the markers are stripped.
3. **Send results back** as a `tool` message whose content is the result; the template wraps it in
   `<|tool_response|>…</tool_response>`. Pass the assistant's reply back unchanged as its `content`.

When no tool fits, Alder says so in plain text instead of calling one.

```python
# Any OpenAI-compatible server: llama-server -hf udgamlabs/alder-1.6b-GGUF:Q8_0 --port 8089
import json, re, urllib.request

URL = "http://127.0.0.1:8089/v1/chat/completions"
TOOLS = [{"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]

def system_with_tools(tools, text=""):
    lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    return (text + "\n\n" if text else "") + "Tools:\n" + lines

def chat(messages):
    body = json.dumps({"messages": messages, "temperature": 0.6, "max_tokens": 256}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"]

def tool_calls(text):
    return [json.loads(m) for m in re.findall(r"<\|tool_call\|>(.*?)</tool_call>", text, re.S)]

messages = [{"role": "system", "content": system_with_tools(TOOLS)},
            {"role": "user", "content": "What's the weather in Pune right now?"}]
reply = chat(messages)
calls = tool_calls(reply)            # [{'name': 'get_weather', 'arguments': {'city': 'Pune'}}]
if calls:
    result = {"city": "Pune", "temp_c": 24, "sky": "clear"}     # run the tool yourself
    messages += [{"role": "assistant", "content": reply}, {"role": "tool", "content": json.dumps(result)}]
    print(chat(messages))            # "The current weather in Pune is clear with a temperature of 24°C."
else:
    print(reply)                     # no tool fits: a plain-text answer or decline
```

Tested 28 Nov 2026 on llama-server with the released Q8_0: the weather call was clean 3 of 3 and used the result
correctly; a currency request with only this weather tool was declined 3 of 3. A chat template that renders the
standard `tools` field is planned.

## Benchmarks & Full All-In Cost ($980.28 Across All 173 Runs)
- **Public MC (`Base → Final`, 32,169 test items, 5/6 UP):** `ARC-Easy` `65.15%` (`norm 58.16→60.40%`), `ARC-Challenge` `norm 33.28→35.58%`, `HellaSwag` `norm 51.46→51.53%`, `WinoGrande` `56.75→56.99%`, `MMLU 5-shot` `24.34→26.38%`, `BoolQ` `62.63→59.02%`. Tool-free `GSM8K` `3.34%` (`n=1,319`).
- **904-Item Verifiable RL Held-Out (`sft2 → rl1 → Final`):** mean reward `+0.085 → +0.389 → +0.389`, honest decline accuracy `30.2% → 48.1% → 59.1%`, exact JSON tool calling `95.7%` (`0%` malformed), passage QA `86.0%`, passage decline `93.0%`.
- **32K Long-Context NIAH (chat mode, 5 depths each):** `4K 80%`, `8K 100%`, `16K 60%`, `24K 100%`, `32K 80%` (`84.0%` mean).
- **Direct Model Training & Final Eval (`34` runs): `$702.96`** — Base pre-training `$549.86` (`$444.23` trunk + `$105.63` cooldown) + SFT 1 & data `$6.37` + Long-context 8K→32K→64K `$79.04` + 32K SFT `$35.18` + 400-step RL `$25.55` + Preference/DPO `$5.39` + Final 32K-item benchmarks `$1.57`.
- **R&D, Data Prep, Experiments & Rehearsals (`139` runs): `$277.32`** — 3 full-scale pre-train rehearsals `$97.59` + 46 architecture/lever/speed experiments `$59.58` + 4-way data recipe screening `$48.79` + 6 mid-run LR/cooldown probes `$25.01` + 26 corpus/tokenizer builds `$21.90` + 15 rival/base evals `$17.66` + 34 pool/envpack/smoke checks `$6.79`.
- **All-In Project Grand Total (`173` runs): `$980.28`** (`$19.72` under `$1,000` all-in). See [`reports/SPEND.md`](reports/SPEND.md) for every single run.

## Where it falls short

From the [Alder model page](https://udgamlabs.com/models/alder):

- Not competitive in absolute capability with frontier trillion-token 1.5B–1.7B models (SmolLM2-1.7B, Qwen2.5-1.5B, Qwen3-1.7B train on 433×–1,417× more tokens).
- Pure-text arithmetic without a calculator tool is weak (GSM8K 3.3%); pair Alder with tools or passages where it reaches 73%–95.7%.
- Under greedy decoding (temperature 0), long open-ended explanations can occasionally repeat paragraphs; light sampling (temperature 0.6, repeat penalty 1.08) prevents this.
- No dedicated safety round (1 of 30 unseen identity prompts followed a direct prompt-injection override); add moderation before user-facing deployment. English only.

## License & Citation
Apache-2.0.
```bibtex
@misc{prasad2026alder,
  title={Alder-1.6B: Training a 1.59B Reasoning and Tool-Use Language Model from Scratch in the Open for \$980 All-In},
  author={Prasad, Jitesh K and {Udgam Labs}},
  year={2026},
  url={https://github.com/udgamlabs/alder}
}
```

---

## About Udgam Labs

Udgam Labs is an independent AI research lab. We work from first principles: before we build, we understand why things work, whether we are training a model, fine-tuning one or applying AI to a new problem. Today we build free, open and useful AI models, and we publish them with honest numbers and a plain account of where each one falls short. Udgam (उद्गम) is Sanskrit for origin.

[udgamlabs.com](https://udgamlabs.com)

Udgam Labs · AI research from first principles
