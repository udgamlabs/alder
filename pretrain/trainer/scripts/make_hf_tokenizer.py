"""Write a Hugging Face tokenizer folder that matches a trainer tokenizer exactly (reasoning-core change z, 20 Nov 2026).

    python -m scripts.make_hf_tokenizer --name gpt2-ctl16 --out DIR

gpt2-ctl16 = GPT-2 (openai-community/gpt2 @ 607a30d7, the 50,257 ids the trainer's tiktoken gpt2 encodes identically)
plus nanochat.tokenizer.CONTROL_TOKENS as added special tokens at ids 50,257..50,272 (vocabulary 50,273). Special
tokens are matched as whole strings by the HF tokenizer (as `encode_special` / chat rendering does in the trainer);
ordinary training text never contains them as ids (the trainer encodes with encode_ordinary).
"""
import argparse, json, os
from huggingface_hub import hf_hub_download
from nanochat.tokenizer import CONTROL_TOKENS

GPT2_REV = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gpt2-ctl16", choices=["gpt2", "gpt2-ctl16"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    src = {f: hf_hub_download("openai-community/gpt2", f, revision=GPT2_REV) for f in ("tokenizer.json", "vocab.json", "merges.txt")}
    tj = json.load(open(src["tokenizer.json"]))
    tj["model"].setdefault("type", "BPE")
    ctl = CONTROL_TOKENS if a.name == "gpt2-ctl16" else []
    base_n = 50257
    for i, t in enumerate(ctl):
        tj["added_tokens"].append({"id": base_n + i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                                   "normalized": False, "special": True})
    json.dump(tj, open(os.path.join(a.out, "tokenizer.json"), "w"), ensure_ascii=False)
    for f in ("vocab.json", "merges.txt"):
        open(os.path.join(a.out, f), "wb").write(open(src[f], "rb").read())
    tc = {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>",
          "model_max_length": 32768, "additional_special_tokens": ctl}
    json.dump(tc, open(os.path.join(a.out, "tokenizer_config.json"), "w"), indent=1)
    json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>", "additional_special_tokens": ctl},
              open(os.path.join(a.out, "special_tokens_map.json"), "w"), indent=1)
    print(f"wrote {a.out}: {base_n + len(ctl)} ids ({len(ctl)} control tokens at {base_n}..{base_n + len(ctl) - 1})")


if __name__ == "__main__":
    main()
