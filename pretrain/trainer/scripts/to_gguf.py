"""Convert an exported Qwen3 folder (scripts/export_qwen3.py) to GGUF with llama.cpp's own converter, unchanged
(reasoning-core addition, 19 Nov 2026, Stage 1.2d).

    python -m scripts.to_gguf HF_DIR OUT.gguf --convert LLAMA_CPP/convert_hf_to_gguf.py [--outtype f32|f16|bf16|q8_0]
                              [--pre NAME]

Why a wrapper: llama.cpp names the pre-tokenizer (the text-splitting rule before BPE) by hashing how the tokenizer
encodes one fixed string, and refuses a tokenizer whose hash it does not list. Two of ours are not listed:
- GPT-2 saved by transformers 5.x hashes differently from the entry llama.cpp recorded, although the splitting rule
  is GPT-2's own (ByteLevel with its built-in regex). We check that rule in tokenizer.json and write "gpt-2".
- our superword tokenizers (T2, T2b2) split with their own multi-word regex, which llama.cpp does not implement.
  There is no correct name; the wrapper refuses unless --pre names a stand-in, and then llama.cpp will split raw text
  differently from transformers and MLX (ids fed directly are unaffected). jobs/lmtrain2/test_export.py measures how
  often.
"""
import argparse
import importlib.util
import json
import os
import sys


def pre_rule(hf_dir):
    """'gpt-2' when tokenizer.json splits exactly as GPT-2 does, else None."""
    j = json.load(open(os.path.join(hf_dir, "tokenizer.json")))
    pt = j.get("pre_tokenizer") or {}
    if pt.get("type") == "ByteLevel" and pt.get("use_regex", True) and not j.get("normalizer"):
        return "gpt-2"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("outfile")
    ap.add_argument("--convert", required=True, help="llama.cpp's convert_hf_to_gguf.py")
    ap.add_argument("--outtype", default="f32")
    ap.add_argument("--pre", default="", help="stand-in pre-tokenizer name when ours is not llama.cpp's (see above)")
    a = ap.parse_args()
    conv_dir = os.path.dirname(os.path.abspath(a.convert))
    sys.path.insert(0, conv_dir)
    gguf_py = os.path.join(conv_dir, "gguf-py")
    if os.path.isdir(gguf_py):
        sys.path.insert(0, gguf_py)
    spec = importlib.util.spec_from_file_location("convert_hf_to_gguf", a.convert)
    conv = importlib.util.module_from_spec(spec)
    sys.modules["convert_hf_to_gguf"] = conv
    spec.loader.exec_module(conv)
    base = getattr(conv, "TextModel", None)
    if base is None:   # newer layouts keep the classes in conversion/base.py
        from conversion.base import TextModel as base   # noqa: N813
    orig = base.get_vocab_base_pre

    def get_vocab_base_pre(self, tokenizer):
        try:
            return orig(self, tokenizer)
        except NotImplementedError:
            name = pre_rule(a.hf_dir)
            if name:
                print(f"to_gguf: tokenizer splits exactly as GPT-2; writing pre-tokenizer '{name}'", file=sys.stderr)
                return name
            if a.pre:
                print(f"to_gguf: WARNING pre-tokenizer not implemented in llama.cpp; stand-in '{a.pre}' (raw-text "
                      f"tokenisation will differ from transformers)", file=sys.stderr)
                return a.pre
            raise SystemExit("to_gguf: llama.cpp has no pre-tokenizer for this tokenizer; pass --pre NAME only if a "
                             "stand-in is acceptable (see the module docstring)")
    base.get_vocab_base_pre = get_vocab_base_pre
    sys.argv = [a.convert, a.hf_dir, "--outfile", a.outfile, "--outtype", a.outtype]
    conv.main()


if __name__ == "__main__":
    main()
