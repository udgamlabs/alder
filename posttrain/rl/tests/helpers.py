"""Shared test setup: import paths, the GPT-2 BPE cache, and a tiny model in Alder's shape.

The tests run on the Mac CPU with a small random model of the same code path (the frozen trainer's GPT, gpt2-ctl16
vocabulary, GQA, SwiGLU); nothing here touches real weights, storage or a GPU."""
import os
import re
import sys
from pathlib import Path

RL = Path(__file__).resolve().parents[1]
CORE = RL.parents[1]                                     # reasoning-core/
TRAINER = Path(os.environ.get("RL_TRAINER_DIR", CORE / "jobs/main-trunk/trainer"))
COMMON = Path(os.environ.get("RL_COMMON_DIR", CORE / "posttrain/common"))
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CORE / "jobs/main-trunk/tiktoken"))
os.environ.setdefault("NANOCHAT_TOKENIZER", "gpt2-ctl16")
os.environ.setdefault("NANOCHAT_DTYPE", "float32")
for p in (RL.parent, COMMON, TRAINER):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import chat_format as cf  # noqa: E402

_CTL = re.compile("(" + "|".join(re.escape(t) for t in cf.CONTROL_TOKENS + ["<|endoftext|>"]) + ")")


def ids(text):
    """Text with control tokens spelled out -> ids (control tokens by id, the rest with encode_ordinary)."""
    out = []
    for part in _CTL.split(text):
        if not part:
            continue
        out.extend([cf.BOS] if part == "<|endoftext|>" else [cf.ID[part]] if part in cf.ID else cf.ENC.encode_ordinary(part))
    return out


def tiny_config(**kw):
    from nanochat.gpt import GPTConfig
    base = dict(sequence_len=256, vocab_size=cf.VOCAB, n_layer=2, n_head=6, n_kv_head=2, n_embd=48, window_pattern="L",
                rope_base=100000.0, norm_eps=1e-6, qk_scale=1.2, smear=False, backout=False, x0_blend=False, mlp="swiglu",
                qk_norm_learned=False, attn_gate="none", value_embeds="none", logit_softcap=0.0)
    base.update(kw)
    return GPTConfig(**base)


def tiny_model(seed=0, scale=0.3, **kw):
    import torch
    from nanochat.gpt import GPT
    torch.manual_seed(seed)
    m = GPT(tiny_config(**kw))
    m.init_weights()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, scale) if p.dim() >= 2 else p.uniform_(0.8, 1.2)
    return m


def save_tiny(m, folder, step, extra_meta=None):
    """Saved like a kit checkpoint: <folder>/model_<step>.pt (fp32 state dict) + meta_<step>.json."""
    import json
    import torch
    from dataclasses import asdict
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.float() for k, v in m.state_dict().items()}, folder / f"model_{step:06d}.pt")
    meta = dict(step=step, model_config=asdict(m.config), norm_eps_in_force=m.config.norm_eps)
    meta.update(extra_meta or {})
    (folder / f"meta_{step:06d}.json").write_text(json.dumps(meta))
    return folder
