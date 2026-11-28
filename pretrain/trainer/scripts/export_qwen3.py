"""Export a udgam-v1 GPT checkpoint to a native Hugging Face Qwen3ForCausalLM folder (reasoning-core addition, 19 Nov
2026; the mapping is jobs/lmtrain2/EXPORT.md). The result loads in transformers without remote code and converts to
GGUF with llama.cpp's convert_hf_to_gguf.py ("qwen3") and to MLX with mlx-lm.

    python -m scripts.export_qwen3 --checkpoint DIR [--step N] --out HF_DIR [--tokenizer-dir GPT2_TOKENIZER_DIR]

Folds (all exact in real arithmetic; RMSNorm's eps is the only approximation, see `resid` below):
- embedding: ours feeds norm(wte[i]) into the stream; Qwen3 feeds embed[i]  -> embed = RMSNorm(wte) row by row.
- residual scalars: ours scales the stream by lambda_l before block l. With s_l = lambda_1...lambda_l and y = x / s_l,
  every pre-norm input is unchanged (RMSNorm is scale-invariant) and the block outputs enter as output / s_l
  -> o_proj = attn.c_proj / s_l, down_proj = mlp.c_proj / s_l. The final norm is scale-invariant too.
- RoPE: ours rotates (x1, x2) by -theta (y1 = x1 cos + x2 sin), HF by +theta. With P = diag(1, -1) on the halves,
  R(-theta) = P R(theta) P and P is orthogonal, so q.k is unchanged when P is folded into q_proj and k_proj
  (negate the second half of each head's rows). The learned QK-norm scales are per channel and P only flips signs,
  so norm(Pq) * g = P (norm(q) * g).
- QK-norm: ours norm(q) * g before RoPE (--qk-norm-learned) or, without it, norm after RoPE times qk_scale (the same
  thing for a uniform scale) -> q_norm.weight = g (or qk_scale), k_norm likewise.
- every other norm is parameter-free -> weight 1. SwiGLU: c_fc = gate_proj, c_up = up_proj, c_proj = down_proj.
- the head keeps the true vocabulary rows (the 47 padding rows are dropped).
Refused (cannot be exported): value embeddings, smear, backout, x0 blend, logit softcap, the attention gate, relu^2,
sliding windows.
"""
import argparse
import json
import os
import shutil

from nanochat.gpt import checkpoint_config
import torch


def _rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def check_exportable(cfg):
    bad = []
    if cfg.get("value_embeds", "alt") != "none":
        bad.append("value embeddings")
    for k in ("smear", "backout", "x0_blend"):
        if cfg.get(k, True):
            bad.append(k)
    if cfg.get("logit_softcap", 15.0) > 0:
        bad.append("logit softcap")
    if cfg.get("attn_gate", "none") != "none":
        bad.append("attention gate (Qwen3-Next only)")
    if cfg.get("mlp", "relu2") != "swiglu":
        bad.append("relu^2 MLP (Arcee layout has no QK-norm)")
    if set(cfg.get("window_pattern", "L").upper()) != {"L"}:
        bad.append("sliding windows")
    return bad


@torch.no_grad()
def to_qwen3_state(sd, cfg):
    """Our GPT state dict + config dict -> (Qwen3 state dict, Qwen3 config dict). fp32."""
    sd = {k.removeprefix("_orig_mod."): v.float() for k, v in sd.items()}
    L, d, H, Hkv = cfg["n_layer"], cfg["n_embd"], cfg["n_head"], cfg["n_kv_head"]
    hd = d // H
    V = cfg["vocab_size"]
    eps = cfg.get("norm_eps", -1.0)
    if eps < 0:
        raise ValueError("export requires a numeric epsilon verified for the training backend")
    out = {}
    out["model.embed_tokens.weight"] = _rms(sd["transformer.wte.weight"][:V], eps)
    out["lm_head.weight"] = sd["lm_head.weight"][:V]
    out["model.norm.weight"] = torch.ones(d)
    lam = sd["resid_lambdas"]
    # (z) the fold divides by cumulative products of these scalars: a zero or negative one has no Qwen3 equivalent
    assert bool((lam > 0).all()), f"resid_lambdas must all be > 0 to fold into Qwen3 (got min {float(lam.min())})"
    s = 1.0

    def flip_halves(w, nh):        # negate the second half of each head's rows (RoPE sign convention)
        w = w.view(nh, hd, -1).clone()
        w[:, hd // 2:, :] *= -1
        return w.view(nh * hd, -1)
    for i in range(L):
        s = s * float(lam[i])
        p = f"transformer.h.{i}."
        q = f"model.layers.{i}."
        out[q + "self_attn.q_proj.weight"] = flip_halves(sd[p + "attn.c_q.weight"], H)
        out[q + "self_attn.k_proj.weight"] = flip_halves(sd[p + "attn.c_k.weight"], Hkv)
        out[q + "self_attn.v_proj.weight"] = sd[p + "attn.c_v.weight"]
        out[q + "self_attn.o_proj.weight"] = sd[p + "attn.c_proj.weight"] / s
        qs = cfg.get("qk_scale", 1.2)
        out[q + "self_attn.q_norm.weight"] = sd.get(p + "attn.q_gain", torch.full((hd,), qs))
        out[q + "self_attn.k_norm.weight"] = sd.get(p + "attn.k_gain", torch.full((hd,), qs))
        out[q + "mlp.gate_proj.weight"] = sd[p + "mlp.c_fc.weight"]
        out[q + "mlp.up_proj.weight"] = sd[p + "mlp.c_up.weight"]
        out[q + "mlp.down_proj.weight"] = sd[p + "mlp.c_proj.weight"] / s
        out[q + "input_layernorm.weight"] = torch.ones(d)
        out[q + "post_attention_layernorm.weight"] = torch.ones(d)
    hcfg = dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", vocab_size=V, hidden_size=d,
                intermediate_size=sd["transformer.h.0.mlp.c_fc.weight"].shape[0], num_hidden_layers=L,
                num_attention_heads=H, num_key_value_heads=Hkv, head_dim=hd, hidden_act="silu",
                max_position_embeddings=32768, rms_norm_eps=eps,   # (z) the main run's target context (was seq_len x 4)
                rope_theta=float(cfg.get("rope_base", 100000.0)), rope_scaling=None,
                rope_parameters={"rope_type": "default", "rope_theta": float(cfg.get("rope_base", 100000.0))},
                attention_bias=False, attention_dropout=0.0, tie_word_embeddings=False, use_sliding_window=False,
                sliding_window=None, max_window_layers=L, use_cache=True, torch_dtype="float32",
                bos_token_id=None, eos_token_id=None)   # dtype and special ids are set by save_hf (change t)
    return out, hcfg


BOS_NAMES = ("<bos>", "<|bos|>", "<|endoftext|>", "<s>")     # the trainer's order (tokenizer.py), then GPT-2, Llama
EOS_NAMES = ("<eos>", "<|end|>", "<|endoftext|>", "</s>")
GPT2_EOT = 50256
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
                   "added_tokens.json")


def special_token_ids(tokenizer_dir, vocab_size):
    """(bos_id, eos_id, bos_text, eos_text) read from the tokenizer that goes with the model (change t, 19 Nov). With
    no tokenizer folder only GPT-2's vocabulary (50,257: <|endoftext|> = 50256 for both) is assumed; anything else must
    say which tokenizer it used."""
    if not tokenizer_dir:
        if vocab_size == GPT2_EOT + 1:
            return GPT2_EOT, GPT2_EOT, "<|endoftext|>", "<|endoftext|>"
        raise SystemExit(f"vocabulary {vocab_size} is not GPT-2's: pass --tokenizer-dir so BOS/EOS come from it")
    tj = json.load(open(os.path.join(tokenizer_dir, "tokenizer.json")))
    ids = dict(tj.get("model", {}).get("vocab", {}) or {})
    ids.update({t["content"]: t["id"] for t in tj.get("added_tokens", [])})
    tc_path = os.path.join(tokenizer_dir, "tokenizer_config.json")
    tc = json.load(open(tc_path)) if os.path.exists(tc_path) else {}

    def pick(key, names):
        want = tc.get(key)
        want = want.get("content") if isinstance(want, dict) else want
        for name in ([want] if want else []) + list(names):
            if name in ids:
                return ids[name], name
        raise SystemExit(f"no {key} in {tokenizer_dir} (looked for {[want] + list(names)})")
    (b, bt), (e, et) = pick("bos_token", BOS_NAMES), pick("eos_token", EOS_NAMES)
    n = max(ids.values()) + 1
    if n != vocab_size:   # (z) exact: the exported head has one row per tokenizer id (e.g. 50,273 for gpt2-ctl16)
        raise SystemExit(f"tokenizer has {n} ids but the model {vocab_size}: wrong --tokenizer-dir?")
    return b, e, bt, et


def save_hf(out, hcfg, out_dir, tokenizer_dir=None, dtype=torch.float32):
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    save_file({k: v.to(dtype).contiguous() for k, v in out.items()}, os.path.join(out_dir, "model.safetensors"),
              metadata={"format": "pt"})
    # change (t): the config states the dtype actually saved and the special ids of the tokenizer actually shipped
    bos, eos, bos_t, eos_t = special_token_ids(tokenizer_dir, hcfg["vocab_size"])
    dname = str(dtype).removeprefix("torch.")
    hcfg = dict(hcfg, torch_dtype=dname, dtype=dname, bos_token_id=bos, eos_token_id=eos)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(hcfg, f, indent=1)
    with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
        json.dump(dict(bos_token_id=bos, eos_token_id=eos), f, indent=1)
    if tokenizer_dir:
        for fn in os.listdir(tokenizer_dir):
            if fn in TOKENIZER_FILES or fn.endswith(".model"):
                shutil.copy(os.path.join(tokenizer_dir, fn), out_dir)
        tc_path = os.path.join(out_dir, "tokenizer_config.json")
        tc = json.load(open(tc_path)) if os.path.exists(tc_path) else {}
        # Without an explicit class, transformers 5 picks the tokenizer by model_type (Qwen2Tokenizer for "qwen3"),
        # which rebuilds the split rule with Qwen's (single digits): GPT-2 text then gets other ids than the trainer's
        # tiktoken in transformers and MLX, and llama.cpp's converter cannot name the pre-tokenizer [MEASURED 19 Nov,
        # 4/10 test texts]. The tokenizer.json we ship is the trainer's, so it is loaded as is.
        tc["tokenizer_class"] = "PreTrainedTokenizerFast"
        tc.setdefault("bos_token", bos_t)
        tc.setdefault("eos_token", eos_t)
        tc.setdefault("model_max_length", hcfg["max_position_embeddings"])
        with open(tc_path, "w") as f:
            json.dump(tc, f, indent=1)
    return hcfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--step", type=int, default=-1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer-dir", required=True, help="the tokenizer shipped with the model (gpt2-ctl16: scripts/make_hf_tokenizer.py)")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--norm-eps", type=float, help="measured backend epsilon for a runtime-default checkpoint")
    a = ap.parse_args()
    import glob
    step = a.step if a.step >= 0 else max(int(os.path.basename(p)[6:12]) for p in glob.glob(os.path.join(a.checkpoint, "model_*.pt")))
    sd = torch.load(os.path.join(a.checkpoint, f"model_{step:06d}.pt"), map_location="cpu")
    with open(os.path.join(a.checkpoint, f"meta_{step:06d}.json")) as stream:
        meta = json.load(stream)
    cfg = checkpoint_config(meta)
    if a.norm_eps is not None:
        import math
        if cfg.get("norm_eps", -1) >= 0 or not math.isfinite(a.norm_eps) or a.norm_eps <= 0:
            ap.error("--norm-eps requires runtime-default metadata and a positive finite epsilon")
        cfg["norm_eps"] = a.norm_eps
    bad = check_exportable(cfg)
    if bad:
        raise SystemExit(f"not exportable to Qwen3: {', '.join(bad)} (jobs/lmtrain2/EXPORT.md)")
    out, hcfg = to_qwen3_state(sd, cfg)
    save_hf(out, hcfg, a.out, a.tokenizer_dir, getattr(torch, a.dtype))
    print(f"wrote {a.out} (step {step}, {sum(v.numel() for v in out.values()):,} parameters)")


if __name__ == "__main__":
    main()
