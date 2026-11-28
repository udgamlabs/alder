"""Lossless export of Alder (1.59B, udgam-v1 export-clean GPT) to native Hugging Face Qwen3ForCausalLM + tokenizer.

Mathematical equivalence (zero approximation, zero trust_remote_code, native transformers / vLLM / llama.cpp / Ollama):
  1. Pre-embedding RMSNorm (`norm(wte(idx))`): folded row-wise into `model.embed_tokens.weight`.
  2. Per-layer `resid_lambdas[i]` (> 0): define cumulative product P_0 = 1, P_{i+1} = lambda_i * P_i.
     Since RMSNorm(c * x) == RMSNorm(x) for c > 0, scaling `o_proj.weight /= P_{i+1}` and `down_proj.weight /= P_{i+1}`
     converts `x_{i+1} = lambda_i * x_i + attn + mlp` identically into standard `z_{i+1} = z_i + attn' + mlp'`,
     and final `RMSNorm(x_L) == RMSNorm(z_L)` so `lm_head` is unchanged.
  3. Conjugate RoPE (`-sin` in Alder vs `+sin` in HF Qwen3): negating the second half of every head (`d/2 .. d-1`)
     in `q_proj.weight` and `k_proj.weight` flips x2 -> -x2, making Q·K attention scores bit-for-bit identical!
  4. QK-Norm (`norm(RoPE(q)) * qk_scale`): because RoPE is orthogonal, `RoPE(norm(q) * qk_scale) == norm(RoPE(q)) * qk_scale`
     identically -> `q_norm.weight = ones(head_dim) * qk_scale`, `k_norm.weight = ones(head_dim) * qk_scale`.
  5. Parameterless RMSNorms -> `weight = ones(hidden_size)` for all layernorms.
  6. Tokenizer `gpt2-ctl16`: standard GPT-2 BPE (50,257) + 16 control tokens (50,257..50,272) with exact Jinja
     `chat_template` matching `posttrain/common/chat_format.py`.

Built-in verification: compares native `Qwen3ForCausalLM` logits against Alder's `GPT` on test sequences and asserts
max abs diff < 1e-3 in fp32 (and exact argmax match)!
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

HERE = Path(__file__).resolve().parent
CORE = HERE.parent
for p in (CORE / "posttrain/common", CORE / "jobs/main-trunk/trainer", CORE / "posttrain/rl"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import chat_format as cf  # noqa: E402

# Exact Jinja chat_template matching posttrain/common/chat_format.py (think & no_think modes, tool calls & tool responses)
ALDER_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "<|im_start|>system\n{{ message['content'] }}<|im_end|>\n"
    "{% elif message['role'] == 'user' %}"
    "<|im_start|>user\n{{ message['content'] }}<|im_end|>\n"
    "{% elif message['role'] == 'tool' %}"
    "<|im_start|>tool\n<|tool_response|>{{ message['content'] }}</tool_response><|im_end|>\n"
    "{% elif message['role'] == 'assistant' %}"
    "<|im_start|>assistant\n"
    "{% if message.get('thinking') is string %}"
    "<|think|>{{ message['thinking'] }}</think>"
    "{% else %}"
    "<|think_off|>"
    "{% endif %}"
    "{% if message.get('no_answer') %}"
    "<|no_answer|>{{ message.get('content', '') }}"
    "{% else %}"
    "{{ message.get('content', '') }}"
    "{% for tc in message.get('tool_calls', []) %}"
    "<|tool_call|>{{ tc | tojson }}</tool_call>"
    "{% endfor %}"
    "{% endif %}"
    "<|im_end|>\n"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking %}"
    "<|think|>"
    "{% else %}"
    "<|think_off|>"
    "{% endif %}"
    "{% endif %}"
)


def _negate_rope_second_half(weight, n_heads, head_dim):
    """Negate second half of each head in (n_heads * head_dim, hidden) to convert Alder -sin RoPE to HF +sin RoPE."""
    w = weight.clone().view(n_heads, head_dim, -1)
    w[:, head_dim // 2:, :] *= -1.0
    return w.view_as(weight)


def convert_state_dict(sd, cfg):
    """Convert Alder GPT state_dict (fp32) to native HF Qwen3ForCausalLM state_dict + Qwen3Config."""
    assert not cfg["smear"] and not cfg["backout"] and not cfg["x0_blend"], "export requires smear=backout=x0_blend=False"
    assert cfg["mlp"] == "swiglu" and cfg["value_embeds"] == "none" and cfg["attn_gate"] == "none"
    assert float(cfg.get("logit_softcap", 0.0)) == 0.0 and cfg.get("window_pattern", "L") == "L"

    n_layer = int(cfg["n_layer"])
    n_head = int(cfg["n_head"])
    n_kv = int(cfg["n_kv_head"])
    n_embd = int(cfg["n_embd"])
    head_dim = n_embd // n_head
    vocab = int(cfg["vocab_size"])  # 50273 (crop padded 50304 rows cleanly!)
    eps = float(cfg["norm_eps"]) if float(cfg.get("norm_eps", -1)) > 0 else 1e-6
    qk_scale = float(cfg.get("qk_scale", 1.2))
    hidden = int(cfg.get("mlp_hidden", 0)) or -(-(8 * n_embd // 3) // 128) * 128

    resid = sd["resid_lambdas"].float()
    assert torch.all(resid > 0).item(), f"resid_lambdas must be positive, got min={resid.min().item()}"

    # 1. Pre-fold initial RMSNorm into embed_tokens (cropped to real vocab_size=50273)
    wte = sd["transformer.wte.weight"][:vocab].float()
    wte_normed = F.rms_norm(wte, (n_embd,), eps=eps)

    hf_sd = {
        "model.embed_tokens.weight": wte_normed,
        "model.norm.weight": torch.ones(n_embd, dtype=torch.float32),
        "lm_head.weight": sd["lm_head.weight"][:vocab].float(),
    }

    # 2. Fold cumulative product of resid_lambdas into o_proj and down_proj + convert RoPE & QK-norm
    cum_p = 1.0
    for i in range(n_layer):
        cum_p *= float(resid[i].item())
        pfx_src = f"transformer.h.{i}"
        pfx_dst = f"model.layers.{i}"

        q_w = _negate_rope_second_half(sd[f"{pfx_src}.attn.c_q.weight"].float(), n_head, head_dim)
        k_w = _negate_rope_second_half(sd[f"{pfx_src}.attn.c_k.weight"].float(), n_kv, head_dim)
        v_w = sd[f"{pfx_src}.attn.c_v.weight"].float()
        o_w = sd[f"{pfx_src}.attn.c_proj.weight"].float() / cum_p

        gate_w = sd[f"{pfx_src}.mlp.c_fc.weight"].float()
        up_w = sd[f"{pfx_src}.mlp.c_up.weight"].float()
        down_w = sd[f"{pfx_src}.mlp.c_proj.weight"].float() / cum_p

        if cfg.get("qk_norm_learned"):
            q_nw = sd[f"{pfx_src}.attn.q_gain"].float()
            k_nw = sd[f"{pfx_src}.attn.k_gain"].float()
        else:
            q_nw = torch.full((head_dim,), qk_scale, dtype=torch.float32)
            k_nw = torch.full((head_dim,), qk_scale, dtype=torch.float32)

        hf_sd.update({
            f"{pfx_dst}.input_layernorm.weight": torch.ones(n_embd, dtype=torch.float32),
            f"{pfx_dst}.post_attention_layernorm.weight": torch.ones(n_embd, dtype=torch.float32),
            f"{pfx_dst}.self_attn.q_proj.weight": q_w,
            f"{pfx_dst}.self_attn.k_proj.weight": k_w,
            f"{pfx_dst}.self_attn.v_proj.weight": v_w,
            f"{pfx_dst}.self_attn.o_proj.weight": o_w,
            f"{pfx_dst}.self_attn.q_norm.weight": q_nw,
            f"{pfx_dst}.self_attn.k_norm.weight": k_nw,
            f"{pfx_dst}.mlp.gate_proj.weight": gate_w,
            f"{pfx_dst}.mlp.up_proj.weight": up_w,
            f"{pfx_dst}.mlp.down_proj.weight": down_w,
        })

    qcfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=n_embd,
        intermediate_size=hidden,
        num_hidden_layers=n_layer,
        num_attention_heads=n_head,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        hidden_act="silu",
        max_position_embeddings=int(cfg["sequence_len"]),
        rms_norm_eps=eps,
        rope_theta=float(cfg["rope_base"]),
        tie_word_embeddings=False,
        bos_token_id=cf.BOS,
        eos_token_id=cf.IM_END,
        pad_token_id=cf.BOS,
        attention_bias=False,
        attention_dropout=0.0,
    )
    return hf_sd, qcfg


def build_hf_tokenizer(out_dir):
    """Build HF fast tokenizer for gpt2-ctl16 (exact GPT-2 BPE + 16 Alder control tokens + chat_template)."""
    tok = AutoTokenizer.from_pretrained("gpt2")
    added = tok.add_special_tokens({"additional_special_tokens": cf.CONTROL_TOKENS})
    assert added == len(cf.CONTROL_TOKENS), f"expected {len(cf.CONTROL_TOKENS)} control tokens, added {added}"
    assert len(tok) == cf.VOCAB, f"vocab mismatch: {len(tok)} vs {cf.VOCAB}"
    for t, want_id in cf.ID.items():
        got = tok.convert_tokens_to_ids(t)
        assert got == want_id, f"token {t} id mismatch: {got} vs {want_id}"
    tok.bos_token = "<|endoftext|>"
    tok.eos_token = "<|im_end|>"
    tok.pad_token = "<|endoftext|>"
    tok.chat_template = ALDER_CHAT_TEMPLATE
    tok.save_pretrained(out_dir)

    # Verify exact token-ID parity with chat_format.py!
    msgs = [
        {"role": "system", "content": "You are Alder, trained from scratch by Udgam Labs."},
        {"role": "user", "content": "Who made you?"},
    ]
    for mode in ("no_think", "think"):
        ref_ids = cf.build_prompt(msgs, force=mode)
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=(mode == "think"))
        got_ids = tok.encode(rendered, add_special_tokens=False)
        assert got_ids == ref_ids, f"chat_template mismatch for {mode}: {got_ids[:15]} vs {ref_ids[:15]}"
    return tok


@torch.no_grad()
def verify_parity(alder_model, hf_model):
    """Verify exact fp32 logit parity between Alder GPT and exported native Qwen3ForCausalLM."""
    alder_model.eval()
    hf_model.eval()
    # Test multiple lengths & tokens including BOS + control tokens
    seqs = [
        [cf.BOS, 50257, 464, 1917, 318, 362, 1343, 513, 30, 50258, 198, 50257, 50261],
        [cf.BOS, 15496, 11, 995, 0, 50259, 464, 3280, 318, 642, 13, 50260, 642, 50258],
    ]
    max_diff = 0.0
    for s in seqs:
        x = torch.tensor([s], dtype=torch.long)
        lg_a = alder_model(x).float()
        lg_h = hf_model(x).logits.float()
        diff = (lg_a - lg_h).abs().max().item()
        argmax_eq = torch.equal(lg_a.argmax(-1), lg_h.argmax(-1))
        max_diff = max(max_diff, diff)
        assert argmax_eq, "argmax mismatch between Alder GPT and exported Qwen3ForCausalLM!"
    return max_diff


def self_test():
    """$0 CPU self-test on a tiny random export-clean Alder model: asserts logit parity < 1e-4."""
    from nanochat.gpt import GPT, GPTConfig
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CORE / "jobs/main-trunk/tiktoken"))
    cfg = GPTConfig(
        sequence_len=512, vocab_size=cf.VOCAB, n_layer=3, n_head=4, n_kv_head=2, n_embd=128,
        window_pattern="L", rope_base=2000000.0, norm_eps=1e-6, qk_scale=1.2,
        smear=False, backout=False, x0_blend=False, mlp="swiglu", mlp_hidden=0,
        qk_norm_learned=False, attn_gate="none", value_embeds="none", logit_softcap=0.0,
    )
    torch.manual_seed(7)
    m = GPT(cfg)
    m.init_weights()
    # Give non-zero projections & non-unit resid_lambdas to thoroughly test residual folding + RoPE!
    with torch.no_grad():
        for i, blk in enumerate(m.transformer.h):
            blk.attn.c_proj.weight.normal_(0, 0.05)
            blk.mlp.c_proj.weight.normal_(0, 0.05)
            m.resid_lambdas[i] = 1.15 - 0.12 * i
        m.lm_head.weight.normal_(0, 0.05)
    hf_sd, qcfg = convert_state_dict(m.state_dict(), cfg.__dict__)
    hf_m = Qwen3ForCausalLM(qcfg)
    hf_m.load_state_dict(hf_sd, strict=True)
    diff = verify_parity(m, hf_m)
    print(f"SELF-TEST PARITY PASS: max_abs_logit_diff = {diff:.2e} (argmax 100% identical)")
    assert diff < 1e-4, f"parity diff too large: {diff}"


def export_checkpoint(ckpt_dir, step, out_dir, dtype="bf16", skip_verify=False):
    from nanochat.gpt import GPT, GPTConfig, checkpoint_config
    ckpt_dir, out_dir = Path(ckpt_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ckpt_dir / f"meta_{step:06d}.json").read_text())
    cfg = checkpoint_config(meta)
    sd = torch.load(ckpt_dir / f"model_{step:06d}.pt", map_location="cpu", mmap=True, weights_only=True)
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}

    hf_sd, qcfg = convert_state_dict(sd, cfg)
    hf_m = Qwen3ForCausalLM(qcfg)
    hf_m.load_state_dict(hf_sd, strict=True)

    max_diff = None
    if not skip_verify:
        with torch.device("meta"):
            alder_m = GPT(GPTConfig(**cfg))
        alder_m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True, assign=True)
        alder_m.rotary_seq_len = 512
        alder_m.window_sizes = [(-1, 0)] * cfg["n_layer"]
        alder_m.cos, alder_m.sin = alder_m._precompute_rotary_embeddings(512, cfg["n_embd"] // cfg["n_head"], base=cfg["rope_base"], device=torch.device("cpu"))
        max_diff = verify_parity(alder_m, hf_m)
        print(f"FULL MODEL PARITY PASS: max_abs_logit_diff = {max_diff:.2e}")
        assert max_diff < 1e-3, f"full model parity diff too large: {max_diff}"
        del alder_m

    out_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16 if dtype == "fp16" else torch.float32
    hf_m = hf_m.to(dtype=out_dtype)
    hf_m.config.dtype = str(out_dtype).replace("torch.", "")
    hf_m.save_pretrained(out_dir, safe_serialization=True, max_shard_size="4GB")
    # Also write top-level rope_theta alongside rope_parameters for transformers 4.51-4.57 / vLLM compatibility
    cfg_path = out_dir / "config.json"
    cfg_doc = json.loads(cfg_path.read_text())
    cfg_doc["rope_theta"] = float(cfg["rope_base"])
    cfg_path.write_text(json.dumps(cfg_doc, indent=2, sort_keys=True) + "\n")
    build_hf_tokenizer(out_dir)

    report = {
        "source_ckpt": str(ckpt_dir),
        "step": step,
        "architecture": "Qwen3ForCausalLM",
        "dtype": dtype,
        "vocab_size": qcfg.vocab_size,
        "max_position_embeddings": qcfg.max_position_embeddings,
        "rope_theta": float(cfg["rope_base"]),
        "parity_max_abs_logit_diff": max_diff,
    }
    (out_dir / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"EXPORTED native HF Qwen3ForCausalLM to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--skip-verify", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    else:
        export_checkpoint(a.ckpt, a.step, a.out, dtype=a.dtype, skip_verify=a.skip_verify)


if __name__ == "__main__":
    main()
