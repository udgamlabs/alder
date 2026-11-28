"""$0 CPU unit tests for sft2_train.py (32K long-context SFT with cu_seqlens zero-leak masking & KV-cache decode)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent
RC = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RC / "jobs" / "main-trunk" / "shim"))
sys.path.insert(0, str(RC / "trainer"))
sys.path.insert(0, str(RC / "posttrain" / "common"))
sys.path.insert(0, str(RC / "posttrain" / "sft"))

import chat_format as C  # noqa: E402
import sft2_train as S2  # noqa: E402
from nanochat.gpt import GPT, GPTConfig  # noqa: E402


def _tiny_alder_lc(seq=256, rope_base=2_000_000.0):
    cfg = GPTConfig(
        sequence_len=seq, vocab_size=C.VOCAB, n_layer=2, n_head=4, n_kv_head=2, n_embd=64,
        window_pattern="L", rope_base=rope_base, norm_eps=1e-6, qk_scale=1.2,
        smear=False, backout=False, x0_blend=False, mlp="swiglu", value_embeds="none", logit_softcap=0.0,
    )
    torch.manual_seed(11)
    m = GPT(cfg)
    m.init_weights()
    with torch.no_grad():
        for b in m.transformer.h:
            b.attn.c_proj.weight.normal_(0, 0.02)
            b.mlp.c_proj.weight.normal_(0, 0.02)
        m.lm_head.weight.normal_(0, 0.02)
    return m


def _sample_jsonl_rows():
    return [
        {
            "id": "m1", "mode": "think", "tags": ["math", "long_cot"], "source": "test",
            "messages": [
                {"role": "user", "content": "Compute 12 * 7."},
                {"role": "assistant", "thinking": "12 times 7 equals 84.", "content": "84"},
            ],
        },
        {
            "id": "r1", "mode": "no_think", "tags": ["long_retrieval"], "source": "test",
            "messages": [
                {"role": "user", "content": "Record: code is 49182. What is the code?"},
                {"role": "assistant", "content": "The code is 49182."},
            ],
        },
        {
            "id": "d1", "mode": "no_think", "tags": ["long_decline"], "source": "test",
            "messages": [
                {"role": "user", "content": "Record: sky is blue. What is the missing vault code?"},
                {"role": "assistant", "no_answer": True, "content": "Not mentioned in the text."},
            ],
        },
        {
            "id": "t1", "mode": "no_think", "tags": ["tools"], "source": "test",
            "messages": [
                {"role": "system", "content": "Tools:\n{\"name\":\"ping\",\"parameters\":{}}"},
                {"role": "user", "content": "Ping the host."},
                {"role": "assistant", "content": "", "tool_calls": [{"name": "ping", "arguments": {}}]},
                {"role": "tool", "content": "{\"ok\":true}"},
                {"role": "assistant", "content": "The host responded OK."},
            ],
        },
    ]


class TestSFT2(unittest.TestCase):
    def test_end_to_end_sft2_zero_packing_leak_and_samples(self):
        prev_tok = os.environ.get("NANOCHAT_TOKENIZER")
        os.environ["NANOCHAT_TOKENIZER"] = "gpt2-ctl16"
        try:
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
                ckpt_dir = td / "lc3_ckpt"
                ckpt_dir.mkdir()
                m = _tiny_alder_lc(seq=256, rope_base=2_000_000.0)
                torch.save({k: v.float() for k, v in m.state_dict().items()}, ckpt_dir / "model_000500.pt")
                mc = {k: getattr(m.config, k) for k in m.config.__dataclass_fields__}
                (ckpt_dir / "meta_000500.json").write_text(json.dumps({"step": 500, "model_config": mc}))

                rows = _sample_jsonl_rows() * 8
                tr_fp = td / "train.jsonl"
                va_fp = td / "val.jsonl"
                tr_fp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
                va_fp.write_text("\n".join(json.dumps(r) for r in _sample_jsonl_rows() * 2) + "\n")

                panel_dir = td / "panel"
                panel_dir.mkdir()
                pq.write_table(
                    pa.table({"text": ["The solar observatory logged clean spectrum lines across all bands. " * 20] * 2}),
                    str(panel_dir / "web_fineweb_edu.parquet"),
                )

                out_dir = td / "out"
                cfg_fp = td / "cfg.json"
                cfg = dict(
                    ckpt_dir=str(ckpt_dir), ckpt_step=500, out=str(out_dir),
                    train_files=[str(tr_fp)], val_files=[str(va_fp)],
                    seq=256, device="cpu", device_batch=1, batch_tokens=512,
                    steps=2, warmup_min=1, grad_checkpoint=True, fused_ce="none", doc_mask=True,
                    compile=False, workers=1, panel_dir=str(panel_dir), panel_batch=2,
                    sample_limit=2, max_new=12, max_new_final_think=12, leak_pairs=4,
                    save_final=True,
                )
                cfg_fp.write_text(json.dumps(cfg))
                rc = S2.main(["--config", str(cfg_fp)])
                self.assertEqual(rc, 0)

                res = json.loads((out_dir / "result.json").read_text())
                self.assertEqual(res["status"], "COMPLETE")
                self.assertEqual(res["updates_done"], 2)
                self.assertIn("start", res["panel"])
                self.assertIn("end", res["panel"])

                # Zero packing leak MUST hold with doc_mask=True!
                lk = res["evals"][-1]["leak"]
                self.assertGreater(lk["pairs"], 0)
                self.assertEqual(lk["mode_flips"], 0)
                self.assertEqual(lk["tool_leaks"], 0)
                self.assertAlmostEqual(lk["delta_loss"], 0.0, places=4)

                # Samples ran cleanly with patched KV cache
                self.assertEqual(res["evals"][-1]["samples_n"], 2)

                # Saved checkpoint preserved native rope_base=2,000,000.0
                saved_dir = Path(res["saves"][-1]["dir"])
                saved_meta = json.loads((saved_dir / "meta_000002.json").read_text())
                self.assertEqual(saved_meta["model_config"]["rope_base"], 2_000_000.0)
        finally:
            if prev_tok is None:
                os.environ.pop("NANOCHAT_TOKENIZER", None)
            else:
                os.environ.pop("NANOCHAT_TOKENIZER", None)
                os.environ["NANOCHAT_TOKENIZER"] = prev_tok


if __name__ == "__main__":
    unittest.main()
