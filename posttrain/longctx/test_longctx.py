"""$0 CPU unit tests for Alder long-context RoPE/YaRN, document-boundary varlen masking, gradient checkpointing,
synthetic long-context generators, and Alder long-context evaluator.
"""
import math
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RC = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RC / "jobs" / "main-trunk" / "shim"))
sys.path.insert(0, str(RC / "trainer"))
sys.path.insert(0, str(RC / "posttrain" / "common"))

import rope  # noqa: E402
import patches  # noqa: E402
import synth_long  # noqa: E402
import eval_long_alder  # noqa: E402
import chat_format as C  # noqa: E402
from nanochat.gpt import GPT, GPTConfig  # noqa: E402
from nanochat.common import COMPUTE_DTYPE  # noqa: E402


def _tiny_alder(seq=64, vocab=50273):
    cfg = GPTConfig(
        sequence_len=seq, vocab_size=vocab, n_layer=2, n_head=4, n_kv_head=2, n_embd=64,
        window_pattern="L", rope_base=100000.0, norm_eps=1e-6, qk_scale=1.2,
        smear=False, backout=False, x0_blend=False, mlp="swiglu", value_embeds="none", logit_softcap=0.0,
    )
    torch.manual_seed(7)
    m = GPT(cfg)
    m.init_weights()
    # Non-zero proj weights so block outputs are non-trivial during parity checks
    with torch.no_grad():
        for b in m.transformer.h:
            b.attn.c_proj.weight.normal_(0, 0.02)
            b.mlp.c_proj.weight.normal_(0, 0.02)
        m.lm_head.weight.normal_(0, 0.02)
    return m


class TestRoPEAndYaRN(unittest.TestCase):
    def test_factor_one_equals_default(self):
        c0, s0, af0 = rope.precompute_rope(128, 128, base=1_000_000.0, dtype=torch.float32, yarn=None)
        c1, s1, af1 = rope.precompute_rope(128, 128, base=1_000_000.0, dtype=torch.float32,
                                           yarn=dict(factor=1.0, original_max_pos=32768))
        self.assertEqual((af0, af1), (1.0, 1.0))
        self.assertTrue(torch.allclose(c0, c1, atol=1e-7))
        self.assertTrue(torch.allclose(s0, s1, atol=1e-7))

    def test_yarn_mscale_survives_post_rope_rmsnorm(self):
        """Regression (audit 27 Nov): Alder has qk_norm_learned=False (RMSNorm after RoPE), so YaRN attn_factor must
        be applied AFTER norm; mscale=1.0 vs mscale=0.0 must produce distinct logits and match Qwen3 pre-RoPE norm."""
        m1 = _tiny_alder(seq=32, vocab=256)
        m2 = _tiny_alder(seq=32, vocab=256)
        m2.load_state_dict(m1.state_dict())
        patches.patch_alder_longctx(m1, max_seq_len=128, rope_base=1_000_000.0,
                                    yarn=dict(factor=2.0, original_max_pos=64, mscale=1.0))
        patches.patch_alder_longctx(m2, max_seq_len=128, rope_base=1_000_000.0,
                                    yarn=dict(factor=2.0, original_max_pos=64, mscale=0.0))
        m1.eval()
        m2.eval()
        # cos^2 + sin^2 == 1 (unit-norm RoPE tables, attn_factor kept separate)
        self.assertTrue(torch.allclose((m1.cos.float() ** 2 + m1.sin.float() ** 2), torch.ones_like(m1.cos.float()), atol=1e-2))
        self.assertGreater(m1._rope_attn_factor, 1.06)
        self.assertAlmostEqual(m2._rope_attn_factor, 1.0, places=6)
        x = torch.randint(0, 255, (1, 48), dtype=torch.long)
        with torch.no_grad():
            diff = (m1(x) - m2(x)).abs().max().item()
        self.assertGreater(diff, 1e-4)

    def test_yarn_2x_high_vs_low_freq_and_mscale(self):
        inv_def, _ = rope.inv_freq_default(128, base=1_000_000.0)
        inv_y, mscale = rope.inv_freq_yarn(128, base=1_000_000.0, factor=2.0, original_max_pos=32768)
        self.assertAlmostEqual(mscale, 0.1 * math.log(2.0) + 1.0, places=6)
        # Highest frequency channel untouched; lowest frequency channel scaled by 1/2
        self.assertAlmostEqual(float(inv_y[0]), float(inv_def[0]), places=7)
        self.assertAlmostEqual(float(inv_y[-1]), float(inv_def[-1]) / 2.0, places=9)
        # Qwen3 config helper matches HF schema
        qc = rope.qwen3_rope_config(1_000_000.0, 65536, yarn=dict(factor=2.0, original_max_pos=32768))
        self.assertEqual(qc["max_position_embeddings"], 65536)
        self.assertEqual(qc["rope_scaling"]["rope_type"], "yarn")
        self.assertEqual(qc["rope_scaling"]["factor"], 2.0)


class TestLongCtxPatches(unittest.TestCase):
    def test_doc_boundary_masking_exact_single_doc_parity(self):
        """A packed 2-doc row with doc_bos_id must produce IDENTICAL logits to running each doc alone (0 leak!)."""
        m = _tiny_alder(seq=64, vocab=1000)
        patches.patch_alder_longctx(m, max_seq_len=256, rope_base=1_000_000.0, grad_checkpoint=False)
        m.eval()
        self.assertEqual(m.window_sizes, [(-1, 0), (-1, 0)])
        self.assertEqual(m.cos.shape[1], 256)

        bos = 999
        doc1 = [bos, 10, 20, 30, 40, 50, 60]
        doc2 = [bos, 70, 80, 90, 100, 110]
        packed = torch.tensor([doc1 + doc2], dtype=torch.long)

        with torch.no_grad():
            lg_packed = m(packed, doc_bos_id=bos)
            lg_d1 = m(torch.tensor([doc1], dtype=torch.long))
            lg_d2 = m(torch.tensor([doc2], dtype=torch.long))
            lg_unmasked = m(packed)  # without doc masking -> doc2 leaks from doc1

        self.assertTrue(torch.allclose(lg_packed[:, :len(doc1)], lg_d1, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(lg_packed[:, len(doc1):], lg_d2, atol=1e-4, rtol=1e-4))
        # Confirm unmasked packed row DOES differ on doc2 (proving the test is non-trivial)
        self.assertGreater((lg_unmasked[:, len(doc1):] - lg_d2).abs().max().item(), 1e-3)

    def test_grad_checkpoint_exact_loss_and_grad_parity(self):
        m1 = _tiny_alder(seq=32, vocab=512)
        m2 = _tiny_alder(seq=32, vocab=512)
        m2.load_state_dict(m1.state_dict())
        patches.patch_alder_longctx(m1, max_seq_len=128, rope_base=2_000_000.0, grad_checkpoint=False)
        patches.patch_alder_longctx(m2, max_seq_len=128, rope_base=2_000_000.0, grad_checkpoint=True)
        m1.train()
        m2.train()

        bos = 511
        x = torch.tensor([[bos, 1, 2, 3, 4, bos, 5, 6, 7, 8]], dtype=torch.long)
        y = torch.tensor([[1, 2, 3, 4, -1, 5, 6, 7, 8, -1]], dtype=torch.long)

        l1 = m1(x, y, doc_bos_id=bos)
        l1.backward()
        l2 = m2(x, y, doc_bos_id=bos)
        l2.backward()

        self.assertAlmostEqual(l1.item(), l2.item(), places=5)
        for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            if p1.grad is not None:
                self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), f"grad mismatch on {n}")

    def test_beyond_old_2048_length_runs_cleanly(self):
        """Confirm patching lifts both the 2048 window cap and the rotary cache length."""
        m = _tiny_alder(seq=32, vocab=256)
        patches.patch_alder_longctx(m, max_seq_len=300, rope_base=2_000_000.0,
                                    yarn=dict(factor=2.0, original_max_pos=150))
        m.eval()
        x = torch.randint(0, 255, (1, 280), dtype=torch.long)
        with torch.no_grad():
            lg = m(x)
        self.assertEqual(tuple(lg.shape), (1, 280, 256))
        self.assertTrue(torch.isfinite(lg).all())


class TestSynthLongAndEval(unittest.TestCase):
    def test_synth_long_sft_rows_pass_contract_render(self):
        filler = [
            "The hydrology survey recorded steady seasonal discharge across all six gauge stations in the basin.",
            "In numerical linear algebra, preconditioned conjugate gradients accelerate convergence on sparse systems.",
            "def parse_header(line):\n    key, _, val = line.partition(':')\n    return key.strip(), val.strip()",
        ]
        for idx in range(6):
            txt = synth_long.generate_midtrain_text(seed=42, index=idx, filler_chunks=filler, target_tokens=600)
            self.assertIn("Question:", txt)
            self.assertIn("Answer:", txt)
            rows = synth_long.generate_sft_rows(seed=42, index=idx, filler_chunks=filler, target_tokens=600)
            self.assertGreaterEqual(len(rows), 1)
            for r in rows:
                ids, mask = C.render_row(r, max_tokens=4096)
                self.assertGreater(len(ids), 250)
                self.assertGreater(sum(mask), 5)
                if r["tags"] == ["long_decline"]:
                    self.assertIn(C.NO_ANSWER, ids)

    def test_eval_long_alder_smoke(self):
        m = _tiny_alder(seq=64, vocab=C.VOCAB)
        patches.patch_alder_longctx(m, max_seq_len=512, rope_base=1_000_000.0)
        m.eval()
        pool = [C.ENC.encode("The quick brown fox jumps over the lazy dog near the river bank. " * 20)]
        sn = eval_long_alder.eval_single_needle(m, C.ENC, C.BOS, pool, [128, 256], trials_per_depth=1, device="cpu", seed=0)
        mn = eval_long_alder.eval_multi_needle(m, C.ENC, C.BOS, pool, [192], trials=2, device="cpu", n_keys=3, seed=1)
        vt = eval_long_alder.eval_var_track(m, C.ENC, C.BOS, pool, [192], trials=2, device="cpu", hops=2, seed=2)
        self.assertIn("256", sn)
        self.assertEqual(len(sn["256"]["by_depth"]), 5)
        self.assertIn("192", mn)
        self.assertIn("192", vt)


class TestBuildLCData(unittest.TestCase):
    def test_licence_chunk_bucket_and_synth_assembly(self):
        import tempfile
        import build_lcdata as B

        self.assertTrue(B.licence_ok("CC-BY-4.0"))
        self.assertTrue(B.licence_ok("Public Domain"))
        self.assertFalse(B.licence_ok("CC-BY-NC-4.0"))
        self.assertFalse(B.licence_ok("CC-BY-ND-4.0"))
        self.assertFalse(B.licence_ok(None, dataset_level=False))
        self.assertTrue(B.licence_ok(None, dataset_level=True))

        # Chunking splits long text cleanly at paragraph boundaries
        para = "The measurement sequence recorded steady temperature across all sensors. " * 25
        long_doc = "\n\n".join([para] * 25)
        pieces = B.chunk_to_pieces(long_doc, max_tok=1500, min_tok=300, max_pieces=3)
        self.assertGreaterEqual(len(pieces), 2)
        self.assertLessEqual(len(pieces), 3)
        for _, n in pieces:
            self.assertLessEqual(n, 1500)
            self.assertGreaterEqual(n, 300)

        self.assertEqual(B.length_bucket(8000), "8k")
        self.assertEqual(B.length_bucket(28000), "32k")
        self.assertEqual(B.length_bucket(55000), "64k")

        # Synthetic part + shard assembly end-to-end
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "w"
            out = Path(td) / "out"
            filler = [
                "The hydrology survey recorded steady seasonal discharge across all six gauge stations.",
                "In numerical linear algebra, preconditioned conjugate gradients speed up convergence.",
            ]
            # Small budget: 150K tokens across 8k/32k/64k
            sres = B._generate_synth_part(150_000, filler, str(work), seed=123)
            self.assertGreaterEqual(sres["tokens"], 120_000)
            files_meta, by_src, by_bkt, n_rows = B.assemble_shards([sres], out, seed=123)
            self.assertEqual(len(files_meta), 1)
            self.assertEqual(by_src["synth_long"], sres["tokens"])
            self.assertIn("8k", by_bkt)
            self.assertIn("32k", by_bkt)
            self.assertIn("64k", by_bkt)
            self.assertTrue((out / files_meta[0]["name"]).exists())

            # Regression (27 Nov): dense code/LaTeX filler (~2.2 chars/tok) must NEVER rejection-spin in _generate_synth_part
            dense_code = ["def f(x,y): return (x*y)+(x^y)-(x&y)//(1+abs(y)) # [a,b,c]={k:v}\n" * 40]
            sres_dense = B._generate_synth_part(150_000, dense_code, str(work / "dense"), seed=99)
            self.assertGreaterEqual(sres_dense["tokens"], 120_000)
            self.assertLess(sres_dense["seconds"], 10.0)

    def test_real_decontam_index_loads_and_runs(self):
        import build_lcdata as B
        lab = RC.parent
        sys.path.insert(0, str(lab / "udgam"))
        idx_path = lab / "data" / "decontam" / "index_13gram_v3.npz"
        if idx_path.exists():
            chk = B.DecontamChecker([str(idx_path)], exclude_ids={"blocked-1"})
            self.assertEqual(chk.is_contaminated("hello world", "blocked-1"), "exclude_id")
            self.assertIsNone(chk.is_contaminated("This completely unique synthetic sentence about purple alpine telemetry never appeared in any eval benchmark anywhere."))


class TestLCTrain(unittest.TestCase):
    def test_end_to_end_cpu_train_save_and_reload(self):
        import json
        import tempfile
        import pyarrow as pa
        import pyarrow.parquet as pq
        import lc_train as LT

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ckpt_dir = td / "base_ckpt"
            ckpt_dir.mkdir()
            m = _tiny_alder(seq=64, vocab=C.VOCAB)
            torch.save({k: v.float() for k, v in m.state_dict().items()}, ckpt_dir / "model_000100.pt")
            mc = {k: getattr(m.config, k) for k in m.config.__dataclass_fields__}
            (ckpt_dir / "meta_000100.json").write_text(json.dumps({"step": 100, "model_config": mc}))

            # Tiny long + replay + val_long parquet shards (test eval_lengths > seq regression!)
            long_fp = td / "long.parquet"
            rep_fp = td / "rep.parquet"
            val_fp = td / "val_long.parquet"
            txt = "The ocean current model converged smoothly across every depth grid cell. " * 40
            pq.write_table(pa.table({"text": [txt] * 8, "src": ["finepdfs_edu"] * 8, "n_tok": [500] * 8, "bucket": ["8k"] * 8}),
                           str(long_fp))
            pq.write_table(pa.table({"text": [txt] * 8}), str(rep_fp))
            pq.write_table(pa.table({"text": [txt] * 4}), str(val_fp))

            out_dir = td / "out"
            cfg_fp = td / "cfg.json"
            cfg = dict(
                stage_name="test_lc", ckpt_dir=str(ckpt_dir), ckpt_step=100, out=str(out_dir),
                long_files=[str(long_fp)], replay_files=[str(rep_fp)], val_long=str(val_fp),
                seq=128, rope_base=500000.0, device="cpu", device_batch=1, batch_tokens=256,
                steps=2, warmup_steps=1, grad_checkpoint=True, fused_ce="none", doc_mask=True, compile=False,
                eval_lengths=[64, 128, 256], eval_bpb_lengths=[128, 256],
                eval_trials_per_depth=1, eval_multi_trials=1, eval_max_docs=2,
                save_final=True,
            )
            cfg_fp.write_text(json.dumps(cfg))
            rc = LT.main(["--config", str(cfg_fp)])
            self.assertEqual(rc, 0)
            res = json.loads((out_dir / "result.json").read_text())
            self.assertEqual(res["status"], "COMPLETE")
            self.assertEqual(res["updates_done"], 2)
            self.assertIn("256", res["long_eval"]["single_needle"])
            self.assertIn("256", res["long_eval"]["long_bpb"])
            # Reload saved checkpoint and verify updated sequence_len & rope_base in meta
            saved_dir = Path(res["saves"][-1]["dir"])
            self.assertTrue((saved_dir / "saved.json").exists())
            meta2 = json.loads((saved_dir / "meta_000002.json").read_text())
            self.assertEqual(meta2["model_config"]["sequence_len"], 128)
            self.assertEqual(meta2["model_config"]["rope_base"], 500000.0)
            m2, _ = LT.load_ckpt(saved_dir, 2, torch.device("cpu"), seq_len=256, rope_base=2_000_000.0)
            self.assertEqual(m2.cos.shape[1], 256)

    def test_chunked_loss_and_last_k_exact_parity(self):
        """Regression (audit Bug #4): last_k suffix logits and chunked loss_reduction='none' must match full forward."""
        m = _tiny_alder(seq=64, vocab=256)
        patches.patch_alder_longctx(m, max_seq_len=256, rope_base=1_000_000.0, grad_checkpoint=False)
        m.eval()
        x = torch.randint(0, 255, (2, 80), dtype=torch.long)
        y = torch.randint(0, 255, (2, 80), dtype=torch.long)
        y[0, -5:] = -1

        with torch.no_grad():
            full_logits = m(x)
            tail_logits = m(x, last_k=7)
            self.assertEqual(tuple(tail_logits.shape), (2, 7, 256))
            self.assertTrue(torch.allclose(tail_logits, full_logits[:, -7:], atol=1e-5, rtol=1e-5))

            m._eval_logit_chunk = 100000
            loss_full = m(x, y, loss_reduction="none")
            m._eval_logit_chunk = 23  # force multi-chunk path with non-divisible remainder
            loss_chunked = m(x, y, loss_reduction="none")
            self.assertEqual(tuple(loss_chunked.shape), tuple(loss_full.shape))
            self.assertTrue(torch.allclose(loss_chunked, loss_full, atol=1e-5, rtol=1e-5))

    def test_mixed_stream_small_shard_rank7_never_hangs(self):
        """Regression (audit Bug #3): 7-row-group parquet on world_size=8 must yield rows on EVERY rank (incl. rank 7)."""
        import tempfile
        import pyarrow as pa
        import pyarrow.parquet as pq
        import lc_train as LT

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            fp = td / "seven_rg.parquet"
            # 14 rows written with row_group_size=2 -> exactly 7 row groups (< world_size=8)
            rows = [f"Document {i}: " + ("steady numerical convergence across ocean grid layers. " * 20) for i in range(14)]
            pq.write_table(pa.table({"text": rows, "bucket": ["8k"] * 14}), str(fp), row_group_size=2)
            self.assertEqual(pq.ParquetFile(str(fp)).metadata.num_row_groups, 7)

            for r in range(8):
                stream = LT.MixedTokenStream(
                    [str(fp)], [str(fp)], seq=64, long_share=0.5, preferred_buckets=["8k"],
                    rank=r, world_size=8, seed=42,
                )
                x, y = stream.next_batch(2)
                self.assertEqual(tuple(x.shape), (2, 64))
                self.assertEqual(tuple(y.shape), (2, 64))

            # Empty parquet must raise RuntimeError instead of spinning forever
            empty_fp = td / "empty.parquet"
            pq.write_table(pa.table({"text": pa.array([], type=pa.string())}), str(empty_fp))
            bad_stream = LT.MixedTokenStream([str(empty_fp)], [], seq=64, long_share=1.0,
                                             preferred_buckets=[], rank=0, world_size=1, seed=0)
            with self.assertRaises(RuntimeError):
                bad_stream.next_batch(1)

    def test_eval_panel_real_signature_and_native_rope_gate(self):
        """Regression (audit Bugs #1 & #2): real evaluate_panel signature + gate runs BEFORE ABF shifts rope_base."""
        import json
        import os
        import tempfile
        import pyarrow as pa
        import pyarrow.parquet as pq
        import lc_train as LT

        prev_tok = os.environ.get("NANOCHAT_TOKENIZER")
        os.environ["NANOCHAT_TOKENIZER"] = "gpt2-ctl16"
        try:
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
                ckpt_dir = td / "base_ckpt"
                ckpt_dir.mkdir()
                m = _tiny_alder(seq=64, vocab=C.VOCAB)
                torch.save({k: v.float() for k, v in m.state_dict().items()}, ckpt_dir / "model_000100.pt")
                mc = {k: getattr(m.config, k) for k in m.config.__dataclass_fields__}
                (ckpt_dir / "meta_000100.json").write_text(json.dumps({"step": 100, "model_config": mc}))

                panel_dir = td / "panel"
                panel_dir.mkdir()
                txt = "The ocean current model converged smoothly across every depth grid cell. " * 25
                pq.write_table(pa.table({"text": [txt] * 4}), str(panel_dir / "web_fineweb_edu.parquet"))

                # Measure exact native rope_base=100K panel bpb first
                m_nat, _ = LT.load_ckpt(ckpt_dir, 100, torch.device("cpu"), seq_len=None, rope_base=None, grad_checkpoint=False)
                p_nat = LT.eval_panel(m_nat, {"panel_dir": str(panel_dir), "panel_batch": 2}, torch.device("cpu"))

                # Confirm ABF 500K shifts logits/bpb if applied prematurely
                m_abf, _ = LT.load_ckpt(ckpt_dir, 100, torch.device("cpu"), seq_len=128, rope_base=500000.0, grad_checkpoint=False)
                p_abf = LT.eval_panel(m_abf, {"panel_dir": str(panel_dir), "panel_batch": 2}, torch.device("cpu"))
                self.assertGreater(abs(p_abf["mean_bpb"] - p_nat["mean_bpb"]), 1e-6)

                # Now run lc_train.main with rope_base=500K AND tight gate on native panel -> must PASS!
                long_fp = td / "long.parquet"
                pq.write_table(pa.table({"text": [txt] * 6, "bucket": ["8k"] * 6}), str(long_fp))
                out_dir = td / "out"
                cfg_fp = td / "cfg.json"
                cfg = dict(
                    stage_name="gate_test", ckpt_dir=str(ckpt_dir), ckpt_step=100, out=str(out_dir),
                    long_files=[str(long_fp)], replay_files=[str(long_fp)],
                    seq=128, rope_base=500000.0, device="cpu", device_batch=1, batch_tokens=128,
                    steps=1, warmup_steps=1, grad_checkpoint=False, fused_ce="none", doc_mask=True, compile=False,
                    panel_dir=str(panel_dir), panel_batch=2,
                    gate={"mean": p_nat["mean_bpb"], "prose": p_nat["groups"]["prose"], "tol": 1e-4},
                    save_final=True,
                )
                cfg_fp.write_text(json.dumps(cfg))
                rc = LT.main(["--config", str(cfg_fp)])
                self.assertEqual(rc, 0)
                res = json.loads((out_dir / "result.json").read_text())
                self.assertEqual(res["status"], "COMPLETE")
                self.assertAlmostEqual(res["panel"]["start"]["mean_bpb"], p_nat["mean_bpb"], places=5)
                self.assertIn("end", res["panel"])
                # Verify checkpoint saved with new ABF rope_base=500K
                saved_meta = json.loads((Path(res["saves"][-1]["dir"]) / "meta_000001.json").read_text())
                self.assertEqual(saved_meta["model_config"]["rope_base"], 500000.0)
        finally:
            if prev_tok is None:
                os.environ.pop("NANOCHAT_TOKENIZER", None)
            else:
                os.environ["NANOCHAT_TOKENIZER"] = prev_tok


if __name__ == "__main__":
    unittest.main()
