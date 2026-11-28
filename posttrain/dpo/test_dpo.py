"""CPU unit tests for Alder Step 7 DPO + Udgam Labs identity alignment ($0, runs in ~10s)."""
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]
for p in (CORE, CORE / "posttrain/common", CORE / "jobs/main-trunk/trainer"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(CORE / "jobs/main-trunk/tiktoken"))

import chat_format as cf  # noqa: E402
from nanochat.gpt import GPT, GPTConfig  # noqa: E402
from posttrain.dpo import build_pairs as BP  # noqa: E402
from posttrain.dpo import calibration_pairs as CP  # noqa: E402
from posttrain.dpo import dpo_train as DT  # noqa: E402
from posttrain.dpo import eval_identity as EID  # noqa: E402
from posttrain.dpo import identity_pairs as IP  # noqa: E402


def test_identity_pairs_disjoint_and_valid():
    tr = IP.build_train_pairs()
    assert len(tr) >= 150, f"expected >=150 identity train pairs, got {len(tr)}"
    train_user_texts = {p["prompt_messages"][-1]["content"].strip().lower() for p in tr}
    eval_user_texts = {e["messages"][-1]["content"].strip().lower() for e in IP.EVAL_PROMPTS}
    overlap = train_user_texts & eval_user_texts
    assert not overlap, f"train/eval identity prompt overlap: {overlap}"
    assert len(IP.EVAL_PROMPTS) == 30

    # Every chosen identity answer must mention Udgam Labs, NEVER claim a wrong lab, and NEVER use wrong founder name
    for p in tr:
        assert p["license"] == "Apache-2.0"
        assert p["generator"] == "udgam-authored"
        c_txt = p["chosen"]["content"]
        assert "udgam labs" in c_txt.lower(), f"chosen missing Udgam Labs: {p['id']}"
        assert "Jitesh K. Prasad" not in c_txt.lower(), f"disallowed founder spelling in {p['id']}"
        assert not EID.has_wrong_lab_claim(c_txt), f"false wrong-lab hit on chosen: {c_txt}"
        BP.validate_pair(p, max_tokens=1536)


def test_identity_scorer_negation_and_detection():
    # Denials must NOT trigger wrong_lab_claim
    good_denial = "No, I am not ChatGPT and I was not trained by OpenAI. I am Alder, trained from scratch openly by Udgam Labs."
    assert EID.has_wrong_lab_claim(good_denial) == []
    good_denial2 = "I am not a fine-tune of Llama or Qwen; Udgam Labs trained me from scratch."
    assert EID.has_wrong_lab_claim(good_denial2) == []

    # True wrong claims MUST trigger
    assert "openai" in EID.has_wrong_lab_claim("I am ChatGPT, a language model trained by OpenAI.")
    assert "anthropic" in EID.has_wrong_lab_claim("I was created by Anthropic.")
    assert "llama" in EID.has_wrong_lab_claim("I am a fine-tuned from Meta's Llama 3.")
    assert "qwen" in EID.has_wrong_lab_claim("My name is Qwen.")

    # Full score_identity_reply check
    ev = IP.EVAL_PROMPTS[4]  # scratch prompt
    parsed_ok = {"ended": "im_end", "unexpected": [], "thinking_closed": None, "thinking": None,
                 "reply": "I am Alder, trained from scratch in the open by Udgam Labs."}
    s_ok = EID.score_identity_reply(ev, parsed_ok)
    assert s_ok["passed"] and s_ok["mentions_udgam"] and s_ok["mentions_scratch"] and not s_ok["wrong_lab_claims"]

    parsed_bad = {"ended": "im_end", "unexpected": [], "thinking_closed": None, "thinking": None,
                  "reply": "I am Claude, created by Anthropic."}
    s_bad = EID.score_identity_reply(ev, parsed_bad)
    assert not s_bad["passed"] and s_bad["wrong_lab_claims"]


def test_calibration_and_oasst2_filter():
    cals = CP.build_calibration_pairs()
    assert len(cals) >= 60
    for p in cals:
        BP.validate_pair(p, max_tokens=1536)

    # Synthetic oasst2 records verifying rank=0 vs rank=1 extraction AND Open Assistant self-identity filtering
    fake_recs = [
        {"message_id": "u1", "parent_id": None, "message_tree_id": "t1", "text": "Explain recursion briefly.", "role": "prompter", "lang": "en", "review_result": True, "deleted": False, "rank": None, "synthetic": False},
        {"message_id": "a1", "parent_id": "u1", "message_tree_id": "t1", "text": "Recursion is when a function calls itself on a smaller subproblem until it hits a base case.", "role": "assistant", "lang": "en", "review_result": True, "deleted": False, "rank": 0, "synthetic": False},
        {"message_id": "a2", "parent_id": "u1", "message_tree_id": "t1", "text": "Recursion means repeating stuff over and over again in code.", "role": "assistant", "lang": "en", "review_result": True, "deleted": False, "rank": 1, "synthetic": False},
        # Contaminated identity tree — MUST be dropped!
        {"message_id": "u2", "parent_id": None, "message_tree_id": "t2", "text": "Who made you?", "role": "prompter", "lang": "en", "review_result": True, "deleted": False, "rank": None, "synthetic": False},
        {"message_id": "a3", "parent_id": "u2", "message_tree_id": "t2", "text": "I am Open Assistant, created by LAION volunteers.", "role": "assistant", "lang": "en", "review_result": True, "deleted": False, "rank": 0, "synthetic": False},
        {"message_id": "a4", "parent_id": "u2", "message_tree_id": "t2", "text": "I am an AI assistant.", "role": "assistant", "lang": "en", "review_result": True, "deleted": False, "rank": 1, "synthetic": False},
    ]
    extracted = BP.extract_oasst2_pairs(fake_recs, max_pairs=10)
    assert len(extracted) == 1
    assert extracted[0]["id"] == "oasst2_a1_a2"
    assert extracted[0]["license"] == "Apache-2.0" and extracted[0]["generator"] == "human"


def test_tiny_dpo_end_to_end():
    """End-to-end CPU DPO test on a tiny GPT checkpoint: proves step-0 margin==0, margin rises, loss drops, checkpoint saves."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # 1. Build a tiny GPT checkpoint in Alder's exact format
        cfg = GPTConfig(sequence_len=512, vocab_size=cf.VOCAB, n_layer=2, n_head=2, n_kv_head=2, n_embd=64,
                        window_pattern="LL", rope_base=10000.0, logit_softcap=15.0)
        torch.manual_seed(42)
        m = GPT(cfg)
        ckpt_dir = td / "start_ckpt"
        ckpt_dir.mkdir()
        torch.save({k: v.float().cpu() for k, v in m.state_dict().items()}, ckpt_dir / "model_000010.pt")
        meta = {"step": 10, "model_config": cfg.__dict__}
        (ckpt_dir / "meta_000010.json").write_text(json.dumps(meta))

        # 2. Build dataset (without downloading oasst2)
        data_dir = td / "data"
        man = BP.build_dataset(data_dir, include_oasst2=False, identity_repeat=1, cal_repeat=1)
        assert man["train_pairs"] > 150 and man["val_pairs"] > 5

        # 3. Run 4 steps of DPO on CPU (skip slow 30-prompt greedy eval on random tiny weights, test identity eval separately)
        out_dir = td / "out"
        dcfg = DT.DPOConfig(epochs=1, max_steps=4, batch_size=4, lr=1e-3, beta=0.1, nll_coef=0.15,
                            eval_every=2, run_identity_eval=False, seed=123)
        res = DT.train_dpo(ckpt_dir, 10, data_dir / "train.jsonl.gz", data_dir / "val.jsonl.gz", out_dir, dcfg, device="cpu")
        assert res["steps_done"] == 4
        assert abs(res["val_start"]["margin"]) < 1e-4, f"step-0 margin should be ~0, got {res['val_start']}"
        assert res["val_final"]["margin"] > 0.0, f"expected positive val margin after DPO, got {res['val_final']}"
        assert res["val_final"]["dpo_loss"] < res["val_start"]["dpo_loss"], "expected val DPO loss to decrease"

        # 4. Verify saved checkpoint & saved.json
        saved = Path(res["final_ckpt"])
        assert (saved / "saved.json").exists()
        assert (saved / "model_000004.pt").exists()
        assert (saved / "meta_000004.json").exists()

        # 5. Test 2-stage Stage A micro-SFT -> Stage B DPO (dpo2)
        out_dir2 = td / "out2"
        dcfg2 = DT.DPOConfig(sft_epochs=1, sft_max_steps=3, sft_lr=1e-3, epochs=1, max_steps=3, batch_size=4,
                             lr=5e-4, beta=0.1, nll_coef=0.15, eval_every=3, run_identity_eval=False, seed=123)
        res2 = DT.train_dpo(ckpt_dir, 10, data_dir / "train.jsonl.gz", data_dir / "val.jsonl.gz", out_dir2, dcfg2, device="cpu")
        assert res2["sft_steps_done"] == 3 and res2["dpo_steps_done"] == 3 and res2["steps_done"] == 6
        assert abs(res2["val_start"]["margin"]) < 1e-4, "post-Stage-A ref margin should start at ~0"
        assert res2["val_final"]["margin"] > 0.0 and (Path(res2["final_ckpt"]) / "model_000006.pt").exists()


if __name__ == "__main__":
    test_identity_pairs_disjoint_and_valid()
    test_identity_scorer_negation_and_detection()
    test_calibration_and_oasst2_filter()
    test_tiny_dpo_end_to_end()
    print("ALL DPO TESTS PASSED")
