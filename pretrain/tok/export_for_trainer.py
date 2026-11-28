"""Export a tokenizer directory for the lab trainer (nanochat with NANOCHAT_TOKENIZER_DIR -> UdgamTokenizer) and
check it through the trainer's own, unmodified class.

  python tok/export_for_trainer.py --src T2_DIR --out T2_TRAINER_DIR [--nanochat NANOCHAT_REPO] [--sample FILE]

What the trainer reads (nanochat/tokenizer.py, udgam_tokenizer.py, as of 13 Nov 2026):
  - DIR/tokenizer.json only. UdgamTokenizer looks up "<bos>" (prepended to every document by the dataloader) and
    "<eos>" (asserted to exist, not used in pre-training), encodes with tok.encode(..., add_special_tokens=False)
    (reserved pieces written in the data text become their single ids), and computes token_bytes() for
    bits-per-byte from the vocab strings, assuming SentencePiece style ("▁" = space, "<0xNN>" = one byte).
What this export writes into OUT:
  - tokenizer.json: the same tokenizer with two names changed and no id changed:
      "<|bos|>" -> "<bos>" (FORMAT's start piece, same id 0; safe because the diet shards never hold a literal
      "<|bos|>": the loader adds the id, and rc-data0 checks rows do not start with it);
      "<|r15|>" -> "<eos>" (the last spare; the trainer only checks that "<eos>" exists).
    tokenizer_v1 (T0) already has <bos>/<eos> and is copied unchanged.
  - token_bytes.npy (int32, one entry per id, 0 for special pieces) and token_bytes.pt when torch is present:
    the true UTF-8 byte length of every piece, for bits-per-byte.
  - trainer_meta.json: ids of bos/eos and of every reserved piece, what was renamed, and the check results.
Trainer change still needed for byte-level tokenizers (T1, T2): UdgamTokenizer.token_bytes() measures a
byte-level vocab string ("Ġthe") as UTF-8 text, which over-counts (Ġ and every byte >= 0x80 become two bytes), so
bits-per-byte would be wrong. The fix is to read OUT/token_bytes.npy when present (see TRAINER_CHANGE below); the
check reports how far off the unmodified method is.
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESERVED, BOS, token_raw_bytes, dump  # noqa: E402

RENAME = {BOS: "<bos>", "<|r15|>": "<eos>"}
TRAINER_CHANGE = """nanochat/udgam_tokenizer.py (suggested, not applied):
  __init__:   self.bos_token_id = self.tok.token_to_id("<bos>") if self.tok.token_to_id("<bos>") is not None else self.tok.token_to_id("<|bos|>")
              self.eos_token_id = self.tok.token_to_id("<eos>") if self.tok.token_to_id("<eos>") is not None else self.tok.token_to_id("<|end|>")
  token_bytes: p = os.path.join(self.dir, "token_bytes.npy")
               if os.path.exists(p): import numpy as np; return np.load(p).astype(int).tolist()
With that change the canonical tokenizer.json (FORMAT names) can be used directly and no renaming is needed."""
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NANOCHAT = os.path.normpath(os.path.join(HERE, "..", "..", "nanochat"))


def export(src, out):
    tj = json.load(open(os.path.join(src, "tokenizer.json"), encoding="utf-8"))
    names = {t["content"] for t in tj["added_tokens"]}
    renamed = {}
    if "<bos>" not in names:
        for t in tj["added_tokens"]:
            if t["content"] in RENAME:
                new = RENAME[t["content"]]
                v = tj["model"]["vocab"]
                if t["content"] in v:
                    assert v[t["content"]] == t["id"]
                    v[new] = v.pop(t["content"])
                renamed[t["content"]] = dict(to=new, id=t["id"])
                t["content"] = new
    raw, kind, special = token_raw_bytes(tj)
    tb = [0 if (i in special or b is None) else len(b) for i, b in enumerate(raw)]
    os.makedirs(out, exist_ok=True)
    dump(tj, os.path.join(out, "tokenizer.json"))
    import numpy as np
    np.save(os.path.join(out, "token_bytes.npy"), np.array(tb, dtype=np.int32))
    have_pt = False
    try:
        import torch
        torch.save(torch.tensor(tb, dtype=torch.int32), os.path.join(out, "token_bytes.pt"))
        have_pt = True
    except Exception:
        pass
    for f in ("verify.json", "chat_template.jinja", "tokenizer_config.json", "config.json"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(out, f))
    ids = {t["content"]: t["id"] for t in tj["added_tokens"]}
    meta = dict(src=src, kind=kind, vocab_size=len(tb), renamed=renamed, bos="<bos>", bos_id=ids.get("<bos>"),
                eos="<eos>", eos_id=ids.get("<eos>"),
                reserved_ids={r: (ids.get(r) if r not in renamed else renamed[r]["id"]) for r in RESERVED},
                token_bytes_files=["token_bytes.npy"] + (["token_bytes.pt"] if have_pt else []),
                trainer_change_needed=TRAINER_CHANGE if kind == "bytelevel" else None)
    return meta, tb


def trainer_check(out, true_tb, nanochat=DEFAULT_NANOCHAT, sample=None):
    """Load OUT through nanochat's own UdgamTokenizer (imported, not modified); encode/decode; compare token_bytes."""
    import numpy as np
    sys.path.insert(0, nanochat)
    from nanochat.udgam_tokenizer import UdgamTokenizer
    res = {"problems": []}
    try:
        tok = UdgamTokenizer.from_directory(out)
    except Exception as e:
        res["problems"].append(f"UdgamTokenizer refused the directory: {type(e).__name__}: {e}")
        res["loads"] = False
        return res
    res["loads"] = True
    res["vocab_size"] = tok.get_vocab_size()
    res["bos_id"] = tok.get_bos_token_id()
    texts = sample or ["Hello world, it's 2026.\n\tcode: x = 12 * 3", "<|user|>What is 12*3?<|end|>\n<|assistant|>36<|end|>",
                       "हिन्दी में ४५६ और 👍🏽"]
    rt = 0
    ids_all = []
    for x in texts:
        ids = tok.encode(x, prepend=tok.get_bos_token_id())
        if ids[0] != tok.get_bos_token_id():
            res["problems"].append("bos not prepended")
        rt += tok.decode(ids[1:]) != x
        ids_all.extend(ids[1:])
    batch = tok.encode(texts, prepend=tok.get_bos_token_id())
    if [b[1:] for b in batch] != [tok.encode(x) for x in texts]:
        res["problems"].append("batch encode differs from single encode")
    res["round_trip_failures"] = rt
    if rt:
        res["problems"].append(f"round trip failed on {rt} of {len(texts)} sample texts")
    res["literal_bos_in_sample"] = sum(x.count(BOS) for x in texts)
    special_ok = []
    has_format = tok.tok.token_to_id("<|user|>") is not None
    for r in (RESERVED if has_format else []):
        name = RENAME.get(r, r) if tok.tok.token_to_id(r) is None else r
        try:
            i = tok.encode_special(name)
            special_ok.append(tok.encode("a" + name + "b").count(i) == 1)
        except AssertionError:
            special_ok.append(False)
    res["reserved_single_via_trainer"] = all(special_ok) if has_format else "n/a (no FORMAT pieces: spelled out as text)"
    if has_format and not all(special_ok):
        res["problems"].append("a reserved piece is not one id through the trainer class")
    utb = np.array(tok.token_bytes(), dtype=np.int64)
    ttb = np.array(true_tb, dtype=np.int64)
    res["token_bytes_len_ok"] = len(utb) == len(ttb)
    res["token_bytes_ids_differing"] = int((utb != ttb).sum()) if len(utb) == len(ttb) else None
    ids_all = np.array(ids_all, dtype=np.int64)
    if len(ids_all) and len(utb) == len(ttb):
        res["trainer_bytes_over_true_bytes_on_sample"] = round(float(utb[ids_all].sum() / max(1, ttb[ids_all].sum())), 4)
    res["bpb_with_unmodified_trainer"] = ("correct" if res.get("token_bytes_ids_differing") == 0 else
                                          "WRONG: needs the trainer change (token_bytes.npy)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nanochat", default=DEFAULT_NANOCHAT)
    ap.add_argument("--sample", help="JSONL with a text field, or a held-out parquet")
    a = ap.parse_args()
    meta, tb = export(a.src, a.out)
    sample = None
    if a.sample and a.sample.endswith(".jsonl"):
        sample = [json.loads(l)["text"] for l in open(a.sample, encoding="utf-8")][:200]
    elif a.sample:
        import pyarrow.parquet as pq
        sample = pq.read_table(a.sample, columns=["text"]).column(0).to_pylist()[:200]
    meta["trainer_check"] = trainer_check(a.out, tb, a.nanochat, sample)
    dump(meta, os.path.join(a.out, "trainer_meta.json"))
    print(json.dumps(meta["trainer_check"], indent=1))
    sys.exit(0 if not meta["trainer_check"]["problems"] else 1)


if __name__ == "__main__":
    main()
