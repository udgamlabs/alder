"""Stage local, pinned inputs. Refuse changed files unless the inventory is deliberately revised."""

import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
RC = HERE.parents[1]
TR = RC.parent
DST = HERE / "inputs"


def files():
    for name in (
        "build_v2.py",
        "build_diet.py",
        "plan_v2/mixes.py",
        "panel_v2/MANIFEST.json",
        "panel_v2/EXCLUDE_IDS.tsv",
        "_cache/gpt2-607a30d7/tokenizer.json",
    ):
        yield RC / "data" / name, name
    for pattern in ("panel_v2/*.parquet", "_cache/*.npz", "_cache/*.json"):
        for p in sorted((RC / "data").glob(pattern)):
            yield p, str(p.relative_to(RC / "data"))
    for name in ("build_mix.py", "decontam.py"):
        yield TR / "udgam" / name, name
    yield TR / "data/decontam/index_13gram_v3.npz", "index_13gram_v3.npz"
    for pattern in (
        "practice/*.py",
        "practice/spec/*",
        "practice/families/*.py",
        "practice/pools/*.json",
        "tapes/*.py",
        "tapes/probes/*.py",
        "tapes/FROZEN_V*.json",
    ):
        for p in sorted(RC.glob(pattern)):
            if p.is_file():
                yield p, str(p.relative_to(RC))
    yield RC / "rivals/results/v3-work/items_v3.jsonl", "items_v3.jsonl"
    for p in sorted((RC / "jobs/scale8/tiktoken").iterdir()):
        yield p, "tiktoken_cache/" + p.name
    for name in (
        "common.py",
        "dataset.py",
        "dataloader.py",
        "udgam_loop.py",
        "tokenizer.py",
    ):
        yield RC / "trainer/nanochat" / name, "nanochat/" + name
    yield RC / "trainer/nanochat/tokenizer.py", "trainer_tokenizer.py"
    yield RC / "jobs/datascreen0/shim/rustbpe.py", "rustbpe.py"


def main():
    import json

    entries = list(files())
    inventory = "".join(
        f"{hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()}  {name}\n"
        for p, name in sorted(entries, key=lambda row: row[1])
    )
    pin = HERE / "INPUTS.sha256"
    if pin.exists() and pin.read_text() != inventory:
        raise SystemExit("Input inventory differs from INPUTS.sha256")
    for p, name in entries:
        target = DST / name
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            shutil.copyfile(p, target)
        if p.read_bytes() != target.read_bytes():
            raise ValueError(f"staged input differs: {name}")
    for s in json.loads((DST / "panel_v2/MANIFEST.json").read_text())["sources"]:
        if (
            hashlib.sha256(
                (DST / "panel_v2" / (s["panel"] + ".parquet")).read_bytes()
            ).hexdigest()
            != s["parquet_sha256"]
        ):
            raise ValueError("panel checksum")
    if not pin.exists():
        pin.write_text(inventory)
    print(f"verified {len(entries)} staged inputs")


if __name__ == "__main__":
    main()
