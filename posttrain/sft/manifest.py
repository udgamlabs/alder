"""The data helper's manifest.json, read without third-party packages (jobs/sft1/mirror.py runs it in the launch kit's
venv, which has no numpy). posttrain/sft/README.md "What the trainer reads from the SFT data" describes the format."""
import re
from pathlib import Path

# a whole name part only: "val-00000.jsonl.zst" or "sft/valid_1.jsonl" is validation, "retrieval-000" or "eval_style"
# is not (independent review, 26 Nov 2026)
VAL_NAME = re.compile(r"(^|[-_./])(val|valid|validation|heldout|held_out)([-_./]|$)")


def manifest_files(manifest):
    """[(name, bytes, sha256, rows, split)] from the data helper's manifest.json. Accepts files as a list of objects
    (name or path) or a dict name -> object; the split comes from the object's `split` or, failing that, the name
    (a name part val / valid / validation / heldout / held_out -> "val", else "train")."""
    files = manifest.get("files")
    if isinstance(files, dict):
        files = [dict(v, name=k) for k, v in files.items()]
    if not isinstance(files, list) or not files:
        raise ValueError("manifest.json has no files")
    out = []
    for f in files:
        name = f.get("name") or f.get("path")
        size, sha = f.get("bytes"), f.get("sha256")
        if not name or not isinstance(size, int) or not (isinstance(sha, str) and len(sha) == 64):
            raise ValueError(f"manifest entry without name, bytes or sha256: {f}")
        if not name.endswith((".jsonl", ".jsonl.zst")):
            continue                                            # other files (licence table, notes) are not rows
        split = f.get("split")
        if split is None:
            split = "val" if VAL_NAME.search(Path(name).name.lower()) else "train"
        if split in ("validation", "valid", "heldout", "held_out", "test"):
            split = "val"
        if split not in ("train", "val"):
            raise ValueError(f"manifest entry {name}: split {split!r}")
        out.append((name, size, sha, f.get("rows"), split))
    if not any(s == "train" for *_, s in out) or not any(s == "val" for *_, s in out):
        raise ValueError("manifest.json needs at least one train and one validation file")
    return out
