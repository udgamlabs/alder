"""Read-only admission functions shared between freeze and startup."""
import io
import transfers
import json
import re
from pathlib import Path
from checkpoints import checksum, progress
from planning import check_manifest
from validation import check_losses


def leg_files(manifest, mode):
    """Files verified at production admission, in manifest order."""
    stages = manifest["stages"]
    selected = {"trunk": stages[:2], "branch-a": stages[2:3]}[mode]
    order = manifest["shard_order"]
    files = ["manifest.json"]
    for stage in selected:
        files.extend(order[stage["first_file"]:stage["last_file"] + 1])
    return files + [order[-1]]


def scoped(template, run):
    prefix = template.format(run=run).rstrip("/")
    if not prefix.startswith(f"launchkit/runs/{run}/") or ".." in prefix.split("/"):
        raise ValueError("mirror outside run scope")
    return prefix


def corpus_admission(receipt, prefix, client, bucket, plan, world, manifest_only=False, names=None, pickup=None, manifest=None):
    for name in names or receipt["files"]:
        if name.startswith("_meta/"):
            continue  # build provenance sidecars are never trainer inputs
        info = receipt["files"][name]
        if name != "manifest.json" and not re.fullmatch(r"shard_\d+\.parquet", name):
            raise ValueError("unsafe corpus path")
        if manifest_only and name != "manifest.json":
            continue
        if pickup is not None:
            pickup(name)
            continue
        output = io.BytesIO() if name == "manifest.json" else None
        try:
            sha = transfers.read_object(client, bucket, f"{prefix}/{name}", info["bytes"], progress(name,info["bytes"]), output)
        except ValueError as exc:
            raise ValueError("corpus bytes differ") from exc
        if sha != info["sha256"]:
            raise ValueError("corpus bytes differ")
        if output is not None:
            manifest = json.loads(output.getvalue())
    if (set(manifest["shard_order"]) - receipt["files"].keys() or manifest["stages"] != receipt["stages"]
            or manifest["config"] != receipt["build"]):
        raise ValueError("manifest differs from receipt")
    check_manifest(manifest, plan, world, 2048)
    return manifest


def check_receipt(r, stores, rec, identity, origin, end, milestones):
    step = rec["step"]
    if (r["outcome"] not in ("complete","partial") or r["outcome"] == "complete" and step != end
            or rec["identity"] != identity or r["inventory"] != checksum(rec) or r["origin"] != origin
            or r["updates"] != step-origin or not origin <= step <= end or r["planned_updates"] != end-origin
            or r["generation"] != rec["generation"] or r["leg"] != ("trunk" if origin == 0 else "branch-a")
            or r["step"] != step or r["milestones"] != milestones or r["run"] != stores.run):
        raise ValueError("incompatible completion receipt")
    check_losses(rec["losses"], origin, step)


def admit_parent(stores, identity, end, milestones, repair=False):
    sides = [stores.read("completion.json", hf) for hf in (False, True)]
    receipt = sides[0] or sides[1]
    if not receipt or not re.fullmatch(fr"gen_{end:06d}_[0-9a-f]{{32}}", receipt.get("generation", "")):
        raise ValueError("missing complete parent")
    rec = stores.read(f"ckpt/{receipt['generation']}/ready.json")
    if not rec or rec["permanent"] != "full":
        raise ValueError("missing full M2")
    if receipt["outcome"] != "complete" or any(side and side != receipt for side in sides):
        raise ValueError("parent requires a verified complete receipt")
    check_receipt(receipt, stores, rec, identity, 0, end, milestones)
    if stores.milestone(rec, copy=repair):
        print("parent custody will repair" if not repair else "parent custody repaired", flush=True)
    for hf, side in enumerate(sides):
        if side is None:
            if repair:
                stores.marker("completion.json", receipt, hf)
            else:
                print("parent receipt will repair", flush=True)
    return rec
