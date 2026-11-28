"""Run-local checkpoints. Publish a verified immutable payload before the create-only index."""

import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

from sources import read_lane


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(task, options, drill):
    inputs = [
        os.environ["KIT_BUNDLE_SHA"],
        os.environ["KIT_PACK_SHA"],
        task,
        options,
        drill,
    ]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def read_index(reply, lane_id):
    with reply["Body"] as body:
        raw = body.read()
    if hashlib.sha256(raw).hexdigest() != reply["Metadata"]["sha256"]:
        raise ValueError("lane index checksum mismatch")
    receipt = json.loads(raw)
    if receipt["identity"] != lane_id:
        raise ValueError("lane index identity mismatch")
    return receipt


def checkpoint_lane(task, work, indexes, options, drill, box=None):
    if box is None:
        sys.path.insert(0, str(Path(os.environ.get("KIT_HOME", "/kit")) / "onbox"))
        import kitbox as box

    bucket = os.environ["KIT_R2_BUCKET"]
    lane_id = identity(task, options, drill)
    folder = f"lanes/{lane_id}"
    index = f"{box.SAVE_PFX}/{folder}/index.json"
    client = box.s3()
    try:
        reply = client.get_object(Bucket=bucket, Key=index)
    except client.exceptions.ClientError as exc:
        if exc.response["Error"]["Code"] not in {"404", "NoSuchKey"}:
            raise
    else:
        receipt = read_index(reply, lane_id)
        path = work / f"{task[1].replace(':', '-')}-{task[2]:03}.parquet"
        client.download_file(bucket, f"{box.SAVE_PFX}/{receipt['object']}", str(path))
        if digest_file(path) != receipt["sha256"]:
            raise ValueError("restored lane checksum mismatch")
        print(f"restored {path.name}", flush=True)
        return path, task[0], receipt["stats"]

    path, source, stats = read_lane(
        task, work, indexes, options, drill=drill, keep_spill=True
    )
    start = time.monotonic()
    key = f"{folder}/{uuid.uuid4().hex}.parquet"
    sha = digest_file(path)
    ok, _, _ = box.save_r2(str(path), key, sha, final=True)
    if not ok:
        raise ValueError("lane read-back failed")
    stats["checkpoint_seconds"] = time.monotonic() - start
    data = json.dumps(
        {"identity": lane_id, "object": key, "sha256": sha, "stats": stats}
    ).encode()
    try:
        client.put_object(
            Bucket=bucket,
            Key=index,
            Body=data,
            IfNoneMatch="*",
            Metadata={"sha256": hashlib.sha256(data).hexdigest()},
        )
    except client.exceptions.ClientError as exc:
        if exc.response["Error"]["Code"] not in {"412", "PreconditionFailed"}:
            raise
        # Another attempt reached the create-only marker first.
    committed = read_index(client.get_object(Bucket=bucket, Key=index), lane_id)
    if committed["sha256"] != sha:
        raise ValueError("published lane differs from local result")
    return path, source, stats
