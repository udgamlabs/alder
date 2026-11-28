"""Exclude the scored conversations. Leave shared scoring instructions out of the index."""

import hashlib
import json

import numpy as np
from sources import INPUTS, v
from tapes.plain import to_chat
from tapes.probes import make_suite


def build(work):
    path = INPUTS / "items_v3.jsonl"
    pin = json.loads((INPUTS / "tapes/FROZEN_V3.json").read_text())
    if hashlib.file_digest(path.open("rb"), "sha256").hexdigest() != pin[path.name]:
        raise ValueError("v3 item identity")
    settings = json.loads((INPUTS / "tapes/FROZEN_V2.json").read_text())["items"]
    groups = make_suite(settings["seed"], settings["n"])
    conversations = (
        to_chat(row["prompt"])[1] for group in groups.values() for row in group
    )
    keys = set()
    short = set()

    def include(messages):
        text = " ".join(m["content"] for m in messages)
        grams, _ = v.decontam.ngram_hashes(text)
        keys.update(map(int, grams))
        if not len(grams):
            short.add(" ".join(v.decontam.words(text)))

    for messages in conversations:
        include(messages)
    with path.open() as f:
        for line in f:
            include(json.loads(line)["messages"])
    key_array = np.array(sorted(keys), dtype=np.uint64)
    dest = work / "tapes.npz"
    np.savez(dest, keys=key_array, src=np.zeros(len(keys), np.uint8), names=["tapes"])
    (work / "short.json").write_text(json.dumps(sorted(short - {""})))
    return dest


def matches(text, index, short):
    if index.hits(text)[0]:
        return True
    if short:
        return any(
            " ".join(v.decontam.words(line.removeprefix("User: "))) in short
            for line in text.splitlines()
            if len(line) < 300
        )
    return False
