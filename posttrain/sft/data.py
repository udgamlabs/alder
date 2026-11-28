"""SFT data for Alder: read the data helper's JSONL(.zst) shards, render every conversation with chat_format (ids + loss
mask), pack whole conversations into fixed rows, deterministically.

    convs = render_files(paths, workers=4)            # Rendered(ids, mask, lengths, meta, dropped)
    rows = pack(convs, seq=2048, seed=1)              # Packed(x, y, conv_of_token) for training or validation

Packing (as pretraining: BOS-separated, full causal attention inside a row): every conversation starts with its own BOS
(chat_format renders it) and is never cut; rows hold seq + 1 tokens (inputs = row[:-1], targets = row[1:]); a target
is trained only where the conversation's mask says so (CONTRACT.md section 1), everything else is -1. The unused tail
of a row is padding (input BOS, target -1): it comes after every real token, so causal attention never lets a real token
see it. Order: conversations are shuffled with the seed, placed best-fit-decreasing within blocks of BLOCK
conversations (so short and long ones mix without sorting the whole set), and the rows are shuffled again with the seed.
Same files + same seed = the same rows, byte for byte (tested).
"""
import io
import json
import os
import random
import shutil
import subprocess
import sys
from bisect import bisect_left, insort
from collections import Counter, namedtuple
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import chat_format as C  # noqa: E402

BLOCK = 8192
PAD = C.BOS
Rendered = namedtuple("Rendered", "ids mask lengths meta dropped policy", defaults=(None,))
Packed = namedtuple("Packed", "x y conv fill")


# ------------------------------------------------------------------ reading
def zstd_binary():
    for p in (os.environ.get("SFT_ZSTD"), os.path.join(os.environ.get("KIT_HOME", "/kit"), "onbox/zstd"), shutil.which("zstd")):
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def read_text(path):
    """Text of a .jsonl or .jsonl.zst file. zstd through the Python `zstandard` module, Python 3.14's compression.zstd,
    or a zstd binary (the kit ships one at $KIT_HOME/onbox/zstd; the posttrain-v2 pack has no zstd module)."""
    path = str(path)
    if not path.endswith(".zst"):
        return Path(path).read_text(encoding="utf-8")
    raw = Path(path).read_bytes()
    try:
        import zstandard
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw), read_across_frames=True) as r:   # every frame
            return r.read().decode("utf-8")
    except ImportError:
        pass
    try:
        from compression import zstd as z      # Python 3.14+
        return z.decompress(raw).decode("utf-8")
    except ImportError:
        pass
    exe = zstd_binary()
    if not exe:
        raise RuntimeError(f"no zstd decoder for {path}: install zstandard or set SFT_ZSTD to a zstd binary")
    out = subprocess.run([exe, "-dc", "-q", path], check=True, capture_output=True)
    return out.stdout.decode("utf-8")


def iter_rows(path):
    # split on "\n" only: str.splitlines() also breaks at U+2028, U+2029 and U+0085, which json.dumps(...,
    # ensure_ascii=False) writes raw inside strings (independent review, 26 Nov 2026)
    for n, line in enumerate(read_text(path).split("\n"), 1):
        if line.strip():
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: not JSON ({exc})") from None


# ------------------------------------------------------------------ think mode teaches real thinking
def think_policy(row):
    """Think mode is trained only on real thinking (coordinator, 26 Nov 2026, after the independent review: in the
    data preflight 34% of think-mode assistant turns had empty thinking, all from our own practice and decline
    generators). A think-mode row in which no assistant message has thinking text is trained as a no-think row (the
    same replies, <|think_off|> instead of <|think|></think>). In a think-mode row that has some thinking, the assistant
    messages whose thinking is empty stay in the context but are not trained.
    Returns (row, ordinals of the assistant messages to leave untrained, converted). A row that breaks the contract
    (for example a think-mode message without a `thinking` string) is returned unchanged for render_row to reject."""
    if not isinstance(row, dict) or row.get("mode") != "think" or not isinstance(row.get("messages"), list):
        return row, (), False
    msgs = row["messages"]
    asst =[m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
    empty = [k for k, m in enumerate(asst) if isinstance(m.get("thinking"), str) and not m["thinking"].strip()]
    if not empty:
        return row, (), False
    if len(empty) == len(asst):
        msgs = [{k: v for k, v in m.items() if k != "thinking"} if isinstance(m, dict) and m.get("role") == "assistant"
                else m for m in msgs]
        return dict(row, mode="no_think", messages=msgs), (), True
    return row, tuple(empty), False


def untrain_turns(mask, ordinals, n_assistant):
    """The mask with the trained span of the given assistant messages (by order among the assistant messages) set to 0.
    In chat_format every assistant message is exactly one contiguous run of trained tokens (its mode token through its
    <|im_end|>), and two runs are always separated by untrained tokens; anything else raises."""
    m = list(mask)
    runs, i, n = [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    if len(runs) != n_assistant:
        raise C.FormatError(f"{len(runs)} trained spans for {n_assistant} assistant messages")
    for k in ordinals:
        s, e = runs[k]
        m[s:e] = [0] * (e - s)
    return m


# ------------------------------------------------------------------ rendering
def _render_file(args):
    path, seq, file_index = args
    ids, mask, lengths, meta, dropped, policy = [], [], [], [], Counter(), Counter()
    for k, row in enumerate(iter_rows(path)):
        row, untrained, converted = think_policy(row)
        try:
            a, m = C.render_row(row, max_tokens=seq)
            if untrained:
                m = untrain_turns(m, untrained, sum(1 for x in row["messages"] if x.get("role") == "assistant"))
        except C.FormatError as exc:
            msg = str(exc)
            dropped["longer than" if "more than" in msg else msg.split(": ", 1)[-1][:80]] += 1
            continue
        if not any(m):
            dropped["nothing trained"] += 1
            continue
        if converted:
            policy["think rows without thinking trained as no_think"] += 1
        if untrained:
            policy["think rows with some empty thinking"] += 1
            policy["empty-thinking turns left untrained"] += len(untrained)
        ids.append(np.asarray(a, dtype=np.uint16))
        mask.append(np.asarray(m, dtype=np.uint8))
        lengths.append(len(a))
        tags = row.get("tags") or []
        meta.append((str(row.get("id", f"{file_index}:{k}")), row["mode"], str(tags[0]) if tags else "untagged",
                     str(row.get("source", ""))))
    cat = lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dt)   # noqa: E731
    return cat(ids, np.uint16), cat(mask, np.uint8), np.asarray(lengths, np.int64), meta, dropped, policy


def render_files(paths, seq=2048, workers=1):
    """Every file, in the given order, rows in file order. Rows that break the contract or exceed seq tokens are
    dropped and counted by reason (Rendered.dropped), never cut."""
    jobs = [(str(p), seq, i) for i, p in enumerate(paths)]
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
            parts = list(ex.map(_render_file, jobs))
    else:
        parts = [_render_file(j) for j in jobs]
    ids = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.uint16)
    mask = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.uint8)
    lengths = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, np.int64)
    meta = [m for p in parts for m in p[3]]
    dropped, policy = Counter(), Counter()
    for p in parts:
        dropped.update(p[4])
        policy.update(p[5])
    return Rendered(ids, mask, lengths, meta, dict(dropped), dict(policy))


def stats(r):
    """Token counts of a Rendered set: all and trained, by mode and by first tag."""
    trained = np.add.reduceat(r.mask.astype(np.int64), np.r_[0, np.cumsum(r.lengths)[:-1]]) if len(r.lengths) else []
    by_mode, by_tag = Counter(), Counter()
    for (_, mode, tag, _), n, t in zip(r.meta, r.lengths, trained):
        by_mode[mode] += int(n)
        by_tag[tag] += int(n)
    return {"conversations": int(len(r.lengths)), "tokens": int(r.lengths.sum()), "trained_tokens": int(r.mask.sum()),
            "tokens_by_mode": dict(by_mode), "tokens_by_tag": dict(by_tag), "dropped": r.dropped,
            "think_policy": dict(r.policy or {}), "longest": int(r.lengths.max()) if len(r.lengths) else 0}


# ------------------------------------------------------------------ packing
def plan_rows(lengths, cap, seed, epochs=1):
    """Lists of conversation indices per row (each row's total <= cap), deterministic for (lengths, cap, seed, epochs)."""
    rows = []
    for e in range(epochs):
        order = list(range(len(lengths)))
        random.Random(seed * 1000003 + e).shuffle(order)
        for b in range(0, len(order), BLOCK):
            block = sorted(order[b:b + BLOCK], key=lambda i: (-int(lengths[i]), i))
            free, bins = [], []          # free: sorted (space left, bin index); best fit = smallest space that fits
            for i in block:
                n = int(lengths[i])
                if n > cap:
                    raise ValueError(f"conversation {i} has {n} tokens, more than a row ({cap})")
                k = bisect_left(free, (n, -1))
                if k < len(free):
                    space, j = free.pop(k)
                    bins[j].append(i)
                    if space - n > 0:
                        insort(free, (space - n, j))
                else:
                    bins.append([i])
                    if cap - n > 0:
                        insort(free, (cap - n, len(bins) - 1))
            rows += bins
    random.Random(seed * 7919 + 17).shuffle(rows)
    return rows


def pack(r, seq=2048, seed=1, epochs=1, max_rows=None, with_conv=True):
    """Packed rows of a Rendered set: x (inputs, int32 [R, seq]), y (targets, int32 [R, seq], -1 = not trained), conv
    (int32 [R, seq], the conversation index of each target, -1 where untrained; None unless with_conv) and fill (share
    of real tokens in the rows)."""
    cap = seq + 1
    plan = plan_rows(r.lengths, cap, seed, epochs)
    if max_rows is not None:
        plan = plan[:max_rows]
    starts = np.r_[0, np.cumsum(r.lengths)[:-1]].astype(np.int64)
    R = len(plan)
    tok = np.full((R, cap), PAD, dtype=np.int32)
    msk = np.zeros((R, cap), dtype=np.uint8)
    cid = np.full((R, cap), -1, dtype=np.int32) if with_conv else None
    real = 0
    for k, convs in enumerate(plan):
        p = 0
        for i in convs:
            s, n = starts[i], int(r.lengths[i])
            tok[k, p:p + n] = r.ids[s:s + n]
            msk[k, p:p + n] = r.mask[s:s + n]
            if with_conv:
                cid[k, p:p + n] = i
            p += n
        real += p
    x = tok[:, :-1].copy()
    y = np.where(msk[:, 1:] == 1, tok[:, 1:], -1).astype(np.int32)
    conv = np.where(y >= 0, cid[:, 1:], -1).astype(np.int32) if with_conv else None
    return Packed(x, y, conv, real / max(1, R * cap))


from manifest import manifest_files  # noqa: E402,F401  (dependency-free, also used by jobs/sft1/mirror.py)
