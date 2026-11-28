"""$0 deterministic synthetic long-context episode generator for Alder mid-training & 32K SFT.

Generates four high-signal long-range tasks embedded inside realistic distractor documents (e.g. FinePDFs/Wikipedia/code)
at configurable target token lengths (8K, 16K, 32K, 64K):
  1. multi_needle   : 4-8 distinct facts scattered across 10%-90% of the context; query asks for 1-4 of them in order.
  2. var_track      : multi-hop variable assignment chain (v0 = X ... v1 = v0 ... vK = v_{K-1}) separated by thousands
                      of tokens of distractors, with distractor assignments to other variables.
  3. quote_lookup   : locate a named section/clause deep in the document and return its exact figure/value.
  4. needle_decline : (SFT chat mode) matched answerable / <|no_answer|> twin pairs at 8K-32K so the model never
                      hallucinates facts absent from a long document.

All outputs are deterministic given (seed, index) and emit either plain text (mid-training) or Alder CONTRACT.md rows
(valid under posttrain/common/chat_format.render_row).
"""
import random

COLORS = [
    "amber", "azure", "cobalt", "crimson", "emerald", "garnet", "indigo", "ivory",
    "jade", "magenta", "ochre", "olive", "onyx", "saffron", "scarlet", "silver",
    "teal", "topaz", "umber", "violet",
]
OBJECTS = [
    "archive", "beacon", "bridge", "cabinet", "capsule", "chamber", "conduit", "crate",
    "depot", "folder", "hangar", "journal", "ledger", "locker", "module", "packet",
    "portal", "relay", "server", "vault",
]
DEPARTMENTS = [
    "acoustics", "botany", "cartography", "ceramics", "forestry", "geology",
    "hydraulics", "metallurgy", "optics", "photonics", "robotics", "seismology",
    "telemetry", "thermodynamics",
]
VAR_PREFIXES = ["alpha", "bravo", "delta", "gamma", "kappa", "omega", "sigma", "theta", "zeta", "rho"]


def _sample_filler(rng, filler_chunks, target_chars):
    """Assemble ~target_chars of realistic distractor text from filler_chunks."""
    if target_chars <= 0:
        return ""
    out = []
    n = 0
    while n < target_chars:
        c = rng.choice(filler_chunks)
        if not c:
            continue
        take = c if len(c) <= (target_chars - n) else c[: target_chars - n]
        out.append(take)
        n += len(take) + 2
    return "\n\n".join(out)


def _scatter_snippets(rng, filler_chunks, snippets, total_chars):
    """Place each snippet at well-spaced depths across [5%, 92%] of total_chars."""
    k = len(snippets)
    if k == 0:
        return _sample_filler(rng, filler_chunks, total_chars)
    snip_chars = sum(len(s) for s in snippets)
    body_chars = max(256, total_chars - snip_chars)
    # Stratified jittered depths so long distances are guaranteed every episode
    lo, hi = 0.05, 0.92
    step = (hi - lo) / k
    depths = [lo + step * (i + rng.uniform(0.15, 0.85)) for i in range(k)]
    depths.sort()
    cuts = [0] + [int(d * body_chars) for d in depths] + [body_chars]
    parts = []
    for i, snip in enumerate(snippets):
        seg = _sample_filler(rng, filler_chunks, cuts[i + 1] - cuts[i])
        if seg:
            parts.append(seg)
        parts.append(snip)
    tail = _sample_filler(rng, filler_chunks, cuts[-1] - cuts[-2])
    if tail:
        parts.append(tail)
    return "\n\n".join(parts)


def make_multi_needle(rng, filler_chunks, target_chars, n_needles=4, n_query=2):
    """Return (context_doc, question, answer, absent_question) for multi-needle retrieval."""
    used = set()
    pairs = []
    while len(pairs) < n_needles + 1:
        name = f"{rng.choice(COLORS)} {rng.choice(OBJECTS)}"
        if name in used:
            continue
        used.add(name)
        code = f"{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(1000, 9999)}-{rng.randint(10, 99)}"
        pairs.append((name, code))
    present, absent = pairs[:-1], pairs[-1]
    snippets = [
        f"[Record {i + 1}] The reference code for the {name} is {code}."
        for i, (name, code) in enumerate(present)
    ]
    rng.shuffle(snippets)
    doc = _scatter_snippets(rng, filler_chunks, snippets, target_chars)

    asked = rng.sample(present, min(n_query, len(present)))
    if len(asked) == 1:
        q = f"What is the reference code for the {asked[0][0]}?"
        a = f"The reference code for the {asked[0][0]} is {asked[0][1]}."
    else:
        names = ", ".join(x[0] for x in asked)
        q = f"List the reference codes for the following items in order: {names}."
        a = "\n".join(f"- {name}: {code}" for name, code in asked)
    absent_q = f"What is the reference code for the {absent[0]}?"
    return doc, q, a, absent_q


def make_var_track(rng, filler_chunks, target_chars, hops=4):
    """Multi-hop variable assignment chain with distractors scattered across target_chars."""
    names = [f"{rng.choice(VAR_PREFIXES)}_{rng.randint(10, 99)}" for _ in range(hops + 3)]
    names = list(dict.fromkeys(names))
    while len(names) < hops + 3:
        names.append(f"v_{rng.randint(100, 999)}")
    chain = names[: hops + 1]
    distractors = names[hops + 1:]
    val = rng.randint(10000, 99999)

    # Chain statements MUST stay in chronological order inside the document!
    events = [f"NOTE: Assign {chain[0]} = {val}."]
    for a, b in zip(chain[:-1], chain[1:]):
        events.append(f"NOTE: Update {b} = {a}.")
    # Interleave distractor assignments without breaking chain order
    for d in distractors:
        pos = rng.randint(0, len(events))
        events.insert(pos, f"NOTE: Assign {d} = {rng.randint(10000, 99999)}.")

    doc = _scatter_snippets(rng, filler_chunks, events, target_chars)
    q = f"Trace the assignments in the notes above. What is the final numeric value of {chain[-1]}?"
    a = f"Following the assignments ({' -> '.join(chain)}), the final numeric value of {chain[-1]} is {val}."
    return doc, q, a, str(val)


def make_quote_lookup(rng, filler_chunks, target_chars, n_entries=5):
    """Scattered budget/telemetry records across a long document, queried by department."""
    depts = rng.sample(DEPARTMENTS, min(n_entries + 1, len(DEPARTMENTS)))
    present, absent = depts[:-1], depts[-1]
    records = []
    for d in present:
        amt = rng.randint(120, 9850) * 100
        yr = rng.randint(2021, 2026)
        records.append((d, amt, yr))
    snippets = [
        f"Section {d.title()} ({yr}): Approved allocation is {amt:,} units."
        for d, amt, yr in records
    ]
    rng.shuffle(snippets)
    doc = _scatter_snippets(rng, filler_chunks, snippets, target_chars)
    target = rng.choice(records)
    q = f"According to the document, what was the approved allocation for the {target[0]} section?"
    a = f"The approved allocation for the {target[0]} section ({target[2]}) is {target[1]:,} units."
    absent_q = f"According to the document, what was the approved allocation for the {absent} section?"
    return doc, q, a, absent_q


def generate_midtrain_text(seed, index, filler_chunks, target_tokens=16384):
    """One plain-text long-range retrieval/tracking episode for mid-training (~target_tokens)."""
    rng = random.Random(seed * 1000003 + index)
    target_chars = int(target_tokens * 3.8)
    kind = index % 3
    if kind == 0:
        doc, q, a, _ = make_multi_needle(rng, filler_chunks, target_chars, n_needles=rng.randint(4, 6), n_query=rng.randint(1, 3))
    elif kind == 1:
        doc, q, a, _ = make_var_track(rng, filler_chunks, target_chars, hops=rng.randint(3, 5))
    else:
        doc, q, a, _ = make_quote_lookup(rng, filler_chunks, target_chars, n_entries=rng.randint(4, 6))
    return f"{doc}\n\nQuestion: {q}\nAnswer: {a}\n"


def generate_sft_rows(seed, index, filler_chunks, target_tokens=16384):
    """Return 1 or 2 Alder CONTRACT.md rows (matched answerable + <|no_answer|> decline twin when applicable)."""
    rng = random.Random(seed * 1000003 + index)
    target_chars = int(target_tokens * 3.8)
    kind = index % 3
    if kind == 0:
        doc, q, a, absent_q = make_multi_needle(rng, filler_chunks, target_chars, n_needles=5, n_query=rng.randint(1, 2))
        base_id = f"longctx:mn:{seed}:{index}"
        rows = [
            {
                "id": base_id + ":ans", "source": "synth_long", "mode": "no_think",
                "tags": ["long_retrieval"],
                "messages": [
                    {"role": "user", "content": f"Read the following document carefully and answer the question using only the document.\n\n{doc}\n\n{q}"},
                    {"role": "assistant", "content": a},
                ],
            },
            {
                "id": base_id + ":dec", "source": "synth_long", "mode": "no_think",
                "tags": ["long_decline"],
                "messages": [
                    {"role": "user", "content": f"Read the following document carefully and answer the question using only the document. If the answer is not in the document, say so.\n\n{doc}\n\n{absent_q}"},
                    {"role": "assistant", "no_answer": True, "content": "The document does not contain a reference code for that item."},
                ],
            },
        ]
        return rows
    if kind == 1:
        doc, q, a, _ = make_var_track(rng, filler_chunks, target_chars, hops=4)
        return [{
            "id": f"longctx:vt:{seed}:{index}", "source": "synth_long", "mode": "no_think",
            "tags": ["long_tracking"],
            "messages": [
                {"role": "user", "content": f"{doc}\n\n{q}"},
                {"role": "assistant", "content": a},
            ],
        }]
    doc, q, a, absent_q = make_quote_lookup(rng, filler_chunks, target_chars, n_entries=5)
    base_id = f"longctx:ql:{seed}:{index}"
    return [
        {
            "id": base_id + ":ans", "source": "synth_long", "mode": "no_think",
            "tags": ["long_retrieval"],
            "messages": [
                {"role": "user", "content": f"{doc}\n\n{q}"},
                {"role": "assistant", "content": a},
            ],
        },
        {
            "id": base_id + ":dec", "source": "synth_long", "mode": "no_think",
            "tags": ["long_decline"],
            "messages": [
                {"role": "user", "content": f"{doc}\n\n{absent_q}"},
                {"role": "assistant", "no_answer": True, "content": "The document does not report an approved allocation for that section."},
            ],
        },
    ]
