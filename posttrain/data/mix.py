"""The v1 mixture (reasons in MIX.md). Shares are of RENDERED training tokens (train split), per bucket.

Every candidate row goes to exactly one bucket by (source, mode, tags). A bucket that cannot be filled from its
source spills what is missing into the named bucket (and the manifest says so); spills never cross subjects.
"""

TARGET_TOKENS = 150_000_000

BUCKETS = {
    # name: (share, spill-to)
    "math_think": (0.13, "math_nothink"),
    "math_nothink": (0.10, None),
    "code_think": (0.07, "code_nothink"),
    "code_nothink": (0.08, None),
    "science_think": (0.05, "science_nothink"),
    "science_nothink": (0.04, None),
    "chat_human": (0.02, "tools_agentic_nothink"),
    "chat_dolly": (0.0, "tools_agentic_nothink"),   # coordinator, 26 Nov: Dolly-15k (CC-BY-SA-3.0, new source) left out; its 2% went to tools_agentic_nothink
    "tools_agentic_think": (0.08, "tools_agentic_nothink"),
    "tools_agentic_nothink": (0.14, None),
    "tools_toucan": (0.08, "tools_agentic_nothink"),
    "practice": (0.14, None),
    "decline_twins": (0.07, "practice"),
}
assert abs(sum(s for s, _ in BUCKETS.values()) - 1) < 1e-9


def bucket(row, source_key):
    think = row["mode"] == "think"
    if source_key == "nemo_math":
        return "math_think" if think else "math_nothink"
    if source_key == "ocr":
        return "code_think" if think else "code_nothink"
    if source_key == "nemo_stem":
        return "science_think" if think else "science_nothink"
    if source_key == "oasst2":
        return "chat_human"
    if source_key == "dolly":
        return "chat_dolly"
    if source_key == "agentic":
        return "tools_agentic_think" if think else "tools_agentic_nothink"
    if source_key == "toucan":
        return "tools_toucan"
    if source_key == "practice":
        return "practice"
    if source_key == "twins":
        return "decline_twins"
    raise ValueError(source_key)


def quotas(total):
    return {b: int(total * s) for b, (s, _) in BUCKETS.items()}
