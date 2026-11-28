"""Secret and personal-data scan, exact and near-duplicate removal.

Secret scan (udgam/CLAUDE.md: "Before any SFT build ... run a secret scan and redact; never print what it finds"):
rows matching a real key shape or personal contact data are DROPPED (not redacted: dropping cannot leave a
half-redacted key behind). Counts by pattern name go to the manifest; matched text is never printed or stored.
Placeholders such as "YOUR_API_KEY" or "sk-..." with no real key body do not match.

Near duplicates: MinHash over word 5-shingles of the first user message (64 hashes, 16 bands of 4 rows: pairs with
Jaccard >= ~0.8 collide with high probability). The first row seen in the build's fixed order wins; the same
prompt may appear once per mode (a think and a no_think version teach the mode switch). Exact duplicates of the
whole conversation text are removed too.
"""

import hashlib
import re
import zlib

import numpy as np

SECRET_PATTERNS = {
    "aws_access_key": r"\b(AKIA|ASIA)[0-9A-Z]{16}\b",
    "github_token": r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{60,}\b",
    "hf_token": r"\bhf_[A-Za-z0-9]{34,}\b",
    "openai_like_key": r"\bsk-(proj-|ant-)?[A-Za-z0-9_\-]{32,}\b",
    "slack_token": r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",
    "google_api_key": r"\bAIza[0-9A-Za-z_\-]{35}\b",
    "stripe_key": r"\b(sk|rk)_live_[0-9a-zA-Z]{24,}\b",
    "private_key_block": r"-----BEGIN (RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY",
    "jwt": r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
    "email": r"\b[A-Za-z0-9._%+-]+@(?!example\.(com|org|net)\b)[A-Za-z0-9.-]+\.(com|net|org|edu|gov|io|in|co|uk|de)\b",
    "phone_intl": r"(?<![\w.])\+\d{1,3}[ -]?\(?\d{2,4}\)?[ -]?\d{3,4}[ -]?\d{3,4}(?![\w.])",
}
_SECRET = {k: re.compile(v) for k, v in SECRET_PATTERNS.items()}


def row_text(row):
    parts = []
    for m in row["messages"]:
        parts.append(m.get("content") or "")
        parts.append(m.get("thinking") or "")
        for c in m.get("tool_calls") or []:
            parts.append(str(c.get("arguments")))
    return "\n".join(parts)


def secret_hit(row):
    """Name of the first matching pattern (never the matched text), else None."""
    t = row_text(row)
    for k, rx in _SECRET.items():
        if rx.search(t):
            return k
    return None


_W = re.compile(r"\w+")
_P = 2 ** 61 - 1
_rng = np.random.default_rng(20261126)
_A = _rng.integers(1, _P - 1, size=64, dtype=np.int64).astype(np.uint64)
_B = _rng.integers(0, _P - 1, size=64, dtype=np.int64).astype(np.uint64)
BANDS, ROWS = 16, 4


def minhash(text, k=5):
    w = _W.findall(text.lower())
    if len(w) < k:
        sh = [" ".join(w)]
    else:
        sh = [" ".join(w[i:i + k]) for i in range(len(w) - k + 1)]
    x = np.fromiter((zlib.crc32(s.encode()) for s in sh), dtype=np.uint64, count=len(sh))
    # (a*x + b) mod 2^64 is a fine universal-ish hash for this purpose; min over shingles per permutation
    hv = (x[:, None] * _A[None, :] + _B[None, :])
    return hv.min(axis=0)


class Dedup:
    def __init__(self):
        self.exact = set()
        self.bands = [set() for _ in range(BANDS)]

    def seen(self, row, prompt):
        """True when the row is a duplicate of an earlier one (and registers it otherwise)."""
        full = hashlib.sha1((row["mode"] + "\x1f" + row_text(row)).encode()).digest()[:12]
        if full in self.exact:
            return "exact"
        sig = minhash(prompt)
        keys = [hash((row["mode"], b, sig[b * ROWS:(b + 1) * ROWS].tobytes())) for b in range(BANDS)]
        if any(k in self.bands[b] for b, k in enumerate(keys)):
            return "near"
        self.exact.add(full)
        for b, k in enumerate(keys):
            self.bands[b].add(k)
        return None
