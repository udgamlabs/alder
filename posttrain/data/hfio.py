"""Anonymous reads of public Hugging Face datasets (no token, no login, no huggingface_hub auth).

Every request is a plain HTTPS GET with no Authorization header, so a machine's HF login is never used for
downloads (brief: public datasets must download without a token). Revisions are pinned by commit hash.

- `list_files(repo, rev, prefix)`: the tree API, recursive, returns [(path, size)].
- `RangeFile(url, size)`: a seekable read-only file over HTTP Range requests, so pyarrow can read one row group of
  a remote parquet file without downloading the whole file (local sample builds stay small).
- `download(url, dest)`: whole-file download with retries (full builds on the rented machine).
- `iter_jsonl_range(url, start, end)`: stream lines of a remote JSONL between two byte offsets.
"""

import io
import json
import os
import time
import urllib.error
import urllib.request

UA = {"User-Agent": "udgam-sftdata1/1"}
HF = "https://huggingface.co"


def resolve_url(repo, rev, path):
    return f"{HF}/datasets/{repo}/resolve/{rev}/{path}"


def _open(url, headers=None, timeout=60, tries=6):
    h = dict(UA)
    h.update(headers or {})
    last = None
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise
            last = e
        except Exception as e:  # network blips
            last = e
        time.sleep(min(60, 2 * 2 ** i))
    raise last


def list_files(repo, rev, prefix=""):
    out = []
    url = f"{HF}/api/datasets/{repo}/tree/{rev}/{prefix}?recursive=true"
    while url:
        r = _open(url)
        out += [(f["path"], f["size"]) for f in json.load(r) if f["type"] == "file"]
        link = r.headers.get("Link") or ""
        url = None
        for part in link.split(","):
            if 'rel="next"' in part:
                url = part.split(";")[0].strip().strip("<>")
    return sorted(out)


class RangeFile(io.RawIOBase):
    """Seekable HTTP file; reads are cached in 8 MiB blocks."""

    BLOCK = 8 << 20

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
        self.cache = {}
        self.bytes_fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            a, b = i * self.BLOCK, min(self.size, (i + 1) * self.BLOCK) - 1
            data = _open(self.url, {"Range": f"bytes={a}-{b}"}).read()
            self.bytes_fetched += len(data)
            if len(self.cache) > 16:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = data
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            i, off = divmod(self.pos, self.BLOCK)
            chunk = self._block(i)[off:off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def download(url, dest, tries=6):
    tmp = f"{dest}.part"
    for i in range(tries):
        try:
            with _open(url, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(16 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(min(60, 2 * 2 ** i))


def iter_jsonl_range(url, start, end):
    """Lines that START inside [start, end) (the first partial line is skipped unless start == 0)."""
    r = _open(url, {"Range": f"bytes={start}-"}, timeout=120)
    pos = start
    buf = b""
    first = start != 0
    while True:
        chunk = r.read(4 << 20)
        if not chunk:
            break
        buf += chunk
        lines = buf.split(b"\n")
        buf = lines.pop()
        for line in lines:
            line_start = pos
            pos += len(line) + 1
            if first:
                first = False
                continue
            if line_start >= end:
                r.close()
                return
            if line.strip():
                yield line
    if buf.strip() and not first and pos < end:
        yield buf
