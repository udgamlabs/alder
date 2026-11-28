"""CPU-only torchrun workers read the uninterrupted stream, fetching each shard on first use."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys


def checksums(loader, origin, end, micros):
    from checkpoints import progress
    from nanochat.fingerprint import batch_update
    advance = None
    result = []
    for step in range(origin, end):
        h = hashlib.blake2b(digest_size=8)
        for _ in range(micros):
            x, y, _ = loader.batch(step)
            batch_update(h, x, y)
            size = x.numel()*x.element_size()+y.numel()*y.element_size()
            if advance is None:
                advance = progress("CPU reference", (end-origin)*micros*size)
            advance(size)
        result.append(h.hexdigest())
    return result


def main():
    import pyarrow.parquet as pq
    from nanochat.dataloader import StagedLoader
    from nanochat.tokenizer import get_tokenizer
    from run_main import fetch
    work, data = map(Path, sys.argv[1:3])
    end, rows, seq, batch = map(int, sys.argv[3:])
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    schedule = json.loads((work/"schedule.json").read_text())
    sys.path.insert(0, str(Path(os.environ.get("KIT_HOME", "/kit"))/"onbox"))
    _, _, pickup, _ = fetch(os.environ, data, "MAIN_LOCAL_CORPUS" in os.environ)
    parquet = pq.ParquetFile

    verified = set()

    def open_shard(path, *args, **kwargs):
        if Path(path).name not in verified:
            with (data/".pickup.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not Path(path).exists():
                    pickup(Path(path).name)
                verified.add(Path(path).name)
        return parquet(path, *args, **kwargs)

    pq.ParquetFile = open_shard
    loader = StagedLoader(schedule, data, get_tokenizer(), rows, seq, device="cpu", keep_tail=True)
    traces = checksums(loader, schedule[0]["start"], end, batch//(rows*seq*world))
    (work/f"reference-{rank}.json").write_text(json.dumps(traces))


if __name__ == "__main__":
    main()
