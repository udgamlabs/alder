"""Append-only R2 generations. The HF milestone receipt names the committed R2 inventory."""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import transfers
import hashlib
import io
import json
import os
import pickle
import re
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path


def progress(label, total):
    done, last = 0, time.monotonic()
    def advance(n, position=None):
        nonlocal done, last
        done = done+n if position is None else position
        now = time.monotonic()
        if n and (now-last >= 50 or done == total and total >= 8 << 20):
            print(f"{label}: {done}/{total} bytes", flush=True)
            last = now
    return advance

class TransferReader(io.BufferedReader):
    def __init__(self, path, chunk=None, offset=0):
        super().__init__(io.FileIO(path, "rb") if chunk is None else io.BytesIO(chunk))
        self.offset = offset
        self.advance = progress(path.name, path.stat().st_size)
    def read(self, size=-1):
        data = super().read(size)
        self.advance(len(data),self.offset+self.tell())
        return data

def digest(path):
    with TransferReader(path) as stream:
        return hash_stream(stream)


def hash_stream(stream, advance=None):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(8 << 20), b""):
        h.update(block)
        if advance:
            advance(len(block))
    return h.hexdigest()


def encoded(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def checksum(record):
    return hashlib.sha256(encoded(record)).hexdigest()


MULTIPART_THRESHOLD = 64 << 20
PART_SIZE = 64 << 20


def payload_names(step, world, panel):
    s = f"{step:06d}"
    names = [f"model_{s}.pt", f"meta_{s}.json", f"state_fp_{s}.json"]
    names.extend(f"{k}_{s}_rank{r}.pt" for r in range(world) for k in ("optim","loader"))
    return names + ([f"panel_{s}.json"] if panel else [])

class DamagedTerminal(ValueError):
    pass


# Three tries in all (REVIEW_7 O7-7). A first-try success makes exactly one call, as before.
PRIVACY_RETRY_SECONDS = (5, 15)


class Stores:
    def __init__(self, run, scratch, local=False, read_prefix=None, namespace="", *, storage=None, repo=None, r2_only=False):
        self.run, self.scratch, self.local = run, scratch, local
        self.namespace = namespace
        self.prefix = read_prefix or f"launchkit/runs/{run}/save"
        self.pending = {}
        self.verified = {}
        self.measurements = []
        self.committed = set()
        self.pickup_times = {}
        self.peak_gb = 0
        if local:
            self.r2 = Path(os.environ["DS_STORE_DIR"])
            self.hf = Path(os.environ["DS_HF_STORE_DIR"])
        else:
            from huggingface_hub import HfApi
            if storage:
                self.s3, self.bucket = transfers.client(storage), storage.bucket()
            else:
                sys.path.insert(0, str(Path(os.environ.get("KIT_HOME", "/kit")) / "onbox"))
                import kitbox
                self.s3, self.bucket = transfers.client(), os.environ["KIT_R2_BUCKET"]
            if r2_only:
                return
            self.repo = repo or os.environ["KIT_HF_REPO"]
            self.api = HfApi()
            for attempt, delay in enumerate(PRIVACY_RETRY_SECONDS + (None,)):
                try:
                    private = self.api.repo_info(self.repo).private
                    break
                except Exception as exc:
                    if delay is None:
                        raise RuntimeError("HF privacy check unavailable before training") from exc
                    time.sleep(delay)
            if not private:
                raise ValueError("checkpoint repository must be private")

    def relative(self, rel):
        return self.namespace + rel

    def key(self, rel):
        return f"{self.prefix}/{self.relative(rel)}"

    def read(self, rel, hf=False):
        if self.local:
            path = (self.hf if hf else self.r2) / self.key(rel)
            return json.loads(path.read_bytes()) if path.exists() else None
        if hf:
            from huggingface_hub import hf_hub_download
            key = f"{self.run}/{self.relative(rel)}"
            if self.api.file_exists(self.repo, key):
                return json.loads(Path(hf_hub_download(self.repo, key)).read_bytes())
        else:
            try:
                with self.s3.get_object(Bucket=self.bucket, Key=self.key(rel))["Body"] as stream:
                    return json.load(stream)
            except self.s3.exceptions.NoSuchKey:
                pass

    def put(self, path, rel, hf=False, slots=None):
        if self.local:
            target = (self.hf if hf else self.r2) / self.key(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
                with path.open("rb") as src:
                    shutil.copyfileobj(src, tmp)
                tmp.flush()
                try:
                    os.link(tmp.name, target)
                except FileExistsError:
                    pass
        elif hf:
            key = f"{self.run}/{self.relative(rel)}"
            rev = self.api.repo_info(self.repo).sha
            if not self.api.file_exists(self.repo, key, revision=rev):
                self.api.upload_file(path_or_fileobj=str(path), path_in_repo=key, repo_id=self.repo, parent_commit=rev)
        else:
            from botocore.exceptions import ClientError
            target = dict(Bucket=self.bucket, Key=self.key(rel))
            try:
                with TransferReader(path) as body:
                    if path.stat().st_size < MULTIPART_THRESHOLD:
                        self.s3.put_object(**target, Body=body, IfNoneMatch="*")
                    else:
                        upload = self.s3.create_multipart_upload(**target)["UploadId"]
                        try:
                            size = path.stat().st_size
                            advance = progress(path.name, size)
                            lock = Lock()
                            def send(index):
                                offset = index * PART_SIZE
                                with path.open("rb") as src:
                                    src.seek(offset)
                                    chunk = src.read(min(PART_SIZE, size-offset))
                                with TransferReader(path, chunk) as reader:
                                    seen = 0
                                    def moved(n, position):
                                        nonlocal seen
                                        with lock:
                                            advance(max(0, position-seen))
                                        seen = max(seen, position)
                                    reader.advance = moved
                                    part = self.s3.upload_part(**target, UploadId=upload, PartNumber=index+1, Body=reader)
                                return dict(PartNumber=index+1, ETag=part["ETag"])
                            parts = list(transfers.ordered(send, range((size+PART_SIZE-1)//PART_SIZE), slots or transfers.workers()))
                            self.s3.complete_multipart_upload(**target, UploadId=upload,
                                MultipartUpload={"Parts":parts}, IfNoneMatch="*")
                        except BaseException:
                            self.s3.abort_multipart_upload(**target, UploadId=upload)
                            raise
            except ClientError as exc:
                # Every caller hashes the winning bytes. Never overwrite a concurrent commit.
                if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
                    raise

    def verify(self, rel, sha, size, hf=False, slots=None, revision=None):
        if self.local:
            path = (self.hf if hf else self.r2) / self.key(rel)
            ok = path.stat().st_size == size and digest(path) == sha
        elif hf:
            from huggingface_hub import hf_hub_download
            key = f"{self.run}/{self.relative(rel)}"
            entries = self.api.get_paths_info(self.repo, [key], revision=revision)
            if not entries:
                raise FileNotFoundError(rel)
            item = entries[0]
            ok = item.size == size and (item.lfs.sha256 if item.lfs else digest(Path(hf_hub_download(self.repo, key, revision=revision)))) == sha
        else:
            try:
                ok = transfers.read_object(self.s3, self.bucket, self.key(rel), size, progress(rel,size), slots=slots) == sha
            except self.s3.exceptions.NoSuchKey as exc:
                raise FileNotFoundError(rel) from exc
        if not ok:
            raise ValueError(f"checkpoint bytes differ for {rel}")

    def marker(self, rel, record, hf=False):
        with tempfile.NamedTemporaryFile(dir=self.scratch) as f:
            raw = encoded(record)
            if not rel.startswith("rescue/"):
                self.check_attempt()
            f.write(raw)
            f.flush()
            self.put(Path(f.name), rel, hf)
            self.verify(rel, hashlib.sha256(raw).hexdigest(), len(raw), hf)

    def download(self, rel, path, size=None):
        if self.local:
            shutil.copyfile(self.r2 / self.key(rel), path)
        else:
            from botocore.exceptions import ClientError
            try:
                with path.open("wb") as out:
                    return transfers.read_object(self.s3, self.bucket, self.key(rel), size, progress(rel,size), out)
            except ClientError as exc:
                if exc.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
                    raise FileNotFoundError(rel) from exc
                raise

    def generations(self, end):
        prefix = self.key("ckpt/")
        if self.local:
            names = (p.parent.name for p in (self.r2 / prefix).glob("gen_*/ready.json"))
        else:
            pages = self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix)
            names = (Path(item["Key"]).parent.name for page in pages for item in page.get("Contents", [])
                     if item["Key"].endswith("/ready.json"))
        return sorted((n for n in names if re.fullmatch(r"gen_\d{6}_[0-9a-f]{32}", n)
                       and int(n[4:10]) <= end and not self.rejected(n)), reverse=True)

    def rejected(self, generation):
        return self.read(f"ckpt/{generation}/rejected.json") is not None

    def reject(self, generation):
        self.marker(f"ckpt/{generation}/rejected.json", {"rejected": True})

    def start(self, identity, world, attempt):
        record = dict(identity=identity, world=world, attempt=int(attempt))
        old = self.read("start.json")
        if old:
            if old["identity"] != identity or old["world"] != world or old["attempt"] > int(attempt):
                raise ValueError("incompatible or newer attempt")
            if not self.generations(999999):
                raise ValueError("start.json exists but generation listing is empty")
        self.must_recover = bool(old)
        self.attempt = record["attempt"]
        if old == record:
            return
        if self.local:
            path = self.r2/self.key("start.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(encoded(record))
            os.replace(tmp.name, path)
        else:
            self.s3.put_object(Bucket=self.bucket, Key=self.key("start.json"), Body=encoded(record))

    def check_attempt(self):
        if hasattr(self, "attempt") and self.read("start.json")["attempt"] != self.attempt:
            raise ValueError("newer attempt owns publication")

    def inventory(self, rec, generation):
        if not re.fullmatch(r"gen_\d{6}_[0-9a-f]{32}", generation):
            raise ValueError("invalid generation name")
        s = generation[4:10]
        required = set(payload_names(int(s), rec["world"], rec["permanent"]))
        if (rec["run"] != self.run or rec["generation"] != generation or rec["step"] != int(s)
                or rec["world"] not in (1, 2, 4, 8) or set(rec["files"]) != required
                or rec["loss_digest"] != checksum(rec["losses"])):
            raise ValueError("invalid generation inventory")

    def restore(self, rec, dest):
        self.inventory(rec, rec["generation"])
        dest.mkdir(parents=True, exist_ok=True)
        download_seconds = 0.
        for name, (size, sha) in rec["files"].items():
            path = dest / name
            started = time.monotonic()
            actual = self.download(f"ckpt/{rec['generation']}/{name}", path, size)
            download_seconds += time.monotonic()-started
            if path.stat().st_size != size or actual not in (None, sha) or digest(path) != sha:
                raise ValueError(f"restore verification failed for {name}")
        return download_seconds

    def recover(self, end, dest, identity, world, validate):
        dest.parent.mkdir(parents=True, exist_ok=True)
        generations = self.generations(end)
        for generation in generations:
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                folder = Path(tmp) / "state"
                try:
                    rec = self.read(f"ckpt/{generation}/ready.json")
                    self.inventory(rec, generation)
                    if (identity, world) != (rec["identity"], rec["world"]):
                        raise ValueError("incompatible generation")
                    self.pickup_times["restore"] = self.restore(rec, folder)
                    validate(rec, folder)
                except (ValueError, KeyError, TypeError, FileNotFoundError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
                    self.reject(generation)
                    print(f"Skipping {generation} ({type(exc).__name__})", flush=True)
                    continue
                folder.rename(dest)
                return rec
        if generations or getattr(self, "must_recover", False):
            raise ValueError("no usable recovery generation; check listing")

    def publish(self, ck, step, world, identity, permanent, losses, summary, terminal=False):
        self.check_attempt()
        started = time.monotonic()
        generation = f"gen_{step:06d}_{time.time_ns():016x}{uuid.uuid4().hex[:16]}"
        folder = f"ckpt/{generation}"
        if terminal:
            from validation import loader_summary, verify_terminal
            try:
                verify_terminal(ck, step, world)
            except (ValueError, RuntimeError, EOFError, FileNotFoundError, pickle.UnpicklingError) as exc:
                damaged = ck.parent / f"{generation}.damaged"
                damaged.mkdir()
                for path in ck.glob(f"*_{step:06d}*"):
                    path.rename(damaged / path.name)
                try:
                    self.reject(generation)
                except Exception as marker_error:
                    raise DamagedTerminal(f"damaged terminal state at {step}; rejection marker unavailable") from marker_error
                raise DamagedTerminal(f"damaged terminal state at {step}") from exc
            summary = loader_summary(ck, step, world)
        files = {}
        stats = dict(step=step, local=(ck/f"saved_{step:06d}.ok").stat().st_mtime -
                     (ck/f"started_{step:06d}.ok").stat().st_mtime, r2_upload=0., r2_verify=0., bytes=0)
        self.cached_generation = None
        self.readback = tempfile.TemporaryDirectory(dir=self.scratch) if permanent else None
        names = payload_names(step, world, permanent)
        total_workers = transfers.workers()
        parallel_files = 1 if self.local else min(4, total_workers, len(names))
        slots = total_workers // parallel_files
        def upload(name, slots=slots):
            path = ck/name
            info = [path.stat().st_size, digest(path)]
            rel = f"{folder}/{name}"
            if self.local:
                self.put(path, rel)
            else:
                self.put(path, rel, slots=slots)
            return name, info

        def readback(name, slots=slots):
            size, sha = files[name]
            rel = f"{folder}/{name}"
            if permanent == "full" or permanent and not name.startswith(("optim_", "loader_", "state_fp_")):
                cached = Path(self.readback.name)/name
                if self.local:
                    self.download(rel, cached, size)
                    actual = digest(cached)
                else:
                    with cached.open("wb") as out:
                        actual = transfers.read_object(self.s3, self.bucket, self.key(rel), size, progress(name,size), out, slots)
                if cached.stat().st_size != size or actual != sha:
                    raise ValueError("R2 read-back differs")
            elif self.local:
                self.verify(rel, sha, size)
            else:
                self.verify(rel, sha, size, slots=slots)

        start = time.monotonic()
        if self.local:
            files.update(map(upload, names))
            sent = time.monotonic()
            for name in names:
                readback(name)
        else:
            # The weights file is about half the bytes. It takes every lane first; the other files then share them.
            big = max(names, key=lambda n: (ck/n).stat().st_size)
            rest = [n for n in names if n != big]
            with ThreadPoolExecutor(max_workers=parallel_files) as pool:
                files.update([upload(big, total_workers), *pool.map(upload, rest)])
                sent = time.monotonic()
                readback(big, total_workers)
                list(pool.map(readback, rest))
        stats.update(r2_upload=sent-start, r2_verify=time.monotonic()-sent,
                     bytes=sum(size for size,_ in files.values()))
        rec = dict(run=self.run, step=step, world=world, identity=identity, generation=generation, files=files,
                   permanent=permanent, losses=losses, loss_digest=checksum(losses), loader=summary, terminal=terminal)
        self.inventory(rec, generation)
        self.check_attempt()
        self.marker(f"{folder}/ready.json", rec)
        self.committed.add(step)
        self.cached_generation = generation
        stats["r2_seconds"] = time.monotonic()-started
        self.measurements.append(stats)
        return rec

    def commit_milestone(self, rec, marker, receipt):
        """Commit absent paths together, fenced by the revision we checked."""
        from huggingface_hub import CommitOperationAdd
        gen = rec["generation"]
        inventory = {f"ckpt/{gen}/{name}": (size, sha) for name, (size, sha) in rec["files"].items()
                     if rec["permanent"] == "full" or not name.startswith(("optim_", "loader_", "state_fp_"))}
        raw = encoded(receipt)
        inventory[marker] = len(raw), hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            for attempt in range(4):
                rev = self.api.repo_info(self.repo).sha
                operations = []
                for key, (size, sha) in inventory.items():
                    try:
                        self.verify(key, sha, size, True, revision=rev)
                    except FileNotFoundError:
                        pass
                    else:
                        if key != marker and getattr(self, "cached_generation", None) != gen:
                            try:
                                self.verify(key, sha, size)
                            except FileNotFoundError:
                                from huggingface_hub import hf_hub_download
                                source = Path(hf_hub_download(self.repo, f"{self.run}/{self.relative(key)}", revision=rev))
                                self.put(source, key)
                                self.verify(key, sha, size)
                        continue
                    path = Path(tmp)/Path(key).name
                    if key == marker:
                        path.write_bytes(raw)
                    else:
                        cached = (Path(self.readback.name)/path.name if
                                  getattr(self,"cached_generation",None) == gen and self.readback else None)
                        if cached and cached.is_file() and cached.stat().st_size == size and digest(cached) == sha:
                            path = cached
                        elif self.download(key, path, size) != sha:
                            raise ValueError("milestone repair source differs")
                    operations.append(CommitOperationAdd(path_in_repo=f"{self.run}/{self.relative(key)}",
                                                         path_or_fileobj=str(path)))
                if not operations:
                    return
                if attempt == 3:
                    raise RuntimeError("HF milestone conflicted repeatedly")
                self.check_attempt()
                try:
                    self.api.create_commit(repo_id=self.repo, operations=operations, parent_commit=rev,
                                           commit_message=f"Save milestone at step {rec['step']}")
                except Exception as exc:
                    if (getattr(getattr(exc,"response",None),"status_code",None) == 429
                            or self.api.repo_info(self.repo).sha == rev):
                        raise
                    # A changed head invalidates every absence check. Verify winners at the new head.
                    continue
                return

    def milestone(self, rec, *, copy=False):
        """Verify both copies. Only a missing HF payload or missing receipt is repairable."""
        started = time.monotonic()
        self.check_attempt()
        step, gen = rec["step"], rec["generation"]
        self.inventory(rec, gen)
        if self.rejected(gen):
            raise ValueError("rejected generation")
        if not rec["permanent"]:
            raise ValueError("generation is not permanent")
        rel = f"milestones/{step:06d}/saved_{step:06d}.ok"
        receipt = dict(generation=gen, inventory=checksum(rec))
        sides = [self.read(rel, hf) for hf in (False, True)]
        if any(side is not None and side != receipt for side in sides):
            raise ValueError("conflicting milestone")
        missing = False
        upload = verify = 0.
        if copy and not self.local:
            self.commit_milestone(rec, rel, receipt)
            self.verify(rel, hashlib.sha256(encoded(receipt)).hexdigest(), len(encoded(receipt)), True)
            upload = time.monotonic()-started
        for name, (size, sha) in rec["files"].items():
            if rec["permanent"] != "full" and name.startswith(("optim_", "loader_", "state_fp_")):
                continue
            key = f"ckpt/{gen}/{name}"
            start = time.monotonic()
            try:
                self.verify(key, sha, size, True)
            except FileNotFoundError:
                missing = True
                if copy and not self.local:
                    raise ValueError("HF commit missing milestone payload")
                if not copy:
                    self.verify(key, sha, size)
                    continue
                # A trainer can rewrite resume metadata while a copy is in flight.
                # Verify and upload a private snapshot of the committed R2 object.
                with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
                    path = Path(tmp)/name
                    if getattr(self, "cached_generation", None) == gen and self.readback:
                        path = Path(self.readback.name)/name
                    else:
                        self.download(key, path, size)
                    if path.stat().st_size != size or digest(path) != sha:
                        raise ValueError("milestone repair source differs")
                    self.put(path, key, True)
                upload += time.monotonic()-start
                start = time.monotonic()
                self.verify(key, sha, size, True)
            else:
                try:
                    if not copy or self.local and getattr(self, "cached_generation", None) != gen:
                        self.verify(key, sha, size)
                except FileNotFoundError:
                    missing = True
                    if copy:
                        if self.local:
                            source = self.hf / self.key(key)
                        else:
                            from huggingface_hub import hf_hub_download
                            source = Path(hf_hub_download(self.repo, f"{self.run}/{self.relative(key)}"))
                        self.put(source, key)
                        self.verify(key, sha, size)
            verify += time.monotonic() - start
        if copy:
            for hf in (True, False):
                if sides[hf] is None and (not hf or self.local):
                    self.marker(rel, receipt, hf)
            if getattr(self,"cached_generation",None) == gen:
                self.readback.cleanup()
                self.cached_generation = None
            self.verified[step] = checksum(rec)
            for stats in self.measurements:
                if stats["step"] == step and "hf_upload" not in stats:
                    stats.update(hf_upload=upload, hf_verify=verify, hf_seconds=time.monotonic()-started)
        return missing or None in sides

    def rescue(self, ck, step, world, losses, identity):
        folder = f"rescue/{step:06d}_{uuid.uuid4().hex}"
        files = {}
        for name in payload_names(step,world,(ck/f"panel_{step:06d}.json").exists()):
            path = ck/name
            size, sha = path.stat().st_size, digest(path)
            self.put(path, f"{folder}/{path.name}", True)
            self.verify(f"{folder}/{path.name}", sha, size, True)
            files[path.name] = [size, sha]
        self.marker(f"{folder}/ready.json", dict(files=files, losses=losses, identity=identity, world=world, step=step), True)
        self.pending[step] = folder
        (self.scratch/"pending.json").write_bytes(encoded(self.pending))

    def record_pending(self):
        path = self.scratch / "pending.json"
        path.write_bytes(encoded(self.pending))
        self.marker(f"pending/{time.time_ns():020d}_{uuid.uuid4().hex}.json", self.pending)


if __name__ == "__main__":
    run, root, namespace, local, filename, *destination = sys.argv[1:]
    store = Stores(run, Path(root), bool(int(local)), namespace=namespace, r2_only=bool(destination))
    path = Path(filename)
    if destination:
        store.put(path, destination[0])
    else:
        for hf in (False, True):
            store.put(path, f"metrics/{path.parent.name}/{path.name}", hf)
