"""Prepare with --plan; on-box entry point for both legs of the pretraining run."""
import argparse
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import shutil
from itertools import islice
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, suppress, contextmanager
import uuid

from checkpoints import DamagedTerminal, Stores, digest, checksum, progress
from validation import verify_terminal, validate_resume, loader_summary, check_losses
import transfers
from admission import leg_files, admit_parent, check_receipt, corpus_admission, scoped
from rehearsal import rows, expected_schedule, check_counts, check_metrics, compare, projected_seconds, ResourceSamples
from planning import (check_manifest, plan, s3_bound, estimates, TIMELINE, REHEARSAL_PROVISION_MIN, BILLED_BOOT_MIN,
                      rehearsal_limits, measured_times)
from peak import PEAK_WARMUP, PEAK_UPDATES, Gate as PeakGate, OverMemory

HERE = Path(__file__).resolve().parent


# The two metrics the production precheck reads. Every other rehearsal metric is telemetry (REVIEW_7 O7-7).
REQUIRED_METRICS = ("rehearsed.json", "rehearsal_verdict")


def kit(*args, local, timeout=None):
    if local:
        return
    cmd = ["kit", *map(str, args)]
    if args[0] != "metric" or os.environ.get("KIT_PREFLIGHT") != "1":
        subprocess.run(cmd, check=True, timeout=timeout)
        return
    required = args[1] in REQUIRED_METRICS
    for attempt in range(3 if required else 1):
        try:
            subprocess.run(cmd, check=True, timeout=30)
            return
        except (OSError, subprocess.SubprocessError) as exc:
            dashboard_event(f"kit metric {args[1]} failed ({type(exc).__name__}), attempt {attempt+1}")
            if required and attempt == 2:
                raise
            if required:
                time.sleep(2**attempt)


def dashboard_event(message):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{stamp}] {message}", flush=True)


def fetch(env, dest, local):
    receipt = json.loads(Path(env["MAIN_RECEIPT"]).read_text())
    prefix = env.get("MAIN_CORPUS_PREFIX") or receipt["prefix"]
    data = dest
    data.mkdir(parents=True, exist_ok=True)

    s3 = None if local else transfers.client()
    verified = set()
    def pickup(name):
        if name in verified:
            return
        path = data / name
        info = receipt["files"][name]
        if path.exists() and path.stat().st_size == info["bytes"] and digest(path) == info["sha256"]:
            verified.add(name)
            return
        started = time.monotonic()
        if env.get("KIT_PREFLIGHT") == "1" and not local:
            if shutil.disk_usage(data).free < info["bytes"] + 6*float(env["MAIN_STATE_GB"])*1e9:
                raise ValueError("insufficient space for next rehearsal shard and six generations")
        if local:
            source = Path(env["MAIN_LOCAL_CORPUS"]) / name
            if not path.exists():
                path.symlink_to(source)
        else:
            transfers.download_verified(s3, os.environ["KIT_R2_BUCKET"], f"{prefix}/{name}", info["bytes"],
                                        info["sha256"], path, progress(name, info["bytes"]),
                                        int(env.get("MAIN_PICKUP_STREAMS", 16)))
        if local and digest(path) != info["sha256"]:
            raise ValueError(f"corpus checksum mismatch: {name}")
        verified.add(name)
        if env.get("KIT_PREFLIGHT") == "1":
            with (dest/"pickup.jsonl").open("a") as log:
                print(json.dumps([name, path.stat().st_size, time.monotonic()-started]), file=log)
    pickup("manifest.json")
    manifest = json.loads((data / "manifest.json").read_text())
    return data, manifest, pickup, digest(Path(env["MAIN_RECEIPT"]))


def needed_files(active, cursors, validation):
    # Each rank may have prefetched a different distance. Keep the earliest unread file.
    index, offset = min(cursors, default=(0, 0))
    return active[index]["files"][offset:] + [name for stage in active[index+1:] for name in stage["files"]] + [validation]


def bundle_digest(folder):
    h = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder)
        if (not path.is_file() or "__pycache__" in rel.parts or rel.parts[0] in ("work", "APPROVED.json")
                or path.name == ".DS_Store" or rel.as_posix() in ("precheck-run.json", "precheck-preflight.json")):
            continue
        h.update(rel.as_posix().encode() + b"\0" + digest(path).encode() + b"\n")
    return h.hexdigest()


def runtime_inputs(cfg, kit):
    pack = kit / "envpack" / cfg["envpack"] / "pack.json"
    return dict(pack=cfg["envpack"], manifest=digest(pack), kernel=cfg["env"]["MAIN_FA3_REVISION"],
                variant=cfg["env"]["MAIN_FA3_VARIANT"])


def require_precheck(folder, mode, inputs):
    record = json.loads((folder / f"precheck-{mode}.json").read_text())
    parent = record.pop("parent_inventory")
    record.pop("rehearsal_inputs", None)
    if record != dict(mode=mode, inputs=inputs, bundle=bundle_digest(folder)):
        raise ValueError("precheck differs from frozen job or runtime inputs")


    return parent


def code_identity(folder, trainer, panel, inputs):
    modules = {f.name: digest(f) for f in folder.glob("*.py")}
    return checksum([modules, bundle_digest(trainer), bundle_digest(panel), inputs])

def training_identity(trainer, receipt_sha, p, seq, env):
    panel = Path(env.get("MAIN_TEST_PANEL", HERE/"panel"))
    recipe = env.get("MAIN_FROZEN_ENV") or json.loads((HERE/"job.json").read_text())["env"]
    implementation = code_identity(HERE, trainer, panel, env.get("MAIN_RUNTIME_INPUTS"))
    return checksum([implementation, recipe, receipt_sha, p, seq, env["MAIN_LOSS_BAND"]])


def branch_identity(identity, parent_run, weight_digest):
    return hashlib.sha256(f"{identity}:{parent_run}:{weight_digest}".encode()).hexdigest()


def schedule_flags(p, branch):
    horizon = p.get("horizon", p["steps"])
    cooldown = (horizon - p.get("real_fork",p["fork"])) / horizon if branch else 0
    return ["--wd-schedule", "flat", "--horizon-steps", p.get("horizon", p["steps"]), "--warmdown-ratio", cooldown]


def stop_minutes(env):
    if env.get("KIT_PREFLIGHT") != "1":
        env = {**env, **measured_times(env)}
    margin = float(env["MAIN_STOP_MARGIN_MIN"])
    required = float(env["MAIN_FULL_SAVE_MIN"]) + float(env["MAIN_PANEL_MIN"])
    if env.get("KIT_PREFLIGHT") == "1":
        limits = json.loads(env["MAIN_PF_LIMIT_SECONDS"])
        required = float(env["MAIN_FULL_SAVE_MIN"]) + sum(limits[k] for k in ("panel","validation","restore_validation"))/60
    if (not math.isfinite(margin) or min(float(env[k]) for k in ("MAIN_FULL_SAVE_MIN","MAIN_PANEL_MIN")) <= 0
            or not 0 < required <= margin):
        raise ValueError("stop margin must cover measured save, transfer and evaluation")
    return margin


def waiting(markers, milestones):
    ordered = sorted(markers)
    rolling = [m for m in ordered if int(m.stem.split("_")[1]) not in milestones]
    return [m for m in ordered if m not in rolling[:-1]], rolling[:-1]


def clean(ck, step):
    for path in ck.glob(f"*_{step:06d}*"):
        if path.name.startswith(("model_", "meta_", "panel_", "optim_", "loader_", "state_fp_")):
            path.unlink(missing_ok=True)


def stop_launcher(proc):
    """torchrun workers can lead separate process groups. Remember them before TERM."""
    from contextlib import suppress
    descendants = set()
    parents = [proc.pid]
    while parents:
        pid = parents.pop()
        with suppress(FileNotFoundError, ProcessLookupError):
            for child in Path(f"/proc/{pid}/task/{pid}/children").read_text().split():
                descendants.add(int(child))
                parents.append(int(child))
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    for pid in descendants:
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def trainer_command(env, p, work, local, mode, world, end, weights, request, peak=False):
    branch = mode == "branch-a"
    seq = 16 if local else 2048
    cmd = [sys.executable]
    if world > 1:
        cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}"]
    entry = "cooldown_rehearsal" if not local or env.get("KIT_PREFLIGHT") == "1" else "scripts.base_train"
    cmd += ["-m", entry, "--preset", "option-a", "--master-dtype", "fp32",
            "--opt-state-dtype", "fp32", "--device-type", "cpu" if local else "cuda",
            "--tokenizer", "gpt2-ctl16", "--loss-mask", "off", "--exact-loader", "--keep-crop-tail", "--state-fingerprint",
            "--stage-schedule", work / "schedule.json", "--model-tag", mode, "--num-iterations", end,
            "--max-seq-len", seq, "--device-batch-size", 1 if local else env["MAIN_DEVICE_BATCH"],
            "--total-batch-size", p["batch"], *schedule_flags(p, branch),
            "--final-lr-frac", 0, "--sample-every", -1, "--core-metric-every", -1, "--save-every", -1,
            "--rolling-seconds", 0 if env.get("KIT_PREFLIGHT") == "1" else env["MAIN_ROLLING_SECONDS"],
            "--eval-every", PEAK_WARMUP if peak else env["MAIN_EVAL_EVERY"], "--eval-tokens", 32 if local else env["MAIN_EVAL_TOKENS"],
            "--fused-ce", env["MAIN_FUSED_CE"], "--stop-request", request,
            "--loss-log", work / "loss.jsonl", "--results-json", work / "result.json"]
    if weights:
        cmd += ["--weight-steps", *weights]
    if local:
        cmd += ["--depth", 2, "--aspect-ratio", 24, "--head-dim", 16]
    else:
        cmd += ["--require-fa3", "--mem-cap", env.get("KIT_MEM_FRACTION", "0")]
    if env["MAIN_FP8"] == "on":
        cmd += ["--fp8", "--no-fp8-head", "--fp8-weight-cache", "--inductor-emulate-casts", env["MAIN_EMULATE"]]
    if peak:
        cmd += ["--warmup-frac", -1, "--warmup-steps", PEAK_WARMUP, "--no-save-final",
                "--fingerprint-log", work/"fingerprint.jsonl"]
    else:
        cmd += ["--panel-dir", env.get("MAIN_TEST_PANEL", HERE/"panel"), "--panel-every", -1]
    return cmd


def save_evidence(stores, namespace, leg, start, work, extra=(), budget=60):
    """Best effort and bounded: 10 s a file and `budget` seconds a call. It never raises."""
    missing = []
    finish = time.monotonic() + budget
    for name in ("fingerprint.jsonl", "evaluations.jsonl", "trainer.log", *extra):
        try:
            remaining = min(10, finish-time.monotonic())
            if remaining <= 0:
                raise subprocess.TimeoutExpired("evidence", budget)
            subprocess.run([sys.executable, str(HERE/"checkpoints.py"), stores.run, str(stores.scratch),
                            namespace, str(int(stores.local)), str(work/name), f"evidence/{leg}/{start}/{name}"],
                           check=True, timeout=remaining)
        except (OSError, subprocess.SubprocessError):
            missing.append(name)
    dashboard_event(f"{leg} evidence at step {start}: " + ("missing " + ", ".join(missing) if missing else "saved"))


def train(env, p, schedule, data, stores, identity, local, mode, root, world, pickup, validation, parent, stop=None):
    # Each new process starts in a fresh folder. Only verified remote state enters it.
    work = root / uuid.uuid4().hex
    work.mkdir(parents=True)
    ck = work / "base_checkpoints" / mode
    seq = 16 if local else 2048
    branch = mode == "branch-a"
    end = p["steps"] if branch else p["fork"]
    weights = p["m3"][:-1] if branch else p["m1"]
    if env.get("KIT_PREFLIGHT") == "1":
        weights = [] if branch else weights[:1]  # exercise one two-place weight save at the real size
    (work / "schedule.json").write_text(json.dumps(schedule[2:] if branch else schedule[:2]))
    request = work / "STOP"
    cmd = trainer_command(env, p, work, local, mode, world, end, weights, request)
    if stop:
        cmd += ["--stop-at-step", stop]
    milestones = [*weights, end]
    origin = p["fork"] if branch else 0
    active = schedule[2:] if branch else schedule[:2]
    if env.get("KIT_PREFLIGHT") == "1" or local:
        cmd += ["--fingerprint-log", work / "fingerprint.jsonl"]
    restore_started = time.monotonic()
    def validate(record, dest):
        verify_terminal(dest, record["step"], world)
        validate_resume(record, dest, origin, end, active, 1 if local else int(env["MAIN_DEVICE_BATCH"]), seq, data, pickup)
    resume = stores.recover(end, ck, identity, world, validate)
    cursors = []
    if resume:
        stores.pickup_times["restore_validation"] = time.monotonic()-restore_started-stores.pickup_times["restore"]
        r2_receipt = stores.read("completion.json")
        try:
            hf_receipt = stores.read("completion.json", True)
        except Exception:
            if r2_receipt:
                raise
            hf_receipt = None
        sides = [r2_receipt, hf_receipt]
        prior = sides[0] or sides[1]
        if prior:
            check_receipt(prior, stores, resume, identity, origin, end, milestones)
            if any(side and side != prior for side in sides):
                raise ValueError("conflicting completion receipts")
            reconcile(stores, resume, milestones, env, local)
            for hf, side in enumerate(sides):
                if side is None:
                    stores.marker("completion.json", prior, hf)
            return work, resume, prior["outcome"] == "partial", True
        import torch
        for rank in range(world):
            saved = torch.load(ck / f"loader_{resume['step']:06d}_rank{rank}.pt", map_location="cpu", weights_only=False)["loader"]
            cursors.append((saved["index"], saved["loader"]["pos"]["pq_idx"]))
        cmd += ["--resume-from-step", resume["step"]]
    elif branch:
        trunk, fork = parent
        source = work / "fork"
        stores.pickup_times["fork_restore"] = trunk.restore(fork, source)
        stores.pickup_times["fork_restore_validation"] = time.monotonic()-restore_started-stores.pickup_times["fork_restore"]
        if fork["world"] != world:
            raise ValueError("fingerprinted fork requires the saved rank count")
        cmd += ["--branch-from", source, "--branch-step", p["fork"]]
    start = resume["step"] if resume else origin
    history = resume["losses"] if resume else []
    check_losses(history, origin, start)
    before = time.monotonic()
    journal = data/"pickup.jsonl"
    transfer_offset = journal.stat().st_size if journal.exists() else 0
    needed = [validation] if env.get("KIT_PREFLIGHT") == "1" else needed_files(active, cursors, validation)
    if env.get("KIT_PREFLIGHT") == "1":
        if not resume:
            refcmd = [sys.executable] + (["-m","torch.distributed.run","--standalone",f"--nproc_per_node={world}"] if world>1 else [])
            reference_started = time.monotonic()
            subprocess.run([*refcmd, str(HERE/"data_reference.py"), str(work), str(data), str(end),
                            "1" if local else env["MAIN_DEVICE_BATCH"], str(seq), str(p["batch"])],
                           env=dict(env, CUDA_VISIBLE_DEVICES="", NANOCHAT_TOKENIZER="gpt2-ctl16", NANOCHAT_LOSS_MASK="off"), check=True)
            stores.pickup_times["data_reference_with_fetch"] = time.monotonic()-reference_started
    for name in needed:
        pickup(name)
    seconds = time.monotonic() - before
    dashboard_event(f"corpus pickup {seconds:.3f}s ({len(needed)} files)")
    stores.pickup_times["resumed" if resume else "cold"] = seconds
    if not local:
        # launchkit's existing log uploader and private dashboard can both read this path.
        logdir = Path(env.get("KIT_HOME", "/kit")) / "logs"
        (work / "loss.jsonl").symlink_to(logdir / f"{mode}-{work.name}.loss.jsonl")
    (work / "loss.jsonl").touch()  # terminal rolling recovery can execute zero further updates
    child_env = dict(env, NANOCHAT_BASE_DIR=str(work), NANOCHAT_DATA_DIR=str(data), PYTHONUNBUFFERED="1")
    stores.committed = {start} if resume else set()
    def guard():
        for marker in ck.glob("saved_*.ok"):
            st = int(marker.stem.split("_")[1])
            if st not in stores.committed and (st in (end, stop) or json.loads(marker.read_bytes()).get("partial")):
                hold(stores, env, local, f"uncommitted terminal generation {st}")
                break
    proc = None
    term_requested = False
    def terminate(signum, frame):
        nonlocal term_requested
        term_requested = True
        if proc is not None:
            guard()
            stop_launcher(proc)
            guard()
            os._exit(128 + signum)

    @contextmanager
    def custody_window():
        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            yield
        except BaseException:
            guard()
            if proc is not None and proc.poll() is None:
                stop_launcher(proc)
                guard()
            raise
        finally:
            signal.signal(signal.SIGTERM, previous)

    stores.pending.clear()
    for generation in stores.generations(end):
        saved = stores.read(f"ckpt/{generation}/ready.json")
        if saved and saved["permanent"] and saved["identity"] == identity and not stores.read(f"milestones/{saved['step']:06d}/saved_{saved['step']:06d}.ok"):
            stores.pending.setdefault(saved["step"], generation)
    terminal = resume
    failed = set()
    unpublished = set()
    retry_at, delays = {}, {}
    def retry_pending():
        for previous, generation in list(stores.pending.items()):
            if time.monotonic() < retry_at.get(previous, 0):
                continue
            try:
                stores.milestone(stores.read(f"ckpt/{generation}/ready.json"), copy=True)
            except Exception:
                delay = delays[previous] = min(120, delays.get(previous, 5)*2)
                retry_at[previous] = time.monotonic()+delay
            else:
                del stores.pending[previous]
                stores.record_pending()
                if not local and previous != start:
                    clean(ck, previous)
        return terminal

    def publish(marker):
        st = int(marker.stem.split("_")[1])
        partial = json.loads(marker.read_text()).get("partial")
        permanent = ("full" if st == end else "weights") if st in milestones else None
        if permanent and not math.isfinite(json.loads((ck/f"panel_{st:06d}.json").read_bytes())["mean_bpb"]):
            raise ValueError("invalid milestone panel")
        with (work/"loss.jsonl").open() as f:
            losses = history + [json.loads(line) for line in islice(f, st-start)]
        check_losses(losses, origin, st)
        # A zero-update terminal replay reuses its already committed generation.
        if resume and st == start and resume["permanent"] == permanent:
            return resume
        is_terminal = bool(partial or st in (end, stop))
        summary = None if is_terminal else loader_summary(ck, st, world)
        for attempt in range(3):
            try:
                rec = stores.publish(ck, st, world, identity, permanent, losses, summary, is_terminal)
                break
            except DamagedTerminal as exc:
                previous = terminal["step"] if terminal else origin
                print(json.dumps(dict(status="partial", step=previous, damaged_step=st)), flush=True)
                raise ValueError(f"partial at {previous}: {exc}") from exc
            except Exception:
                if attempt < 2:
                    time.sleep(.05 if local else 2**attempt)
                elif is_terminal:
                    stores.rescue(ck, st, world, losses, identity)
                    raise
                elif permanent:
                    unpublished.add(marker)
                    return terminal
                else:
                    failed.add(st)
                    return terminal
        for previous in failed:
            clean(ck, previous)
        failed.clear()
        unpublished.discard(marker)
        stats = stores.measurements[-1]
        stats["permanent"] = bool(permanent)
        if permanent:
            try:
                stores.milestone(rec, copy=True)
            except Exception:
                stores.pending[st] = rec["generation"]
                retry_at[st] = time.monotonic()+5
                stores.record_pending()
                return rec
        if not local and not (Path(env.get("KIT_HOME", "/kit"))/"state/HOLD").exists():
            clean(ck, st)
        return rec

    def upload_process_evidence():
        extra = []
        if not resume:
            extra = [f"reference-{r}.json" for r in range(world)] + ["comparison.json"]
            try:
                context = dict(p=p, branch=branch, local=local, band=float(env["MAIN_LOSS_BAND"]),
                               stages=schedule, scale=float(env.get("MAIN_REPLAY_SCALE", 1)), world=world,
                               device_batch=int(env["MAIN_DEVICE_BATCH"]))
                (work/"comparison.json").write_text(json.dumps(context))
            except Exception:
                pass  # save_evidence reports missing files
        save_evidence(stores, f"attempts/{int(env.get('KIT_ATTEMPT', 1))}/", mode, start, work, extra)

    trainer = Path(env.get("MAIN_TRAINER", HERE / "trainer"))
    kit("phase", "train", "--stall-min", 12, local=local)
    with (work/"trainer.log").open("w") as log:
        future = None
        seen = set()
        offset = 0
        deadline = float(env.get("KIT_DEADLINE", "inf")) - 180 - 60*stop_minutes(env)
        with ExitStack() as cleanup, ThreadPoolExecutor(max_workers=1) as uploader, custody_window():
            launched = time.monotonic()
            proc = subprocess.Popen(list(map(str, cmd)), cwd=trainer, env=child_env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            if env.get("KIT_PREFLIGHT") == "1":
                cleanup.callback(upload_process_evidence)
            if term_requested:
                terminate(signal.SIGTERM,None)
            while True:
                if time.time() >= deadline:
                    request.touch()
                rc = proc.poll()
                if rc:
                    raise RuntimeError(f"trainer exited {rc}; inspect {work}/trainer.log")
                if future is None or future.done():
                    if future:
                        terminal = future.result()
                        future = None
                    ready, skip = waiting(set(ck.glob("saved_*.ok")) - seen, milestones)
                    for marker in skip:
                        clean(ck, int(marker.stem.split("_")[1]))
                    seen.update(skip)
                    if ready:
                        seen.add(ready[0])
                        future = uploader.submit(publish, ready[0])
                    elif rc == 0:
                        break
                    elif any(retry_at.get(st, 0) <= time.monotonic() for st in stores.pending):
                        future = uploader.submit(retry_pending)
                with (work/"trainer.log").open() as f:
                    f.seek(offset)
                    lines = f.read()
                    offset = f.tell()
                if lines:
                    print(lines, end="", flush=True)
                time.sleep(.1 if local else 1)
    if env.get("KIT_PREFLIGHT") == "1":
        log = work/"fingerprint.jsonl"
        first = next((r for r in rows(log) if "batches" in r), None) if log.exists() else None
        evaluations = rows(work/"evaluations.jsonl") if (work/"evaluations.jsonl").exists() else []
        if first:
            lines = (work/"trainer.log").read_text().splitlines()
            entered, = (float(line.split()[-1]) for line in lines if line.startswith("Trainer started "))
            initial = sum(e["seconds"] for e in evaluations if e["started"] < first["finished_at"])
            stores.pickup_times[f"launch_{start}"] = entered-launched
            stores.pickup_times[f"initial_validation_{start}"] = initial
            stores.pickup_times[f"first_update_{start}"] = first["finished_at"]-entered-initial
        for i, row in enumerate(evaluations):
            stores.pickup_times[f"{row['operation']}_{start}_{i}"] = row["seconds"]
        if not resume:
            with journal.open() as log:
                log.seek(transfer_offset)
                transfers = [json.loads(line) for line in log]
            elapsed = sum(seconds for _, _, seconds in transfers)
            if elapsed:
                rate = sum(size for _,size,_ in transfers)/elapsed
                sizes = json.loads(Path(env["MAIN_RECEIPT"]).read_bytes())["files"]
                # The leg's shards are on verified local disk after production admission.
                stores.pickup_times["projected_cold"] = 0.
                stores.pickup_times["projected_admission_read"] = (sizes["manifest.json"]["bytes"]
                    + sum(sizes[f]["bytes"] for f in needed_files(active, [], validation)))/rate
                kit("metric", f"{mode}_pickup_MB_per_second", rate/1e6, local=local)
            stores.pickup_times["cold"] = elapsed
    result = json.loads((work/"result.json").read_bytes())
    actual = result.get("stopped_at_step", end)
    for marker in sorted(unpublished):
        publish(marker)
        if marker in unpublished:
            hold(stores, env, local, f"permanent generation still local: {marker.name}")
            raise IOError("unpublished permanent generation")
    if not terminal or terminal["step"] != actual:
        raise ValueError("missing terminal generation")
    check_losses(terminal["losses"], origin, actual)
    if result.get("num_iterations") != end or (actual == end and "stopped_at_step" not in result and
            result["time_breakdown"]["steps"] != end-start):
        raise ValueError("trainer update coverage differs")
    if not local:
        source = Path(result["fa3_source"])
        if (source.name != env["MAIN_FA3_VARIANT"] or source.parents[1].name != env["MAIN_FA3_REVISION"]
                or source.parents[3].name != "models--kernels-community--flash-attn3"
                or source != Path(env["NANOCHAT_FA3_DIR"]).resolve()):
            raise ValueError("worker loaded a different FA3 kernel")
    return work, terminal, actual < end and bool(json.loads((ck/f"saved_{actual:06d}.ok").read_bytes()).get("partial")), False


class ProofFailure(ValueError):
    pass


class TimingFailure(ValueError):
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--dashboard-config", action="store_true", help="print the private pusher config after sizing")
    parser.add_argument("--cpu-test", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE / "job.json").read_text())
    env = {**cfg["env"], **os.environ}
    env["MAIN_RECEIPT"] = str(HERE / env["MAIN_RECEIPT"])
    local = args.cpu_test
    if local and (env.get("CUDA_VISIBLE_DEVICES") != "" or env.get("KIT_HOME")):
        raise ValueError("CPU test requires hidden CUDA and local stores")
    batch = int(env.get("MAIN_TEST_BATCH", 32)) if local else int(env.get("MAIN_TOTAL_BATCH", 2097152))
    p = plan(env, batch)
    if args.dashboard_config:
        if not p["steps"]:
            raise ValueError("dashboard needs the frozen step count")
        end = p["fork"] if env["MAIN_MODE"] == "trunk" else p["steps"]
        print(json.dumps(dict(run=cfg["run"], title=f"Shape X {env['MAIN_MODE']}", config=dict(
            steps_total=end, batch=batch, tokens_target=end*batch, phase_b_start=p["fork"],
            ema_start=end+1, price_h=float(env["MAIN_PRICE_H"]), cap=550 if env["MAIN_MODE"]=="trunk" else 135,
            model="Shape X 1.591B", data="B_moderate staged", hardware="excesssupply 8 x H100 on demand")), indent=2))
        return
    if args.plan:
        p["rehearsal_minutes"] = TIMELINE
        job_minutes = sum(TIMELINE.values())
        expected = job_minutes + BILLED_BOOT_MIN
        duration = REHEARSAL_PROVISION_MIN + math.ceil(job_minutes*1.3)
        p["rehearsal_budget"] = dict(job_minutes=job_minutes, expected_paid_minutes=expected, expected_usd=expected*24/60,
                                     provision_minutes=REHEARSAL_PROVISION_MIN, max_min=duration, ceiling_usd=(duration+10)*24/60+cfg["max_failed_start_usd"])
        p["rehearsal_budget"]["by_price"] = {rate: dict(expected_usd=expected*rate/60,
            ceiling_usd=(duration+10)*rate/60+cfg["max_failed_start_usd"]) for rate in (24,32)}
        p["stop_margin"] = dict(minutes=stop_minutes(env),
                                minutes_per_save=float(measured_times(env).get("MAIN_FULL_SAVE_MIN", env["MAIN_FULL_SAVE_MIN"])),
                                longest_evaluation_minutes=float(measured_times(env).get("MAIN_PANEL_MIN",env["MAIN_PANEL_MIN"])),
                                )
        receipt = Path(env["MAIN_RECEIPT"])
        p["s3_bound_tokens"] = (s3_bound(json.loads(receipt.read_text())["stages"], cfg["gpu_count"], 2048,
                                         batch, float(env["MAIN_FORK_FRAC"])) if receipt.is_file() else "pending corpus receipt")
        p["s3_floor_estimate_tokens"] = int(44e9 * .18 * 1.03 * 2048 / 2050 / (1 - float(env["MAIN_FORK_FRAC"])))
        ceiling = p["s3_bound_tokens"] if receipt.is_file() else p["s3_floor_estimate_tokens"]
        p["headroom_comparison"] = estimates(env, batch, ceiling, 24)
        p["headroom_comparison_32"] = estimates(env, batch, ceiling, 32)
        print(json.dumps(p, indent=2))
        return
    pre = env.get("KIT_PREFLIGHT") == "1"
    state = Path(env.get("KIT_HOME", "/kit"))/"state/status.json" if pre and not local else None
    with ResourceSamples(state) as resources:
        try:
            execute(cfg, env, p, batch, pre, local, resources)
        except (TimingFailure, ProofFailure):
            raise
        except Exception as exc:
            if pre and hasattr(resources, "active_store"):
                store = resources.active_store
                evidence = dict(phase=resources.phase, result="failed", reason=type(exc).__name__,
                                checkpoints=store.measurements, pickup=store.pickup_times,
                                timing_misses=resources.timing_misses, peak_gb=resources.peak_gb)
                # A failed backend must not mask the original correctness failure.
                with suppress(Exception):
                    kit("metric", f"{resources.phase}_failure", json.dumps(evidence), local=local)
                with suppress(Exception):
                    store.marker("phase-failure.json", evidence)
            raise


def execute(cfg, env, p, batch, pre, local, resources):
    if not local:
        os.environ["MAIN_PICKUP_STREAMS"] = env["MAIN_PICKUP_STREAMS"]
        kit_home = Path(env.get("KIT_HOME", "/kit"))
        sys.path.insert(0, str(kit_home / "onbox"))
        inputs = runtime_inputs(cfg, kit_home)
        checked_parent = require_precheck(HERE, "preflight" if pre else "run", inputs)
        if (any(key not in cfg["env"] for key in env if key.startswith("MAIN_")) or
                Path(env["MAIN_RECEIPT"]) != HERE / cfg["env"]["MAIN_RECEIPT"] or
                any(env.get(key) != value for key, value in cfg["env"].items() if key != "MAIN_RECEIPT")):
            raise ValueError("runtime configuration differs from precheck")
        fa3 = json.loads((kit_home / "state/fa3.json").read_text())
        if (fa3["repo"], fa3["revision"], fa3["variant"]) != ("kernels-community/flash-attn3", inputs["kernel"], inputs["variant"]):
            raise ValueError("runtime FA3 differs from frozen kernel")
        os.environ["NANOCHAT_FA3_DIR"] = env["NANOCHAT_FA3_DIR"] = str(kit_home / "state/fa3-variant")
        env["MAIN_RUNTIME_INPUTS"] = json.dumps(inputs, sort_keys=True)
    if not p["steps"]:
        raise ValueError("freeze MAIN_TOKENS or measured MAIN_TPS first")
    world = 1 if local else int(env.get("KIT_GPU_COUNT", cfg["gpu_count"]))
    mode = env["MAIN_MODE"]
    if mode not in ("trunk", "branch-a"):
        raise ValueError("unknown job mode")
    root = Path(env.get("MAIN_WORK", HERE / "work")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = env.get("KIT_RUN", cfg["run"])
    namespace = f"attempts/{int(env.get('KIT_ATTEMPT', 1))}/" if pre else ""
    admission_started = time.monotonic()
    stores = Stores(run, root, local, namespace=namespace)
    kit("phase", "fetch", "--stall-min", 12, local=local)
    if not local:
        raw = json.loads(Path(env["MAIN_RECEIPT"]).read_bytes())
        env["MAIN_CORPUS_PREFIX"] = scoped(env.get("MAIN_CORPUS_PREFIX") or raw["prefix"], run)
    data, m, pickup, receipt_sha = fetch(env, root / f"data-{uuid.uuid4().hex}", local)
    kit("phase", "check", "--stall-min", 12, local=local)
    seq = 16 if local else 2048
    bound = s3_bound(m["stages"], world, seq, batch, float(env["MAIN_FORK_FRAC"]))
    print("Weakest-rank S3 bound (full plan tokens):", bound, flush=True)
    schedule = check_manifest(m, p, world, seq)
    real_plan = p
    if not local:
        receipt = json.loads(Path(env["MAIN_RECEIPT"]).read_bytes())
        names = ["manifest.json"] if pre else leg_files(m, mode)
        corpus_bytes = 0 if pre else sum(receipt["files"][n]["bytes"] for n in names)
        if shutil.disk_usage(root).free < corpus_bytes + 6*float(env["MAIN_STATE_GB"])*1e9:
            raise ValueError("free disk below corpus plus six generations")
        corpus_admission(receipt, env["MAIN_CORPUS_PREFIX"], stores.s3, stores.bucket, p, world, manifest_only=pre, names=names, pickup=pickup, manifest=m)
    if pre:
        env.update(rehearsal_limits(env))
        # Both legs execute KIT_MAX_STEPS updates, with a shared synthetic fork.
        updates = int(env["KIT_MAX_STEPS"])
        horizon = p["steps"]
        p = plan(dict(env, MAIN_FORK_FRAC=".5", MAIN_S1_FRAC=".3"), batch, 2 * updates)
        p["horizon"] = horizon
        p["real_fork"] = real_plan["fork"]
        if mode == "branch-a":
            env["MAIN_TRUNK_RUN"] += "-pf"
            env["MAIN_REPLAY_WINDOW"] = json.dumps([p["fork"], updates, real_plan["fork"], real_plan["steps"]])
        schedule = check_manifest(m, p, world, seq)
    if not local and mode == "branch-a":
        # Frozen job settings may name in-scope, server-side mirrors for each machine.
        # Templates accept the kit run name (including the distinct preflight suffix).
        env["MAIN_FORK_R2_PREFIX"] = scoped(env["MAIN_FORK_R2_PREFIX"], run)
    trainer = Path(env.get("MAIN_TRAINER", HERE / "trainer"))
    identity = training_identity(trainer, receipt_sha, p, seq, env)
    parent = None
    if mode == "branch-a":
        parent_ns = f"attempts/{int(env.get('MAIN_PARENT_ATTEMPT', 1))}/" if pre else ""
        trunk = Stores(env["MAIN_TRUNK_RUN"], root, local, None if local else env["MAIN_FORK_R2_PREFIX"], parent_ns)
        parent_env = json.loads((HERE/"parent-job.json").read_text())["env"] if (HERE/"parent-job.json").exists() else cfg["env"]
        parent_id = training_identity(trainer, receipt_sha, p, seq, dict(env, MAIN_FROZEN_ENV=parent_env))
        fork = admit_parent(trunk, parent_id, p["fork"], [*(p["m1"][:1] if pre else p["m1"]), p["fork"]], repair=True)
        if not local and checksum(fork) != checked_parent:
            raise ValueError("parent differs from precheck")
        parent = trunk, fork
        identity = branch_identity(identity, trunk.run, checksum(fork))
    combined = pre and mode == "trunk" and env.get("MAIN_PREFLIGHT_BOTH") == "1"
    timing_misses = []
    proof_failures = []
    for mode in (["trunk", "branch-a"] if combined else [mode]):
        peak_failed = None
        if combined and mode == "branch-a":
            admission_started = time.monotonic()
            parent = stores, rec
            identity = branch_identity(identity, stores.run, checksum(rec))
            stores = Stores(run, root, local, namespace=namespace+"branch-a/")
            env["MAIN_REPLAY_WINDOW"] = json.dumps([p["fork"], updates, real_plan["fork"], real_plan["steps"]])
        if pre and stores.read("start.json"):
            raise ValueError("preflight already started; a fresh attempt is required")
        stores.start(identity, world, env.get("KIT_ATTEMPT",1))
        if pre:
            resources.active_store, resources.phase = stores, mode
            resources.timing_misses = timing_misses
        stores.pickup_times["admission"] = time.monotonic()-admission_started
        env["PYTHONPATH"] = os.pathsep.join(map(str, [trainer, HERE, HERE / "shim", env.get("PYTHONPATH", "")]))
        env.setdefault("TIKTOKEN_CACHE_DIR", str(HERE / "tiktoken"))
        stop = int(env.get("MAIN_TEST_STOP", "0")) if local else 0
        if pre:
            stop = (p["s2"]+p["fork"])//2 if mode == "trunk" else p["fork"]+1
        sys.path[:0] = [str(trainer), str(HERE / "shim")]
        if pre and mode == "branch-a":
            scale = expected_schedule(p, False, local).get_lr_multiplier(p["fork"]-1)
            env["MAIN_REPLAY_SCALE"] = str(scale)
        else:
            scale = 1.0

        def leg(stop=None):
            return train(env, p, schedule, data, stores, identity, local, mode, root, world, pickup,
                         m["shard_order"][-1], parent, stop=stop)

        work, rec, partial, finished = leg(stop)
        if pre:
            if finished or partial or rec["step"] != stop:
                raise ValueError("preflight missed the forced restart")
            first = work
            work, rec, partial, finished = leg()
            if partial or finished:
                raise ValueError("preflight incomplete after restart")
        origin = p["fork"] if mode == "branch-a" else 0
        end = p["steps"] if origin else p["fork"]
        step = rec["step"]
        if step != end and not partial and not (local and stop and not pre and step == stop):
            raise ValueError("unexpected end of training")
        milestones = p["m3"][:-1] if origin else p["m1"]
        milestones = [*(([] if origin else milestones[:1]) if pre else milestones), end]
        if not finished and (step == end or partial):
            if step == end and not partial and rec["permanent"] != "full":
                raise ValueError("complete leg requires a permanent terminal generation")
            reconcile(stores, rec, milestones, env, local)
            for measurement in stores.measurements:
                for key, value in measurement.items():
                    if key not in ("step", "permanent"):
                        kit("metric", f"{mode}_checkpoint_{measurement['step']}_{key}", value, local=local)
            for key, seconds in stores.pickup_times.items():
                kit("metric", f"{mode}_{key}_pickup_seconds", seconds, local=local)
            if pre:
                resources.check()
                comparison = {}
                try:
                    refs = [json.loads((first/f"reference-{r}.json").read_bytes()) for r in range(world)]
                    comparison = compare(first/"fingerprint.jsonl", work/"fingerprint.jsonl", refs, p,
                                         bool(origin), local, float(env["MAIN_LOSS_BAND"]), schedule, scale,
                                         int(env["MAIN_DEVICE_BATCH"]))
                except Exception as exc:
                    proof_failures.append(dict(leg=mode, check="compare", message=str(exc)))
                if comparison and not local:
                    try:  # telemetry only; compare already checked per-rank memory
                        memory = [r["memory"] for folder in (first,work) for r in rows(folder/"fingerprint.jsonl") if "memory" in r]
                        for rank, samples in enumerate(zip(*memory,strict=True)):
                            for key, values in zip(("allocated","reserved","smi_used"), zip(*samples,strict=True),strict=True):
                                kit("metric", f"{mode}_rank{rank}_{key}_bytes", max(values), local=False)
                    except ValueError as exc:
                        dashboard_event(f"{mode} memory metrics skipped: {exc}")
                resources.peak_gb = stores.peak_gb = max(comparison.get("peak_gb", 0), resources.peak_gb)
                leg_misses = []
                projection = None
                if not partial:
                    for name, check, args in (("check_counts", check_counts, (stores,p,bool(origin),stop,milestones,int(env["MAIN_EVAL_EVERY"]))),
                                        ("check_metrics", check_metrics, (stores,env,local,leg_misses))):
                        try:
                            check(*args)
                        except Exception as exc:
                            proof_failures.append(dict(leg=mode, check=name, message=str(exc)))
                    timing_misses.extend(dict(leg=mode, **m) for m in leg_misses)
                    if not any(f["leg"] == mode and f["check"] != "compare" for f in proof_failures):
                        projection = projected_seconds(stores, real_plan, origin != 0, env)
                        kit("metric", f"{mode}_projected_full_seconds", json.dumps(projection), local=local)
                kit("metric", "peak_mem_gb", stores.peak_gb, local=local)
            stores.check_attempt()
            receipt = dict(run=run, leg=mode, attempt=env.get("KIT_ATTEMPT","1"), step=step,
                           outcome="partial" if partial else "complete", inventory=checksum(rec),
                           generation=rec["generation"], origin=origin, updates=step-origin,
                           planned_updates=end-origin, milestones=milestones)
            if pre:
                receipt["proof_failures"] = list(proof_failures)
                for field in ("restart_loss_delta", "restart_loss_band_exceeded"):
                    if field in comparison:
                        receipt[field] = comparison[field]
                        kit("metric", f"{mode}_{field}", comparison[field], local=local)
                if origin:
                    receipt["replay_scale"] = scale
                    kit("metric", f"{mode}_replay_scale", scale, local=local)
                receipt["measurements"] = dict(checkpoints=stores.measurements, pickup=stores.pickup_times,
                                               projection=projection, peak_gb=stores.peak_gb)
                receipt["timing_misses"] = list(timing_misses)
                kit("metric", f"{mode}_custody", "proof failed" if any(f["leg"] == mode for f in proof_failures)
                    else "pass", local=local)
                kit("metric", f"{mode}_timing_misses", json.dumps(leg_misses), local=local)
            final = pre and (not combined or mode == "branch-a")
            if combined and mode == "branch-a":
                custody = {"trunk": parent[0].read("completion.json"), "branch": receipt.copy()}
                stores.marker("custody.json", custody)
                from peak import run_peak
                kit("phase", "peak", "--stall-min", 12, local=local)
                resources.phase = "peak"
                peak_env = env.copy()
                peak_env.pop("MAIN_REPLAY_WINDOW", None)
                peak_env.pop("MAIN_REPLAY_SCALE", None)
                evidence_seconds = 0
                def save_peak(work):
                    nonlocal evidence_seconds
                    started = time.monotonic()
                    save_evidence(stores, namespace, "peak", 0, work, ("result.json", "loss.jsonl"))
                    evidence_seconds = time.monotonic()-started
                peak_started = time.monotonic()
                try:
                    # Precheck already replayed the packing order against receipt-bound shards.
                    needed = schedule[0]["files"] if local else json.loads(
                        (HERE/"precheck-preflight.json").read_bytes())["rehearsal_inputs"]
                    inputs_needed = [n for n in schedule[0]["files"] if n in needed and not (data/n).is_file()]
                    evidence = run_peak(peak_env, real_plan, schedule[0], data, root, local, world,
                                        pickup_files=inputs_needed, save_evidence=save_peak)
                    resources.check()
                    if not local and resources.peak_gb > float(env["KIT_TARGET_MEM_GB"])*float(env.get("KIT_MEM_HEADROOM", ".85")):
                        raise OverMemory("peak phase exceeded device memory limit")
                except Exception as exc:
                    # Worker exit, pickup, timeout and sampler failures are never called instability (R7-5).
                    status = exc.status if isinstance(exc, PeakGate) else "peak phase did not complete"
                    evidence = dict(status=status, reason=str(exc), **getattr(exc, "evidence", {}))
                    peak_failed = evidence
                evidence["seconds"] = time.monotonic()-peak_started-evidence_seconds
                if not peak_failed:
                    kit("metric", "peak_mem_gb", resources.peak_gb, local=local)
                    peak_limit = float(env["MAIN_PF_PEAK_SECONDS"])
                    if evidence["seconds"] > peak_limit:
                        timing_misses.append(dict(leg="peak", operation="peak_phase", seconds=evidence["seconds"], limit=peak_limit))
                receipt["peak"] = evidence
                kit("metric","peak_result",json.dumps(evidence),local=local)
                stores.marker("peak-result.json", evidence)
                stores.marker("peak-result.json", evidence, True)
            proof = None
            if final:
                # The pass record is written last (R7-6): every check that can still fail runs first.
                try:
                    resources.check()
                except Exception as exc:
                    proof_failures.append(dict(leg="final", check="resources", message=str(exc)))
                verdict = ("proof failed" if proof_failures else peak_failed["status"] if peak_failed
                           else "timing failed" if timing_misses else "pass")
                receipt.update(verdict=verdict, proof_failures=list(proof_failures), timing_misses=list(timing_misses))
                if combined and verdict == "pass":
                    proof = {"code": code_identity(HERE, trainer, HERE/"panel", inputs if not local else {})}
                    receipt["rehearsed.json"] = proof
            stores.marker("completion.json", receipt, True)
            stores.marker("completion.json", receipt)
            for filename in ("loss.jsonl","result.json"):
                try:
                    if pre:
                        subprocess.run([sys.executable, str(HERE/"checkpoints.py"), run, str(root), stores.namespace,
                                        str(int(local)), str(work/filename)], check=True, timeout=10)
                    else:
                        kit("save", work/filename, "--as", stores.relative(f"metrics/{work.name}/{filename}"), local=local, timeout=10)
                except (OSError, subprocess.SubprocessError):
                    dashboard_event(f"ancillary upload incomplete: {filename}")
            if final:
                kit("metric", "rehearsal_verdict", verdict, local=local)
                if proof:
                    kit("metric", "rehearsed.json", json.dumps(proof), local=local)
                    stores.marker("rehearsed.json", proof)
        if step == end or partial:
            if not combined or mode == "branch-a":
                if pre:
                    if proof_failures:
                        raise ProofFailure("proof failed: " + json.dumps(proof_failures))
                    if peak_failed:
                        raise ValueError(f"{peak_failed['status']}: {peak_failed['reason']}")
                    if timing_misses:
                        raise TimingFailure("rehearsal timing limits exceeded: " + json.dumps(timing_misses))
                kit("beat", step-origin, local=local)
                kit("done", local=local)
        print(json.dumps(dict(work=str(work), step=step, executed_updates=step-origin,
                              status="partial" if partial or step!=end else "done", plan=p)))

def hold(stores, env, local, reason):
    folder = stores.scratch if local else Path(env.get("KIT_HOME", "/kit"))/"state"
    (folder/"HOLD").write_text(reason)


def prove_r2_milestones(stores, terminal, milestones):
    """On HF rate limit, release only after independently re-reading all required R2 bytes."""
    evidence = {}
    for step in milestones:
        if step > terminal["step"]:
            continue
        records = (stores.read(f"ckpt/{g}/ready.json") for g in stores.generations(step)
                   if int(g[4:10]) == step)
        rec = next(r for r in records if r and r["identity"] == terminal["identity"] and r["permanent"])
        stores.inventory(rec, rec["generation"])
        if step == terminal["step"] and rec != terminal:
            raise ValueError("R2 terminal inventory differs")
        for name, (size, sha) in rec["files"].items():
            stores.verify(f"ckpt/{rec['generation']}/{name}", sha, size)
        evidence[step] = checksum(rec)
    return evidence


def reconcile(stores, terminal, milestones, env, local):
    for step in milestones:
        if step > terminal["step"] or (step == terminal["step"] and not terminal["permanent"]):
            continue
        try:
            marker = stores.read(f"milestones/{step:06d}/saved_{step:06d}.ok")
            names = [marker["generation"]] if marker else [g for g in stores.generations(step) if int(g[4:10])==step]
            rec = next(r for name in names if not stores.rejected(name) and (r := stores.read(f"ckpt/{name}/ready.json")) and
                       r["identity"] == terminal["identity"] and r["permanent"])
            if step == terminal["step"] and rec != terminal:
                raise ValueError("milestone differs from terminal generation")
            if stores.verified.get(step) != checksum(rec) or not marker or marker != stores.read(f"milestones/{step:06d}/saved_{step:06d}.ok", True):
                stores.milestone(rec, copy=True)
        except Exception as exc:
            if (env.get("KIT_PREFLIGHT") == "1" and stores.pending
                    and getattr(getattr(exc, "response", None), "status_code", None) == 429):
                try:
                    evidence = prove_r2_milestones(stores, terminal, milestones)
                    stores.marker("second-store-unavailable.json",
                                  dict(status="second store unavailable", r2=evidence, pending=stores.pending))
                except Exception:
                    hold(stores, env, local, "Unverified R2 custody after HF rate limit")
                    raise
                raise RuntimeError("second store unavailable: HF rate limit after verified R2 custody") from exc
            # kit save --final can auto-DONE after retrying a single file. Only the
            # driver can certify the whole leg. Request the kit's end-of-leg HOLD.
            hold(stores, env, local, f"Unverified milestone {step}")
            raise
        if not local:
            # Kit reads these verified finals for its own preflight pass and done checks.
            with (Path(env.get("KIT_HOME", "/kit"))/"state/saves.jsonl").open("a") as ledger:
                for name, (size, sha) in rec["files"].items():
                    if rec["permanent"] == "full" or not name.startswith(("optim_", "loader_", "state_fp_")):
                        key = f"ckpt/{rec['generation']}/{name}"
                        ledger.write(json.dumps(dict(rel=stores.relative(key), size=size, sha256=sha,
                            t=time.time(), final=True, hf_ok=True, r2_ok=True))+"\n")
    if not stores.read("completion.json") and not stores.read("completion.json", True):
        stores.pending.clear()
        stores.record_pending()


if __name__ == "__main__":
    main()
