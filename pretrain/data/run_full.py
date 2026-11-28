"""Kit entry point. Only the receipt is saved to HF; verify every corpus object by reading it back."""

import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import tape_index
from assemble import assemble, check_dedup, open_index, verify
from collect import fill_shortfalls
from lane_cache import checkpoint_lane
from sources import HERE, INPUTS, BuildOptions, measured_supply, quotas, task_list, v
from supply import A1_INVENTORY, A1_SUPPLY, probe_lane, projection

# isort: split
# sources adds the pinned trainer modules to sys.path.
from trainer_tokenizer import RustBPETokenizer


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def kit(*args):
    subprocess.run(["kit", *args], check=True)


def check_inputs():
    for line in (HERE / "INPUTS.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if sha(INPUTS / name) != expected:
            raise ValueError(f"input checksum: {name}")


def loader_probe(out, tok, problems=None):
    from unittest.mock import patch

    from nanochat.dataloader import ExactBestFitLoader

    starts = [
        s["first_file"]
        for s in json.loads((out / "manifest.json").read_text())["stages"]
    ]
    probes = []
    for rank in range(8):
        with patch.dict(
            os.environ,
            RANK=str(rank),
            LOCAL_RANK=str(rank),
            WORLD_SIZE="8",
            NANOCHAT_LOSS_MASK="off",
        ):
            for split, start in [("train", i) for i in starts] + [("val", 0)]:
                try:
                    loader = ExactBestFitLoader(
                        tok,
                        1,
                        2048,
                        split,
                        device="cpu",
                        data_dir=str(out),
                        keep_tail=True,
                        buffer_size=8,
                        tokenizer_batch_size=8,
                    )
                    loader.pos["pq_idx"] = start
                    x, y, state = next(loader)
                    if (
                        loader.rank != rank
                        or loader.world != 8
                        or x.shape != (1, 2048)
                        or y.shape != x.shape
                        or (y < 0).any()
                        or state["epoch"] != 1
                    ):
                        detail = (
                            f"rank={loader.rank}/{loader.world}, x={tuple(x.shape)}, "
                            f"y={tuple(y.shape)}, min_target={y.min().item()}, epoch={state['epoch']}"
                        )
                        message = f"exact loader failed rank {rank}/{split} start {start}: {detail}"
                        if problems is None:
                            raise ValueError(message)
                        problems.append(message)
                        continue
                    probes.append(
                        {
                            "rank": rank,
                            "split": split,
                            "start": start,
                            "tokens": x.numel(),
                            "epoch": state["epoch"],
                            "loss_mask": "off",
                        }
                    )
                except Exception as exc:
                    if problems is None:
                        raise
                    problems.append(
                        f"exact loader failed rank {rank}/{split} start {start} ({type(exc).__name__})"
                    )
    return probes


def verify_build(out, work, m, plan, need, tok):
    check = verify(out, m, plan, need, tok.enc)
    m["check"] = check
    started = time.monotonic()
    m["loader_probes"] = loader_probe(out, tok, check["problems"])
    check["loader_seconds"] = time.monotonic() - started
    fatal = bool(check["problems"])
    for miss in check["quota_violations"]:
        check["problems"].append(
            f"S{miss['stage']} {miss['source']} {miss['actual']}/{miss['target']:.0f}"
        )
    check["ok"] = not check["problems"]
    if fatal:
        dest = work / "verification-failed.json"
        dest.write_text(json.dumps(m, indent=1))
        kit(
            "save", str(dest), "--final", "--as", f"diagnostics/{work.name}/{dest.name}"
        )
        raise ValueError("\n".join(check["problems"]))


def fits_deadline(minutes, limit):
    return minutes <= 0.75 * limit


def upload(out, work, m):
    sys.path.insert(0, str(Path(os.environ.get("KIT_HOME", "/kit")) / "onbox"))
    import kitbox

    prefix = f"corpus/{uuid.uuid4().hex}"
    files = sorted(p for p in out.rglob("*") if p.is_file())
    receipt = {"prefix": f"{kitbox.SAVE_PFX}/{prefix}", "files": {}}
    started = time.monotonic()
    for p in files:
        rel = p.relative_to(out).as_posix()
        h = sha(p)
        ok, _, _ = kitbox.save_r2(str(p), f"{prefix}/{rel}", h, final=True)
        if not ok:
            raise RuntimeError(f"R2 read-back failed: {rel}")
        receipt["files"][rel] = {"bytes": p.stat().st_size, "sha256": h}
        print(f"verified {rel}", flush=True)
    if os.environ.get("KIT_PREFLIGHT") == "1":
        largest = max(out.glob("*.parquet"), key=lambda p: p.stat().st_size)
        before = time.monotonic()
        key = f"{kitbox.SAVE_PFX}/{prefix}/{largest.name}"
        body = kitbox.s3().get_object(Bucket=os.environ["KIT_R2_BUCKET"], Key=key)[
            "Body"
        ]
        try:
            remote_hash = hashlib.sha256()
            for block in iter(lambda: body.read(8 << 20), b""):
                remote_hash.update(block)
        finally:
            body.close()
        if remote_hash.hexdigest() != receipt["files"][largest.name]["sha256"]:
            raise ValueError("timed R2 download disagrees")
        seconds = time.monotonic() - before
        receipt["second_download"] = {"file": largest.name, "seconds": seconds}
        receipt["r2_read_MB_s"] = largest.stat().st_size / 1e6 / seconds
    receipt.update(
        transfer_and_readback_seconds=time.monotonic() - started,
        build=m["config"],
        stages=m["stages"],
        check=m["check"],
    )
    projection_ok = True
    if os.environ.get("KIT_PREFLIGHT") == "1":
        projected_gb = (
            sum(p.stat().st_size for p in work.rglob("*") if p.is_file()) * 100 / 1e9
        )
        # Work per worker scales with tokens. Budget at least the screen collection rate.
        cpus = min(24, int(os.environ["KIT_CPUS"]))
        budget = int(os.environ["DB_NEED"]) / 1e9
        cpu_minutes = (
            sum(s["cpu_seconds"] for s in m["source_filters"].values())
            * 100
            / (60 * cpus)
        )
        io_minutes = (
            sum(s["steady_seconds"] for s in m["source_filters"].values())
            * 100
            / (60 * cpus)
        )
        collection = max(
            cpu_minutes * 1.15, io_minutes * 1.15, budget * 1.08 * 9.1 * 14 / cpus
        )
        # Tiny shards underuse the parallel recount and have a larger fixed cost per byte.
        # Concurrent workers share a link. Also price all lane bytes at the rehearsal's
        # aggregate verified corpus rate so sparse worker occupancy cannot hide transfer.
        lane_bytes = sum(
            (work / name).stat().st_size
            for name in m["source_filters"]
            if not name.endswith(".fill.parquet")
        )
        corpus_bytes = sum(p.stat().st_size for p in files)
        checkpoint_minutes = (
            max(
                sum(
                    s.get("checkpoint_seconds", 0) for s in m["source_filters"].values()
                )
                / cpus,
                lane_bytes * receipt["transfer_and_readback_seconds"] / corpus_bytes,
            )
            * 100
            / 60
        )
        receipt["projected_checkpoint_minutes"] = checkpoint_minutes
        minutes = (
            15
            + m["phase_seconds"]["source_probe"] / 60
            + max(m["phase_seconds"]["refill"] / 60, 20)
            + checkpoint_minutes
            + collection
            + 100
            * (
                m["phase_seconds"]["assemble_and_check"]
                + receipt["transfer_and_readback_seconds"]
            )
            / 60
        )
        receipt.update(projected_work_gb=projected_gb, projected_minutes=minutes)
        print(f"full projection {projected_gb:.1f} GB, {minutes:.0f} min", flush=True)
        limit = json.loads((HERE / "job.json").read_text())["max_min"]
        projection_ok = projected_gb <= 380 and fits_deadline(minutes, limit)
        receipt["projection_ok"] = projection_ok
    dest = work / "receipt.json"
    dest.write_text(json.dumps(receipt, indent=2))
    kit("save", str(dest), "--final", "--as", f"{prefix}/receipt.json")
    return projection_ok


def main():
    if not os.getenv("KIT_RUN") or not shutil.which("kit"):
        raise SystemExit("requires a launch-kit machine")
    probe_deadline = time.monotonic() + 40 * 60
    check_inputs()
    from huggingface_hub import HfApi

    if not HfApi().repo_info(os.environ["KIT_HF_REPO"]).private:
        raise ValueError("receipt destination must be private")
    probe = open_index(":memory:")
    check_dedup(probe)
    probe.close()
    pre = os.environ.get("KIT_PREFLIGHT") == "1"
    scale = 0.01 if pre else 1
    need = int(os.environ["DB_NEED"])
    if not 27e9 <= need <= 44e9:
        raise ValueError("reprice outside the planned range")
    options = BuildOptions.from_env()
    arm = os.environ["DB_ARM"]
    census = measured_supply(options)
    plan = quotas(arm, need, scale, census=census)
    work = (
        Path(os.environ.get("KIT_HOME", "/kit")) / "work" / f"data-{uuid.uuid4().hex}"
    )
    work.mkdir(parents=True)
    out = work / "final"
    out.mkdir()
    indexes = [
        str(INPUTS / p)
        for p in (
            "index_13gram_v3.npz",
            "_cache/decontam_extra.npz",
            "_cache/panel_13gram_v2.npz",
        )
    ]
    meta = json.loads((INPUTS / "_cache/decontam_extra.json").read_text())
    if meta["errors"] or meta["limit_per_eval"] is not None:
        raise ValueError("incomplete eval index")
    kit("phase", "sources", "--stall-min", "25")
    tape_index.build(work)
    workers = min(24, int(os.environ["KIT_CPUS"]))
    drill = os.getenv("DB_PREFLIGHT_STARVE") if pre else None
    tasks = task_list(plan, workers, drill, options)
    if drill and drill not in {f"{t[1]}/{t[2]}" for t in tasks}:
        raise ValueError("drill lane does not exist")
    # Probe the full topology and need during the rehearsal, including late-starting lanes.
    probe_tasks = (
        task_list(quotas(arm, need, census=census), workers, options=options)
        if pre
        else tasks
    )
    start = time.monotonic()
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        floor = (
            A1_SUPPLY
            if sha(HERE / "INPUTS.sha256") == A1_INVENTORY and options == BuildOptions()
            else {}
        )
        supply = projection(
            pool.map(
                partial(
                    probe_lane,
                    work=work,
                    indexes=indexes,
                    options=options,
                    deadline=probe_deadline,
                ),
                sorted(probe_tasks, key=lambda task: (task[2], task[1])),
            ),
            measured=floor,
            exact=measured_supply(options),
        )
        sampled = time.monotonic()
        parts = list(
            pool.map(
                partial(
                    checkpoint_lane,
                    work=work,
                    indexes=indexes,
                    options=options,
                    drill=drill,
                ),
                tasks,
            )
        )
    refill_start = time.monotonic()
    parts, fill = fill_shortfalls(tasks, parts, work, indexes, options)
    if drill:
        sub, _, lane = drill.rpartition("/")
        if not any(fill[sub][int(lane)]["deficit"]) or not any(
            sum(row["fill"]) for row in fill[sub]
        ):
            raise ValueError("starvation drill produced no recorded deficit and fill")
    collected = time.monotonic()
    kit("phase", "assemble", "--stall-min", "40")
    db = open_index(work / "shuffle.sqlite")
    try:
        m = assemble(parts, plan, out, db, arm, options)
    finally:
        db.close()
    m.update(
        input_inventory=sha(HERE / "INPUTS.sha256"),
        tape_index=sha(work / "tapes.npz"),
        planned=plan,
        lane_fill=fill,
        supply_projection=supply,
        source_filters={p.name: stats for p, _, stats in parts},
        sources={
            s: {k: v.SOURCES[s][k] for k in ("repo", "rev", "licence", "generator")}
            for s in m["source_ids"]
        },
    )
    if "practice" in m["sources"]:
        m["sources"]["practice"] = {
            "method": "practice_v0 programs and accepted pools",
            "seed": 20261120,
        }
    manifest = out / "manifest.json"
    manifest.write_text(json.dumps(m))
    assembled = time.monotonic()
    m["phase_seconds"] = {
        "collect": collected - start,
        "source_probe": sampled - start,
        "refill": collected - refill_start,
        "assemble": assembled - collected,
    }
    kit("phase", "loader-check", "--stall-min", "45")
    tok = RustBPETokenizer.from_pretrained("gpt2-ctl16")
    finish_build(out, work, m, plan, need * scale, tok, pre, assembled)


def finish_build(out, work, m, plan, need, tok, pre, assembled):
    verify_build(out, work, m, plan, need, tok)
    seconds = time.monotonic() - assembled
    loader = m["check"]["loader_seconds"]
    phases = m["phase_seconds"]
    phases.update(
        assemble_and_check=phases["assemble"] + seconds,
        screen_and_recount=seconds - loader,
        loader=loader,
    )
    (out / "manifest.json").write_text(json.dumps(m, indent=1))
    kit("phase", "verified-upload", "--stall-min", "25")
    try:
        fits = upload(out, work, m)
    except Exception:
        state = Path(os.environ.get("KIT_HOME", "/kit")) / "state/HOLD"
        with state.open("a") as f:
            f.write(
                "Corpus transfer unverified. Inspect the partial prefix before shutdown.\n"
            )
        raise
    if not m["check"]["ok"]:
        raise ValueError(
            "Corpus verified and saved with quota violations: "
            + ", ".join(m["check"]["problems"])
        )
    if not fits:
        raise ValueError("full-size projection exceeds disk or time with headroom")
    kit("beat", "1")
    kit("metric", "peak_mem_gb", "0")
    if pre:
        print("PREFLIGHT PASS", flush=True)
    kit("done")


if __name__ == "__main__":
    main()
