"""Fresh S1 optimizer probe following both custody proofs."""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import os
import signal
import sys
import subprocess
import time
from statistics import fmean
from tempfile import mkdtemp


# One definition of the peak phase's shape (REVIEW_7 O7-1, O7-4; PREP_10 P1). The warm-up is the shortest of any
# candidate production plan (1% of a 9,531-update horizon), then 33 updates at the full rate.
PEAK_WARMUP = 95
PEAK_UPDATES = 128
WINDOW = 16


class Gate(ValueError):
    status = "peak phase did not complete"

    def __init__(self, reason, evidence=None):
        super().__init__(reason)
        self.evidence = dict(evidence or {})


class Unstable(Gate):
    status = "peak learning rate unstable"


class Incomplete(Gate):
    status = "peak evidence incomplete"


class DidNotComplete(Gate):
    status = "peak phase did not complete"


class OverMemory(Gate):
    status = "peak memory over limit"


def finite(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def assess(records, curve, batch, world, spike, kinds, learn=0.0):
    """Gate the fresh full-rate probe. Incomplete evidence is never reported as instability."""
    W, U = PEAK_WARMUP, PEAK_UPDATES
    if [r.get("step") for r in records] != list(range(U)):
        raise Incomplete(f"optimizer trace is not exactly updates 0 to {U-1}")
    for i, r in enumerate(records):
        if len(r.get("loss") or []) != world:
            raise Incomplete(f"missing rank loss at update {i}")
    steps = sorted(point[0] for point in curve)
    if steps != [0, W, U]:
        raise Incomplete(f"validation points {steps}, expected exactly [0, {W}, {U}]")
    for i in range(W-1, U):
        ranks = records[i].get("groups") or []
        if len(ranks) != world or any([g.get("kind") for g in gs] != list(kinds) for gs in ranks):
            raise Incomplete(f"missing optimizer groups at update {i}")
        for gs in ranks:
            for g in gs:
                lr0 = g.get("initial_lr")
                if not (isinstance(lr0, (int, float)) and not isinstance(lr0, bool) and math.isfinite(lr0) and lr0 > 0 and g.get("lr") == lr0):
                    raise Incomplete(f"applied rate differs from the group's initial rate at update {i}")
    bad = next((i for i, r in enumerate(records) if not all(map(math.isfinite, r["loss"]))), None)
    if bad is not None:
        raise Unstable(f"non-finite loss at update {bad}")
    losses = [fmean(r["loss"]) for r in records]
    vals = {step: bpb for step, bpb, *_ in curve}
    warm, last = fmean(losses[W-WINDOW:W]), fmean(losses[-WINDOW:])
    recorded = dict(
        warmup_window_mean=warm, final_window_mean=last,
        spikes=[dict(update=i, loss=losses[i], prior_mean=fmean(losses[i-WINDOW:i]))
                for i in range(WINDOW, U) if losses[i] > fmean(losses[i-WINDOW:i]) + spike],
        validation_end_minus_warmup=finite(vals[U]-vals[W]))
    if last > warm + spike:
        raise Unstable(f"final {WINDOW}-update mean loss {last:.4f} is more than {spike} nats above the "
                       f"{WINDOW} updates ending at update {W} ({warm:.4f})", recorded)
    if not vals[U] < vals[0]:
        raise Unstable(f"validation at update {U} is not below validation at update 0", recorded)
    # A model that blows up in the warm-up and settles at "every token equally likely" ends a hair below its start.
    if vals[0] - vals[U] < learn:
        raise Unstable(f"validation fell {vals[0]-vals[U]:.4f} bits per byte by update {U}, "
                       f"under the {learn} that counts as having learned", recorded)
    return dict(status="pass", validation=vals, loss_by_tokens={
        (i+1)*batch:loss for i,loss in enumerate(losses)}, **recorded)


def run_peak(env, plan, stage, data, root, local, world, extra_cpu_flags=(), pickup_files=(), save_evidence=None):
    from run_main import trainer_command, stop_launcher
    from rehearsal import optimizer_kinds
    work = Path(mkdtemp(prefix="peak-", dir=root))
    (work/"schedule.json").write_text(json.dumps([stage]))
    cmd = trainer_command(env, plan, work, local, "peak", world, PEAK_UPDATES, [], work/"STOP", peak=True)
    if local:
        cmd.extend(extra_cpu_flags)
    child = dict(env, NANOCHAT_BASE_DIR=str(work), NANOCHAT_DATA_DIR=str(data), PYTHONUNBUFFERED="1")
    # The external billing deadline remains hard. The phase target is judged after evidence is saved.
    deadline = float(env["KIT_DEADLINE"])-180 if "KIT_DEADLINE" in env else None
    if deadline is not None and deadline <= time.time():
        raise DidNotComplete("no time for peak phase")
    commands = []
    if pickup_files:
        commands.append([sys.executable, __file__, data, *pickup_files])
    for argv in [*commands, cmd]:
        with ExitStack() as stack:
            output = None
            if argv is cmd and save_evidence:
                stack.callback(save_evidence, work)
                # Preserve live progress for the watchdog as well as the offline log.
                tee = stack.enter_context(subprocess.Popen(["tee", str(work/"trainer.log")], stdin=subprocess.PIPE))
                output = stack.enter_context(tee.stdin)
            proc = subprocess.Popen(list(map(str,argv)), env=child, start_new_session=True,
                                    stdout=output, stderr=subprocess.STDOUT if output else None)
            def interrupted(signum, frame):
                raise SystemExit(128+signum)
            previous = signal.signal(signal.SIGTERM, interrupted)
            try:
                rc = proc.wait(timeout=max(0,deadline-time.time()) if deadline is not None else None)
            except subprocess.TimeoutExpired as exc:
                raise DidNotComplete("peak worker reached the rehearsal deadline") from exc
            finally:
                try:
                    if proc.poll() is None:
                        stop_launcher(proc)
                finally:
                    signal.signal(signal.SIGTERM, previous)
        if rc:
            raise DidNotComplete(f"peak {'trainer' if argv is cmd else 'input pickup'} exited {rc}")
    try:
        records = [json.loads(line) for line in (work/"fingerprint.jsonl").read_text().splitlines()]
        curve = json.loads((work/"result.json").read_bytes())["val_curve"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Incomplete(f"unreadable peak evidence: {type(exc).__name__}: {exc}") from exc
    try:
        evidence = assess(records, curve, plan["batch"], world, float(env["MAIN_PF_SPIKE_NATS"]), optimizer_kinds(local),
                          0.0 if local else float(env.get("MAIN_PF_LEARN_BPB", 0)))
    except Gate as exc:
        # Preserve observed points on a failed gate, including which points became nonfinite.
        points = {}
        for r in records:
            value = fmean(r["loss"]) if r.get("loss") else math.nan
            points[(r.get("step", -2)+1)*plan["batch"]] = finite(value)
        exc.evidence.update(loss_by_tokens=points, validation={
            point[0]: finite(point[1]) for point in curve})
        raise
    evidence["peak_groups"] = records[PEAK_WARMUP-1]["groups"]
    return evidence


if __name__ == "__main__":
    from run_main import fetch
    sys.path.insert(0, str(Path(os.environ.get("KIT_HOME", "/kit"))/"onbox"))
    _, _, pickup, _ = fetch(os.environ, Path(sys.argv[1]), "MAIN_LOCAL_CORPUS" in os.environ)
    for filename in sys.argv[2:]:
        pickup(filename)
