"""Pure plan and corpus checks, also used by the training driver."""
import hashlib
import json
import math
from pathlib import Path
import re

from peak import PEAK_UPDATES


def measured_times(env):
    """Frozen per-operation seconds, plus expected invocation counts for each leg."""
    profile = json.loads(env.get("MAIN_TIMING_PROFILE") or "{}")
    if not profile:
        return {}
    seconds = profile["seconds"]
    if any(not math.isfinite(v) or v < 0 or v == 0 and k != "cold_pickup" for k,v in seconds.items()):
        raise ValueError("invalid measured duration")
    publication = seconds["r2_upload"] + seconds["r2_readback"] + seconds["hf_copy"]
    full = seconds["local_write"] + publication
    result = dict(MAIN_FULL_SAVE_MIN=(full+seconds["restore_validation"])/60, MAIN_PANEL_MIN=(seconds["panel"]+seconds["validation"])/60)
    for leg in ("TRUNK","A"):
        n = profile[leg]
        if any(type(v) != int or v < 0 for v in n.values()) or n["generations"] < n["permanent"]:
            raise ValueError("invalid timing counts")
        admission_read = seconds.get(f"admission_read_{leg.lower()}", seconds["admission_read"])
        startup = seconds["admission"] + admission_read + seconds["cold_pickup"] + seconds["launch"] + seconds["first_update"]
        fork_restore = seconds["restore"] + seconds["restore_validation"] if leg == "A" else 0
        costs = dict(STARTUP=startup+fork_restore, EVAL=n["panels"]*seconds["panel"]+n["validations"]*seconds["validation"],
                     SAVE=n["generations"]*seconds["local_write"] + publication,
                     RESTART=startup+seconds["restore_validation"]+seconds["restore"]+float(env["MAIN_ROLLING_SECONDS"]))
        result.update({f"MAIN_{leg}_{k}_MIN":v/60 for k,v in costs.items()})
    return result


def plan(env, batch, pre_steps=0):
    env = {**env, **measured_times(env)}
    price, speed = float(env["MAIN_PRICE_H"]), float(env["MAIN_TPS"])
    tokens = int(env["MAIN_TOKENS"])
    if price <= 0 or speed < 0 or tokens < 0:
        raise ValueError("invalid budget inputs")
    fraction = float(env["MAIN_FORK_FRAC"])
    if not 0 < fraction < 1 or batch < 1:
        raise ValueError("invalid fork fraction or batch")
    legs = {}
    caps = []
    for leg, dollars, share in (("TRUNK", 550, fraction), ("A", 135, 1-fraction)):
        paid = dollars * 60 / price
        deadline = float(env.get(f"MAIN_{leg}_DEADLINE_MIN", 1460 if leg == "TRUNK" else 348)) - PROVISION_MIN - 3
        usable = min(paid, deadline)
        times = {k: float(env.get(f"MAIN_{leg}_{k}_MIN", 0)) for k in ("STARTUP", "EVAL", "SAVE", "RESTART")}
        reclaims = int(env.get("MAIN_RECLAIMS", 1))
        headroom = float(env.get("MAIN_HEADROOM_FRAC", .25))
        if any(v < 0 for v in times.values()) or reclaims < 0 or not 0 <= headroom < 1:
            raise ValueError("invalid planning reserves")
        work_minutes = min(usable * (1-headroom), deadline-float(env["MAIN_STOP_MARGIN_MIN"]))
        minutes = work_minutes - times["STARTUP"] - times["EVAL"] - times["SAVE"] - reclaims * times["RESTART"]
        if minutes <= 0:
            raise ValueError("no usable training time")
        legs[leg] = dict(paid_minutes=paid, kit_work_minutes=deadline, overhead_minutes=times,
                         headroom_minutes=usable*headroom, reclaims=reclaims, training_minutes=minutes,
                         overhead_inputs_complete=all(v > 0 for k,v in times.items() if k != "RESTART" or reclaims))
        caps.append(math.floor(minutes * 60 * speed / batch))
    if not tokens and not speed and not pre_steps:
        return dict(steps=None, legs=legs, formula="floor each leg's usable seconds x measured TPS / batch; fit both legs")
    n = pre_steps or math.ceil(tokens / batch)
    if not n:
        low, high = 0, sum(caps)
        while low < high:
            mid = (low + high + 1) // 2
            fork = round(mid * fraction)
            if fork <= caps[0] and mid - fork <= caps[1]:
                low = mid
            else:
                high = mid - 1
        n = low
    if speed and not pre_steps and (round(n*fraction) > caps[0] or n-round(n*fraction) > caps[1]):
        raise ValueError("requested tokens exceed usable leg minutes")
    fork = round(n * float(env["MAIN_FORK_FRAC"]))
    switch = round(n * float(env["MAIN_S1_FRAC"]))
    if not 0 < switch < fork < n or fork < 10:
        raise ValueError("step budget too small for distinct stages and milestones")
    return dict(legs=legs, steps=n, batch=batch, tokens=n*batch, s2=switch, fork=fork,
                m1=[round(fork*i/10) for i in range(1, 8)],
                m3=sorted({fork + max(1, round((n-fork)*i/5)) for i in range(1, 6)}))


def waived(m):
    """A written founder waiver accepts ONE corpus whose ONLY failures are the per-source stage quotas it lists.

    corpus-waiver.json sits beside this file (so it is part of the frozen job). It must repeat the manifest's
    quota violations exactly and bind the corpus by its row count, file count and shard table. Any other
    problem, a panel hit, or a different corpus is not waived."""
    path = Path(__file__).with_name("corpus-waiver.json")
    c = m["check"]
    violations = c.get("quota_violations") or []
    # The manifest lists its problems as text, one per violation ("S3 fineweb_edu 901818646/1026432000").
    problems = c.get("problems")
    expected = sorted(f"S{v['stage']} {v['source']} {v['actual']}/{v['target']:.0f}" for v in violations)
    if (not path.exists() or not violations or c.get("panel_sha_hits")
            or not isinstance(problems, list) or sorted(problems) != expected):
        return False
    w = json.loads(path.read_text())
    shards = hashlib.sha256(json.dumps(m["shards"], sort_keys=True).encode()).hexdigest()
    return (w.get("quota_violations") == violations and w.get("rows") == c.get("rows")
            and w.get("files") == c.get("files") and w.get("shards_sha256") == shards)


def check_manifest(m, p, world, seq):
    cfg = m["config"]
    if not (m["check"]["ok"] or waived(m)) or any(cfg.get(k) != v for k, v in
        dict(arm="B_moderate", loss_mask="store", train_loss_mask="off", tokenizer="gpt2-ctl16").items()):
        raise ValueError("corpus did not pass verification for the locked recipe")
    shards = m["shards"]
    names = [s["file"] for s in shards]
    if (names != sorted(set(names)) or names != m["shard_order"] or
            {s["stage"] for s in shards[:-1]} != {1,2,3} or
            not all(re.fullmatch(r"shard_\d+\.parquet", n) for n in names) or
            [s["stage"] for s in shards] != sorted(s["stage"] for s in shards[:-1]) + [0] or
            [s["split"] for s in shards] != ["train"] * (len(names)-1) + ["val"] or
            any(s["row_groups"] < world for s in shards) or [s["stage"] for s in m["stages"]] != [1, 2, 3]):
        raise ValueError("invalid shard sequence or validation layout")
    if world not in (1, 2, 4, 8) or p["batch"] % (world*seq):
        raise ValueError("eight-rank counts cannot certify this batch/card count")
    schedule = []
    ends = [0, p["s2"], p["fork"], p["steps"]]
    for i, st in enumerate(m["stages"], 1):
        files = names[st["first_file"]:st["last_file"]+1]
        if not files or files != [s["file"] for s in shards if s["stage"] == i] or not m["heldout_rows_by_stage"].get(str(i)):
            raise ValueError(f"invalid S{i} file range or missing holdout")
        ranks = st["train_tokens_by_rank"]
        # A T-target row consumes T+1 input ids and can discard a single-token tail.
        need = (ends[i]-ends[i-1]) * (p["batch"] // (world*seq)) * (seq+2)
        if len(ranks) != 8 or any(sum(ranks[r::world]) < need for r in range(world)):
            raise ValueError(f"S{i}: rank shortfall (need {need} ordinary tokens per rank)")
        schedule.append(dict(name=f"S{i}", start=ends[i-1], files=files))
    return schedule

def s3_bound(stages, world, seq, batch, fraction):
    if world not in (1, 2, 4, 8) or batch <= 0 or batch % (world*seq) or not 0 < fraction < 1:
        raise ValueError("invalid batch, rank count or S3 fraction")
    ranks = stages[2]["train_tokens_by_rank"]
    weakest = min(sum(ranks[r::world]) for r in range(world))
    steps = weakest // ((batch // (world * seq)) * (seq + 2))
    n = math.floor((steps + .5) / (1 - fraction))
    while n - round(n * fraction) > steps:
        n -= 1
    return n * batch

def estimates(env, batch, ceiling, price):
    table = []
    for reserve in (.25, .10, .08, .05):
        settings = dict(env, MAIN_TPS=432420, MAIN_PRICE_H=price, MAIN_TOKENS=0, MAIN_HEADROOM_FRAC=reserve)
        sized = plan(settings, batch)
        dollars = sized["tokens"] / 432420 * price / 3600
        table.append(dict(headroom=reserve, tokens=sized["tokens"], steps=sized["steps"], fork=sized["fork"],
                          training_share=dollars/685, corpus_ceiling=ceiling, exceeds_supply=sized["tokens"] > ceiling))
    return table


# Rehearsal job minutes, from REHEARSAL_2.md's measured timings (PREP_10 P6). Custody of both legs took 48 minutes of
# job time [MEASURED]. The rest is [ESTIMATE]: 30 bounded evidence uploads, the new peak phase from rehearsal 2's
# parts (launch 9 s, compile and first update 95 s, 5.2 s an update, three validations at the slow 29 s, three extra
# S1 shards of 166 MB at 100 MB/s), its evidence upload, and final markers and ancillary uploads.
PEAK_ESTIMATE_SECONDS = 9 + 95 + (PEAK_UPDATES-1)*5.2 + 3*29 + 3*166e6/100e6
TIMELINE = dict(custody_trunk_and_branch=48, evidence_uploads=2, peak=PEAK_ESTIMATE_SECONDS/60,
                peak_evidence=0.5, final_records=1)
REHEARSAL_PROVISION_MIN = 13  # rehearsal 2 reached READY 12.2 minutes after creation [MEASURED]
BILLED_BOOT_MIN = 2.4  # rehearsal 2 billed 50.4 minutes ($26.88 at $32/h) for 48 minutes of job [MEASURED]
PROVISION_MIN = 10

def rehearsal_limits(env):
    return {f"MAIN_{name}_MIN": env[f"MAIN_PF_{name}_MIN"] for name in ("PANEL","FULL_SAVE","STOP_MARGIN")}
