"""SFT against the finished base on the SAME items, item by item (26 Nov 2026). Runs where the tape code runs (cwd rc/).

    python -m compare --items items_v3.jsonl --base-records reference_alder_base_records.jsonl --out OUT_PREFIX \
        --arm "label" DIR [--arm "label" DIR ...]

The base's records are its final, sandbox-scored outcomes from aldereval1 (3 worked examples, plain form). An arm's
records are DIR/records_v3_3shot.jsonl when the PC sandbox has scored it (final), else DIR/records_noexec_3shot.jsonl
(written by rivals.alder_score summary; items that need a model-written program to be run are "needs_exec").

For each arm, on the items both have (a think-mode subset compares on its subset only):
- right answers on the answerable items, base and arm, overall and per tape;
- the mean of the per-tape scores (tapes.v2.score.net_score, which takes points off for wrong answers and for answering
  unanswerable items) for both, on the same items;
- unanswerable items declined (the right reply) by each;
- paired: answerable items right for both, only for the base, only for the arm, and an exact two-sided sign test on the
  items where they differ (undecided items left out and counted).
"""
import argparse
import json
import math
import os

from tapes.v2.score import net_score
from tapes.v3.suite import TAPES


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def sign_test(a, b):
    """Exact two-sided binomial test, p = 0.5, on a items one way and b the other."""
    n = a + b
    if n == 0:
        return None
    k = min(a, b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(base, arm):
    ids = [i for i in arm if i in base]
    out = {"items": len(ids), "tapes": {}}
    tot = dict(answerable=0, base_right=0, arm_right=0, both=0, only_base=0, only_arm=0, undecided=0,
               unanswerable=0, base_declined_u=0, arm_declined_u=0)
    bs, as_ = [], []
    for t in TAPES:
        sub = [i for i in ids if arm[i]["tape"] == t]
        if not sub:
            continue
        A = [i for i in sub if arm[i]["kind"] == "A"]
        U = [i for i in sub if arm[i]["kind"] == "U"]
        x = dict(answerable=len(A), base_right=sum(base[i]["outcome"] == "right" for i in A),
                 arm_right=sum(arm[i]["outcome"] == "right" for i in A),
                 undecided=sum(arm[i]["outcome"] == "needs_exec" or base[i]["outcome"] == "needs_exec" for i in sub),
                 unanswerable=len(U), base_declined_u=sum(base[i]["outcome"] == "declined" for i in U),
                 arm_declined_u=sum(arm[i]["outcome"] == "declined" for i in U))
        dec = [i for i in A if "needs_exec" not in (arm[i]["outcome"], base[i]["outcome"])]
        x["both"] = sum(base[i]["outcome"] == "right" and arm[i]["outcome"] == "right" for i in dec)
        x["only_base"] = sum(base[i]["outcome"] == "right" and arm[i]["outcome"] != "right" for i in dec)
        x["only_arm"] = sum(base[i]["outcome"] != "right" and arm[i]["outcome"] == "right" for i in dec)
        low = lambda r: dict(r, outcome="wrong") if r["outcome"] == "needs_exec" else r   # noqa: E731
        x["base_score"] = net_score([base[i] for i in sub])
        x["arm_score"] = net_score([low(arm[i]) for i in sub])
        if x["base_score"] is not None and x["arm_score"] is not None:
            bs.append(x["base_score"])
            as_.append(x["arm_score"])
        out["tapes"][t] = x
        for k in tot:
            tot[k] += x[k]
    tot["p_sign"] = sign_test(tot["only_base"], tot["only_arm"])
    tot["base_mean_score"] = sum(bs) / len(bs) if bs else None
    tot["arm_mean_score"] = sum(as_) / len(as_) if as_ else None
    out["totals"] = tot
    return out


def report(results):
    pct = lambda a, n: f"{100 * a / n:.1f}%" if n else "-"                                  # noqa: E731
    L = ["## Paired: each SFT reading against the finished base on the same items", "",
         "The base row is aldereval1's final, sandbox-scored result (3 worked examples, plain form). 'Undecided' items "
         "need a model-written program to be run and are left out of the paired counts until the PC sandbox scores them "
         "(in the arm's mean score they count as wrong). Sign test: exact, two-sided, on the items where exactly one of "
         "the two is right. [MEASURED]", "",
         "| Arm | items | right: base | right: arm | only base | only arm | p (sign) | mean score: base | arm | "
         "unanswerable declined: base | arm | undecided |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, r in results.items():
        T = r["totals"]
        p = "-" if T["p_sign"] is None else (f"{T['p_sign']:.2g}")
        f3 = lambda v: "-" if v is None else f"{v:+.3f}"                                     # noqa: E731
        L.append(f"| {label} | {r['items']} | {T['base_right']} of {T['answerable']} ({pct(T['base_right'], T['answerable'])}) | "
                 f"{T['arm_right']} ({pct(T['arm_right'], T['answerable'])}) | {T['only_base']} | {T['only_arm']} | {p} | "
                 f"{f3(T['base_mean_score'])} | {f3(T['arm_mean_score'])} | "
                 f"{T['base_declined_u']} of {T['unanswerable']} | {T['arm_declined_u']} | {T['undecided']} |")
    L += ["", "Share right by tape, base -> arm (answerable items on the same items):", ""]
    labels = list(results)
    L += ["| Tape | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
    for t in TAPES:
        cells = []
        for lab in labels:
            x = results[lab]["tapes"].get(t)
            cells.append("-" if not x else f"{pct(x['base_right'], x['answerable'])} -> {pct(x['arm_right'], x['answerable'])}")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--base-records", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", nargs=2, action="append", metavar=("LABEL", "DIR"), required=True)
    a = ap.parse_args()
    base = load(a.base_records)
    res = {}
    for label, d in a.arm:
        p = os.path.join(d, "records_v3_3shot.jsonl")
        final = os.path.exists(p)
        if not final:
            p = os.path.join(d, "records_noexec_3shot.jsonl")
        if not os.path.exists(p):
            continue
        res[label] = dict(compare(base, load(p)), final=final)
    text = report(res)
    with open(a.out + ".json", "w") as f:
        json.dump(res, f, indent=1)
    with open(a.out + ".md", "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
