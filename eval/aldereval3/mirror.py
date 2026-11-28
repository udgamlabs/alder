"""Mirror Alder base (step 12,100) and Alder final (dpo2 step 141) into launchkit/runs/aldereval3/inputs/, server-side in R2."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DST = "launchkit/runs/{run}/inputs"

BASE_SRC = "launchkit/runs/main-branch-a/save/ckpt/gen_012100_18eaaf848ec18e219b9633570f0044fd"
BASE_STEP = 12100
FINAL_SRC = "launchkit/runs/dpo2/save/a1/ckpt/step_000141"
FINAL_STEP = 141


def read_json(s3, bucket, key):
    with s3.get_object(Bucket=bucket, Key=key)["Body"] as body:
        return json.loads(body.read())


def ckpt_info(s3, bucket, folder, step):
    rec = read_json(s3, bucket, f"{folder}/ready.json")
    names = (f"model_{step:06d}.pt", f"meta_{step:06d}.json")
    raw = rec.get("files", {})
    files = {}
    for n in names:
        v = raw[n]
        if isinstance(v, dict):
            files[n] = [int(v["bytes"]), v["sha256"]]
        else:
            files[n] = [int(v[0]), v[1]]
    return {"source": folder, "step": step, "files": files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="aldereval3")
    ap.add_argument("--mode", choices=("run", "preflight"), default="run")
    act = ap.add_mutually_exclusive_group(required=True)
    act.add_argument("--dry-run", action="store_true")
    act.add_argument("--copy", action="store_true")
    a = ap.parse_args()

    sys.path.insert(0, str(HERE.parents[2] / "ops/launchkit"))
    from lk import r2
    s3, b = r2.client(), r2.bucket()
    doc = {
        "run": a.run,
        "base": ckpt_info(s3, b, BASE_SRC, BASE_STEP),
        "final": ckpt_info(s3, b, FINAL_SRC, FINAL_STEP),
    }
    (HERE / "inputs.json").write_text(json.dumps(doc, indent=1) + "\n")
    run_key = a.run + ("-pf" if a.mode == "preflight" else "")
    dst = DST.format(run=run_key)
    for tag in ("base", "final"):
        info = doc[tag]
        for n, (sz, sha) in info["files"].items():
            src, to = f"{info['source']}/{n}", f"{dst}/weights/{tag}/{n}"
            print(f"{src} -> {to} ({sz:,} bytes)")
            if a.copy:
                s3.copy({"Bucket": b, "Key": src}, b, to)
    print(f"{a.mode}: mirrored base (step {BASE_STEP}) + final (dpo2 step {FINAL_STEP}); inputs.json written")


if __name__ == "__main__":
    main()
