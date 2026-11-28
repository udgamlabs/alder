"""An SFT state in the BASE check's plain form (optional arm of aldereval2, ALDEREVAL2_PLAIN=1): exactly the
aldereval1 path (rivals.alder_native -> rivals.run_rival_v3, plain text, 3 worked examples, "\\nAssistant:", stop
strings, greedy), for a state that is not one of the two named in alder_native.ARMS. It separates "SFT changed the
model" from "the chat format changed the prompt", as the Laghu and Gargi chat weights were also run both ways.

    python -m plain_v3 --state sft_final --gen GEN --step 600 v3 --items items_v3.jsonl ... --model sft_final --out OUT

Registers the state in alder_native.ARMS (the module is imported, never edited), then hands over to alder_native's own
`v3` command. Weights: ALDER_CKPT_DIR/<GEN>/.
"""
import argparse
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--step", type=int, required=True)
    a, rest = ap.parse_known_args()
    from rivals import alder_native as A
    if a.state in A.ARMS:
        raise SystemExit(f"{a.state} is already an alder_native arm")
    A.ARMS[a.state] = (a.gen, a.step, "sft")
    sys.argv = [sys.argv[0]] + rest
    A.main()


if __name__ == "__main__":
    main()
