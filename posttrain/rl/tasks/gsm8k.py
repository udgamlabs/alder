"""GSM8K (openai/gsm8k, main, TRAIN split only; MIT licence; problems and solutions written by hired people) as RL items,
and unanswerable twins made by deleting one needed sentence.

Twin rule (all must hold, else no twin for that problem):
  - the problem splits into 3 or more sentences; the last one (the question) is kept whole;
  - the deleted sentence is not the first one (it usually names who the story is about) and holds a number N that
    the reference solution uses as an input of one of its calculator steps (<<a*b=c>>);
  - N appears nowhere else in the remaining text (not in another sentence, not in the question);
  - N is not the result of any calculator step (so it cannot be worked out from the other numbers);
  - the question does not aggregate ("in all", "total", "altogether", "combined", "together", "average", "both",
    "overall", "sum", "each week"-style totals): deleting one of several parallel quantities there often leaves a
    different but answerable question (found by reading 32 twins on 26 Nov: 2 such mislabels, e.g. an average over the
    weeks still named);
  - sentences are split after . ! ? but never after Mr. Mrs. Ms. Dr. St. Jr. Sr. vs. e.g. i.e. a.m. p.m. (one twin
    had been cut after "Mr.").
This removes a needed quantity from a human-written problem without writing any new words (no Claude-written text
enters the prompt). Label noise remains possible where the deleted fact is restated in words; the build report
prints a sample for reading by eye.
"""
import re

from rl.rewards import numbers_in, parse_number

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
ABBR = re.compile(r"\b(Mr|Mrs|Ms|Dr|St|Jr|Sr|vs|e\.g|i\.e|a\.m|p\.m)\.", re.I)
AGG = re.compile(r"\b(in all|in total|total|totals|altogether|combined|together|average|both|overall|sum|all of)\b", re.I)
DOT = "\u2024"   # one-dot leader: stands in for an abbreviation's full stop while splitting
CALC = re.compile(r"<<([^=<>]*)=([^<>]*)>>")


def gold_of(answer):
    tail = answer.rsplit("####", 1)
    if len(tail) != 2:
        return None
    v = parse_number(tail[1].strip().replace(",", ""))
    if v is None or v.denominator != 1:
        return None
    return str(int(v))


def calc_numbers(answer):
    ins, outs = set(), set()
    for expr, res in CALC.findall(answer):
        ins.update(numbers_in(expr.replace(",", "")))
        outs.update(numbers_in(res.replace(",", "")))
    return ins, outs


def sentences(q):
    protected = ABBR.sub(lambda m: m.group(0)[:-1] + DOT, q.strip())
    return [s.replace(DOT, ".") for s in SENT.split(protected) if s.strip()]


def twin(question, answer, rng):
    """(twin_text, deleted_sentence, number) or None."""
    ss = sentences(question)
    if len(ss) < 3 or AGG.search(ss[-1]):
        return None
    ins, outs = calc_numbers(answer)
    cands = []
    for k in range(1, len(ss) - 1):
        nums = set(numbers_in(ss[k]))
        rest = " ".join(ss[:k] + ss[k + 1:])
        rest_nums = set(numbers_in(rest))
        needed = [n for n in nums if n in ins and n not in rest_nums and n not in outs]
        if not needed:
            continue
        cands.append((k, needed[0]))
    if not cands:
        return None
    k, n = rng.choice(cands)
    text = " ".join(ss[:k] + ss[k + 1:])
    return text, ss[k], str(n)
