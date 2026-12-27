"""Find candidate linear plans using the official GSM8K TRAIN annotations only.

Run with the original grade_school_math/data/train.jsonl. Writes aggregate
counts; use --ids for qualifying one-based line numbers. No external packages.
The two plans expose the arithmetic structure supplied by the reference.
They are for supervised training or controlled diagnostics, NEVER raw test prompts.
"""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import operator
from pathlib import Path
import re

TRAIN_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
STEP = re.compile(rf"({NUM})\s*([+*/-])\s*({NUM})\s*=\s*({NUM})")
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def number(s):
    return Fraction(s.replace(",", ""))


def screen(row):
    answer = row["answer"]
    tags = re.findall(r"<<(.*?)>>", answer)
    if len(tags) < 2 or len(tags) != answer.count("<<") or len(tags) != answer.count(">>"):
        return "insufficient_or_malformed_calculator_tags", None
    final = re.search(rf"####\s*({NUM})\s*$", answer)
    if not final:
        return "unsupported_final_number", None
    steps = []
    for tag in tags:
        match = STEP.fullmatch(tag.strip())
        if not match:
            return "not_simple_binary", None
        a, op, b, result = match.groups()
        x, y, z = map(number, (a, b, result))
        if (op == "/" and not y) or OPS[op](x, y) != z:
            return "arithmetic_mismatch", None
        steps.append((x, op, y, z, a, b))
    if steps[-1][3] != number(final[1]):
        return "final_mismatch", None
    question_numbers = {number(s) for s in re.findall(NUM, row["question"])}
    results = [row[3] for row in steps]
    if len(set(results)) != len(results) or set(results) & question_numbers:
        return "ambiguous_or_visible_result", None
    # Each later step consumes the previous value exactly once. All leaves
    # must be visible numerals, without inventing conversion factors.
    compact, detailed, leaves = "", [], []
    for i, (x, op, y, z, a, b) in enumerate(steps):
        if not i:
            leaves.extend([x, y])
            lhs = f"{a} {op} {b}"
            compact = f"({lhs})"
        else:
            prev = results[i - 1]
            if (x == prev) == (y == prev):
                return "not_single_chain", None
            leaves.append(y if x == prev else x)
            if x == prev:
                lhs, compact = f"t{i} {op} {b}", f"({compact} {op} {b})"
            else:
                lhs, compact = f"{a} {op} t{i}", f"({a} {op} {compact})"
        detailed.append(f"t{i+1} = {lhs}")
    if not set(leaves) <= question_numbers:
        return "implicit_or_unmatched_constant", None
    return "candidate", (compact, detailed)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("--ids", action="store_true")
    args = p.parse_args()
    raw = args.train.read_bytes()
    if sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError("Expected the exact original GSM8K training JSONL. See TRAIN_SHA.")
    counts, depth, ids = Counter(), Counter(), []
    for i, line in enumerate(raw.splitlines(), 1):
        reason, plans = screen(json.loads(line))
        counts[reason] += 1
        if plans:
            depth[len(plans[1])] += 1
            ids.append(i)
    out = {"split": "GSM8K train", "sha256": TRAIN_SHA, "n": sum(counts.values()),
           "counts_first_exclusion": counts, "candidate_depth": dict(sorted(depth.items()))}
    if args.ids:
        out["candidate_lines_one_based"] = ids
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
