"""Audit the visible arithmetic equations in Whetstone's archived dev completions.

Run from Whetstone with python3 /path/to/audit_arithmetic_plans.py [--root ...].
Stdlib only. Inputs are fixed greedy outputs, not independent rollout samples.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import re

EQUATION = re.compile(r"(\d+)\s*([+-])\s*(\d+)\s*=\s*(-?\d+)")
DECLARATION = re.compile(r"把\s*(\d+)\s*拆成\s*(\d+)\s*和\s*(\d+)(?:\s*和\s*(\d+))?\s*[：:]")
SLICES = {"3_3": r"\d{3} [+-] [1-9]{3}", "3_2": r"\d{3} [+-] [1-9]{2}",
          "1_3": r"\d \+ [1-9]{3}", "3_1": r"\d{3} [+-] [1-9]"}
FIELDS = ("n", "two", "three", "declared", "linked", "first", "second", "answer",
          "linked_first", "linked_answer", "faithful", "other_text")


def calc(x, op, y):
    return x + y if op == "+" else x - y


def score(item):
    a, op, b = item["question"].split()
    a, b = int(a), int(b)
    s = item["completion"]
    tagged = re.search(r"<answer>(.*?)</answer>", s, re.S)
    value = tagged[1].strip() if tagged else ""
    answer = bool(re.fullmatch(r"-?\d+", value) and int(value) == calc(a, op, b))
    if answer != item["correct"]:
        raise ValueError("Answer differs from the archived label: " + s)
    block = re.search(r"<think>(.*?)</think>", s, re.S)
    think = block[1] if block else ""
    eq = [(int(x), sign, int(y), int(z)) for x, sign, y, z in EQUATION.findall(think)]
    dec = DECLARATION.match(think)
    # For 3-digit b, recognize either tens + units or hundreds + tens + units.
    # No multi-step declaration is expected in the single-digit control.
    parts = (b - b % 10, b % 10)
    if dec and dec[4] and b >= 100:
        parts = (b - b % 100, b % 100 - b % 10, b % 10)
    declared = bool(b >= 10 and dec and tuple(int(x) for x in dec.groups() if x) == (b, *parts))
    two, three = len(eq) == 2, len(eq) == 3
    local = [calc(x, sign, y) == z for x, sign, y, z in eq]
    first, second = bool(local and local[0]), bool(len(local) > 1 and local[1])
    # The operations must implement the declared plan, even if the model's intermediate value is wrong.
    linked = declared and len(eq) == len(parts) and all(
        eq[i][:3] == (a if i == 0 else eq[i - 1][3], op, part) for i, part in enumerate(parts)
    )
    other = bool(EQUATION.sub("", DECLARATION.sub("", think)).strip(" 。，；;.\n"))
    return Counter(n=1, two=two, three=three, declared=declared, linked=linked, first=first,
                   second=second, answer=answer, linked_first=linked and first,
                   linked_answer=linked and answer, faithful=linked and all(local) and answer and not other,
                   other_text=other)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=Path.cwd(), type=Path)
    args = p.parse_args()
    root = args.root / "records"
    base = root / "curriculum_v1"
    data = {"sft": [base / "sft_dev.json"], "sft123": [root / "posttrain_v3/arith/sft123/dev.json"]}
    for alg in ("grpo", "dapo_lite"):
        data[alg] = [base / f"{alg}_s{i}" / "dev.json" for i in range(1, 6)]
        # The archival 600-step grid uses the v5 rerun if available. It is NOT a
        # later checkpoint of the above 300-step run. See records/posttrain_v5/README.md.
        data[alg + "_600"] = [next(p for v in ("posttrain_v5", "posttrain_v4")
                                 if (p := root / v / f"{alg}_s{i}" / "dev.json").is_file())
                              for i in range(1, 4)]
    questions = None
    results = {}
    for alg, files in data.items():
        totals = {k: Counter() for k in SLICES}
        per_seed = {}
        for file in files:
            rows = json.loads(file.read_text(encoding="utf-8"))["per_item"]
            keys = [r["question"] for r in rows]
            if questions is None:
                questions = keys
            if questions != keys or len(set(keys)) != len(rows) or len(rows) != 500:
                raise ValueError(f"Misaligned or duplicate rows: {file}")
            if not alg.startswith("sft"):
                metrics = file.with_name("grpo_metrics.jsonl").read_text().splitlines()
                if max(json.loads(r)["step"] for r in metrics) != (600 if alg.endswith("_600") else 300):
                    raise ValueError(f"Unexpected number of steps: {file}")
            stats = {}
            for group, pattern in SLICES.items():
                counts = Counter({k: 0 for k in FIELDS})
                for r in rows:
                    if re.fullmatch(pattern, r["question"]):
                        counts.update(score(r))
                stats[group] = dict(counts)
                totals[group].update(counts)
            per_seed[str(file.relative_to(root))] = stats
        results[alg] = dict(total=totals, by_file=per_seed)
    print(json.dumps({"split": "arith_v2/dev", "slices": SLICES, "runs": results}, indent=2))


if __name__ == "__main__":
    main()
