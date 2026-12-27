"""Paired, two-fold diagnostic on two complete eval_plans.py sample files.

Use one half of the draws to select a plan, and the other to estimate its
value, then swap halves. This uses feedback on each evaluated item. It does
not measure the policy's ability to select a plan at inference time.
Bootstrap intervals resample whole questions and condition on this training
seed, the observed draws, and the two checkpoints.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np

from plan_tasks import PLANS, sha256


def estimate(early, late):
    """Four selection-by-executor cells on a matched question, ties weighted 50/50."""
    n = len(early["coarse"])
    if n < 2 or n % 2:
        raise ValueError("need a positive even number of draws per plan")
    times = {"early": early, "late": late}
    for row in times.values():
        for plan in PLANS:
            a = row[plan]
            if not isinstance(a, list) or len(a) != n or any(type(x) is not int or x not in (0, 1) for x in a):
                raise ValueError("outcomes must be equally sized lists of binary integers")
    halves = (slice(0, n // 2), slice(n // 2, n))
    cells = {}
    for choose, score in (halves, halves[::-1]):
        for selected, row in times.items():
            diff = sum(row["fine"][choose]) - sum(row["coarse"][choose])
            p_fine = 1.0 if diff > 0 else 0.0 if diff < 0 else 0.5
            for executed, executor in times.items():
                c, f = [mean(executor[p][score]) for p in PLANS]
                key = f"select_{selected}_execute_{executed}"
                cells[key] = cells.get(key, 0.0) + (c + p_fine * (f - c)) / 2
    cells["late_gain"] = cells["select_late_execute_late"] - cells["select_early_execute_late"]
    cells["early_gain"] = cells["select_early_execute_early"] - cells["select_late_execute_early"]
    cells["symmetric_gain"] = (cells["late_gain"] + cells["early_gain"]) / 2
    for plan in PLANS:
        cells["late_vs_" + plan] = cells["select_late_execute_late"] - mean(late[plan])
    deltas = [sum(r["fine"]) - sum(r["coarse"]) for r in times.values()]
    cells["naive_strict_flip"] = float(deltas[0] * deltas[1] < 0)
    return cells


def reversal_p(early, late):
    """Test opposite true orderings, assuming independent binomial draws.

    A direction requires BOTH inequalities, so take the larger one-sided
    Fisher p-value. Bonferroni across the two possible directions. A change
    in the magnitude of a same-sign gap is part of the null.
    """
    def tail(row, better):
        n = len(row["fine"])
        total = sum(sum(row[p]) for p in PLANS)
        return sum(comb(n, k) * comb(n, total - k)
                   for k in range(sum(row[better]), min(n, total) + 1)) / comb(2 * n, total)

    cf = max(tail(early, "coarse"), tail(late, "fine"))
    fc = max(tail(early, "fine"), tail(late, "coarse"))
    return min(1.0, 2 * min(cf, fc))


def holm(p_values):
    """Family-wise error control across all questions in one comparison."""
    adjusted, previous = {}, 0.0
    for i, (item, p) in enumerate(sorted(p_values.items(), key=lambda pair: pair[1])):
        previous = min(1.0, max(previous, p * (len(p_values) - i)))
        adjusted[item] = previous
    return adjusted


def coverage(outcomes, k):
    """Probability at least one of k draws chosen without replacement succeeds."""
    n = len(outcomes)
    if not 1 <= k <= n:
        raise ValueError("expected 1 <= k <= number of draws")
    return 1 - comb(n - sum(outcomes), k) / comb(n, k)


def _metadata(path):
    meta = json.loads(Path(str(path) + ".summary.json").read_text("utf-8"))
    if sha256(path) != meta["samples_sha256"]:
        raise ValueError(f"sample checksum mismatch for {path}")
    return meta


def _verified(row):
    outcomes = {}
    for plan in PLANS:
        samples = row["samples"][plan]
        flags = []
        for sample, success in zip(samples, row[plan], strict=True):
            verified = sample["verified"]
            if type(verified) is not bool or (verified and not success):
                raise ValueError(f"inconsistent verified flag for {row['item']}")
            flags.append(int(verified))
        outcomes[plan] = flags
    return outcomes


def paired_bootstrap(scores, verified, *, samples, seed):
    """Use one set of resampled question indices for both criteria and all cells."""
    if samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    if not scores or scores.keys() != verified.keys():
        raise ValueError("expected matched questions")
    keys = list(next(iter(scores.values())))
    rows = np.array([[table[item][k] for table in (scores, verified) for k in keys]
                     for item in scores], dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty((samples, rows.shape[1]))
    # Draw bootstrap multiplicities directly. Avoid materializing a
    # samples x questions x metrics tensor for large evaluations.
    n = len(rows)
    uniform = np.full(n, 1 / n)
    for start in range(0, samples, 128):
        chunk = means[start:start + 128]
        counts = rng.multinomial(n, uniform, size=len(chunk))
        chunk[:] = counts @ rows / n
    intervals = np.quantile(means, [0.025, 0.975], axis=0).T.tolist()
    return tuple(dict(zip(keys, intervals[i:i + len(keys)], strict=True)) for i in (0, len(keys)))


def compare(early: Path, late: Path, *, bootstrap_samples=2000, bootstrap_seed=2026) -> dict:
    # Same checkpoint is allowed as a stationary null, but never replay its RNG.
    start, end = _metadata(early), _metadata(late)
    for key in ("seed", "eval_sha256", "tokenizer_sha256", "prompts_sha256", "max_new_tokens", "temperature",
                "top_p", "draws", "max_rows", "dtype", "items"):
        if start[key] != end[key]:
            raise ValueError(f"mismatched {key}")
    if start["device"].split(":")[0] != end["device"].split(":")[0]:
        raise ValueError("mismatched device backend")
    if start["sampling_seed"] == end["sampling_seed"]:
        raise ValueError("use independent sampling_seed values")
    scores = {}
    verified = {}
    p_values = {}
    if start.get("sample_free", False) != end.get("sample_free", False):
        raise ValueError("mismatched sample_free")
    with early.open(encoding="utf-8") as a, late.open(encoding="utf-8") as b:
        for x, y in zip(a, b, strict=True):
            x, y = json.loads(x), json.loads(y)
            for key in ("item", "answer", "prefixes", "seed"):
                if x[key] != y[key]:
                    raise ValueError(f"mismatched {key} for {x['item']}")
            if x["item"] in scores:
                raise ValueError(f"duplicate item {x['item']}")
            if x["seed"] != start["seed"] or len(x["coarse"]) != start["draws"]:
                raise ValueError("seed or draw count inconsistent with summary")
            scores[x["item"]] = estimate(x, y)
            verified[x["item"]] = estimate(_verified(x), _verified(y))
            p_values[x["item"]] = reversal_p(x, y)
            if start.get("sample_free"):
                for row in (x, y):
                    if len(row["samples"]["free"]) != start["draws"]:
                        raise ValueError("free draws inconsistent with summary")
                for table, field in ((scores, "success"), (verified, "verified")):
                    target = table[x["item"]]
                    for phase, row in (("early", x), ("late", y)):
                        free = mean(int(s[field]) for s in row["samples"]["free"])
                        target[phase + "_free"] = free
                        outcomes = [int(s[field]) for s in row["samples"]["free"]]
                        for k in (4, 8, 16):
                            if k <= len(outcomes):
                                target[f"{phase}_free_pass@{k}"] = coverage(outcomes, k)
                        for p in PLANS:
                            target[f"{phase}_{p}_vs_free"] = mean(int(s[field]) for s in row["samples"][p]) - free
    if not scores or len(scores) != start["items"]:
        raise ValueError("item count inconsistent with summary")
    keep = ("checkpoint", "checkpoint_sha256", "samples_sha256", "sampling_seed")
    ci, verified_ci = paired_bootstrap(scores, verified, samples=bootstrap_samples, seed=bootstrap_seed)
    adjusted = holm(p_values)

    def report(table, intervals):
        return {
            "metrics": {k: mean(s[k] for s in table.values()) for k in next(iter(table.values()))},
            "metrics_ci95": intervals, "per_item": table,
        }

    return {
        "early": {k: start[k] for k in keep}, "late": {k: end[k] for k in keep},
        "items": len(scores), "seed": start["seed"], "draws": start["draws"],
        "reversals": {"method": "one-sided Fisher intersection-union, both directions, Holm over items",
                      "p_adjusted": adjusted, "count_at_0.05": sum(p <= 0.05 for p in adjusted.values())},
        "bootstrap": {"method": "percentile", "unit": "paired_question", "confidence": 0.95,
                      "samples": bootstrap_samples, "seed": bootstrap_seed},
        **report(scores, ci), "verified": report(verified, verified_ci),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("early", "late", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--bootstrap_seed", type=int, default=2026)
    args = parser.parse_args(argv)
    report = compare(args.early, args.late, bootstrap_samples=args.bootstrap_samples,
                     bootstrap_seed=args.bootstrap_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({key: {k: source[k] for k in ("metrics", "metrics_ci95")}
                      for key, source in (("outcome", report), ("verified", report["verified"]))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
