"""Decompose the change in sampled free accuracy across two checkpoints.

Each question has its own literal prefix frequencies and forced continuation
success rates. Crossing these estimates is a standardization diagnostic.
It does not identify a causal effect of choosing a particular plan.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from compare_plans import compare, paired_bootstrap
from plan_tasks import PLANS


def estimate(early, late, *, outcome="success"):
    """Cross this item's observed free prefix shares with controlled rates.

    Missing mass contributes zero to each V cell. It is never redistributed
    over the two canonical plans. Both components average the two possible
    substitution orders.
    """
    cells = {}
    for phase, row in (("early", early), ("late", late)):
        free = row["samples"]["free"]
        heads = row["prefixes"]
        if heads["coarse"].startswith(heads["fine"]) or heads["fine"].startswith(heads["coarse"]):
            raise ValueError("prefixes must be nonempty and mutually exclusive")
        rate = mean(s[outcome] for s in free)
        cells[f"{phase}_free"] = rate
        covered = 0
        for p in PLANS:
            count = sum(s["completion"].startswith(heads[p]) for s in free)
            covered += count
            fixed = mean(s[outcome] for s in row["samples"][p])
            cells[f"{phase}_{p}_weight"] = count / len(free)
            cells[f"{phase}_fixed_{p}"] = fixed
            cells[f"{phase}_free_minus_{p}"] = rate - fixed
        cells[f"{phase}_uncovered"] = (len(free) - covered) / len(free)

    for t in ("early", "late"):
        for s in ("early", "late"):
            cells[f"V_{t}_{s}"] = sum(cells[f"{t}_{p}_weight"] * cells[f"{s}_fixed_{p}"] for p in PLANS)
    ee, el = cells["V_early_early"], cells["V_early_late"]
    le, ll = cells["V_late_early"], cells["V_late_late"]
    cells["free_change"] = cells["late_free"] - cells["early_free"]
    cells["selection"] = ((le - ee) + (ll - el)) / 2
    cells["execution"] = ((el - ee) + (ll - le)) / 2
    cells["residual"] = cells["free_change"] - cells["selection"] - cells["execution"]
    return cells


def _check_outcomes(row):
    for mode in (*PLANS, "free"):
        for i, draw in enumerate(row["samples"][mode]):
            if (any(type(draw.get(k)) is not bool for k in ("success", "correct", "eos", "verified"))
                    or draw["success"] != (draw["correct"] and draw["eos"])
                    or (draw["verified"] and not draw["success"])
                    or (mode in PLANS and draw["success"] != row[mode][i])):
                raise ValueError(f"inconsistent success flag for {row['item']} {mode} draw {i}")


def decompose(early: Path, late: Path, *, bootstrap_samples=2000, bootstrap_seed=2026) -> dict:
    """Validate with the paired comparison, then bootstrap all contrasts jointly."""
    # Only consume compare's validation and provenance. Its own intervals
    # describe a different estimator, so avoid bootstrapping them thousands of times.
    paired = compare(early, late, bootstrap_samples=1, bootstrap_seed=bootstrap_seed)
    if "early_free" not in paired["metrics"]:
        raise ValueError("both evaluation files must be generated with --sample_free")
    scores, verified = {}, {}
    with early.open(encoding="utf-8") as a, late.open(encoding="utf-8") as b:
        for line_a, line_b in zip(a, b, strict=True):
            x, y = json.loads(line_a), json.loads(line_b)
            _check_outcomes(x)
            _check_outcomes(y)
            scores[x["item"]] = estimate(x, y)
            verified[x["item"]] = estimate(x, y, outcome="verified")
    ci, verified_ci = paired_bootstrap(scores, verified, samples=bootstrap_samples, seed=bootstrap_seed)

    def report(table, intervals):
        return {
            "metrics": {k: mean(row[k] for row in table.values()) for k in intervals},
            "metrics_ci95": intervals,
            "per_item": table,
        }

    return {
        **{k: paired[k] for k in ("early", "late", "seed", "draws", "items")},
        "interpretation": (
            "This standardization cannot identify causal effects. V_t_s combines free exact-prefix "
            "frequencies at t and forced success rates at s within each question. Selection also "
            "captures changes in prefix coverage. The residual includes unmatched outputs, differences "
            "between free and forced execution, and sampling noise. Success requires a correct tagged "
            "answer and EOS. The verified analysis also requires a correct visible trace."
        ),
        "bootstrap": {**paired["bootstrap"], "samples": bootstrap_samples,
                      "conditional_on": "training seed, checkpoints and observed draws"},
        **report(scores, ci),
        "verified": report(verified, verified_ci),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("early", "late", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--bootstrap_seed", type=int, default=2026)
    args = parser.parse_args(argv)
    report = decompose(args.early, args.late, bootstrap_samples=args.bootstrap_samples,
                       bootstrap_seed=args.bootstrap_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({k: report[k] for k in ("metrics", "metrics_ci95")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
