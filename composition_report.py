"""Summarize composition evaluations and compare two checkpoints by paired bootstrap.

Free means the model selects A or B under the two-token constraint. Report
the unconstrained mass on A and B separately. The selector uses per-question
answer feedback on one half of the forced draws to choose the plan evaluated
on the other half. This is a diagnostic, not a deployable routing policy.
All rates are fractions. Token counts include the chosen plan and any EOS.
For grid2x3, 2x3 is the orientation used when training on that family. Its
3x2 counterpart is held out. Both orientations use the same bootstrap pairs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np


def _selector(a, b):
    """Two-fold out-of-sample value with equal weights on ties."""
    n = len(a)
    cut = n // 2
    total = 0.
    for select, score in ((slice(0, cut), slice(cut, n)), (slice(cut, n), slice(0, cut))):
        diff = sum(a[select]) - sum(b[select])
        p = 1. if diff > 0 else 0. if diff < 0 else .5
        total += p * sum(a[score]) + (1 - p) * sum(b[score])
    return total / n


def _item(row, n):
    p, mass = row["p_a"], row["plan_mass"]
    if not (0 <= p <= 1 and 0 <= mass <= 1.000001):
        raise ValueError(f"invalid probabilities for {row['id']}")
    scores = dict(p_a=p, plan_mass=mass, item_concentration=max(p, 1 - p))
    samples = row["samples"]
    for mode in ("free", "A", "B"):
        group = samples[mode]
        if not isinstance(group, list) or len(group) != n:
            raise ValueError("draw counts must agree across modes and questions")
        lengths = []
        for d in group:
            tokens = len(d["tokens"]) if isinstance(d["tokens"], list) else d["tokens"]
            if type(tokens) is not int or tokens < 1:
                raise ValueError(f"invalid token count for {row['id']}")
            lengths.append(tokens)
            if d["choice"] not in ("A", "B") or mode != "free" and d["choice"] != mode:
                raise ValueError(f"invalid choice for {row['id']} {mode}")
            if (any(type(d[k]) is not bool for k in ("success", "verified", "format_ok"))
                    or d["verified"] and not d["success"]
                    or d["success"] and not (d["format_ok"] and d.get("eos", True))
                    or "correct" in d and d["success"] != (d["correct"] and d.get("eos", True))):
                raise ValueError(f"inconsistent grade for {row['id']} {mode}")
        scores[mode + "_tokens"] = sum(lengths) / n
        scores[mode + "_format"] = sum(d["format_ok"] for d in group) / n
        for field in ("success", "verified"):
            passed = sum(d[field] for d in group)
            scores[f"{mode}_{field}"] = passed / n
            if mode == "free":
                tag = "free" if field == "success" else "free_verified"
                for k in (2, 4, 8, 16):
                    if k <= n:
                        scores[f"{tag}_pass@{k}"] = 1 - comb(n - passed, k) / comb(n, k)
    scores["free_a_share"] = sum(d["choice"] == "A" for d in samples["free"]) / n
    for field in ("success", "verified"):
        a, b = scores["A_" + field], scores["B_" + field]
        scores["uniform_" + field] = (a + b) / 2
        scores["mixture_" + field] = p * a + (1 - p) * b
        if n >= 2:
            scores["selector_" + field] = _selector(*([d[field] for d in samples[m]] for m in ("A", "B")))
    return scores


def _grid(task):
    """Recover grid2x3 values from earlier records storing only the question."""
    try:
        if "question" in task:
            values = [list(map(int, line.split(","))) for line in task["question"].splitlines()]
            if task.get("values", values) != values:
                raise ValueError("question and values disagree")
        else:
            values = task["values"]
        if len(values) not in (2, 3) or any(len(row) != 6 // len(values) for row in values):
            raise ValueError("unexpected dimensions")
        return tuple(map(tuple, values))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid grid2x3 task in {task['pair_id']}") from exc


def _collect(rows, *, paired=False):
    """Keep task identifiers and estimates only, even for large JSONL inputs."""
    items, counts, families = {}, defaultdict(int), {}
    n = None
    for row in rows:
        key, pair, family = row["id"], row["pair_id"], row["family"]
        if key in items:
            raise ValueError(f"duplicate id {key}")
        counts[pair] += 1
        if counts[pair] > 2 or families.setdefault(pair, family) != family:
            raise ValueError(f"inconsistent pair {pair}")
        if n is None:
            n = len(row["samples"]["free"])
            if not n:
                raise ValueError("no draws")
        identity = {k: row[k] for k in ("pair_id", "family", "question", "values", "answer", "task_sha256")
                    if k in row}
        if family == "grid2x3":
            identity["values"] = _grid(identity)
        items[key] = (identity, _item(row, n))
    if not items:
        raise ValueError("empty evaluation")
    if paired and any(count != 2 for count in counts.values()):
        raise ValueError("need two questions per pair_id")
    return items, n


def _derived(means):
    """Take maxima after grouping. The same rule applies within each bootstrap sample."""
    p = means["p_a"]
    means["population_concentration"] = np.maximum(p, 1 - p)
    for field, prefix in (("success", ""), ("verified", "verified_")):
        best = np.maximum(means["A_" + field], means["B_" + field])
        means["best_fixed_" + field] = best
        if "selector_" + field in means:
            for baseline in ("A", "B", "free", "best_fixed"):
                means[prefix + "selector_vs_" + baseline] = means["selector_" + field] - means[baseline + "_" + field]
    return means


def _grouped(items):
    families = defaultdict(list)
    for key, (identity, _) in items.items():
        families[identity["family"]].append(key)
    return families


def _orientations(items):
    """Check transpose pairing and identify orientation without relying on item order."""
    result, tables = defaultdict(list), {}
    for key, (task, _) in items.items():
        if task["family"] != "grid2x3":
            continue
        grid = task["values"]
        shape = f"{len(grid)}x{len(grid[0])}"
        pair = task["pair_id"]
        if pair in tables and tables[pair] != tuple(zip(*grid, strict=True)):
            raise ValueError(f"invalid grid2x3 transpose for {pair}")
        result[shape].append(key)
        tables[pair] = grid
    return result


def summarize(rows):
    """Summarize a JSONL iterator or list. With a single draw selector metrics are omitted."""
    items, n = _collect(rows)

    def group(keys):
        pairs = {items[k][0]["pair_id"] for k in keys}
        scores = [items[k][1] for k in keys]
        means = _derived({k: sum(row[k] for row in scores) / len(scores) for k in scores[0]})
        return dict(items=len(keys), pairs=len(pairs), draws=n, **{k: float(v) for k, v in means.items()})

    result = {"overall": group(items), "by_family": {k: group(v) for k, v in _grouped(items).items()}}
    if orientations := _orientations(items):
        result["by_orientation"] = {k: group(v) for k, v in orientations.items()}
    return result


def _load(path):
    path = Path(path)
    receipt = Path(str(path) + ".summary.json")
    with path.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    with path.open(encoding="utf-8") as f:
        items, n = _collect((json.loads(line) for line in f), paired=True)
    meta = dict(samples_sha256=checksum)
    if receipt.is_file():
        info = json.loads(receipt.read_text("utf-8"))
        if info["samples_sha256"] != checksum:
            raise ValueError(f"sample checksum mismatch for {path}")
        if info["items"] != len(items) or info["draws"] != n:
            raise ValueError(f"evaluation counts disagree with {receipt}")
        for key in ("input_sha256", "step", "split", "max_new_tokens", "tokenizer_sha256", "draw_seed"):
            if key in info:
                meta[key] = info[key]
    return items, n, meta


def _decompose(x, y):
    """Average the two orders of replacing p(A) and forced execution rates."""
    result = {}
    for field, prefix in (("success", ""), ("verified", "verified_")):
        diff_x = x["A_" + field] - x["B_" + field]
        diff_y = y["A_" + field] - y["B_" + field]
        selection = (y["p_a"] - x["p_a"]) * (diff_x + diff_y) / 2
        mixture_delta = y["mixture_" + field] - x["mixture_" + field]
        result[prefix + "selection"] = selection
        result[prefix + "execution"] = mixture_delta - selection
        result[prefix + "residual"] = y["free_" + field] - x["free_" + field] - mixture_delta
    return result


def _compare_group(x, y, keys, n, samples, rng):
    clusters = defaultdict(list)
    for key in sorted(keys):
        clusters[x[key][0]["pair_id"]].append(key)
    first = next(iter(keys))
    metrics = list(x[first][1])
    components = list(_decompose(x[first][1], y[first][1]))

    def vector(key):
        a, b = x[key][1], y[key][1]
        return [*a.values(), *b.values(), *_decompose(a, b).values()]

    # All pairs contain two questions, or one per pair in an orientation stratum.
    rows = np.array([[vector(k) for k in clusters[pair]] for pair in sorted(clusters)],
                    dtype=np.float64).mean(axis=1)
    count = len(rows)
    # Row zero is the point estimate. Resample entire pairs jointly for every contrast.
    means = np.empty((samples + 1, rows.shape[1]))
    means[0] = rows.mean(axis=0)
    uniform = np.full(count, 1 / count)
    for start in range(1, samples + 1, 128):
        chunk = means[start:start + 128]
        chunk[:] = rng.multinomial(count, uniform, size=len(chunk)) @ rows / count
    a, b, parts = np.split(means.T, [len(metrics), 2 * len(metrics)])
    early = _derived(dict(zip(metrics, a, strict=True)))
    late = _derived(dict(zip(metrics, b, strict=True)))
    delta = {k: late[k] - early[k] for k in early}
    decomposition = dict(zip(components, parts, strict=True))

    def estimates(values):
        return {k: float(v[0]) for k, v in values.items()}

    def intervals(values):
        bounds = np.quantile(np.array(list(values.values()))[:, 1:], [.025, .975], axis=1)
        return dict(zip(values, bounds.T.tolist(), strict=True))

    return dict(items=len(keys), pairs=count, draws=n, early=estimates(early), late=estimates(late),
                early_ci95=intervals(early), late_ci95=intervals(late),
                delta=estimates(delta), delta_ci95=intervals(delta),
                decomposition=estimates(decomposition), decomposition_ci95=intervals(decomposition))


def compare(early, late, *, bootstrap_samples=2000, bootstrap_seed=2026):
    """Report late minus early, with percentile intervals conditional on observed runs."""
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    x, n, before = _load(early)
    y, m, after = _load(late)
    if x.keys() != y.keys() or n != m:
        raise ValueError("unmatched item ids or draw counts")
    for key in x:
        if x[key][0] != y[key][0]:
            raise ValueError(f"mismatched task {key}")
    for field in ("input_sha256", "split", "max_new_tokens", "tokenizer_sha256"):
        if before.get(field) != after.get(field):
            raise ValueError(f"mismatched {field}")
    rng = np.random.default_rng(bootstrap_seed)

    def group(keys):
        return _compare_group(x, y, keys, n, bootstrap_samples, rng)

    result = {
        "early": before, "late": after,
        "bootstrap": dict(seed=bootstrap_seed, samples=bootstrap_samples, confidence=.95, unit="pair_id",
                          method="percentile", conditional_on="checkpoints, training seeds, observed draws"),
        "interpretation": (
            "Deltas are late minus early. Free samples select A or B with normalized probabilities. "
            "Selectors use held-out folds of forced draws and answer feedback for the corresponding criterion. "
            "Best fixed is the larger of two group means, recomputed within each resample. "
            "Selection and execution standardize the predicted mixture using both substitution orders. "
            "Residual is observed free change minus mixture change. This decomposition is descriptive."
        ),
        "overall": group(x),
        "by_family": {family: group(keys) for family, keys in sorted(_grouped(x).items())},
    }
    if orientations := _orientations(x):
        # Restart the same random stream for each orientation, indexed by sorted pair_id.
        result["by_orientation"] = {
            shape: _compare_group(x, y, keys, n, bootstrap_samples, np.random.default_rng(bootstrap_seed))
            for shape, keys in orientations.items()
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("early", "late", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--bootstrap_seed", type=int, default=2026)
    args = parser.parse_args(argv)
    result = compare(args.early, args.late, bootstrap_samples=args.bootstrap_samples,
                     bootstrap_seed=args.bootstrap_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({k: result["overall"][k] for k in ("delta", "delta_ci95")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
