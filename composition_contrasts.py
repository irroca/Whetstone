"""Paired effects for the skill manipulation and the 2 x 2 RL experiment.

Intervals resample complete transpose pairs conditional on the fitted models.
Run separately per training seed. Each group must use the same question pool.
"""
from collections import defaultdict
from statistics import mean

import numpy as np


def _estimate(differences, seed=2026, samples=2000):
    x = np.asarray(differences, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("need a nonempty vector of finite paired differences")
    rng = np.random.default_rng(seed)
    draws = rng.choice(x, size=(samples, len(x))).mean(axis=1)
    return dict(effect=float(x.mean()), ci95=np.quantile(draws, [.025,.975]).tolist())


def skill_contrast(row_arm, column_arm, kind):
    """(Row minus column accuracy in R) minus (row minus column accuracy in C)."""
    def group(rows):
        out = {}
        for row in rows:
            if row["kind"] != kind:
                continue
            key = tuple(row[k] for k in ("pair_id", "orientation", "index", "axis"))
            if key in out or type(row["success"]) is not bool:
                raise ValueError("invalid or duplicate probe")
            out[key] = (row["question"], row["answer"], int(row["success"]))
        return out
    r, c = group(row_arm), group(column_arm)
    pairs = sorted({k[0] for k in r})
    expected = {(p,o,i,a) for p in pairs for o in (0,1) for i in (0,1) for a in ("row","column")}
    if r.keys() != expected or c.keys() != expected or any(r[k][:2] != c[k][:2] for k in r):
        raise ValueError("incomplete or different matched probes")

    def gap(table, pair):
        return mean(table[pair,o,i,"row"][2] - table[pair,o,i,"column"][2]
                    for o in (0,1) for i in (0,1))
    return dict(pairs=len(pairs), **_estimate([gap(r, p)-gap(c, p) for p in pairs]))


def factorial(arms):
    """Paired method effects. The interaction is the difference of improvements."""
    order = ("joint", "split", "explore", "split_explore")
    coefs = dict(both_vs_joint=[-1,0,0,1], split_main=[-.5,.5,-.5,.5],
                 explore_main=[-.5,-.5,.5,.5], split_x_explore=[1,-1,-1,1])
    if set(arms) != set(order):
        raise ValueError("need exactly four methods")
    data = []
    for method in order:
        ids, pairs, scores = {}, defaultdict(list), {}
        for row in arms[method]:
            key, pair = row["id"], row["pair_id"]
            s = row["samples"]["free"]
            if key in ids or not s:
                raise ValueError("duplicate id or empty sample")
            ids[key] = (pair, row["family"], row["question"], row["answer"], len(s))
            pairs[pair].append(key)
            scores[key] = [mean(d[f] for d in s) for f in ("success", "verified")] + [row["p_a"]]
        if any(len(keys) != 2 for keys in pairs.values()) or not ids:
            raise ValueError("expected complete transpose pairs")
        if data and reference != ids:
            raise ValueError("unmatched evaluation inputs")
        reference = ids
        data.append([[scores[k] for k in sorted(pairs[p])] for p in sorted(pairs)])
    values = np.asarray(data).mean(axis=2)
    return {metric: {name: _estimate(np.array(weights) @ values[:,:,i]) for name, weights in coefs.items()}
            for i, metric in enumerate(("free_success","free_verified","p_a"))}


def costs(logs, steps, batch, group):
    result, reference = {}, None
    for method, log in logs.items():
        prompts = [r["prompts_sha256"] for r in log]
        if len(log) != steps or reference is not None and reference != prompts:
            raise ValueError("different prompt schedules")
        reference = prompts
        updates = 0
        for step, row in enumerate(log, 1):
            updates += int(row["groups_used"] > 0)
            if (row["step"] != step or row["updates"] != updates or not 0 <= row["groups_used"] <= batch
                    or row["A_draws"] + row["B_draws"] != batch * group):
                raise ValueError(f"inconsistent training log at step {step}")
        result[method] = dict(updates=updates, draws=steps*batch*group,
                              tokens=sum(r["generated_tokens"] for r in log),
                              groups_used=sum(r["groups_used"] for r in log),
                              quota_changes=sum(r["quota_changes"] for r in log),
                              quota_rate=mean(r["quota_rate"] for r in log))
    return result


def transfer(row_arm, column_arm):
    """R minus C at one checkpoint. Fixed-plan gaps keep the A minus B sign."""
    def by_pair(rows):
        ids, pairs = {}, defaultdict(list)
        for row in rows:
            if row["id"] in ids:
                raise ValueError("duplicate item")
            a, b = row["samples"]["A"], row["samples"]["B"]
            ids[row["id"]] = (row["pair_id"], row["question"], row["answer"], len(a), len(b))
            if not a or len(a) != len(b):
                raise ValueError("unmatched forced draws")
            values = {"p_a":row["p_a"]}
            for field in ("success","verified"):
                values["A_"+field] = mean(s[field] for s in a)
                values["B_"+field] = mean(s[field] for s in b)
                values["gap_"+field] = values["A_"+field] - values["B_"+field]
            pairs[row["pair_id"]].append(values)
        if not pairs or any(len(x) != 2 for x in pairs.values()):
            raise ValueError("missing pair")
        return ids, pairs
    first, r = by_pair(row_arm)
    second, c = by_pair(column_arm)
    if first != second:
        raise ValueError("unmatched tasks")
    fields = next(iter(r.values()))[0]
    return {k:_estimate([mean(x[k] for x in r[pair]) - mean(x[k] for x in c[pair])
                         for pair in sorted(r)]) for k in fields}


def trace_errors(rows):
    """Classify the first failed check. Self-consistency is an additional overlapping count."""
    from composition_tasks import _OUTPUT, subtotals
    out = {}
    for r in rows:
        if r["family"] != "grid2x3":
            continue
        shape = f"{len(r['values'])}x{len(r['values'][0])}"
        for mode, group in r["samples"].items():
            t = out.setdefault(shape, {}).setdefault(mode, dict(
                draws=0, invalid=0, wrong_count=0, wrong_subtotals=0, wrong_final=0,
                verified=0, self_consistent=0))
            for draw in group:
                t["draws"] += 1
                match = _OUTPUT.fullmatch(draw["text"])
                if not match or not draw["eos"] or match[1] != draw["choice"]:
                    t["invalid"] += 1
                    continue
                parts = list(map(int, match[2].split(",")))
                expected = subtotals(r, draw["choice"])
                t["self_consistent"] += int(sum(parts) == int(match[3]))
                if len(parts) != len(expected):
                    t["wrong_count"] += 1
                elif parts != expected:
                    t["wrong_subtotals"] += 1
                elif match[3] != str(r["answer"]):
                    t["wrong_final"] += 1
                else:
                    t["verified"] += 1
    return out
