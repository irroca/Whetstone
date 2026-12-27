"""Matched row-first and column-first addition tasks for the composition study.

All evaluation sizes count questions, two per pair. Pairing transposes a
grid or swaps the addends of an optional distributivity task. Training
uses one orientation per fact.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from plan_tasks import sha256
from envs.generate_data import write_jsonl

PLANS = ("A", "B")
GRIDS = {"grid2": (2, 2, 2), "grid2_3d": (2, 2, 3), "grid2x3": (2, 3, 2),
         "grid3": (3, 3, 2), "grid4x2": (4, 2, 2), "grid2x4": (2, 4, 2),
         "stores": (2, 2, 2), "products": (2, 2, 2)}
HARD = ("grid2_3d", "grid2x3", "grid3", "stores", "products")
FAMILIES = (*GRIDS, "distribute")
SIZES = dict(sft=12000, rl=20000, dev=256, test=2000, ood=1000, dev_hard=256)
_NUMBER = r"(?:0|[1-9][0-9]*)"
_OUTPUT = re.compile(rf"([AB]):({_NUMBER}(?:,{_NUMBER})*)=({_NUMBER})")


def _effective_plan(row, plan):
    if plan not in PLANS:
        raise ValueError(f"unknown plan {plan}")
    if row.get("swap_labels"):
        return "B" if plan == "A" else "A"
    return plan


def messages(row):
    swapped = bool(row.get("swap_labels"))
    if row["family"] == "distribute":
        system = ("求值。A分别相乘后相加，B先加后乘。输出方案:中间值=结果，中间值用逗号分隔。"
                  if swapped else
                  "求值。A先加后乘，B分别相乘后相加。输出方案:中间值=结果，中间值用逗号分隔。")
    else:
        system = ("求总和。A按列，B按行。输出方案:各组小计=总和，小计用逗号分隔。"
                  if swapped else
                  "求总和。A按行，B按列。输出方案:各组小计=总和，小计用逗号分隔。")
    return [{"role": "system", "content": system}, {"role": "user", "content": row["question"]}]


def subtotals(row, plan):
    eff = _effective_plan(row, plan)
    table = row["values"]
    if row["family"] == "distribute":
        a, b, factor = table
        return [a + b] if eff == "A" else [a * factor, b * factor]
    return list(map(sum, table if eff == "A" else zip(*table, strict=True)))


def solution(row, plan):
    eff = _effective_plan(row, plan)
    parts = subtotals(row, plan)
    result = parts[0] * row["values"][2] if row["family"] == "distribute" and eff == "A" else sum(parts)
    return plan + ":" + ",".join(map(str, parts)) + "=" + str(result)


def grade(row, text, eos):
    """Give credit for a well-shaped correct final answer plus EOS. Check the trace separately."""
    match = _OUTPUT.fullmatch(text) if isinstance(text, str) else None
    plan = match[1] if match else None
    steps = match[2].split(",") if match else []
    expected = subtotals(row, plan) if match else []
    valid = bool(match and len(steps) == len(expected))
    checks = [x == str(y) for x, y in zip(steps, expected)] if valid else []
    correct = valid and match[3] == str(row["answer"])
    success = correct and bool(eos)
    return dict(plan=plan, format_ok=valid, correct=correct, eos=bool(eos), success=success,
                verified=success and all(checks), step_correct=checks)


def _question(family, values, swap_labels=False, explicit_dims=False):
    if family == "distribute":
        a, b, factor = values
        return f"({a}+{b})*{factor}"
    if family in ("stores", "products"):
        x, y = values
        if family == "stores":
            hint = "A按商品，B按门店。" if swap_labels else "A按门店，B按商品。"
            return f"甲店售苹果{x[0]}件、梨{x[1]}件，乙店售苹果{y[0]}件、梨{y[1]}件。共几件？{hint}"
        hint = "A按门店，B按商品。" if swap_labels else "A按商品，B按门店。"
        return f"苹果在甲、乙两店各售{x[0]}件和{x[1]}件，梨各售{y[0]}件和{y[1]}件。共售几件？{hint}"
    grid_text = "\n".join(",".join(map(str, line)) for line in values)
    if explicit_dims:
        return f"rows={len(values)} cols={len(values[0])}\n{grid_text}"
    return grid_text


def _split(name, size, families, used, seed, *, swap_labels=False, explicit_dims=False):
    paired = name not in ("sft", "rl")
    if size < 1 or (paired and size % 2):
        raise ValueError(f"{name} size must be positive, and even for paired evaluation")
    rng = random.Random(f"composition_v1:{seed}:{name}")
    rows = []
    for i in range(size // (2 if paired else 1)):
        family = families[i % len(families)]
        height, width, digits = (1, 3, 2) if family == "distribute" else GRIDS[family]
        for _ in range(1000):
            flat = rng.sample(range(10**(digits - 1), 10**digits), height * width)
            key = tuple(sorted(flat))
            if key not in used:
                used.add(key)
                break
        else:
            raise ValueError(f"not enough distinct number sets for {family}")
        pair_id = f"{name}-{i:06d}"
        if family == "distribute":
            a, b, factor = flat
            tables = [flat, [b, a, factor]] if paired else [flat]
            result = (a + b) * factor
        else:
            table = [flat[j:j + width] for j in range(0, len(flat), width)]
            tables = [table]
            if paired:
                tables.append([list(line) for line in zip(*table)])
            result = sum(flat)
        for orientation, values in enumerate(tables):
            entry = dict(id=f"{pair_id}-{orientation}", pair_id=pair_id, family=family,
                         values=values,
                         question=_question(family, values, swap_labels=swap_labels, explicit_dims=explicit_dims),
                         answer=str(result))
            if swap_labels:
                entry["swap_labels"] = True
            rows.append(entry)
    return rows


def _sft(rows, plans):
    for row, plan in zip(rows, plans, strict=True):
        yield {"conversations": [*messages(row), {"role": "assistant", "content": solution(row, plan)}]}


def build(out_dir, seed=2026, *, train_families=("grid2",), rl_families=None,
          eval_family="grid2", hard_families=HARD, swap_labels=False, explicit_dims=False, **sizes):
    out_dir = Path(out_dir)
    rl_fams = train_families if rl_families is None else rl_families
    for key, choices in (("train_families", train_families), ("rl_families", rl_fams),
                         ("eval_family", (eval_family,)), ("hard_families", hard_families)):
        if not choices or set(choices) - set(FAMILIES) or len(set(choices)) != len(choices):
            raise ValueError(f"{key} must contain distinct registered families")
    if sizes.keys() - SIZES.keys():
        raise ValueError("unknown split")
    sizes = {**SIZES, **sizes}
    used = set()
    splits = {}
    # Freeze evaluation before drawing either training pool.
    for name in ("test", "dev", "ood", "dev_hard", "sft", "rl"):
        families = hard_families if name in ("ood", "dev_hard") else (eval_family,)
        if name == "sft":
            families = train_families
        elif name == "rl":
            families = rl_fams
        splits[name] = _split(name, sizes[name], families, used, seed,
                              swap_labels=swap_labels, explicit_dims=explicit_dims)
    plans = [PLANS[i % 2] for i in range(sizes["sft"])]
    random.Random(f"demo:{seed}").shuffle(plans)
    manifest = dict(version="composition_v1", seed=seed, sizes=sizes, train_families=list(train_families),
                    sft_plans=dict(Counter(plans)), paired_splits=["dev", "dev_hard", "test", "ood"],
                    families={k: dict(Counter(r["family"] for r in rows)) for k, rows in splits.items()})
    if rl_families is not None and tuple(rl_fams) != tuple(train_families):
        manifest["rl_families"] = list(rl_fams)
    if swap_labels:
        manifest["swap_labels"] = True
    if explicit_dims:
        manifest["explicit_dims"] = True
    if eval_family != "grid2":
        manifest["eval_family"] = eval_family
    if tuple(hard_families) != HARD:
        manifest["hard_families"] = list(hard_families)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as tmp:
        stage = Path(tmp) / "composition"
        for name, rows in splits.items():
            filename = "sft_tasks" if name == "sft" else name
            write_jsonl(str(stage / f"{filename}.jsonl"), rows)
        write_jsonl(str(stage / "sft.jsonl"), _sft(splits["sft"], plans))
        manifest["files"] = {p.name: sha256(p) for p in sorted(stage.iterdir())}
        (stage / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", "utf-8")
        try:
            stage.replace(out_dir)
        except OSError:
            if not out_dir.is_dir() or not any(out_dir.iterdir()):
                raise
            for p in stage.iterdir():
                existing = out_dir / p.name
                if not existing.is_file() or sha256(existing) != sha256(p):
                    raise FileExistsError(f"{existing} differs or is missing, choose a fresh --out_dir")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--seed", default=2026, type=int)
    parser.add_argument("--train_families", nargs="+", choices=FAMILIES, default=["grid2"])
    parser.add_argument("--rl_families", nargs="+", choices=FAMILIES, default=None)
    parser.add_argument("--eval_family", choices=FAMILIES, default="grid2")
    parser.add_argument("--hard_families", nargs="+", choices=FAMILIES, default=list(HARD))
    parser.add_argument("--swap_labels", action="store_true")
    parser.add_argument("--explicit_dims", action="store_true",
                        help="prepend rows=H cols=W header to avoid 2x3/3x2 token-length collisions")
    for name, count in SIZES.items():
        parser.add_argument("--"+name, default=count, type=int)
    args = parser.parse_args(argv)
    result = build(**vars(args))
    print(f"Wrote or verified {args.out_dir}/manifest.json {result['sizes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
