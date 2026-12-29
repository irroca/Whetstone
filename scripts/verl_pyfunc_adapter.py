"""Adapter and custom reward functions to run Whetstone dual-paradigm Python RLVR inside verl (FSDP + vLLM).

Provides two reward entrypoints for ``verl``:
  1. ``compute_score``: Standard binary terminal-outcome reward (reproduces strategy collapse under standard GRPO).
  2. ``compute_score_strategy_anneal``: Annealed verifiable partial-test credit + minority-paradigm diversity
     shaping during early RL steps, decaying strictly to ``0`` after ``VERL_ANNEAL_CALLS`` so second-half
     training and all validation splits evaluate pure binary terminal outcome ``1.0 if all_passed else 0.0``.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys

ROOT = Path("/workspace/Whetstone") if Path("/workspace/Whetstone/envs").is_dir() else Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.pyfunc_compose import build_messages, grade_completion

_TRAIN_CALL_COUNT = 0
_RECENT_PARADIGMS: deque[str] = deque(maxlen=256)


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """verl custom_reward_function entrypoint returning terminal binary reward + AST paradigm metadata."""
    cases = ground_truth if isinstance(ground_truth, list) else json.loads(ground_truth)
    row = {"cases": cases}
    res = grade_completion(row, solution_str, mode="free")
    return {
        "score": 1.0 if res["all_passed"] else 0.0,
        "acc": 1.0 if res["all_passed"] else 0.0,
        "is_functional": 1.0 if res["paradigm"] == "F" else 0.0,
        "is_imperative": 1.0 if res["paradigm"] == "I" else 0.0,
        "format_ok": 1.0 if res["format_ok"] else 0.0,
    }


def compute_score_strategy_anneal(data_source, solution_str, ground_truth, extra_info=None):
    """verl strategy-aware annealed reward entrypoint (decays strictly to pure binary outcome)."""
    global _TRAIN_CALL_COUNT
    cases = ground_truth if isinstance(ground_truth, list) else json.loads(ground_truth)
    row = {"cases": cases}
    res = grade_completion(row, solution_str, mode="free")
    base_acc = 1.0 if res["all_passed"] else 0.0
    paradigm = res["paradigm"]

    split = (extra_info or {}).get("split", "train") if isinstance(extra_info, dict) else "train"
    if split != "train":
        return {
            "score": base_acc,
            "acc": base_acc,
            "is_functional": 1.0 if paradigm == "F" else 0.0,
            "is_imperative": 1.0 if paradigm == "I" else 0.0,
            "format_ok": 1.0 if res["format_ok"] else 0.0,
        }

    _TRAIN_CALL_COUNT += 1
    if paradigm in ("I", "F"):
        _RECENT_PARADIGMS.append(paradigm)

    # Default horizon: 6 steps * (32 prompts * 8 rollouts = 256 calls/step) = 1536 calls
    horizon_calls = int(os.environ.get("VERL_ANNEAL_CALLS", "1536"))
    if _TRAIN_CALL_COUNT > horizon_calls or not res["format_ok"]:
        lam = 0.0
        shaped = base_acc
    else:
        lam = max(0.0, 1.0 - (_TRAIN_CALL_COUNT - 1) / max(1, horizon_calls))
        # Rolling rare-paradigm exploration bonus when one paradigm drops below 35% share
        rare_bonus = 0.0
        if len(_RECENT_PARADIGMS) >= 16 and paradigm in ("I", "F"):
            share = sum(1 for p in _RECENT_PARADIGMS if p == paradigm) / len(_RECENT_PARADIGMS)
            if share < 0.35:
                rare_bonus = 0.35 * (0.35 - share) / 0.35 * (0.5 + 0.5 * float(res["pass_fraction"]))
        shaped = base_acc + lam * (0.45 * float(res["pass_fraction"]) + rare_bonus)

    return {
        "score": float(shaped),
        "acc": base_acc,
        "is_functional": 1.0 if paradigm == "F" else 0.0,
        "is_imperative": 1.0 if paradigm == "I" else 0.0,
        "format_ok": 1.0 if res["format_ok"] else 0.0,
    }


def export_parquet(data_dir: Path, out_dir: Path):
    import pandas as pd
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, fn, limit in (("train", "rl.jsonl", 512), ("val", "dev.jsonl", 90), ("ood", "ood.jsonl", 90)):
        rows = [json.loads(x) for x in (data_dir / fn).read_text("utf-8").splitlines()][:limit]
        records = []
        for r in rows:
            records.append({
                "data_source": "whetstone_pyfunc_compose",
                "prompt": build_messages(r, "free"),
                "ability": "code",
                "reward_model": {"style": "rule", "ground_truth": json.dumps(r["cases"])},
                "extra_info": {"id": r["id"], "family": r["family"], "split": split},
            })
        pd.DataFrame(records).to_parquet(out_dir / f"{split}.parquet", index=False)
        print(f"Exported {len(records)} rows -> {out_dir / (split + '.parquet')}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("export")
    pe.add_argument("--data_dir", type=Path, default=Path("datasets/pyfunc_compose_v5"))
    pe.add_argument("--out_dir", type=Path, default=Path("datasets/pyfunc_compose_v5_verl"))
    args = p.parse_args()
    if args.cmd == "export":
        export_parquet(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
