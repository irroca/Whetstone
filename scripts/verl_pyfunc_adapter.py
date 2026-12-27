"""Adapter and custom reward function to run Whetstone dual-paradigm Python RLVR inside verl (FSDP + vLLM).

Usage:
  1) Export parquet files for verl:
       /opt/conda/envs/mc-search-r1/bin/python scripts/verl_pyfunc_adapter.py export
  2) Launch verl GRPO via `custom_reward_function.path=scripts/verl_pyfunc_adapter.py`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path("/workspace/Whetstone") if Path("/workspace/Whetstone/envs").is_dir() else Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.pyfunc_compose import build_messages, grade_completion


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
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("export")
    pe.add_argument("--data_dir", type=Path, default=Path("datasets/pyfunc_compose_v5"))
    pe.add_argument("--out_dir", type=Path, default=Path("datasets/pyfunc_compose_v5_verl"))
    args = p.parse_args()
    if args.cmd == "export":
        export_parquet(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
