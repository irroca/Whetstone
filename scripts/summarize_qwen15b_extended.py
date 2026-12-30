"""Compile Qwen2.5-1.5B component ablation (2b) and R1-Zero base RLVR (2c) results with Bootstrap CIs."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (1, 2, 3)


def paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], n_boot: int = 2000, seed: int = 2026) -> list[float]:
    arr = np.asarray(vals_b, dtype=np.float64) - np.asarray(vals_a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def summarize_group(paths: list[Path]) -> tuple[dict, list[dict]]:
    ds = [json.loads(p.read_text("utf-8")) for p in paths]
    dev_m = [d["dev_summary"] for d in ds]
    ood_m = [d["ood_summary"] for d in ds]
    keys = (
        "pass_at_1", "pass_at_8", "f_share_all", "f_share_valid", "i_share_all",
        "format_rate", "forced_I_success", "forced_I_all_passed",
        "forced_F_success", "forced_F_all_passed",
    )
    summary = {
        "dev_mean": {k: round(mean(x[k] for x in dev_m), 4) for k in keys if k in dev_m[0]},
        "ood_mean": {k: round(mean(x[k] for x in ood_m), 4) for k in keys if k in ood_m[0]},
        "ood_sd": {k: round(pstdev([x[k] for x in ood_m]), 4) for k in ("pass_at_1", "pass_at_8", "f_share_all", "forced_F_success")},
        "per_seed": {
            "dev_pass_at_1": [round(x["pass_at_1"], 4) for x in dev_m],
            "dev_f_share": [round(x["f_share_all"], 4) for x in dev_m],
            "dev_forced_F_success": [round(x["forced_F_success"], 4) for x in dev_m],
            "ood_pass_at_1": [round(x["pass_at_1"], 4) for x in ood_m],
            "ood_pass_at_8": [round(x["pass_at_8"], 4) for x in ood_m],
            "ood_f_share": [round(x["f_share_all"], 4) for x in ood_m],
            "ood_forced_F_success": [round(x["forced_F_success"], 4) for x in ood_m],
        },
    }
    return summary, ds


def compare_pair(ds_base: list[dict], ds_ours: list[dict]) -> dict:
    a_dev = [it for d in ds_base for it in d["dev_items"]]
    b_dev = [it for d in ds_ours for it in d["dev_items"]]
    a_ood = [it for d in ds_base for it in d["ood_items"]]
    b_ood = [it for d in ds_ours for it in d["ood_items"]]
    return {
        "n_item_seed_pairs": len(a_ood),
        "dev_pass1_delta": round(mean(y["pass_at_1"] - x["pass_at_1"] for x, y in zip(a_dev, b_dev, strict=True)), 4),
        "dev_f_share_delta": round(mean(y["f_share_all"] - x["f_share_all"] for x, y in zip(a_dev, b_dev, strict=True)), 4),
        "dev_f_share_ci95": paired_bootstrap_ci([x["f_share_all"] for x in a_dev], [y["f_share_all"] for y in b_dev]),
        "dev_forced_F_delta": round(mean(y["forced_F_success"] - x["forced_F_success"] for x, y in zip(a_dev, b_dev, strict=True)), 4),
        "dev_forced_F_ci95": paired_bootstrap_ci([x["forced_F_success"] for x in a_dev], [y["forced_F_success"] for y in b_dev]),
        "ood_pass1_delta": round(mean(y["pass_at_1"] - x["pass_at_1"] for x, y in zip(a_ood, b_ood, strict=True)), 4),
        "ood_pass1_ci95": paired_bootstrap_ci([x["pass_at_1"] for x in a_ood], [y["pass_at_1"] for y in b_ood]),
        "ood_pass8_delta": round(mean(y["pass_at_8"] - x["pass_at_8"] for x, y in zip(a_ood, b_ood, strict=True)), 4),
        "ood_pass8_ci95": paired_bootstrap_ci([x["pass_at_8"] for x in a_ood], [y["pass_at_8"] for y in b_ood]),
        "ood_f_share_delta": round(mean(y["f_share_all"] - x["f_share_all"] for x, y in zip(a_ood, b_ood, strict=True)), 4),
        "ood_f_share_ci95": paired_bootstrap_ci([x["f_share_all"] for x in a_ood], [y["f_share_all"] for y in b_ood]),
        "ood_forced_F_delta": round(mean(y["forced_F_success"] - x["forced_F_success"] for x, y in zip(a_ood, b_ood, strict=True)), 4),
        "ood_forced_F_ci95": paired_bootstrap_ci([x["forced_F_success"] for x in a_ood], [y["forced_F_success"] for y in b_ood]),
    }


def per_family_ood(ds: list[dict]) -> dict:
    fam_map: dict[str, list[dict]] = {}
    for d in ds:
        for it in d["ood_items"]:
            fam_map.setdefault(it["family"], []).append(it)
    return {
        fam: {
            "pass_at_1": round(mean(x["pass_at_1"] for x in items), 4),
            "pass_at_8": round(mean(x["pass_at_8"] for x in items), 4),
            "f_share": round(mean(x["f_share_all"] for x in items), 4),
        }
        for fam, items in fam_map.items()
    }


def main() -> int:
    q15_root = ROOT / "results/v5_qwen_code"

    # 2b) Component ablation on light_biased_sft_s{1,2,3}
    abl_methods = (
        "grpo_joint",
        "grpo_dapo",
        "grpo_joint_anneal",
        "strategy_split_only",
        "strategy_split_no_quota_anneal",
        "strategy_split_anneal",
    )
    abl_summary = {}
    abl_raw = {}
    abl_fam = {}
    for m in abl_methods:
        ps = [q15_root / f"rl_light_biased_s{s}" / m / "final_eval.json" for s in SEEDS]
        if all(p.is_file() for p in ps):
            abl_summary[m], abl_raw[m] = summarize_group(ps)
            abl_fam[m] = per_family_ood(abl_raw[m])

    # Include balanced_grpo_joint for completeness
    bal_ps = [q15_root / f"rl_light_bal_s{s}" / "grpo_joint" / "final_eval.json" for s in SEEDS]
    bal_summary = {}
    bal_raw = None
    if all(p.is_file() for p in bal_ps):
        bal_summary, bal_raw = summarize_group(bal_ps)

    abl_comparisons = {}
    if "strategy_split_anneal" in abl_raw:
        for b in ("grpo_joint", "grpo_dapo", "grpo_joint_anneal", "strategy_split_only", "strategy_split_no_quota_anneal"):
            if b in abl_raw:
                abl_comparisons[f"strategy_split_anneal_minus_{b}"] = compare_pair(abl_raw[b], abl_raw["strategy_split_anneal"])
        if bal_raw is not None:
            abl_comparisons["strategy_split_anneal_minus_balanced_grpo_joint"] = compare_pair(bal_raw, abl_raw["strategy_split_anneal"])
    if "grpo_joint" in abl_raw:
        for m in ("grpo_joint_anneal", "strategy_split_only", "strategy_split_no_quota_anneal"):
            if m in abl_raw:
                abl_comparisons[f"{m}_minus_grpo_joint"] = compare_pair(abl_raw["grpo_joint"], abl_raw[m])

    # 2c) R1-Zero direct RLVR from raw Qwen2.5-1.5B base (ZERO SFT)
    r1z_methods = ("grpo_joint", "grpo_dapo", "strategy_split_anneal")
    r1z_summary = {}
    r1z_raw = {}
    r1z_fam = {}
    for m in r1z_methods:
        ps = [q15_root / f"rl_base_s{s}" / m / "final_eval.json" for s in SEEDS]
        if all(p.is_file() for p in ps):
            r1z_summary[m], r1z_raw[m] = summarize_group(ps)
            r1z_fam[m] = per_family_ood(r1z_raw[m])

    r1z_comparisons = {}
    if "strategy_split_anneal" in r1z_raw:
        for b in ("grpo_joint", "grpo_dapo"):
            if b in r1z_raw:
                r1z_comparisons[f"strategy_split_anneal_minus_{b}"] = compare_pair(r1z_raw[b], r1z_raw["strategy_split_anneal"])

    out = {
        "hyperparameters": {
            "model": "Qwen2.5-1.5B",
            "rl_steps": 60,
            "lr": 5e-6,
            "batch_size": 8,
            "group_size": 8,
            "floor": 2,
            "shaping_weight": 0.5,
            "shaping_steps": 25,
            "max_new_tokens": 160,
            "eval_items": 90,
            "eval_draws": 8,
            "seeds": list(SEEDS),
        },
        "component_ablation_biased_sft": {
            "rl_3seed": abl_summary,
            "balanced_grpo_joint_3seed": bal_summary,
            "paired_bootstrap_comparisons": abl_comparisons,
            "per_family_ood_3seed": abl_fam,
        },
        "r1zero_raw_base": {
            "rl_3seed": r1z_summary,
            "paired_bootstrap_comparisons": r1z_comparisons,
            "per_family_ood_3seed": r1z_fam,
        },
    }
    out_p = ROOT / "records/v6_unified/qwen15b_extended.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"Wrote {out_p} cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
