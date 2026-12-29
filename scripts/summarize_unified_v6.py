"""Compile unified Phase 1–4 metrics & paired bootstrap 95% CIs into records/v6_unified/unified_metrics.json."""
from __future__ import annotations

import json
from pathlib import Path
import re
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


def summarize_eval_group(paths: list[Path]) -> tuple[dict, list[dict]]:
    ds = [json.loads(p.read_text("utf-8")) for p in paths]
    dev_m = [d["dev_summary"] for d in ds]
    ood_m = [d["ood_summary"] for d in ds]
    keys = ("pass_at_1", "pass_at_8", "f_share_all", "f_share_valid", "i_share_all",
            "format_rate", "forced_I_success", "forced_F_success")
    summary = {
        "dev_mean": {k: round(mean(x[k] for x in dev_m), 4) for k in keys},
        "ood_mean": {k: round(mean(x[k] for x in ood_m), 4) for k in keys},
        "ood_sd": {k: round(pstdev([x[k] for x in ood_m]), 4) for k in ("pass_at_1", "pass_at_8", "f_share_all", "i_share_all")},
        "per_seed": {
            "dev_pass_at_1": [round(x["pass_at_1"], 4) for x in dev_m],
            "dev_f_share": [round(x["f_share_all"], 4) for x in dev_m],
            "dev_i_share": [round(x["i_share_all"], 4) for x in dev_m],
            "dev_forced_F": [round(x["forced_F_success"], 4) for x in dev_m],
            "dev_forced_I": [round(x["forced_I_success"], 4) for x in dev_m],
            "ood_pass_at_1": [round(x["pass_at_1"], 4) for x in ood_m],
            "ood_pass_at_8": [round(x["pass_at_8"], 4) for x in ood_m],
            "ood_f_share": [round(x["f_share_all"], 4) for x in ood_m],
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
        "dev_f_share_delta": round(mean(y["f_share_all"] - x["f_share_all"] for x, y in zip(a_dev, b_dev, strict=True)), 4),
        "dev_f_share_ci95": paired_bootstrap_ci([x["f_share_all"] for x in a_dev], [y["f_share_all"] for y in b_dev]),
        "dev_i_share_delta": round(mean(y["i_share_all"] - x["i_share_all"] for x, y in zip(a_dev, b_dev, strict=True)), 4),
        "dev_i_share_ci95": paired_bootstrap_ci([x["i_share_all"] for x in a_dev], [y["i_share_all"] for y in b_dev]),
        "dev_forced_F_delta": round(mean(y["forced_F_success"] - x["forced_F_success"] for x, y in zip(a_dev, b_dev, strict=True)), 4),
        "dev_forced_F_ci95": paired_bootstrap_ci([x["forced_F_success"] for x in a_dev], [y["forced_F_success"] for y in b_dev]),
        "dev_forced_I_delta": round(mean(y["forced_I_success"] - x["forced_I_success"] for x, y in zip(a_dev, b_dev, strict=True)), 4),
        "dev_forced_I_ci95": paired_bootstrap_ci([x["forced_I_success"] for x in a_dev], [y["forced_I_success"] for y in b_dev]),
        "ood_pass1_delta": round(mean(y["pass_at_1"] - x["pass_at_1"] for x, y in zip(a_ood, b_ood, strict=True)), 4),
        "ood_pass1_ci95": paired_bootstrap_ci([x["pass_at_1"] for x in a_ood], [y["pass_at_1"] for y in b_ood]),
        "ood_pass8_delta": round(mean(y["pass_at_8"] - x["pass_at_8"] for x, y in zip(a_ood, b_ood, strict=True)), 4),
        "ood_pass8_ci95": paired_bootstrap_ci([x["pass_at_8"] for x in a_ood], [y["pass_at_8"] for y in b_ood]),
    }


def parse_verl_log(log_path: Path) -> dict:
    if not log_path.is_file():
        return {}
    txt = re.sub(r"\x1b\[[0-9;]*m", "", log_path.read_text("utf-8", errors="ignore"))
    val_pat = re.compile(r"([A-Za-z0-9_./@-]+):(?:np\.(?:float|int)[0-9]*\()?([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\)?")
    steps = []
    vals = []
    for line in txt.splitlines():
        if "step:" in line and "timing_s/step:" in line:
            kv = {}
            for m in val_pat.finditer(line):
                try:
                    kv[m.group(1)] = float(m.group(2))
                except ValueError:
                    pass
            if "step" in kv:
                steps.append(kv)
        if "val-core/whetstone_pyfunc_compose/acc/mean@1" in line or "Initial validation metrics" in line:
            kv = {}
            for m in val_pat.finditer(line):
                if m.group(1).startswith(("step", "training/global_step", "val-core/", "val-aux/")):
                    try:
                        kv[m.group(1)] = float(m.group(2))
                    except ValueError:
                        pass
            if "val-core/whetstone_pyfunc_compose/acc/mean@1" in kv:
                vals.append(kv)
    steady = steps[2:] if len(steps) > 2 else steps
    return {
        "num_steps": len(steps),
        "steady_step_s": round(mean(s.get("timing_s/step", 0.0) for s in steady), 3) if steady else 0.0,
        "steady_gen_s": round(mean(s.get("timing_s/gen", 0.0) for s in steady), 3) if steady else 0.0,
        "steady_update_s": round(mean(s.get("timing_s/update_actor", 0.0) for s in steady), 3) if steady else 0.0,
        "steady_actor_mfu": round(mean(s.get("perf/mfu/actor", 0.0) for s in steady), 4) if steady else 0.0,
        "max_mem_gb": round(max((s.get("actor/perf/max_memory_allocated_gb", 0.0) for s in steps), default=0.0), 2),
        "val_records": vals,
    }


def compile_stage_b() -> dict:
    manifest_p = ROOT / "datasets/midtrain_645m_v1/manifest.json"
    manifest = json.loads(manifest_p.read_text("utf-8")) if manifest_p.is_file() else {}
    rec = ROOT / "records/v6_unified"
    branches = {}
    for arm in ("bal", "iter_bias", "func_bias"):
        val_entries = []
        train_last = {}
        for mp in sorted((ROOT / f"results/midtrain_645m/{arm}/runs").glob("*/metrics.jsonl")):
            for line in mp.read_text("utf-8").splitlines():
                row = json.loads(line)
                if row.get("split") == "val":
                    val_entries.append(row)
                elif row.get("split") == "train":
                    train_last = row
        zs_p = rec / f"whetstone_645m_{arm}_zeroshot.json"
        zs = json.loads(zs_p.read_text("utf-8")) if zs_p.is_file() else {}
        sft_paths = [rec / f"whetstone_645m_{arm}_sft_s{s}_eval.json" for s in SEEDS]
        sft_sum = summarize_eval_group(sft_paths)[0] if all(p.is_file() for p in sft_paths) else {}
        branches[arm] = {
            "corpus": manifest.get("arms", {}).get(arm, {}),
            "final_train_step": train_last,
            "val_history": val_entries,
            "zeroshot": {"dev": zs.get("dev_summary"), "ood": zs.get("ood_summary")},
            "after_symmetric_50_50_sft_3seed": sft_sum,
        }
    return {
        "natural_code_audit": manifest.get("natural_code_audit", {}),
        "effective_targets_per_branch": manifest.get("effective_targets"),
        "windows_per_branch": manifest.get("windows"),
        "branches": branches,
    }


def compile_stage_c() -> dict:
    rec = ROOT / "records/v6_unified"
    out = ROOT / "results/v6_645m_code"
    bench_p = rec / "whetstone_645m_rollout_bench.json"
    bench = json.loads(bench_p.read_text("utf-8")) if bench_p.is_file() else {}

    arm_methods = {
        "iter_biased12": ("grpo_joint", "grpo_dapo", "strategy_split_anneal"),
        "func_bias": ("grpo_joint", "grpo_dapo", "strategy_split_anneal"),
        "iter_bias": ("grpo_joint", "strategy_split_anneal"),
        "bal": ("grpo_joint", "strategy_split_anneal"),
    }
    ib_sft_paths = [rec / f"whetstone_645m_iter_biased12_sft_s{s}_eval.json" for s in SEEDS]
    ib_sft_sum = summarize_eval_group(ib_sft_paths)[0] if all(p.is_file() for p in ib_sft_paths) else {}
    rl_results = {}
    raw_ds = {}
    for arm, methods in arm_methods.items():
        rl_results[arm] = {}
        raw_ds[arm] = {}
        for m in methods:
            paths = [out / f"rl_{arm}_s{s}" / m / "final_eval.json" for s in SEEDS]
            if all(p.is_file() for p in paths):
                rl_results[arm][m], raw_ds[arm][m] = summarize_eval_group(paths)

    comparisons = {}
    for arm in ("iter_biased12", "func_bias", "iter_bias", "bal"):
        if "strategy_split_anneal" in raw_ds.get(arm, {}):
            for base_m in ("grpo_joint", "grpo_dapo"):
                if base_m in raw_ds[arm]:
                    comparisons[f"{arm}_strategy_split_anneal_minus_{base_m}"] = compare_pair(
                        raw_ds[arm][base_m], raw_ds[arm]["strategy_split_anneal"]
                    )

    verl_res = {
        "standard_grpo": parse_verl_log(ROOT / "logs/verl_645m_standard_grpo.log"),
        "strategy_anneal": parse_verl_log(ROOT / "logs/verl_645m_strategy_anneal.log"),
    }
    return {
        "rollout_benchmark": bench,
        "iter_biased12_sft_3seed": ib_sft_sum,
        "rl_3seed": rl_results,
        "paired_bootstrap_comparisons": comparisons,
        "verl_4gpu_fsdp_vllm": verl_res,
    }


def compile_stage_d() -> dict:
    rec = ROOT / "records/v6_unified"
    out = ROOT / "results/v6_qwen3b_code"
    zs = json.loads((rec / "qwen25_3b_zeroshot.json").read_text("utf-8")) if (rec / "qwen25_3b_zeroshot.json").is_file() else {}
    bench = json.loads((rec / "qwen25_3b_rollout_bench.json").read_text("utf-8")) if (rec / "qwen25_3b_rollout_bench.json").is_file() else {}

    sft = {}
    for tag in ("biased", "bal"):
        ps = [rec / f"qwen25_3b_light_{tag}_sft_s{s}_eval.json" for s in SEEDS]
        if all(p.is_file() for p in ps):
            sft[f"light_12step_{tag}_3seed"] = summarize_eval_group(ps)[0]

    rl_arms = {
        "biased_grpo_joint": [out / f"rl_light_biased_s{s}/grpo_joint/final_eval.json" for s in SEEDS],
        "biased_grpo_dapo": [out / f"rl_light_biased_s{s}/grpo_dapo/final_eval.json" for s in SEEDS],
        "biased_strategy_split_anneal": [out / f"rl_light_biased_s{s}/strategy_split_anneal/final_eval.json" for s in SEEDS],
        "balanced_grpo_joint": [out / f"rl_light_bal_s{s}/grpo_joint/final_eval.json" for s in SEEDS],
    }
    rl_res = {}
    raw = {}
    for k, ps in rl_arms.items():
        if all(p.is_file() for p in ps):
            rl_res[k], raw[k] = summarize_eval_group(ps)

    comps = {}
    if "biased_strategy_split_anneal" in raw:
        for b in ("biased_grpo_joint", "biased_grpo_dapo", "balanced_grpo_joint"):
            if b in raw:
                comps[f"strategy_split_anneal_minus_{b}"] = compare_pair(raw[b], raw["biased_strategy_split_anneal"])

    return {
        "zeroshot": {"dev": zs.get("dev_summary"), "ood": zs.get("ood_summary")},
        "rollout_benchmark": bench,
        "sft_3seed": sft,
        "rl_3seed": rl_res,
        "paired_bootstrap_comparisons": comps,
    }


def main() -> int:
    rec = ROOT / "records/v6_unified"
    rec.mkdir(parents=True, exist_ok=True)

    trunk_state_p = ROOT / "results/pretrain_v3/state.json"
    trunk_state = json.loads(trunk_state_p.read_text("utf-8")) if trunk_state_p.is_file() else {}
    grid_p = rec / "whetstone_645m_deconf_grid_summary.json"
    grid_res = json.loads(grid_p.read_text("utf-8")) if grid_p.is_file() else {}
    v5_p = ROOT / "records/v5_summary/all_metrics.json"
    v5_res = json.loads(v5_p.read_text("utf-8")) if v5_p.is_file() else {}

    payload = {
        "stage_a_pretrain_645m_trunk": trunk_state,
        "stage_b_midtrain_645m_branches": compile_stage_b(),
        "stage_c_whetstone_645m_rlvr_and_verl": compile_stage_c(),
        "stage_d_qwen25_3b_scaling": compile_stage_d(),
        "stage_e_whetstone_645m_deconf_grid": grid_res,
        "v5_reference_phases_1_to_3": {
            "qwen25_15b_rl_3seed": v5_res.get("phase2_qwen25_15b_code", {}).get("rl_3seed", {}),
            "qwen25_15b_rollout_bench": v5_res.get("phase2_qwen25_15b_code", {}).get("rollout_benchmark", {}),
            "qwen25_15b_verl": v5_res.get("phase2_qwen25_15b_code", {}).get("verl_4gpu_fsdp_vllm", {}),
        },
    }
    out_p = rec / "unified_metrics.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"Wrote unified Phase 1-4 summary -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
