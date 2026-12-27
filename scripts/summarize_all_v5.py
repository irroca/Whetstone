"""Compile all verified v5 metrics across Phase 1 (99.5M white-box), Phase 2 (Qwen2.5-1.5B + verl), and Phase 3 (645M MFU)."""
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


def compile_phase1():
    p1 = json.loads(Path("records/v5_whitebox/phase1_summary.json").read_text("utf-8"))
    bridge = json.loads(Path("records/v5_whitebox/bridge_factorial.json").read_text("utf-8"))

    # Add frozen_test summaries for v5_sq & v5_sq_swapped
    frozen_sq = {}
    for arm in ("R", "B", "C"):
        frozen_sq[arm] = {}
        for v in ("joint", "split_explore", "split_explore_anneal"):
            ms = [json.loads(Path(f"results/v5_sq/seed{s}/{arm}/{v}/frozen_test/dev_0.jsonl.summary.json").read_text())["metrics"] for s in SEEDS]
            frozen_sq[arm][v] = {k: round(mean(m[k] for m in ms), 4) for k in ("p_a", "free_verified", "A_verified", "B_verified")}
        ms_sw = [json.loads(Path(f"results/v5_sq_swapped/seed{s}/{arm}/joint/frozen_test/dev_0.jsonl.summary.json").read_text())["metrics"] for s in SEEDS]
        frozen_sq[arm]["swapped_joint"] = {
            "p_token_a": round(mean(m["p_a"] for m in ms_sw), 4),
            "p_row": round(1.0 - mean(m["p_a"] for m in ms_sw), 4),
            "free_verified": round(mean(m["free_verified"] for m in ms_sw), 4),
            "row_verified": round(mean(m["B_verified"] for m in ms_sw), 4),
            "col_verified": round(mean(m["A_verified"] for m in ms_sw), 4),
        }
    return dict(dev_and_rect=p1, frozen_sq_test=frozen_sq, bridge_factorial=bridge)


def compile_phase2():
    root = Path("results/v5_qwen_code")
    rec = Path("records/v5_qwen_code")

    base = json.loads((rec / "base_zeroshot.json").read_text("utf-8"))
    bench_hf = json.loads((rec / "bench_hf.json").read_text("utf-8"))
    bench_vllm = json.loads((rec / "bench_vllm.json").read_text("utf-8"))
    verl_data = json.loads((rec / "verl_metrics_extracted.json").read_text("utf-8"))

    # SFT baselines
    sft_summary = {
        "full_75step_biased_s1": {k: json.loads((rec / "biased_sft_s1_eval.json").read_text())[k] for k in ("dev_summary", "ood_summary")},
        "full_75step_bal_s1": {k: json.loads((rec / "bal_sft_s1_eval.json").read_text())[k] for k in ("dev_summary", "ood_summary")},
    }
    for tag in ("biased", "bal"):
        devs, oods = [], []
        for s in SEEDS:
            d = json.loads((rec / f"light_{tag}_sft_s{s}_eval.json").read_text("utf-8"))
            devs.append(d["dev_summary"])
            oods.append(d["ood_summary"])
        sft_summary[f"light_12step_{tag}_3seed"] = {
            "dev_mean": {k: round(mean(x[k] for x in devs), 4) for k in devs[0]},
            "ood_mean": {k: round(mean(x[k] for x in oods), 4) for k in oods[0]},
            "per_seed_dev_pass1": [round(x["pass_at_1"], 4) for x in devs],
            "per_seed_dev_pf": [round(x["f_share_all"], 4) for x in devs],
            "per_seed_ood_pass1": [round(x["pass_at_1"], 4) for x in oods],
            "per_seed_ood_pass8": [round(x["pass_at_8"], 4) for x in oods],
        }

    # RL 3-seed arms
    rl_arms = {
        "biased_grpo_joint": [root / f"rl_light_biased_s{s}/grpo_joint/final_eval.json" for s in SEEDS],
        "biased_grpo_dapo": [root / f"rl_light_biased_s{s}/grpo_dapo/final_eval.json" for s in SEEDS],
        "biased_strategy_split_anneal": [root / f"rl_light_biased_s{s}/strategy_split_anneal/final_eval.json" for s in SEEDS],
        "balanced_grpo_joint": [root / f"rl_light_bal_s{s}/grpo_joint/final_eval.json" for s in SEEDS],
    }
    rl_table = {}
    loaded = {}
    for name, paths in rl_arms.items():
        ds = [json.loads(p.read_text("utf-8")) for p in paths]
        loaded[name] = ds
        dev_m = [d["dev_summary"] for d in ds]
        ood_m = [d["ood_summary"] for d in ds]
        rl_table[name] = {
            "dev_mean": {k: round(mean(x[k] for x in dev_m), 4) for k in dev_m[0]},
            "ood_mean": {k: round(mean(x[k] for x in ood_m), 4) for k in ood_m[0]},
            "ood_sd": {k: round(pstdev([x[k] for x in ood_m]), 4) for k in ("pass_at_1", "pass_at_8", "f_share_all", "forced_F_success")},
            "per_seed": {
                "dev_pass_at_1": [round(x["pass_at_1"], 4) for x in dev_m],
                "dev_f_share": [round(x["f_share_all"], 4) for x in dev_m],
                "dev_forced_F_success": [round(x["forced_F_success"], 4) for x in dev_m],
                "ood_pass_at_1": [round(x["pass_at_1"], 4) for x in ood_m],
                "ood_pass_at_8": [round(x["pass_at_8"], 4) for x in ood_m],
                "ood_f_share": [round(x["f_share_all"], 4) for x in ood_m],
            },
        }

    # Pooled 3-seed item-level paired bootstrap comparisons (270 item-seed pairs)
    paired_comparisons = {}
    for baseline in ("biased_grpo_joint", "biased_grpo_dapo", "balanced_grpo_joint"):
        a_dev = [it for d in loaded[baseline] for it in d["dev_items"]]
        b_dev = [it for d in loaded["biased_strategy_split_anneal"] for it in d["dev_items"]]
        a_ood = [it for d in loaded[baseline] for it in d["ood_items"]]
        b_ood = [it for d in loaded["biased_strategy_split_anneal"] for it in d["ood_items"]]
        paired_comparisons[f"strategy_split_anneal_minus_{baseline}"] = {
            "n_item_seed_pairs": len(a_ood),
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
        }

    # Per-family OOD breakdown across 3 seeds
    per_family_ood = {}
    for name, ds in loaded.items():
        fam_map = {}
        for d in ds:
            for it in d["ood_items"]:
                fam_map.setdefault(it["family"], []).append(it)
        per_family_ood[name] = {
            fam: {
                "pass_at_1": round(mean(x["pass_at_1"] for x in items), 4),
                "pass_at_8": round(mean(x["pass_at_8"] for x in items), 4),
                "f_share": round(mean(x["f_share_all"] for x in items), 4),
            }
            for fam, items in fam_map.items()
        }

    raw_base_rl = json.loads((root / "rl_base_s1/grpo_joint/final_eval.json").read_text("utf-8"))

    hf_tps = bench_hf["hf_sdpa_batched"]["tokens_per_s"]
    vllm_tps = bench_vllm["vllm_paged_attention"]["tokens_per_s"]

    return {
        "base_zeroshot": {"dev": base["dev_summary"], "ood": base["ood_summary"]},
        "raw_base_grpo_joint_s1": {"dev": raw_base_rl["dev_summary"], "ood": raw_base_rl["ood_summary"]},
        "sft_baselines": sft_summary,
        "rl_3seed": rl_table,
        "paired_comparisons": paired_comparisons,
        "per_family_ood_3seed": per_family_ood,
        "rollout_benchmark": {
            "hf_sdpa_batched": bench_hf["hf_sdpa_batched"],
            "vllm_paged_attention": bench_vllm["vllm_paged_attention"],
            "token_speedup": round(vllm_tps / hf_tps, 2),
            "wall_speedup": round(bench_hf["hf_sdpa_batched"]["elapsed_s"] / bench_vllm["vllm_paged_attention"]["elapsed_s"], 2),
        },
        "verl_4gpu_fsdp_vllm": {
            "steps_logged": len(verl_data["training_steps"]),
            "steady_step_s": round(mean(s["timing_s/step"] for s in verl_data["training_steps"][2:]), 2),
            "steady_gen_s": round(mean(s["timing_s/gen"] for s in verl_data["training_steps"][2:]), 2),
            "steady_update_s": round(mean(s["timing_s/update_actor"] for s in verl_data["training_steps"][2:]), 2),
            "steady_actor_mfu": round(mean(s["perf/mfu/actor"] for s in verl_data["training_steps"][4:]), 4),
            "max_mem_gb": round(max(s["actor/perf/max_memory_allocated_gb"] for s in verl_data["training_steps"]), 2),
            "val_step0": {"acc": 0.9222, "is_functional": 0.4111, "is_imperative": 0.5889},
            "val_step5": {"acc": 1.0, "is_functional": 0.0, "is_imperative": 1.0},
            "val_step8": {"acc": 1.0, "is_functional": 0.0, "is_imperative": 1.0},
        },
    }


def compile_phase3():
    single = json.loads(Path("records/v3_pilot/l40_mfu_bench/single_gpu_matrix.json").read_text("utf-8"))
    ddp_rows = [json.loads(x) for x in Path("records/v3_pilot/l40_mfu_bench/ddp_4gpu_cudnn_compile_b8.jsonl").read_text().splitlines()]
    ddp_sum = json.loads(Path("records/v3_pilot/l40_mfu_bench/ddp_4gpu_cudnn_compile_b8_summary.json").read_text("utf-8"))
    pretrain_v3_state = json.loads(Path("results/pretrain_v3/state.json").read_text("utf-8"))

    # Steady-state 4-GPU throughput from steps 2..12 (excluding step 1 TorchInductor compile overhead)
    dt_steady = ddp_rows[-1]["elapsed_s"] - ddp_rows[0]["elapsed_s"]
    toks_steady = ddp_rows[-1]["tokens"] - ddp_rows[0]["tokens"]
    steady_tps = toks_steady / dt_steady
    best_1gpu = max(r["tokens_per_s"] for r in single["rows"] if r["status"] == "ok")
    baseline_4gpu = pretrain_v3_state["train"]["tokens_per_s"]

    return {
        "single_gpu_matrix": single["rows"],
        "single_gpu_best_tps": round(best_1gpu, 1),
        "ddp_4gpu_optimized_steady_tps": round(steady_tps, 1),
        "ddp_4gpu_scaling_efficiency": round(steady_tps / (4.0 * best_1gpu), 4),
        "pretrain_v3_paused_baseline_tps": baseline_4gpu,
        "ddp_speedup_over_paused_baseline": round(steady_tps / baseline_4gpu, 3),
        "pretrain_v3_step2100_state": pretrain_v3_state,
        "ddp_4gpu_summary": ddp_sum,
    }


def main():
    out = Path("records/v5_summary")
    out.mkdir(parents=True, exist_ok=True)
    all_metrics = dict(
        phase1_whitebox_99m=compile_phase1(),
        phase2_qwen25_15b_code=compile_phase2(),
        phase3_645m_l40_mfu=compile_phase3(),
    )
    (out / "all_metrics.json").write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print("Wrote records/v5_summary/all_metrics.json cleanly!")


if __name__ == "__main__":
    main()
