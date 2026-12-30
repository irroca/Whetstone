"""Pure-Python unit tests verifying figure data loading against committed v5/v6 records."""
from __future__ import annotations

from pathlib import Path

from scripts.generate_v6_figures import FIGURE_NAMES, load_figure_data


def test_load_figure_data_matches_verified_metrics():
    root = Path(__file__).resolve().parents[1]
    data = load_figure_data(root)

    assert len(FIGURE_NAMES) == 6
    assert "fig1_strategy_split_anneal_mechanism.png" in FIGURE_NAMES
    assert "fig_app1_system_data_structures.png" in FIGURE_NAMES

    audit = data["v6"]["stage_b_midtrain_645m_branches"]["natural_code_audit"]
    assert audit["docs_scanned"] == 384000
    assert round(audit["natural_i_doc_share"] * 100, 2) == 77.88
    assert round(audit["natural_f_doc_share"] * 100, 2) == 22.12

    branches = data["v6"]["stage_b_midtrain_645m_branches"]["branches"]
    assert round(branches["bal"]["val_history"][-1]["ppl"], 4) == 8.6452
    assert round(branches["iter_bias"]["after_symmetric_50_50_sft_3seed"]["ood_mean"]["f_share_all"] * 100, 2) == 55.32
    assert round(branches["func_bias"]["after_symmetric_50_50_sft_3seed"]["ood_mean"]["f_share_all"] * 100, 2) == 92.55

    q15_cmp = data["v5"]["phase2_qwen25_15b_code"]["paired_comparisons"]
    assert q15_cmp["strategy_split_anneal_minus_biased_grpo_joint"]["ood_pass1_delta"] == 0.0236
    assert q15_cmp["strategy_split_anneal_minus_biased_grpo_dapo"]["ood_pass1_delta"] == 0.0477
    assert q15_cmp["strategy_split_anneal_minus_balanced_grpo_joint"]["ood_pass1_delta"] == 0.0403

    grid_ft = data["grid"]["rl_120_frozen_test"]["split_explore_anneal"]
    assert grid_ft["unseen_3x2"]["free_format_ok"] == 0.9982
    assert grid_ft["seen_2x3"]["A_verified"] == 0.23
    assert data["ddp_opt_v2"]["steady_tokens_per_s"] == 77670.2
