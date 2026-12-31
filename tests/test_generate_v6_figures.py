"""Pure-Python unit tests verifying figure data loading against committed records."""
from __future__ import annotations

from pathlib import Path

from scripts.generate_v6_figures import FIGURE_NAMES, load_figure_data


def test_load_figure_data_matches_verified_metrics():
    root = Path(__file__).resolve().parents[1]
    data = load_figure_data(root)

    assert len(FIGURE_NAMES) == 8
    assert "fig3_qwen15b_main_and_ood_families.png" in FIGURE_NAMES
    assert "fig4_qwen15b_ablation_and_r1zero.png" in FIGURE_NAMES
    assert "fig5_scaling_3b_and_regime_map.png" in FIGURE_NAMES
    assert "fig6_truth_tests_inst_and_mbpp.png" in FIGURE_NAMES

    tt = data["tt"]
    q3_cmp = tt["qwen3b_inst"]["paired_bootstrap"]
    assert q3_cmp["strategy_split_anneal - grpo_joint"]["dev_f_share_all"]["mean"] == 0.18009
    assert q3_cmp["strategy_split_anneal - grpo_dapo"]["dev_forced_F_success"]["mean"] == 0.08889
    assert q3_cmp["strategy_split_anneal - strategy_split_only"]["ood_pass_at_8"]["mean"] == 0.05185
    mb_cmp = tt["mbpp_3b_inst"]["paired_bootstrap"]
    assert mb_cmp["strategy_split_anneal - grpo_dapo"]["mbpp_test_pass_at_1"]["mean"] == -0.002
    assert mb_cmp["strategy_split_anneal - grpo_dapo"]["mbpp_test_both_if_pass"]["mean"] == -0.01733
    assert tt["qwen3b_inst"]["r1zero_long180_s1"]["final_eval.json"]["dev_summary"]["f_share_all"] == 0.3125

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

    ext_cmp = data["ext"]["component_ablation_biased_sft"]["paired_bootstrap_comparisons"]
    assert ext_cmp["strategy_split_anneal_minus_strategy_split_no_quota_anneal"]["ood_pass1_delta"] == 0.0241
    assert ext_cmp["grpo_joint_anneal_minus_grpo_joint"]["ood_pass1_delta"] == 0.0028
    assert data["ext"]["r1zero_raw_base"]["rl_3seed"]["strategy_split_anneal"]["dev_mean"]["f_share_all"] == 0.4236
    assert data["ddp_opt_v2"]["steady_tokens_per_s"] == 77670.2
