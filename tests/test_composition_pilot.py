"""Offline study reproducibility. Training data and weights are not required."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parents[1] / "records/composition_pilot"


def test_archive_reproduces_every_stage_and_checks_splits():
    from records.composition_pilot.summarize import reproduce
    data = reproduce()
    assert data == json.loads((HERE / "report.json").read_text())
    assert data["calibration"]["dev"]["overall"]["free_success"] == 1916 / 2048
    assert data["calibration"]["hard"]["overall"]["free_success"] == 2 / 2048
    assert data["skills"]["pilot"]["XR"]["lookup"]["row"] == 1
    assert data["skills"]["pilot"]["XR"]["lookup"]["column"] == 92/128
    assert data["rl"]["R"]["joint"]["dev"]["free_success"] == 125/256
    assert data["rl"]["R"]["split_explore"]["dev"]["free_success"] == 136/256
    assert data["factorial"]["dev"]["free_success"]["both_vs_joint"]["effect"] == 11/256
    assert len(data["costs"]) == 8
    assert all(r["draws"] == 1536 for r in data["costs"].values())


def test_strict_skill_probe_and_transfer_are_independent():
    from records.composition_pilot.summarize import reproduce
    data = reproduce()
    assert data["skills"]["strict"]["sum_contrast"]["effect"] == 263/256
    assert data["skills"]["strict"]["B"]["sum"]["row"] == 234/256
    assert data["skills"]["strict"]["B"]["sum"]["column"] == 234/256
    assert data["transfer"]["pilot"]["sft"]["p_a"]["effect"] < 0
    assert data["transfer"]["pilot"]["joint"]["gap_verified"]["effect"] < 0


def test_rectangle_out_of_distribution_and_posthoc_probe():
    from records.composition_pilot.summarize import reproduce
    rect = reproduce()["rectangle"]
    for name in ("joint","split_explore"):
        assert rect[name]["dev"]["by_orientation"]["3x2"]["free_success"] == 0
        assert rect[name]["trace_checks"]["3x2"]["free"]["self_consistent"] == 154
        assert rect[name]["oracle"]["3x2"]["B_only"]["passed"] == 0
    assert rect["joint"]["oracle"]["3x2"]["B_oracle"] == {"draws":40,"passed":31}


def test_dose_two_includes_all_policy_runs_and_counts_group_signal():
    from records.composition_pilot.summarize import reproduce
    data = reproduce()
    assert data["strict_rl"]["C"]["sft"]["dev"]["A_success"] == 10/320
    assert data["strict_rl"]["C"]["sft"]["dev"]["B_success"] == 239/320
    assert data["strict_costs"]["C/joint"]["A_draws"] == 270
    assert data["strict_costs"]["C/split_explore"]["A_draws"] == 725
    assert data["strict_costs"]["C/split_explore"]["A_mixed_groups"] == 12
    assert data["strict_rl"]["C"]["joint"]["dev"]["A_success"] == 5/320
    assert data["strict_rl"]["C"]["split_explore"]["dev"]["A_success"] == 5/320
