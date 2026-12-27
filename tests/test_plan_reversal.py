import math
import pytest

import compare_plans as cp


def row(coarse, fine, n=16):
    return {key: [1] * c + [0] * (n - c) for key, c in (("coarse", coarse), ("fine", fine))}


def test_both_directions_require_evidence_at_both_checkpoints():
    strong = row(16, 0)
    reverse = row(0, 16)
    tie = row(7, 7)
    assert cp.reversal_p(strong, reverse) == pytest.approx(2 / math.comb(32, 16))
    assert cp.reversal_p(reverse, strong) == cp.reversal_p(strong, reverse)
    assert cp.reversal_p(strong, tie) == 1
    assert cp.reversal_p(strong, row(8, 9)) > 0.05
    assert cp.reversal_p(strong, row(8, 0)) == 1
    assert cp.reversal_p(strong, row(0, 8)) == pytest.approx(2 * math.comb(16, 8) / math.comb(32, 8))


def test_control_familywise_error_over_matched_items():
    adj = cp.holm({"x": 0.01, "y": 0.011, "z": 0.87, "w": 0.81})
    assert adj == {"x": 0.04, "y": 0.04, "z": 1, "w": 1}


def test_positive_refresh_gain_without_any_flip_still_loses_to_fixed_fine():
    # The first half of the early samples ties, the other half prefers fine.
    early = row(2, 2, 4)
    early["fine"] = [1, 1, 1, 0]
    late = row(0, 4, 4)
    estimates = cp.estimate(early, late)
    assert estimates["late_gain"] > 0 and estimates["naive_strict_flip"] == 0
    assert estimates["late_vs_fine"] == 0
    assert estimates["late_vs_coarse"] == 1
    assert cp.reversal_p(early, late) == 1


def test_coverage_uses_without_replacement_estimate_per_problem():
    assert cp.coverage([1, 0, 1, 0], 1) == 0.5
    assert cp.coverage([1, 0, 1, 0], 2) == pytest.approx(5 / 6)
    assert cp.coverage([1, 0, 1, 0], 4) == 1
    assert cp.coverage([0, 0, 0, 0], 4) == 0
    with pytest.raises(ValueError):
        cp.coverage([1], 2)
