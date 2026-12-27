"""Offline audit of the observed CUDA trajectory, without training or scoring test."""
from pathlib import Path

import pytest

ARCHIVE = Path(__file__).resolve().parents[1] / "records/v3_pilot/rl"


def test_rl_pilot_reconstructs_early_choice_and_execution():
    from records.v3_pilot.rl.summarize import summarize

    report = summarize(ARCHIVE, phases=("0", "100", "300"), samples=100)
    assert report["costs"]["sampled_tokens"] == 5745679
    assert report["costs"]["optimizer_steps"] == 556
    assert report["costs"]["informative_groups"] == 1970
    assert report["trajectory"]["0"]["free_sampled"] == 3304/4096
    first = report["comparisons"]["0_to_100"]
    assert first["free_change"]["mean"] == 411/4096
    assert first["selection"]["mean"] == pytest.approx(.098, abs=.0001)
    assert first["execution"]["ci95"][0] < 0 < first["execution"]["ci95"][1]
    assert report["comparisons"]["100_to_300"]["execution"]["mean"] > .03
    assert first["significant_reversals"] == 0


def test_l40_pilot_records_match_committed_mixture_and_throughput():
    import json
    from plan_tasks import sha256
    from datatools.build_corpus_v3 import DEFAULT_SPEC, V3_EVAL_SHA256

    folder = ARCHIVE.parent / "l40"
    receipt = json.loads((folder / "verified.json").read_text())
    spec = json.loads((folder / "spec.json").read_text())
    assert receipt["spec_sha256"] == sha256(folder / "spec.json")
    assert receipt["eval_sha256"] == V3_EVAL_SHA256
    assert spec == dict(json.loads(Path(DEFAULT_SPEC).read_text()), name="v3-preflight-64M", total_tokens=64_000_000)
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    summary = json.loads((folder / "summary.json").read_text())
    assert [x["step"] for x in rows if x["split"] == "train"] == list(range(1, 21))
    assert rows[-2]["tokens"] == summary["tokens"] == 10485760
    assert rows[-2]["tokens"] / rows[-2]["elapsed_s"] == pytest.approx(59534.6, abs=.3)
    assert rows[-1]["loss"] == summary["last"]["val_loss"]


def test_archived_trajectory_reproduces_main_report_and_only_includes_finished_runs():
    import json
    from records.v3_pilot.rl.summarize import summarize

    report = summarize(ARCHIVE)
    saved = json.loads((ARCHIVE / "report.json").read_text())
    assert report["trajectory"] == saved["trajectory"]
    assert report["comparisons"].keys() == saved["comparisons"].keys()
    assert report["trajectory"]["600"]["free_sampled"] == 3999 / 4096
    assert report["comparisons"]["0_to_600"]["significant_reversals"] == 0
    assert report["comparisons"]["0_to_600"]["free_change"]["mean"] == 695 / 4096
    for pair, evaluated in report["comparisons"].items():
        for key in ("selection", "execution", "residual", "late_gain", "late_vs_fine"):
            assert evaluated[key]["mean"] == saved["comparisons"][pair][key]["mean"]


def test_arithmetic_replications_check_seed_and_resampling_controls():
    import json
    from records.v3_pilot.rl.replicate import replicate
    table = replicate(samples=10)
    assert len(table) == 3
    assert [r["seed"] for r in table] == [1, 2, 3]
    assert table[0]["fine_share100"] == 4065 / 4096
    assert all(r["null"]["significant_reversals"] == 0 for r in table)
    saved = json.loads((ARCHIVE / "replications.json").read_text())
    for r, s in zip(table, saved, strict=True):
        assert r["sample_hashes"] == s["sample_hashes"]
        assert r["free600"] == s["free600"]
