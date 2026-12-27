"""Regression checks against the recorded 100M dev questions, without model weights."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import pytest


ROOT = Path(__file__).resolve().parents[1] / "records/v3_pilot"


def pilot():
    assert importlib.util.find_spec("records.v3_pilot.summarize"), "pilot audit entry point is missing"
    from records.v3_pilot import summarize
    return summarize


def test_paired_exact_test_retains_ties_and_uses_only_discordant_counts():
    # Three wins, zero losses, one both correct and one both wrong.
    stats = pilot().paired([1, 1, 1, 1, 0], [0, 0, 0, 1, 0])
    assert (stats["wins"], stats["losses"], stats["both"], stats["neither"]) == (3, 0, 1, 1)
    assert stats["difference"] == pytest.approx(0.6)
    assert stats["p_exact"] == 0.25
    assert pilot().paired([1, 0], [1, 0])["p_exact"] == 1
    with pytest.raises(ValueError):
        pilot().paired([1], [1, 1])


def test_bootstrap_resamples_whole_questions_and_preserves_signed_differences():
    # Resampling each rollout as an independent observation would give a
    # varying interval although the two question means are identical.
    api = pilot()
    ci = api.bootstrap([[1, 1, 0, 0], [0, 0, 1, 1]], samples=500, seed=9)
    assert ci == [0.5, 0.5]
    signed = [[-1, -1], [1, 1], [1, 1]]
    assert api.bootstrap(signed, samples=500, seed=9) == [-1.0, 1.0]
    assert api.bootstrap([[1], [1]], samples=500, seed=9) == [1.0, 1.0]
    with pytest.raises(ValueError):
        api.bootstrap([], samples=100, seed=4)


def test_pilot_reconstructs_discordances_oracle_and_the_actual_replay_exception():
    report = pilot().summarize(ROOT)
    assert report["questions"] == 256
    assert report["greedy"]["successes"] == {"coarse": 217, "fine": 245, "free": 232}
    assert report["greedy"]["selected"] == {"coarse": 122, "fine": 134}
    pair = report["greedy"]["paired"]["fine_minus_coarse"]
    assert [pair[k] for k in ("wins", "losses", "both", "neither")] == [35, 7, 210, 4]
    assert pair["difference"] == 28/256
    assert report["greedy"]["paired"]["fine_minus_free"]["wins"] == 17
    assert report["greedy"]["paired"]["fine_minus_free"]["losses"] == 4
    assert report["greedy"]["oracle_correct"] == 252
    assert report["greedy"]["oracle_over_fixed_fine"] == 7/256
    assert report["replay"]["same_text"] == report["replay"]["same_success"] == 255
    assert report["replay"]["different_items"] == ["626 + 173"]
    assert report["replay"]["chosen_prefix_correct"] == 233
    assert report["examples"]["coarse_only"]["item"] == "967 + 236"
    assert report["examples"]["fine_only"]["item"] == "711 - 213"
    assert "<answer>800</answer>" in report["examples"]["replay_mismatch"]["free"]
    assert "<answer>799</answer>" in report["examples"]["replay_mismatch"]["coarse"]
    sampled = report["sampled"]
    assert sampled["draws_per_plan"] == 1024 and sampled["successes"] == {"coarse": 723, "fine": 922}
    assert sampled["fine_minus_coarse"] == pytest.approx(199/1024)
    assert sampled["question_counts"] == {"fine_higher": 131, "coarse_higher": 29, "tied": 96}
    assert sampled["adherent"] == {"coarse": 1024, "fine": 1022}
    assert sampled["verified"] == sampled["successes"]
    assert report["sft"]["tokens"] == 810086 and report["sft"]["steps"] == 375


def test_pilot_checks_hashes_pairing_and_regrades_edited_text(tmp_path):
    api = pilot()
    for source in ROOT.glob("*.json*"):
        shutil.copyfile(source, tmp_path / source.name)
    samples = tmp_path / "dev_pilot.jsonl"
    summary = tmp_path / "dev_pilot.jsonl.summary.json"
    meta = json.loads(summary.read_text())
    text = samples.read_text()
    samples.write_text(text + "\n")
    with pytest.raises(ValueError, match="checksum"):
        api.summarize(tmp_path)
    lines = text.splitlines()

    def update(rows):
        samples.write_text("\n".join(rows) + "\n")
        meta["samples_sha256"] = hashlib.sha256(samples.read_bytes()).hexdigest()
        summary.write_text(json.dumps(meta))

    update([lines[1], lines[0], *lines[2:]])
    with pytest.raises(ValueError, match="pair"):
        api.summarize(tmp_path)
    update([lines[0].replace("<answer>498</answer>", "<answer>998</answer>", 1), *lines[1:]])
    with pytest.raises(ValueError, match="label"):
        api.summarize(tmp_path)
