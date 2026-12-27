"""Hand-calculated checks for the paired plan decomposition."""

import json

import pytest

from plan_tasks import sha256


COARSE = "<think>把 618 拆成 610 和 8："
FINE = "<think>把 618 拆成 600 和 10 和 8："


def _draw(text, success):
    return dict(completion=text, correct=bool(success), eos=True, success=bool(success), verified=False)


def _row(free, coarse, fine, item="654 - 618"):
    return {
        "seed": 7, "item": item, "answer": "36", "prefixes": {"coarse": COARSE, "fine": FINE},
        "coarse": coarse, "fine": fine, "free": _draw("greedy", 0),
        "samples": {"free": free, "coarse": [_draw(COARSE, c) for c in coarse],
                    "fine": [_draw(FINE, f) for f in fine]},
    }


def _pair():
    # Leading whitespace prevents an exact prefix match, even if a looser
    # trace parser labels the decomposition 'fine'. Truncation counts as
    # failure but leaves selection weight intact.
    truncated = dict(_draw(COARSE, 0), correct=True, eos=False)
    early = _row([_draw(COARSE, 1), truncated, _draw(FINE, 0),
                  dict(_draw(" " + FINE, 1), selected="fine")], [1, 0, 0, 0], [1, 1, 0, 0])
    late = _row([_draw(COARSE, 0)] + [_draw(FINE, 1)] * 3, [1, 1, 0, 0], [1] * 4)
    return early, late


def _save(path, rows, sampling_seed, sample_free=True):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    meta = dict(checkpoint=path.stem, checkpoint_sha256=path.stem, samples_sha256=sha256(path),
                eval_sha256="tasks", tokenizer_sha256="tokenizer", prompts_sha256="prompt", seed=7,
                sampling_seed=sampling_seed, sample_free=sample_free, max_rows=2, draws=4, items=len(rows),
                device="cpu", dtype="float32", top_p=1, temperature=1, max_new_tokens=128)
    path.with_suffix(".jsonl.summary.json").write_text(json.dumps(meta))


def test_literal_weights_and_correct_eos_annotate_all_four_cells():
    from plan_decomposition import estimate

    scores = estimate(*_pair())
    assert scores["early_coarse_weight"] == .5 and scores["early_fine_weight"] == .25
    assert scores["late_coarse_weight"] == .25 and scores["late_fine_weight"] == .75
    assert scores["early_uncovered"] == .25 and scores["late_uncovered"] == 0
    assert scores["early_free"] == .5 and scores["late_free"] == .75
    assert scores["early_fixed_coarse"] == .25 and scores["late_fixed_fine"] == 1
    assert scores["early_free_minus_coarse"] == .25 and scores["late_free_minus_fine"] == -.25
    assert scores["V_early_early"] == .25 and scores["V_early_late"] == .5
    assert scores["V_late_early"] == .4375 and scores["V_late_late"] == .875
    assert scores["free_change"] == .25
    assert scores["selection"] == .28125 and scores["execution"] == .34375
    assert scores["residual"] == -.375
    assert scores["selection"] + scores["execution"] + scores["residual"] == scores["free_change"]


def test_absent_prefixes_leave_the_entire_change_in_the_residual():
    from plan_decomposition import estimate

    early, late = _pair()
    early["samples"]["free"] = [_draw("unrecognized", 0)] * 4
    late["samples"]["free"] = [_draw("other", 1)] * 4
    scores = estimate(early, late)
    assert scores["early_uncovered"] == scores["late_uncovered"] == 1
    assert scores["execution"] == scores["selection"] == 0
    assert scores["residual"] == scores["free_change"] == 1


def test_cli_averages_item_products_and_bootstraps_whole_pairs(tmp_path):
    import plan_decomposition

    a, b, out = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "report.json"
    # Each question emits its own best plan. Product of global mean rates
    # would give 0.5, whereas the mean of question-wise products is 1.
    rows = [_row([_draw(COARSE, 1)] * 4, [1] * 4, [0] * 4),
            _row([_draw(FINE, 0)] * 4, [0] * 4, [1] * 4, item="655 - 618")]
    _save(a, rows, 31)
    _save(b, rows, 32)
    args = ["--early", str(a), "--late", str(b), "--out", str(out)]
    assert plan_decomposition.main(args) == 0
    report = json.loads(out.read_text())
    assert report["items"] == 2 and report["draws"] == 4 and report["seed"] == 7
    assert report["early"]["samples_sha256"] == sha256(a)
    assert report["metrics"]["V_early_early"] == 1
    assert report["metrics_ci95"]["early_free"] == [0, 1]
    assert report["metrics_ci95"]["free_change"] == [0, 0]
    assert report["verified"]["metrics"]["V_early_early"] == 0
    assert report["verified"]["metrics_ci95"]["early_free"] == [0, 0]
    assert report["bootstrap"]["unit"] == "paired_question"
    assert len(report["per_item"]) == 2
    with pytest.raises(FileExistsError):
        plan_decomposition.main(args)


def test_require_sampled_free_and_reject_bad_pair_or_fabricated_success(tmp_path):
    from plan_decomposition import decompose

    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    early, late = _pair()
    _save(a, [early], 31, sample_free=False)
    _save(b, [late], 32, sample_free=False)
    with pytest.raises(ValueError, match="sample_free"):
        decompose(a, b)
    _save(a, [early], 31)
    _save(b, [late], 31)
    with pytest.raises(ValueError, match="sampling_seed"):
        decompose(a, b)
    _save(b, [late], 32)
    b.write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        decompose(a, b)
    late["samples"]["free"][1]["eos"] = False
    _save(b, [late], 32)
    with pytest.raises(ValueError, match="success"):
        decompose(a, b)
