"""Paired reporting on complete composition evaluations."""
from copy import deepcopy
from importlib.util import find_spec
import json

import pytest


def api():
    assert find_spec("composition_report"), "composition_report is missing"
    import composition_report
    return composition_report


def item(pair, pos, p, *, a="1111", b="0000", free="11x-", family="grid2"):
    # 1 = fully verified, x = correct outcome only, 0 = wrong answer, - = invalid
    def draws(mode, outcomes):
        return [dict(choice=("AB"[i % 2] if mode == "free" else mode), text="", tokens=i + 2,
                     success=t in "1x", verified=t == "1", format_ok=t != "-")
                for i, t in enumerate(outcomes)]

    return dict(id=f"{pair}-{pos}", pair_id=pair, family=family, question=f"task {pair} {pos}",
                p_a=p, plan_mass=.999, samples={"A": draws("A", a), "B": draws("B", b),
                                               "free": draws("free", free)})


def test_concentration_and_selector_vs_global_fixed_baseline():
    c = api()
    x = item("x", 0, .9)
    y = item("x", 1, .1, a="0000", b="xxxx")
    z = item("y", 0, .8, family="stores")
    w = item("y", 1, .8, family="stores")
    report = c.summarize(iter([x, y, z, w]))
    assert report["overall"]["items"] == 4 and report["overall"]["pairs"] == 2
    assert set(report["by_family"]) == {"grid2", "stores"}
    r = report["by_family"]["grid2"]
    assert (r["items"], r["pairs"], r["draws"]) == (2, 1, 4)
    assert r["free_success"] == .75 and r["free_verified"] == .5 and r["free_format"] == .75
    assert r["free_tokens"] == 3.5 and r["free_pass@4"] == 1.
    assert r["p_a"] == .5 and r["plan_mass"] == .999
    assert r["item_concentration"] == .9 and r["population_concentration"] == .5
    assert r["A_success"] == r["B_success"] == .5
    assert r["A_verified"] == .5 and r["B_verified"] == 0.
    assert r["selector_success"] == 1. and r["selector_verified"] == .5
    assert r["selector_vs_best_fixed"] == r["selector_vs_A"] == r["selector_vs_B"] == .5
    assert r["selector_vs_free"] == .25 and r["verified_selector_vs_best_fixed"] == 0.
    # max after aggregation, not the average of each family's best fixed plan.
    assert report["overall"]["selector_vs_best_fixed"] == .25
    assert report["by_family"]["stores"]["population_concentration"] == .8
    json.dumps(report, allow_nan=False)


def test_split_selector_scores_unseen_half_and_splits_ties():
    c = api()
    # In-sample max is 100%, but both halves choose the wrong plan for the other half.
    rows = [item("x", i, .5, a="1100", b="0011") for i in range(2)]
    r = c.summarize(rows)["overall"]
    assert r["selector_success"] == 0.0 and r["selector_vs_best_fixed"] == -.5
    # First half ties, giving (1 + 0)/2 on the second. Second picks A, scoring zero.
    rows = [item("x", i, .5, a="0011", b="0000") for i in range(2)]
    assert c.summarize(rows)["overall"]["selector_success"] == .25


def test_single_draw_has_no_selector_estimate():
    rows = [item("x", i, .5, a="1", b="1", free="1") for i in range(2)]
    r = api().summarize(rows)["overall"]
    assert r["draws"] == 1 and r["free_success"] == 1.0
    assert r.get("selector_success") is None


@pytest.mark.parametrize("bad", ["draws", "forced", "flags", "finite", "tokens", "duplicate", "family"])
def test_rejects_malformed_data(bad):
    c = api()
    rows = [item("x", i, .3) for i in range(2)]
    a = rows[0]["samples"]["A"]
    if bad == "draws":
        a.pop()
    elif bad == "forced":
        a[0]["choice"] = "B"
    elif bad == "flags":
        a[0]["success"] = False
    elif bad == "finite":
        rows[1]["p_a"] = float("nan")
    elif bad == "tokens":
        a[0]["tokens"] = 0
    elif bad == "duplicate":
        rows[1]["id"] = rows[0]["id"]
    else:
        rows[1]["family"] = "stores"
    with pytest.raises(ValueError):
        c.summarize(rows)


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_cli_resamples_pairs_together_and_recomputes_best_fixed_per_resample(tmp_path):
    c = api()
    # Opposite changes within every pair give a zero-width interval on free_success.
    # The best fixed plan switches between pairs, testing the order of aggregation.
    early, late = [], []
    for pair in ("x", "y"):
        for i in range(2):
            early.append(item(pair, i, .5, a="0000", b="0000", free="0000" if i else "1111"))
            late.append(item(pair, i, .5, a="1111" if pair == "x" else "0000",
                             b="1111" if pair == "y" else "0000", free="xxxx" if i else "0000"))
    x = write(tmp_path/"x.jsonl", early)
    y = write(tmp_path/"y.jsonl", late[::-1])
    out = tmp_path / "comp.json"
    args = ["--early", str(x), "--late", str(y), "--out", str(out), "--bootstrap_samples", "1000"]
    assert c.main(args) == 0
    with pytest.raises(FileExistsError):
        c.main(args)
    parsed = json.loads(out.read_text())
    assert parsed == c.compare(x, y, bootstrap_samples=1000)
    assert parsed["bootstrap"]["unit"] == "pair_id"
    assert set(parsed["by_family"]) == {"grid2"}
    r = parsed["overall"]
    assert r["pairs"] == 2 and r["items"] == 4
    assert r["delta"]["free_success"] == 0.
    assert r["delta_ci95"]["free_success"] == [0., 0.]
    assert r["delta_ci95"]["free_verified"] == [-.5, -.5]
    assert r["delta"]["A_success"] == r["delta"]["B_success"] == .5
    assert r["early_ci95"]["selector_vs_best_fixed"] == [0., 0.]
    assert r["late_ci95"]["selector_vs_best_fixed"] == [0., .5]
    assert r["delta"]["selector_vs_best_fixed"] == .5
    assert r["delta_ci95"]["selector_vs_best_fixed"] == [0., .5]


def test_standardization_averages_both_substitution_orders(tmp_path):
    c = api()
    x = write(tmp_path/"x.jsonl", [item("x", i, .25, free="0001") for i in range(2)])
    y = write(tmp_path/"y.jsonl", [item("x", i, .75, a="1100", b="0101", free="0011") for i in range(2)])
    r = c.compare(x, y, bootstrap_samples=20)["overall"]
    # Early executor gains .50 under new p_A, late executor gains 0.
    assert r["decomposition"]["selection"] == .25
    assert r["decomposition"]["execution"] == 0.
    assert r["decomposition"]["residual"] == 0.
    assert r["decomposition_ci95"]["verified_selection"] == [.25, .25]


@pytest.mark.parametrize("change", ["new_item", "different_question", "other_pair", "missing_pair", "draws"])
def test_comparison_requires_complete_matched_pairs_and_equal_draw_counts(tmp_path, change):
    c = api()
    rows = [item("x", i, .5) for i in range(2)]
    if change == "missing_pair":
        rows.pop()
    other = deepcopy(rows)
    if change == "new_item":
        other[0]["id"] = "new"
    elif change == "different_question":
        other[0]["question"] += "!"
    elif change == "other_pair":
        for row in other:
            row["pair_id"] = "wrong"
    elif change == "draws":
        for r in other:
            for group in r["samples"].values():
                del group[2:]
    with pytest.raises(ValueError):
        c.compare(write(tmp_path/"x", rows), write(tmp_path/"y", other), bootstrap_samples=5)


def test_comparison_validates_evaluation_receipts_if_present(tmp_path):
    import hashlib
    c = api()
    paths = [tmp_path/s for s in ("a.jsonl", "b.jsonl")]
    for path in paths:
        write(path, [item("x", i, .5) for i in range(2)])
        receipt = dict(samples_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       input_sha256="same", draws=4, items=2, step=0, split="dev")
        path.with_suffix(".jsonl.summary.json").write_text(json.dumps(receipt))
    c.compare(*paths, bootstrap_samples=5)
    paths[0].write_text(paths[0].read_text().replace("0.999", "0.9"))
    with pytest.raises(ValueError, match="checksum"):
        c.compare(*paths, bootstrap_samples=5)


def rectangular(pair, orientation, **kwargs):
    # IDs are deliberately independent of orientation.
    r = item(pair, int(orientation == "2x3"), .8 if orientation == "2x3" else .2,
             family="grid2x3", **kwargs)
    r["question"] = "12,34,56\n78,90,23" if orientation == "2x3" else "12,78\n34,90\n56,23"
    return r


def test_orientation_uses_geometry_not_ids_and_handles_both_record_versions():
    c = api()
    other = [item("y", i, .3) for i in range(2)]
    assert "by_orientation" not in c.summarize(other)
    x = rectangular("x", "2x3", free="1111")
    y = rectangular("x", "3x2", free="0000")
    report = c.summarize([y, *other, x])
    assert report["by_family"]["grid2x3"]["free_success"] == .5
    grouped = report["by_orientation"]
    assert set(grouped) == {"2x3", "3x2"}
    assert grouped["2x3"]["free_success"] == 1.
    assert grouped["3x2"]["free_success"] == 0.
    for r in (x, y):
        r["values"] = [[int(i) for i in row.split(",")] for row in r.pop("question").splitlines()]
    assert c.summarize([y, x])["by_orientation"] == grouped


def test_orientation_bootstrap_matches_a_pair_across_file_orders(tmp_path):
    c = api()
    rows, later = [], []
    for i in range(11):
        for shape in ("2x3", "3x2"):
            pair = f"test-{i:02}"
            rows.append(rectangular(pair, shape, free="0000"))
            # Each 3x2 change is the complement of its 2x3 pair. With shared
            # bootstrap draws this also holds for the reversed CI endpoints.
            success = i < 4 if shape == "2x3" else i >= 4
            later.append(rectangular(pair, shape, free="1111" if success else "0000"))
    x = write(tmp_path/"x", rows[::-1])
    y = write(tmp_path/"y", later)
    result = c.compare(x, y, bootstrap_samples=53)
    assert result["by_family"]["grid2x3"]["delta_ci95"]["free_success"] == [.5, .5]
    a, b = (result["by_orientation"][k] for k in ("2x3", "3x2"))
    assert a["pairs"] == b["pairs"] == a["items"] == b["items"] == 11
    assert a["delta"]["free_success"] == 4 / 11
    assert b["delta"]["free_success"] == 7 / 11
    assert a["delta_ci95"]["free_success"] == pytest.approx([1-x for x in b["delta_ci95"]["free_success"][::-1]])


def test_orientation_rejects_invalid_shape_or_wrong_transpose():
    c = api()
    a = rectangular("x", "2x3")
    b = rectangular("x", "3x2")
    for question in ("12,78\n34,90\n56,24", "12,78\n34,90", a["question"]):
        with pytest.raises(ValueError, match="grid2x3"):
            c.summarize([a, dict(b, question=question)])


def test_compare_old_and_new_grid_rows_checks_consistency_and_tracks_sampling_seed(tmp_path):
    import hashlib
    c = api()
    old = [rectangular("x", orientation) for orientation in ("2x3", "3x2")]
    new = deepcopy(old)
    for row in new:
        row["values"] = [[int(x) for x in line.split(",")] for line in row["question"].splitlines()]
    x, y = write(tmp_path/"x", old), write(tmp_path/"y", new)
    for i, path in enumerate((x, y)):
        receipt = dict(samples_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       input_sha256="same", draws=4, items=2, step=i, split="dev", draw_seed=i+10)
        path.with_suffix(".summary.json").write_text(json.dumps(receipt))
    result = c.compare(x, y, bootstrap_samples=10)
    assert result["by_orientation"]["2x3"]["delta"]["free_success"] == 0.
    assert result["early"]["draw_seed"] == 10 and result["late"]["draw_seed"] == 11
    new[0]["values"][0][0] = new[1]["values"][0][0] = 90
    with pytest.raises(ValueError, match="grid2x3"):
        c.summarize(new)
