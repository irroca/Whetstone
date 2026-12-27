"""Tests for v5 white-box controls: label swapping, split SFT/RL families, and annealed execution shaping."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

import composition_rl as cr
import composition_tasks as ct


def test_swap_labels_inverts_plan_semantics_and_preserves_default_hashes(tmp_path):
    default_dir = tmp_path / "default"
    swapped_dir = tmp_path / "swapped"
    sizes = dict(sft=12, rl=12, dev=12, test=12, ood=12, dev_hard=12)
    m_def = ct.build(default_dir, seed=2026, **sizes)
    m_swp = ct.build(swapped_dir, seed=2026, swap_labels=True, **sizes)
    assert "swap_labels" not in m_def
    assert m_swp["swap_labels"] is True

    row_def = json.loads((default_dir / "dev.jsonl").read_text().splitlines()[0])
    row_swp = json.loads((swapped_dir / "dev.jsonl").read_text().splitlines()[0])
    assert row_def["values"] == row_swp["values"]
    assert "A按行，B按列" in ct.messages(row_def)[0]["content"]
    assert "A按列，B按行" in ct.messages(row_swp)[0]["content"]
    assert ct.solution(row_def, "A")[1:] == ct.solution(row_swp, "B")[1:]
    assert ct.solution(row_def, "B")[1:] == ct.solution(row_swp, "A")[1:]
    assert ct.grade(row_swp, ct.solution(row_swp, "A"), True)["verified"]
    assert not ct.grade(row_swp, ct.solution(row_def, "A"), True)["verified"]


def test_rl_families_allows_3x3_grammar_in_sft_while_holding_out_3x2_and_training_rl_on_2x3(tmp_path):
    out = tmp_path / "rect_v5"
    sizes = dict(sft=30, rl=20, dev=16, test=16, ood=16, dev_hard=16)
    manifest = ct.build(out, seed=2026, train_families=("grid2", "grid2x3", "grid3"),
                        rl_families=("grid2x3",), eval_family="grid2x3", **sizes)
    assert manifest["rl_families"] == ["grid2x3"]
    sft_rows = [json.loads(x) for x in (out / "sft_tasks.jsonl").read_text().splitlines()]
    rl_rows = [json.loads(x) for x in (out / "rl.jsonl").read_text().splitlines()]
    dev_rows = [json.loads(x) for x in (out / "dev.jsonl").read_text().splitlines()]

    sft_shapes = {(len(r["values"]), len(r["values"][0])) for r in sft_rows}
    rl_shapes = {(len(r["values"]), len(r["values"][0])) for r in rl_rows}
    dev_shapes = {(len(r["values"]), len(r["values"][0])) for r in dev_rows}

    assert sft_shapes == {(2, 2), (2, 3), (3, 3)}
    assert rl_shapes == {(2, 3)}
    assert (3, 2) not in sft_shapes and (3, 2) not in rl_shapes
    assert dev_shapes == {(2, 3), (3, 2)}


def test_annealed_shaping_breaks_zero_variance_for_execution_only_and_decays_to_zero():
    args = SimpleNamespace(exec_shaping="subtotal_anneal", shaping_weight=0.5, shaping_steps=4, rl_steps=10)
    assert cr.shaping_lambda(1, args) == pytest.approx(0.5)
    assert cr.shaping_lambda(3, args) == pytest.approx(0.25)
    assert cr.shaping_lambda(4, args) == pytest.approx(0.125)
    assert cr.shaping_lambda(5, args) == 0.0
    assert cr.shaping_lambda(10, args) == 0.0

    half_ok = dict(format_ok=True, step_correct=[True, False], success=False)
    fmt_only = dict(format_ok=True, step_correct=[False, False], success=False)
    bad_fmt = dict(format_ok=False, step_correct=[], success=False)
    assert cr.aux_progress(half_ok, "subtotal_anneal") == pytest.approx(0.5)
    assert cr.aux_progress(fmt_only, "subtotal_anneal") == 0.0
    assert cr.aux_progress(fmt_only, "format_anneal") == 1.0
    assert cr.aux_progress(bad_fmt, "format_anneal") == 0.0

    # Group of 4: Plan A (action 0) fails final sum twice, but draw 0 gets 1/2 subtotal right;
    # Plan B (action 1) gets final sum right twice (1.0).
    actions = torch.tensor([[0, 0, 1, 1]])
    p_a = torch.tensor([0.1])
    term_r = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    exec_r = torch.tensor([[0.25, 0.0, 1.5, 1.5]])

    # Without shaping, Plan A execution advantage is identically zero (deadlocked!).
    plan_base, exec_base = cr.credits(term_r, actions, p_a, split=True, quota=True)
    assert torch.all(exec_base[0, :2] == 0.0)

    # With split annealed shaping, plan_adv stays identical to pure terminal utility,
    # while Plan A gets non-zero opposite-sign execution advantages!
    plan_shaped, _ = cr.credits(term_r, actions, p_a, split=True, quota=True)
    _, exec_shaped = cr.credits(exec_r, actions, p_a, split=True, quota=True)
    assert torch.allclose(plan_shaped, plan_base)
    assert exec_shaped[0, 0] > 0.0 and exec_shaped[0, 1] < 0.0
    assert exec_shaped[0, :2].sum().item() == pytest.approx(0.0, abs=1e-6)


def test_explicit_dims_eliminates_2x3_and_3x2_token_length_collision():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("tokenizer/v1_32k", local_files_only=True)
    grid_2x3 = [[83, 35, 76], [44, 28, 66]]
    grid_3x2 = [[83, 44], [35, 28], [76, 66]]
    q_2x3_raw = ct._question("grid2x3", grid_2x3, explicit_dims=False)
    q_3x2_raw = ct._question("grid2x3", grid_3x2, explicit_dims=False)
    assert len(tok.encode(q_2x3_raw, add_special_tokens=False)) == len(tok.encode(q_3x2_raw, add_special_tokens=False))

    q_2x3 = ct._question("grid2x3", grid_2x3, explicit_dims=True)
    q_3x2 = ct._question("grid2x3", grid_3x2, explicit_dims=True)
    assert q_2x3.startswith("rows=2 cols=3\n")
    assert q_3x2.startswith("rows=3 cols=2\n")
    assert q_2x3 != q_3x2
    assert tok.encode(q_2x3, add_special_tokens=False)[:6] != tok.encode(q_3x2, add_special_tokens=False)[:6]
