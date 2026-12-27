"""Verify dual-paradigm AST classifier, reference equivalence across all 16 families, and sandbox grading."""
from __future__ import annotations

import random

import envs.pyfunc_compose as pc


def test_every_family_has_ast_pure_and_functionally_equivalent_i_and_f_references():
    rng = random.Random(2026)
    assert len(pc.ID_FAMILIES) == 10 and len(pc.OOD_FAMILIES) == 6
    for fam in pc.FAMILIES:
        for idx in range(3):
            task = pc.instantiate_task(fam, rng, f"{fam.name}-{idx}")
            assert pc.classify_paradigm(task["ref_i"]) == "I", f"{fam.name} ref_i not pure I"
            assert pc.classify_paradigm(task["ref_f"]) == "F", f"{fam.name} ref_f not pure F"

            gi = pc.grade_completion(task, f"```python\n{task['ref_i']}\n```", mode="I")
            gf = pc.grade_completion(task, f"```python\n{task['ref_f']}\n```", mode="F")
            assert gi["success"] and gi["all_passed"] and gi["paradigm"] == "I"
            assert gf["success"] and gf["all_passed"] and gf["paradigm"] == "F"

            # Mode compliance catches wrong-paradigm solutions even when tests pass
            wrong_mode = pc.grade_completion(task, f"```python\n{task['ref_i']}\n```", mode="F")
            assert wrong_mode["all_passed"] and not wrong_mode["mode_compliant"] and not wrong_mode["success"]


def test_build_dataset_splits_and_bias_ratio(tmp_path):
    m = pc.build_dataset(tmp_path / "code_ds", seed=42, sft_i_share=0.8,
                         sft_size=20, rl_size=16, dev_size=10, ood_size=12)
    assert m["sizes"] == {"sft": 20, "rl": 16, "dev": 10, "ood": 12}
    assert (tmp_path / "code_ds" / "ood.jsonl").exists()
