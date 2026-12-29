"""Tests for controlled AST-classified Python mid-training corpus construction."""
from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer

from dataset import MemmapPretrainDataset
from datatools.midtrain_code_bias import (
    build,
    build_general_bilingual_primitives,
    extract_paradigm_units,
)
from datatools.tokenize_corpus import tokenize_corpus
from envs.pyfunc_compose import FAMILIES


def test_extract_paradigm_units_classifies_and_decontaminates():
    imp = (
        "def accumulate_positive(items):\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        if item > 0:\n"
        "            total += item\n"
        "    return total\n"
    )
    st_i, u_i = extract_paradigm_units(imp)
    assert st_i["pure_i_doc"] == 1
    assert u_i == [("I", imp.strip())]

    func = (
        "def accumulate_positive(items):\n"
        "    return sum(item for item in items if item > 0)\n"
    )
    st_f, u_f = extract_paradigm_units(func)
    assert st_f["pure_f_doc"] == 1
    assert u_f == [("F", func.strip())]

    leaked = "def solve(xs):\n    return [x + 1 for x in xs]\n"
    st_b, u_b = extract_paradigm_units(leaked)
    assert st_b["blocked"] == 1
    assert u_b == []

    leaked_fam = "def nested_depth_weighted_sum(xs):\n    return sum(x for x in xs)\n"
    st_b2, u_b2 = extract_paradigm_units(leaked_fam)
    assert st_b2["blocked"] == 1
    assert u_b2 == []


def test_general_bilingual_primitives_ast_pure_and_disjoint():
    pools = build_general_bilingual_primitives(seed=7, per_template=8)
    assert len(pools["I"]) == 80
    assert len(pools["F"]) == 80
    forbidden = ("def solve(", *(f.name for f in FAMILIES))
    for p_key in ("I", "F"):
        for doc in pools[p_key]:
            for marker in forbidden:
                assert marker not in doc


def test_build_midtrain_code_bias_exact_equal_tokens(tmp_path: Path):
    tok = AutoTokenizer.from_pretrained("tokenizer/v1_32k", local_files_only=True)
    replay_jsonl = tmp_path / "replay_src.jsonl"
    replay_rows = [
        {"text": f"Natural replay document number {i} with general prose and math x + {i} = {2*i}."}
        for i in range(500)
    ]
    replay_jsonl.write_text("\n".join(json.dumps(r) for r in replay_rows) + "\n", "utf-8")
    train_prefix = tmp_path / "train"
    tokenize_corpus([str(replay_jsonl)], tok, str(train_prefix), tokenizer_path="tokenizer/v1_32k")

    code_jsonl = tmp_path / "code.jsonl"
    code_rows = []
    for i in range(60):
        code_rows.append({
            "text": (
                f"def loop_sum_{i}(arr):\n"
                f"    acc = {i}\n"
                f"    for v in arr:\n"
                f"        acc += v * 2\n"
                f"    return acc\n"
            )
        })
        code_rows.append({
            "text": (
                f"def comp_sum_{i}(arr):\n"
                f"    return {i} + sum(v * 2 for v in arr if v >= 0)\n"
            )
        })
    code_rows.append({"text": "def solve(xs):\n    return [x for x in xs]\n"})
    code_jsonl.write_text("\n".join(json.dumps(r) for r in code_rows) + "\n", "utf-8")

    out_dir = tmp_path / "midtrain_out"
    rep = build(
        train_prefix.with_suffix(".bin"),
        code_jsonl,
        out_dir,
        tok,
        tokenizer_path="tokenizer/v1_32k",
        target_tokens=4096,
        treatment_ratio=0.5,
        bilingual_share_of_treatment=0.3,
        max_seq_len=129,
        seed=42,
        workers=1,
    )
    assert rep["natural_code_audit"]["blocked_docs"] == 1
    assert set(rep["arms"]) == {"bal", "iter_bias", "func_bias"}

    lengths = set()
    for arm in ("bal", "iter_bias", "func_bias"):
        ds = MemmapPretrainDataset(str(out_dir / f"{arm}.bin"), tok, max_length=129)
        lengths.add(len(ds))
    assert lengths == {32}
    assert rep["arms"]["iter_bias"]["quota_i_tokens"] > rep["arms"]["iter_bias"]["quota_f_tokens"]
    assert rep["arms"]["func_bias"]["quota_f_tokens"] > rep["arms"]["func_bias"]["quota_i_tokens"]
    assert rep["arms"]["bal"]["quota_i_tokens"] == rep["arms"]["bal"]["quota_f_tokens"]
