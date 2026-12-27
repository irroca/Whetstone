import gzip
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

import eval_skills as evaluator
from config import LLMConfig
from datatools.records import write_jsonl
from datatools.skill_intervention import _row, reserve_eval
from datatools.tokenize_corpus import tokenizer_fingerprint
from model import Whetstone
from plan_tasks import sha256
from train_utils import save_final_weights


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("tokenizer/v1_32k", local_files_only=True)


def test_archived_bare_model_digit_scores_reproduce_from_individual_predictions(tok):
    folder = Path(__file__).resolve().parents[1] / "records/v3_pilot/skills"
    report = json.loads((folder / "100m_digits.jsonl.summary.json").read_text())
    probe = folder / "single_step_eval.jsonl"
    assert sha256(probe) == report["eval_sha256"]
    assert sha256(folder / "manifest.json") == report["manifest_sha256"]
    cases = evaluator.prepare([json.loads(line) for line in probe.read_text().splitlines()], tok)
    raw = gzip.decompress((folder / "100m_digits.jsonl.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == report["samples_sha256"]
    rows = [json.loads(line) for line in raw.splitlines()]
    ids, _ = evaluator.digit_inputs(tok, cases)
    assert len(rows) == len(cases) == 512
    for expected, row in zip(cases, rows, strict=True):
        assert all(row[k] == v for k, v in expected.items())
        assert tok.eos_token_id not in row["generated_ids"]
        assert row["completion"].strip() != row["answer"]
        for target, digit in zip(row["answer"], row["teacher_forced"], strict=True):
            assert digit["target"] == int(target)
            assert digit["vocab_correct"] == (digit["vocab_argmax_id"] == ids[int(target)])
            assert digit["digit_correct"] == (digit["digit_argmax"] == int(target))
    result = evaluator.metrics(rows)
    assert result == report["metrics"]
    stats = result["overall"]["teacher_forced"]
    assert stats["digits"] == 1559
    assert stats["vocab_accuracy"] == 342 / 1559
    assert stats["digit_accuracy"] == 354 / 1559
    # All non-unit interventions preserve the units digit of the left operand.
    preserved = [r for r in rows if r["b"] % 10 == 0]
    assert len(preserved) == 384
    assert all(int(r["answer"][-1]) == r["a"] % 10 for r in preserved)
    assert sum(r["teacher_forced"][-1]["digit_correct"] for r in preserved) == 43
    assert sum(r["teacher_forced"][-1]["vocab_correct"] for r in preserved) == 33


def test_greedy_bare_prefix_first_eos_and_exact_answers(tok):
    rows = [_row(199, "+", 1, "units"), _row(550, "-", 120, "coarse"),
            _row(300, "-", 10, "tens"), _row(501, "+", 200, "hundreds"),
            _row(888, "-", 3, "units")]
    # Include an exact answer cut off without EOS, extra digits, no answer,
    # and an extra special token that skip_special_tokens would hide.
    outputs = [" 200</s>", " 430", " 2900</s>", "</s>", "<unk> 885</s>"]
    answers = {}
    for row, text in zip(rows, outputs):
        equation = row["question"] + " = " + row["answer"]
        ids = tok(equation, add_special_tokens=False).input_ids
        prefix = [tok.bos_token_id] + ids[:-(1 + len(row["answer"]))]
        answers[tuple(prefix)] = tok(text, add_special_tokens=False).input_ids

    class Policy(torch.nn.Module):
        def generate(self, prompts, **kw):
            assert not self.training and kw["temperature"] == 0 and len(prompts) <= 2
            completions = [answers[tuple(ids)] for ids in prompts.tolist()]
            width = kw["max_new_tokens"]
            space = tok(" ", add_special_tokens=False).input_ids[0]
            return torch.tensor([ids + [tok.pad_token_id if ids[-1] == tok.eos_token_id else space]
                                 * (width - len(ids)) for ids in completions])

    cases = evaluator.prepare(rows, tok)
    result = evaluator.evaluate(Policy(), tok, cases, device="cpu", max_new_tokens=8, max_rows=2)
    assert [r["question"] for r in result] == [r["question"] for r in rows]
    assert [r["exact_match"] for r in result] == [True, True, False, False, False]
    assert [r["success"] for r in result] == [True, False, False, False, False]
    assert [r["eos"] for r in result] == [True, False, True, True, True]
    assert result[0]["completion"] == " 200" and result[0]["generated_tokens"] == 5
    assert result[3]["generated_ids"] == [tok.eos_token_id]
    assert "<unk>" in result[4]["completion"]
    metrics = evaluator.metrics(result)
    assert metrics["overall"]["numeric_coverage"] == 3 / 5
    assert metrics["overall"]["success"] == 1 / 5
    assert metrics["by_kind"]["units"]["items"] == 2
    assert metrics["by_carry_or_borrow"]["borrow"]["items"] == 1
    assert metrics["by_carry_or_borrow"]["carry"]["success"] == 1


def test_invalid_probe_or_repeated_inverse_is_rejected(tok):
    first = _row(300, "+", 10, "tens")
    for invalid in ([], [first, _row(310, "-", 10, "tens")], [{**first, "answer": "99"}],
                    [{**first, "carry_or_borrow": True}], [{**first, "kind": "coarse"}]):
        with pytest.raises(ValueError):
            evaluator.prepare(invalid, tok)


def test_teacher_forcing_uses_only_true_prefix_and_weights_digits(tok):
    cases = evaluator.prepare([_row(101, "-", 100, "hundreds"), _row(999, "+", 100, "hundreds")], tok)
    for case in cases:
        case.update(numeric=False, exact_match=False, success=False, verbatim=False, eos=False, generated_tokens=2)
    # First item has one target. Second has four. The model always predicts
    # '1' among digits and prefers EOS to any digit on the second question.
    expected = {}
    for i, case in enumerate(cases):
        for j in range(len(case["answer"])):
            text = case["question"] + " = " + case["answer"][:j]
            ids = [tok.bos_token_id, *tok(text, add_special_tokens=False).input_ids]
            expected[tuple(ids)] = i
    one = tok("1", add_special_tokens=False).input_ids[0]

    class PrefixPolicy(torch.nn.Module):
        def forward(self, input_ids):
            assert not self.training and not torch.is_grad_enabled()
            assert len(input_ids) == 1
            i = expected.pop(tuple(input_ids[0].tolist()))
            logits = torch.zeros((*input_ids.shape, tok.vocab_size))
            logits[0, -1, one] = math.log(2)
            if i == 1:
                logits[0, -1, tok.eos_token_id] = math.log(3)
            return SimpleNamespace(logits=logits)

    ids, buckets = evaluator.digit_inputs(tok, cases)
    evaluator.score_digits(PrefixPolicy(), cases, ids, buckets, device="cpu", max_rows=1)
    assert not expected
    assert [len(row["teacher_forced"]) for row in cases] == [1, 4]
    assert [d["target"] for d in cases[1]["teacher_forced"]] == [1, 0, 9, 9]
    result = evaluator.metrics(cases)
    tf = result["overall"]["teacher_forced"]
    assert tf["digits"] == 5
    assert tf["digit_accuracy"] == 2 / 5 and tf["vocab_accuracy"] == 1 / 5
    assert tf["digit_nll"] == pytest.approx(math.log(11) - 2 * math.log(2) / 5)
    full_nll = (math.log(tok.vocab_size + 1) + 4 * math.log(tok.vocab_size + 3) - 2 * math.log(2)) / 5
    # FP32 softmax reduces 32,768 logits here, whereas the reference is analytic.
    assert tf["vocab_nll"] == pytest.approx(full_nll, abs=5e-5)
    assert tf == result["by_kind"]["hundreds"]["teacher_forced"]
    assert result["by_carry_or_borrow"]["carry"]["teacher_forced"]["digit_accuracy"] == 1 / 4
    assert result["by_kind_and_carry"]["hundreds/no_borrow"]["teacher_forced"]["vocab_accuracy"] == 1


def test_digit_inputs_reject_nonatomic_or_contextually_merged_digits(tok):
    cases = evaluator.prepare([_row(101, "-", 100, "hundreds")], tok)
    for corrupt in ("7", "101 - 100 = 1"):
        def broken(text, **kwargs):
            ids = tok(text, **kwargs).input_ids
            return SimpleNamespace(input_ids=ids + [42] if text == corrupt else ids)

        broken.bos_token_id = tok.bos_token_id
        with pytest.raises(ValueError, match="digit"):
            evaluator.digit_inputs(broken, cases)


def test_cli_cpu_preserves_probe_order_and_checks_manifest_and_hashes(tok, tmp_path):
    rows = reserve_eval(17, 128, set())
    probe = tmp_path / "single_step_eval.jsonl"
    write_jsonl(str(probe), rows)
    manifest = tmp_path / "manifest.json"
    meta = {"version": "skill_v1", "probe_items": 512, "probe_per_type": 128,
            "tokenizer_fingerprint": tokenizer_fingerprint(tok), "sha256": {probe.name: sha256(probe)}}
    manifest.write_text(json.dumps(meta))
    config = LLMConfig(dim=32, n_layers=1, n_heads=2, n_kv_heads=2, vocab_size=tok.vocab_size, max_seq_len=32)
    checkpoint = tmp_path / "base.pth"
    save_final_weights(str(checkpoint), Whetstone(config), config)
    out = tmp_path / "predictions.jsonl"
    args = ["--checkpoint", str(checkpoint), "--eval_path", str(probe), "--out", str(out),
            "--device", "cpu", "--max_new_tokens", "6", "--max_rows", "64"]
    assert evaluator.main(args) == 0
    result = [json.loads(s) for s in out.read_text().splitlines()]
    assert [r["question"] for r in result] == [r["question"] for r in rows]
    assert all(r["generated_tokens"] == len(r["generated_ids"]) <= 6 for r in result)
    summary = json.loads(Path(str(out) + ".summary.json").read_text())
    assert summary["coverage"] == 1 and summary["items"] == 512
    assert summary["metrics"]["overall"]["items"] == 512
    assert "teacher_forced" not in result[0] and "teacher_forced" not in summary["metrics"]["overall"]
    assert {k: group["items"] for k, group in summary["metrics"]["by_kind"].items()} == {
        "coarse": 128, "hundreds": 128, "tens": 128, "units": 128,
    }
    assert sum(g["items"] for g in summary["metrics"]["by_kind_and_carry"].values()) == 512
    for key, path in (("samples", out), ("checkpoint", checkpoint), ("eval", probe), ("manifest", manifest)):
        assert summary[key + "_sha256"] == sha256(path)
    assert summary["config_sha256"] == sha256(tmp_path / "base.config.json")
    scored = tmp_path / "digit.jsonl"
    assert evaluator.main(args + ["--score_digits", "--max_new_tokens", "1", "--out", str(scored)]) == 0
    report = json.loads(Path(str(scored) + ".summary.json").read_text())
    tf = report["metrics"]["overall"]["teacher_forced"]
    assert tf["digits"] == sum(len(row["answer"]) for row in rows)
    assert 0 < tf["digit_nll"] < tf["vocab_nll"]
    with pytest.raises(SystemExit):
        evaluator.main(args)
    write_jsonl(str(probe), rows[:-1])
    with pytest.raises(ValueError, match="probe"):
        evaluator.main(args + ["--out", str(tmp_path / "changed.jsonl")])
    manifest.unlink()
    partial = tmp_path / "partial.jsonl"
    write_jsonl(str(probe), rows[:3])
    assert evaluator.main(args + ["--out", str(partial)]) == 0
    summary = json.loads(Path(str(partial) + ".summary.json").read_text())
    assert summary["items"] == 3 and summary["manifest_sha256"] is None
    assert summary["coverage"] is None and summary["expected_items"] is None
