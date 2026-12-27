import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

import eval_composition_skills as evaluator
from config import LLMConfig
from datatools.composition_cpt import VERSION, probe_rows
from datatools.records import write_jsonl
from datatools.tokenize_corpus import tokenizer_fingerprint
from model import Whetstone
from plan_tasks import sha256
from train_utils import save_final_weights


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("tokenizer/v1_32k", local_files_only=True)


def test_balanced_pairs_checked_without_reading_task_labels(tok):
    rows = probe_rows(11, 8, set())
    cases = evaluator.prepare(rows, tok)
    assert [r["question"] for r in cases] == [r["question"] for r in rows]
    for row in cases:
        assert tok.decode(row["prompt_ids"]) == tok.bos_token + row["question"] + " ="
    for invalid in (rows[:-1], rows[:-1] + rows[:1], [dict(rows[0], answer="1234"), *rows[1:]],
                    [dict(rows[0], question="different"), *rows[1:]], [dict(rows[0], pair_id=100), *rows[1:]]):
        with pytest.raises(ValueError):
            evaluator.prepare(invalid, tok)


@pytest.mark.parametrize("digits", [2, 3])
def test_cli_greedy_and_teacher_forced_scores_by_axis_and_operation(tmp_path, tok, digits):
    rows = probe_rows(11, 8, set(), digits)
    path = tmp_path / "skill_eval.jsonl"
    write_jsonl(str(path), rows)
    meta = dict(version=VERSION, tokenizer_fingerprint=tokenizer_fingerprint(tok), probe_items=64,
                probe_tables=8, sha256={path.name: sha256(path)})
    if digits == 3:
        meta["digits"] = 3
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    config = LLMConfig(dim=32, n_layers=1, n_heads=2, n_kv_heads=2, vocab_size=tok.vocab_size, max_seq_len=32)
    checkpoint = tmp_path / "base.pth"
    save_final_weights(str(checkpoint), Whetstone(config), config)
    out = tmp_path / "predictions.jsonl"
    args = ["--checkpoint", str(checkpoint), "--eval_path", str(path), "--out", str(out),
            "--device", "cpu", "--max_rows", "8", "--max_new_tokens", "2"]
    assert evaluator.main(args) == 0
    samples = [json.loads(s) for s in out.read_text().splitlines()]
    assert all(len(r["teacher_forced"]) == len(r["answer"]) and r["generated_tokens"] <= 2 for r in samples)
    report = json.loads(Path(str(out) + ".summary.json").read_text())
    assert report["samples_sha256"] == sha256(out)
    assert report["checkpoint_sha256"] == sha256(checkpoint)
    assert report["coverage"] == 1 and report["pair_count"] == 4
    assert report["digits"] == digits
    metrics = report["metrics"]
    assert metrics["overall"]["items"] == 64 and metrics["by_kind"]["sum"]["items"] == 32
    assert all(g["items"] == 8 for g in metrics["lookup_by_position_and_axis"].values())
    assert len(metrics["lookup_by_position_and_axis"]) == 4
    for kind in ("sum", "lookup"):
        for axis in ("row", "column"):
            group = metrics["by_kind_and_axis"][kind + "/" + axis]
            assert group["items"] == 16 and 0 <= group["success"] <= 1
            assert group["teacher_forced"]["digits"] == sum(
                len(r["answer"]) for r in rows if r["axis"] == axis and r["kind"] == kind)
        gap = metrics["row_minus_column"][kind]
        row, col = [metrics["by_kind_and_axis"][f"{kind}/{axis}"] for axis in ("row", "column")]
        assert gap["vocab_nll"] == pytest.approx(row["teacher_forced"]["vocab_nll"] - col["teacher_forced"]["vocab_nll"])
    with pytest.raises(SystemExit):
        evaluator.main(args)
    write_jsonl(str(path), rows[::-1])
    with pytest.raises(ValueError, match="manifest"):
        evaluator.main(args + ["--out", str(tmp_path / "new.jsonl")])
