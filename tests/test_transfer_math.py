"""Keep examples for supervision separate from the questions used for generation."""
import json

import pytest
from transformers import AutoTokenizer

from dataset import SFTDataset
from plan_tasks import sha256


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("tokenizer/v1_32k", local_files_only=True)


def toy_data():
    return [{"question": f"Which number is {i} plus one?",
             "answer": f"Adding one gives {i}+1=<<{i}+1={i+1}>>{i+1}.\n#### {i+1}"} for i in range(8)]


def test_question_assignment_ignores_order_and_answers_but_rejects_ambiguous_duplicates():
    from transfer_math import split_train

    rows = toy_data()
    train, dev = split_train(rows, 3)
    assert len(train) == 5 and len(dev) == 3
    qs = lambda rs: [r["question"] for r in rs]
    assert set(qs(train)).isdisjoint(qs(dev))
    assert sorted(qs(train) + qs(dev)) == sorted(qs(rows))
    reordered = [{**row, "answer": "irrelevant\n#### 999"} for row in reversed(rows)]
    assert [qs(group) for group in split_train(reordered, 3)] == [qs(train), qs(dev)]
    with pytest.raises(ValueError, match="duplicate"):
        split_train(rows + [{**rows[0], "question": "  WHICH   number is 0 plus one?"}], 3)
    for size in (0, len(rows)):
        with pytest.raises(ValueError):
            split_train(rows, size)


def test_train_only_sft_reuses_eval_prompt_and_does_not_publish_dev_solutions(tmp_path, tokenizer):
    from transfer_math import build, prompt_ids

    out = tmp_path / "data"
    report = build(toy_data(), out, tokenizer, dev_size=3)
    train = SFTDataset(out / "sft.jsonl", tokenizer, max_length=report["max_sft_tokens"])
    dev = [json.loads(s) for s in (out / "dev.jsonl").read_text().splitlines()]
    assert len(train) == 5 and len(dev) == 3
    assert all(set(row) == {"question", "answer"} for row in dev)
    for i, sample in enumerate(train.samples):
        system, user, assistant = sample["conversations"]
        assert user["content"] not in {row["question"] for row in dev}
        assert "Adding one" in assistant["content"] and "<<" not in assistant["content"]
        assert assistant["content"].endswith(f'<answer>{int(user["content"].split()[3])+1}</answer>')
        ids = prompt_ids(tokenizer, user["content"])
        x, y, mask = train[i]
        assert x[:len(ids)].tolist() == ids
        assert mask[:len(ids)-1].sum() == 0 and mask[len(ids)-1] == 1
        assert tokenizer.eos_token_id in y[mask.bool()]
    assert report["files"]["sft.jsonl"] == sha256(out / "sft.jsonl")
    assert report["files"]["dev.jsonl"] == sha256(out / "dev.jsonl")
    with pytest.raises(FileExistsError):
        build(toy_data(), out, tokenizer, dev_size=3)


def test_prepare_rejects_unverified_source(tmp_path):
    from transfer_math import main

    source = tmp_path / "wrong.jsonl"
    source.write_text("\n".join(map(json.dumps, toy_data())))
    with pytest.raises(ValueError, match="GSM8K"):
        main(["prepare", "--train", str(source), "--out_dir", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_prompts_cannot_use_solutions_equations_original_templates_or_grades(tmp_path):
    from transfer_math import read_cases

    for name, row, question in [
        ("gsm8k", {"question": "How many?", "answer": "hidden\n#### 2,010"}, "How many?"),
        ("gsm_symbolic", {"question": "How many?", "answer": "hidden\n#### 2,010",
                          "id": 21, "instance": 3, "original_question": "secret",
                          "original_answer": "hint"}, "How many?"),
        ("svamp", {"Body": "Read this.", "Question": "How many?", "Answer": 2010,
                   "Equation": "secret", "Type": "hint"}, "Read this. How many?"),
    ]:
        path = tmp_path / name
        path.write_text(json.dumps([row] if name == "svamp" else row))
        result = read_cases(name, path)
        assert len(result) == 1
        assert result[0]["question"] == question and result[0]["answer"] == "2010"
        if name == "gsm_symbolic":
            assert result[0]["template_id"] == 21 and result[0]["instance"] == 3
        assert not any(term in str(result) for term in ("secret", "hidden", "hint"))

    xml = tmp_path / "asdiv.xml"
    xml.write_text("""<Dataset><Problem><Body>A has a box.</Body><Question>How many?</Question>
      <Answer>2 (pieces)</Answer><Formula>secret</Formula></Problem>
      <Problem><Body>Time?</Body><Question>When?</Question><Answer>10:45</Answer></Problem></Dataset>""")
    cases = read_cases("asdiv", xml)
    assert len(cases) == 2 and cases[0]["question"] == "A has a box. How many?"
    assert [r["answer"] for r in cases] == ["2", None]
    assert "secret" not in str(cases)


@pytest.mark.parametrize("text", [
    "<answer>1</answer><answer>2</answer>", "I get 2", "<answer>1,00</answer>",
    "<answer>2</answer>x", "<answer>NaN</answer>", "<answer>1+1</answer>", "<answer>2",
    "<answer>oops <answer>2</answer>", "<answer>1<unk>2</answer>",
])
def test_no_credit_for_intermediate_numbers_malformed_or_duplicate_finals(text):
    from transfer_math import grade

    result = grade(text, "2", True)
    assert result["invalid"] and not result["correct"]


def test_termination_and_unsupported_reference_accounting_are_separate():
    from transfer_math import grade, metrics

    rows = [grade("<think>step 0</think><answer> -1,200.00 </answer>\n", "-1200", True),
            grade("<answer>+2</answer>", "2", False), grade("<answer>10</answer>", "11", True),
            grade("no number", "2", False), grade("<answer>0</answer>", None, True)]
    assert [r["correct"] for r in rows] == [True, False, False, False, False]
    assert rows[1]["answer_match"] and rows[1]["truncated"] and not rows[1]["invalid"]
    assert rows[4]["scorable"] is False
    stats = metrics([{**r, "generated_tokens": i} for i, r in enumerate(rows, 1)])
    assert stats["items"] == 5 and stats["scorable"] == 4
    assert stats["accuracy"] == 1 / 5 and stats["scorable_accuracy"] == 1 / 4
    assert stats["invalid_rate"] == 1 / 5 and stats["truncated_rate"] == 2 / 5
    assert stats["mean_generated_tokens"] == 3


def test_evaluation_issues_only_the_question_preserves_order_and_stops_at_first_eos(tokenizer):
    import torch
    from transfer_math import evaluate, prompt_ids

    data = [{"question": q, "answer": str(i + 1)}
            for i, q in enumerate(["How many?", "A longer question?", "How much?"])]
    outputs = {}
    for row, text in zip(data, ["<answer>1</answer></s>", "<answer>2</answer>", "bad</s>"]):
        ids = prompt_ids(tokenizer, row["question"])
        outputs[tuple(ids)] = tokenizer(text, add_special_tokens=False).input_ids

    class Policy(torch.nn.Module):
        def generate(self, prompts, **kw):
            assert kw["temperature"] == 0 and not self.training
            ids = [outputs[tuple(p)] for p in prompts.tolist()]
            return torch.tensor([x + [tokenizer(" ").input_ids[0]] * (kw["max_new_tokens"] - len(x))
                                 for x in ids])

    rows = evaluate(Policy(), tokenizer, data, device="cpu", max_new_tokens=24, max_rows=2)
    assert [r["question"] for r in rows] == [r["question"] for r in data]
    assert [r["correct"] for r in rows] == [True, False, False]
    assert rows[0]["completion"] == "<answer>1</answer>" and rows[0]["generated_tokens"] < 24
    assert rows[1]["answer_match"] and rows[1]["truncated"] and rows[1]["generated_tokens"] == 24
    assert rows[2]["invalid"] and not rows[2]["truncated"]


def test_cli_direct_records_coverage_provenance_and_refuses_tampered_inputs(tmp_path, tokenizer):
    from config import LLMConfig
    from model import Whetstone
    from train_utils import save_final_weights
    from transfer_math import build, main

    directory = tmp_path / "split"
    build(toy_data(), directory, tokenizer, dev_size=3)
    config = LLMConfig(dim=32, n_layers=1, n_heads=2, n_kv_heads=2, vocab_size=tokenizer.vocab_size)
    checkpoint = tmp_path / "base.pth"
    save_final_weights(str(checkpoint), Whetstone(config), config)
    out = tmp_path / "pilot.json"
    args = ["eval", "--dataset", "gsm8k_dev", "--eval_path", str(directory / "dev.jsonl"),
            "--checkpoint", str(checkpoint), "--device", "cpu", "--protocol", "direct",
            "--limit", "2", "--max_new_tokens", "2", "--out", str(out)]
    assert main(args) == 0
    report = json.loads(out.read_text())
    assert report["protocol"] == "direct" and report["checkpoint_sha256"] == sha256(checkpoint)
    assert report["metrics"]["items"] == len(report["per_item"]) == 2
    assert report["coverage"] == 2 / 3 and report["adaptation_sha256"] is None
    assert all(r["generated_tokens"] <= 2 for r in report["per_item"])
    with pytest.raises(SystemExit):
        main(args)
    new = args[:-1] + [str(tmp_path / "new.json")]
    with pytest.raises(ValueError, match="adaptation"):
        main(new + ["--protocol", "adapted"])
    with pytest.raises(ValueError, match="official"):
        main(new + ["--dataset", "gsm8k"])
    (directory / "dev.jsonl").write_text('{"question":"x", "answer":"1"}\n')
    with pytest.raises(ValueError, match="dev"):
        main(new)


def test_adapted_dev_accepts_unicode_inside_training_rows_and_rejects_overlap(tmp_path, tokenizer):
    from types import SimpleNamespace
    from transfer_math import _check_inputs, build

    data = [{**r, "answer": "line\u2028break " + r["answer"]} for r in toy_data()]
    directory = tmp_path / "split"
    manifest = build(data, directory, tokenizer, dev_size=3)
    args = SimpleNamespace(dataset="gsm8k_dev", eval_path=directory / "dev.jsonl",
                           protocol="adapted", adaptation_dir=directory)
    cases, _, _, digest = _check_inputs(args, tokenizer)
    assert len(cases) == 3 and digest == sha256(directory / "sft.jsonl")
    sft = directory / "sft.jsonl"
    with sft.open("a") as out:
        out.write(json.dumps({"conversations": [{}, {"content": cases[0]["question"]}]}) + "\n")
    with pytest.raises(ValueError, match="adaptation"):
        _check_inputs(args, tokenizer)
    manifest["files"]["sft.jsonl"] = sha256(sft)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="overlap"):
        _check_inputs(args, tokenizer)


def test_pilot_aggregate_recomputes_rates_and_has_no_questions_or_local_paths():
    from pathlib import Path
    from records.v4_transfer.summarize import recompute

    folder = Path(__file__).resolve().parents[1] / "records"
    archived = (folder / "v4_transfer" / "pilot.json").read_text()
    assert all(key not in archived for key in ('"question"', '"answer"', '"completion"', "/Users/", "hostname"))
    report = json.loads(archived)
    release = json.loads((folder / "v3_pilot/dev_greedy.jsonl.summary.json").read_text())
    assert report["models"]["arith_sft"]["checkpoint_sha256"] == release["checkpoint_sha256"]
    assert report["total_items"] == 512
    for label, invalid, truncated in (("base", 32, 32), ("arith_sft", 29, 4)):
        model = report["models"][label]
        stats = recompute(model["counts"])
        assert stats == model["metrics"]
        assert stats["items"] == 32 and stats["correct"] == 0
        assert stats["invalid_rate"] == invalid / 32 and stats["truncated_rate"] == truncated / 32


def test_export_checks_raw_scores_and_preserves_only_counts(tmp_path):
    from records.v4_transfer.summarize import summarize
    from transfer_math import grade, metrics

    paths = [tmp_path / f"{arm}.json" for arm in ("base", "sft")]
    item = {"question": "Private?", "answer": "11", "completion": "<answer>11</answer>",
            **grade("<answer>11</answer>", "11", True), "generated_tokens": 12}
    raw = {"per_item": [item], "metrics": metrics([item]), "prompts_sha256": "same", "eval_sha256": "data",
           "protocol": "direct", "dataset": "gsm8k_dev", "variant": "dev", "total_items": 512, "greedy": True,
           "tokenizer_fingerprint": "tok", "max_new_tokens": 128, "max_rows": 16, "device": "cpu",
           "dtype": "float32", "config_sha256": "c", "checkpoint_sha256": "m", "hostname": "secret"}
    for path in paths:
        path.write_text(json.dumps(raw))
    exported = json.dumps(summarize(*paths))
    assert "secret" not in exported and "Private?" not in exported
    assert "<answer>11</answer>" not in exported
    paths[1].write_text(json.dumps({**raw, "prompts_sha256": "different"}))
    with pytest.raises(ValueError):
        summarize(*paths)
    item["completion"] = "tampered"
    paths[1].write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        summarize(*paths)
