import json

import pytest
import torch
from transformers import AutoTokenizer

from config import LLMConfig
from dataset import SFTDataset
from envs import ArithmeticEnv, Task, load_tasks
import eval_plans
from model import Whetstone
from plan_tasks import PLANS, build, completion, fact, generate, prefix, sha256, step_facts
from rollout import build_prompt_ids
from train_utils import save_final_weights

SIZES = dict(sft=20, rl=15, dev=7, test=12, ood=8)


def test_disjoint_facts_including_commutation_and_inverse():
    assert fact(654, "-", 618) == fact(654, "-", 36) == fact(36, "+", 618) == fact(618, "+", 36)
    groups = generate(17, **SIZES)
    assert {name: len(rows) for name, rows in groups.items()} == SIZES
    more = generate(17, **{**SIZES, "rl": 43, "sft": 23})
    all_keys, held_out, training_steps = set(), set(), set()
    for name, tasks in groups.items():
        if name in ("test", "dev", "ood"):
            assert more[name] == tasks
        assert abs(sum(1 if t.meta["op"] == "+" else -1 for t in tasks)) <= 1
        for t in tasks:
            a, op, b = eval_plans.operands(t)
            assert len(str(a)) == len(str(b)) == (4 if name == "ood" else 3)
            assert "0" not in str(b)
            key = fact(a, op, b)
            assert key not in all_keys
            all_keys.add(key)
            if name in ("test", "dev", "ood"):
                held_out.add(key)
            else:
                training_steps.update(step_facts(a, op, b))
            for mode in PLANS:
                text = completion(a, op, b, mode)
                assert "=" not in prefix(b, mode)
                assert text.startswith(prefix(b, mode))
                assert eval_plans.diagnose(t, text, mode, True)["verified"]
    assert not training_steps & held_out


def test_aligned_sft_prompts_and_frozen_manifest(tmp_path):
    m = build(tmp_path, seed=3, **SIZES)
    assert build(tmp_path, seed=3, **SIZES) == m
    for path, digest in m["files"].items():
        assert sha256(tmp_path / path) == digest
    with pytest.raises(FileExistsError):
        build(tmp_path, seed=2, **SIZES)
    tok = AutoTokenizer.from_pretrained("./tokenizer/v1_32k")
    tasks = load_tasks(tmp_path / "sft_tasks.jsonl")
    for mode in (*PLANS, "mixed"):
        dataset = SFTDataset(tmp_path / f"sft_{mode}.jsonl", tok, max_length=256)
        choices = []
        for i, task in enumerate(tasks):
            x, y, mask = dataset[i]
            prompt = build_prompt_ids(tok, ArithmeticEnv(), task)
            assert torch.equal(x[:len(prompt)], prompt)
            content = dataset.samples[i]["conversations"][-1]["content"]
            result = eval_plans.diagnose(task, content, "free", True)
            assert result["verified"]
            selected = result["selected"]
            choices.append(selected)
            head = tok(prefix(task.meta["b"], selected), add_special_tokens=False).input_ids
            assert x[len(prompt):len(prompt) + len(head)].tolist() == head
            assert mask.nonzero()[0].item() == len(prompt) - 1
            assert tok.eos_token_id in y[mask.bool()]
        if mode == "mixed":
            assert choices.count("coarse") == choices.count("fine")
        else:
            assert set(choices) == {mode}


def test_separate_outcome_linkage_execution_and_stopping():
    task = Task("654 - 618", "36")
    good = completion(654, "-", 618, "coarse")
    broken = good.replace("44", "144").replace("36", "136")
    failed = eval_plans.diagnose(task, broken, "coarse", True)
    assert failed["adherent"] and failed["step_correct"] == [False, True]
    assert not failed["success"] and not failed["verified"]
    truncated = eval_plans.diagnose(task, good, "coarse", False)
    assert truncated["correct"] and not truncated["success"] and not truncated["verified"]
    shortcut = eval_plans.diagnose(task, "<answer>36</answer>", "coarse", True)
    assert shortcut["success"] and not shortcut["adherent"] and not shortcut["verified"]
    other = "<think>把 618 拆成 600 和 18：654 - 600 = 54；54 - 18 = 36。</think><answer>36</answer>"
    assert eval_plans.diagnose(task, other, "free", True)["verified"]
    assert not eval_plans.diagnose(task, other, "coarse", True)["adherent"]
    assert not eval_plans.diagnose(task, good.replace("44 - 8", "45 - 9"), "coarse", True)["adherent"]
    assert not eval_plans.diagnose(task, good.replace("。</think>", "；36 - 0 = 36。</think>"),
                                   "coarse", True)["adherent"]


def test_budget_bucketing_and_draw_order_with_small_microbatches():
    tok = AutoTokenizer.from_pretrained("./tokenizer/v1_32k")
    env = ArithmeticEnv()
    tasks = [Task("654 - 618", "36"), Task("7654 - 1618", "6036"), Task("234 + 567", "801")]
    responses = {}
    for task in tasks:
        a, op, b = eval_plans.operands(task)
        prompt = build_prompt_ids(tok, env, task).tolist()
        for mode in ("free", *PLANS):
            head = "" if mode == "free" else prefix(b, mode)
            ids = tok(head, add_special_tokens=False).input_ids
            text = completion(a, op, b, "fine" if mode == "free" else mode)
            suffix = tok(text[len(head):], add_special_tokens=False).input_ids
            responses[tuple(prompt + ids)] = mode, len(ids), suffix + [tok.eos_token_id]

    class FakePolicy(torch.nn.Module):
        def generate(self, batch, **kwargs):
            assert len(batch) <= 2
            samples = []
            for ids in batch.tolist():
                mode, supplied, suffix = responses[tuple(ids)]
                assert kwargs["max_new_tokens"] == 128 - supplied
                assert kwargs["temperature"] == (0 if mode == "free" else 0.8)
                samples.append(suffix)
            width = max(map(len, samples))
            return torch.tensor([s + [tok.pad_token_id] * (width - len(s)) for s in samples])

    settings = dict(device="cpu", seed=7, draws=5, max_rows=2, temperature=0.8, top_p=1.0)
    outputs = eval_plans.evaluate(FakePolicy(), tok, tasks, max_new_tokens=128, **settings)
    assert [o["item"] for o in outputs] == [t.question for t in tasks]
    assert all(o["free"]["verified"] and o["coarse"] == o["fine"] == [1] * 5 for o in outputs)
    assert all(row["verified"] == 1.0 for row in eval_plans.metrics(outputs).values())
    with pytest.raises(ValueError, match="prefix"):
        eval_plans.evaluate(FakePolicy(), tok, tasks, max_new_tokens=3, **settings)


def test_probe_cli_with_tiny_checkpoint(tmp_path):
    token_path = "./tokenizer/zh_6400"
    tok = AutoTokenizer.from_pretrained(token_path)
    cfg = LLMConfig(dim=32, n_layers=1, n_heads=2, n_kv_heads=2, vocab_size=tok.vocab_size, max_seq_len=256)
    checkpoint = str(tmp_path / "sft_final.pth")
    save_final_weights(checkpoint, Whetstone(cfg), cfg)
    build(tmp_path / "data", seed=3, **SIZES)
    out = str(tmp_path / "eval.jsonl")
    path = str(tmp_path / "data/dev.jsonl")
    args = ["--tokenizer_path", token_path, "--checkpoint", checkpoint, "--eval_path", path,
            "--device", "cpu", "--limit", "1", "--draws", "2", "--max_new_tokens", "40",
            "--sampling_seed", "45", "--seed", "17", "--out", out]
    assert eval_plans.main(args) == 0
    report = json.loads((tmp_path / "eval.jsonl.summary.json").read_text("utf-8"))
    assert report["checkpoint_sha256"] == sha256(checkpoint)
    assert report["eval_sha256"] == sha256(path)
    assert report["samples_sha256"] == sha256(out)
    assert report["sampling_seed"] == 45
    row = json.loads((tmp_path / "eval.jsonl").read_text("utf-8"))
    assert row["seed"] == 17 and row["item"] == load_tasks(path)[0].question
    for mode in PLANS:
        assert len(row[mode]) == 2
        for sample in row["samples"][mode]:
            assert sample["generated_tokens"] + sample["prefix_tokens"] <= 40


def test_comparison_cross_fits_and_retains_ties():
    from compare_plans import estimate

    prefer_coarse = {"coarse": [1] * 4, "fine": [0] * 4}
    prefer_fine = {"coarse": [0] * 4, "fine": [1] * 4}
    tie = {"coarse": [1] * 4, "fine": [1] * 4}
    assert estimate(prefer_coarse, prefer_fine)["late_gain"] == 1.0
    assert estimate(tie, prefer_fine)["late_gain"] == 0.5
    assert estimate(prefer_fine, prefer_fine)["late_gain"] == 0.0
    # Selecting and scoring on the same draw would give +1, not -1.
    left = {"coarse": [0, 0, 1, 1], "fine": [1, 1, 0, 0]}
    right = {"coarse": [1, 1, 0, 0], "fine": [0, 0, 1, 1]}
    assert estimate(left, right)["late_gain"] == -1.0
    assert estimate(left, right)["naive_strict_flip"] == 0
    with pytest.raises(ValueError, match="binary"):
        estimate(left, dict(right, coarse=[1, 0, 0, 2]))
    with pytest.raises(ValueError, match="even"):
        estimate(dict(left, coarse=[1, 1, 1]), right)


def test_comparison_cli_validates_pairing_and_refuses_stale_files(tmp_path):
    import compare_plans

    def save(path, seed, *, text="618", verified=True, **settings):
        row = dict(item="654 - 618", answer="36", prefixes={"coarse": text, "fine": text},
                   seed=2, coarse=[1, 1], fine=[0, 0],
                   samples={"coarse": [{"verified": verified}] * 2, "fine": [{"verified": False}] * 2})
        path.write_text(json.dumps(row))
        meta = dict(checkpoint="model", checkpoint_sha256="same", samples_sha256=sha256(path),
                    eval_sha256="eval", tokenizer_sha256="tok", prompts_sha256="prompt", device="cpu", dtype="float32",
                    seed=2, sampling_seed=seed, draws=2, max_rows=32, max_new_tokens=128, items=1,
                    top_p=1, temperature=1)
        meta.update(settings)
        (tmp_path / (path.name + ".summary.json")).write_text(json.dumps(meta))

    a, b, out = tmp_path / "a", tmp_path / "b", tmp_path / "out"
    save(a, 4)
    save(b, 5, verified=False)
    compare_plans.main(["--early", str(a), "--late", str(b), "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["metrics"]["symmetric_gain"] == 0
    assert report["metrics_ci95"]["symmetric_gain"] == [0, 0]
    # The late policy gives correct answers but none of its traces verifies.
    # It ties the two plans. Its early-executor regret is 0.5, late regret 0.
    assert report["verified"]["metrics"]["symmetric_gain"] == 0.25
    assert report["verified"]["metrics_ci95"]["early_gain"] == [0.5, 0.5]
    assert report["bootstrap"]["unit"] == "paired_question"
    save(b, 5, prompts_sha256="different")
    with pytest.raises(ValueError, match="prompts_sha256"):
        compare_plans.compare(a, b)
    save(b, 4)
    with pytest.raises(ValueError, match="sampling_seed"):
        compare_plans.compare(a, b)
    save(b, 5, temperature=0.9)
    with pytest.raises(ValueError, match="temperature"):
        compare_plans.compare(a, b)
    save(b, 5, text="different")
    with pytest.raises(ValueError, match="prefixes"):
        compare_plans.compare(a, b)
    b.write_text("truncated")
    with pytest.raises(ValueError, match="checksum"):
        compare_plans.compare(a, b)


def test_joint_bootstrap_resamples_whole_questions_in_both_reports():
    import compare_plans

    # Every item has identical paired scores, so uncertainty in their
    # difference must be zero even though the individual scores vary.
    rows = {str(i): {"x": i % 2, "y": i % 2, "gain": 0} for i in range(40)}
    a, b = compare_plans.paired_bootstrap(rows, dict(reversed(list(rows.items()))), samples=500, seed=19)
    assert a == b and a["x"] == a["y"] and a["gain"] == [0, 0]
    assert a["x"][0] < 0.5 < a["x"][1]
    assert (a, b) == compare_plans.paired_bootstrap(rows, rows, samples=500, seed=19)
    with pytest.raises(ValueError, match="matched"):
        compare_plans.paired_bootstrap(rows, {}, samples=500, seed=19)
    with pytest.raises(ValueError, match="positive"):
        compare_plans.paired_bootstrap(rows, rows, samples=0, seed=19)


def test_matched_greedy_is_single_draw_only():
    tok = AutoTokenizer.from_pretrained("tokenizer/v1_32k")
    class Policy(torch.nn.Module):
        def generate(self, batch, **kwargs):
            assert kwargs["temperature"] == 0
            return torch.full((len(batch), 1), tok.eos_token_id)
    args = dict(device="cpu", seed=1, temperature=0, top_p=1, max_rows=1, max_new_tokens=128)
    t = [Task("654 - 618", "36")]
    rows = eval_plans.evaluate(Policy(), tok, t, draws=1, **args)
    assert rows[0]["fine"] == rows[0]["coarse"] == [0]
    with pytest.raises(ValueError, match="greedy"):
        eval_plans.evaluate(Policy(), tok, t, draws=2, **args)


def test_free_sampling_matches_forced_decode_and_counts_invalid_draws():
    tok = AutoTokenizer.from_pretrained("tokenizer/v1_32k")
    task = Task("654 - 618", "36")
    prompt = build_prompt_ids(tok, ArithmeticEnv(), task).tolist()
    coarse = "<think>把 618 拆成 610 和 8：654 - 610 = 44；44 - 8 = 36。</think><answer>36</answer>"
    fine = "<think>把 618 拆成 600 和 10 和 8：654 - 600 = 54；54 - 10 = 44；44 - 8 = 36。</think><answer>36</answer>"
    other = "<think>把 618 拆成 600 和 18：654 - 600 = 54；54 - 18 = 36。</think><answer>36</answer>"
    replies = iter([coarse, fine, other, "<answer>35</answer>"])

    class Policy(torch.nn.Module):
        def generate(self, batch, **kwargs):
            if batch[0].tolist() != prompt:
                return torch.full((len(batch), 1), tok.eos_token_id)
            if kwargs["temperature"] == 0:
                return torch.tensor([tok(coarse + tok.eos_token, add_special_tokens=False).input_ids])
            assert kwargs["temperature"] == 0.8 and kwargs["top_p"] == 0.9
            assert kwargs["max_new_tokens"] == 128
            texts = [next(replies) + tok.eos_token for _ in batch]
            return tok(texts, add_special_tokens=False, padding=True, return_tensors="pt").input_ids

    rows = eval_plans.evaluate(Policy(), tok, [task], device="cpu", seed=7, draws=4, max_rows=2,
                               max_new_tokens=128, temperature=0.8, top_p=0.9, sample_free=True)
    assert rows[0]["free"]["verified"]
    assert [s["selected"] for s in rows[0]["samples"]["free"]] == ["coarse", "fine", "other", "invalid"]
    summary = eval_plans.metrics(rows)
    assert summary["free"]["verified"] == 1.0
    assert summary["free_sampled"]["verified"] == 0.75
    assert summary["free_sampled"]["prefix_tokens"] == 0
    assert summary["free_sampled"]["selected"] == {"coarse": .25, "fine": .25, "other": .25, "invalid": .25}


def test_cli_optional_free_draws_do_not_shift_existing_samples(tmp_path):
    tokenizer = "tokenizer/zh_6400"
    cfg = LLMConfig(dim=32, n_layers=1, n_heads=2, n_kv_heads=2, vocab_size=6400, max_seq_len=256)
    path = str(tmp_path / "init.pth")
    save_final_weights(path, Whetstone(cfg), cfg)
    build(tmp_path / "data", seed=3, **SIZES)
    args = ["--tokenizer_path", tokenizer, "--checkpoint", path, "--eval_path", str(tmp_path / "data/dev.jsonl"),
            "--device", "cpu", "--limit", "2", "--draws", "2", "--sampling_seed", "37", "--max_new_tokens", "40"]
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    eval_plans.main([*args, "--out", str(old)])
    eval_plans.main([*args, "--out", str(new), "--sample_free"])
    for a, b in zip(old.read_text().splitlines(), new.read_text().splitlines(), strict=True):
        before, after = json.loads(a), json.loads(b)
        assert len(after["samples"].pop("free")) == 2
        assert before == after
    report = json.loads((tmp_path / "new.jsonl.summary.json").read_text())
    assert report["sample_free"] and sum(report["metrics"]["free_sampled"]["selected"].values()) == 1
