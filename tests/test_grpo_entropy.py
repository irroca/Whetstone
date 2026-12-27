"""``entropy_all`` in grpo.py's metrics: the whole sampled batch, not just the groups the update used."""

import json
import sys

import pytest
import torch
from transformers import AutoTokenizer

import grpo
from config import LLMConfig
from model import Whetstone
from train_utils import save_final_weights

TOKENIZER = "./tokenizer/zh_6400"


def _run_grpo(tmp_path, monkeypatch, *extra):
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    torch.manual_seed(0)
    config = LLMConfig(dim=32, n_layers=1, n_heads=2, n_kv_heads=2, vocab_size=tokenizer.vocab_size, max_seq_len=128)
    policy = tmp_path / "sft_final.pth"
    save_final_weights(str(policy), Whetstone(config).eval(), config)
    save_dir = tmp_path / "out"
    argv = [
        "grpo.py", "--policy_path", str(policy), "--tokenizer_path", TOKENIZER, "--save_dir", str(save_dir),
        "--device", "cpu", "--rl_steps", "2", "--batch_size", "3", "--group_size", "4", "--max_new_tokens", "4",
        "--max_seq_len", "128", "--eval_size", "2", "--log_step", "1", *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    grpo.main()
    rows = [json.loads(line) for line in (save_dir / "grpo_metrics.jsonl").read_text("utf-8").splitlines()]
    return [row for row in rows if "entropy_all" in row]


def test_unfiltered_entropy_all_is_the_updates_own_entropy(tmp_path, monkeypatch):
    rows = _run_grpo(tmp_path, monkeypatch)

    assert len(rows) == 2
    for row in rows:
        assert row["groups_used"] == 3
        # one PPO epoch: the update's entropy is measured on the same weights and the same tokens
        assert row["entropy_all"] == pytest.approx(row["entropy"], rel=1e-3)


def test_filtering_every_group_still_reports_the_batchs_entropy(tmp_path, monkeypatch):
    # A random policy never answers correctly, so every group is silent and the filter drops all of them.
    rows = _run_grpo(tmp_path, monkeypatch, "--filter_zero_variance", "True")

    for row in rows:
        assert row["groups_used"] == 0
        assert row["entropy"] == 0.0
        assert row["entropy_all"] > 1.0


def test_filtered_rollout_cost_and_immutable_snapshots(tmp_path, monkeypatch):
    rows = _run_grpo(tmp_path, monkeypatch, "--filter_zero_variance", "True", "--snapshot_steps", "1")
    out = tmp_path / "out"
    summary = json.loads(next((out / "runs").glob("*/summary.json")).read_text())
    assert summary["tokens"] == sum(row["sampled_tokens"] for row in rows) > 0
    assert all(row["groups_used"] == 0 and row["updated_tokens"] == 0 for row in rows)
    assert torch.load(out / "grpo_step1.pth", weights_only=True)["norm.weight"].shape == (32,)
    assert json.loads((out / "grpo_step1.config.json").read_text())["n_heads"] == 2
    assert not (out / "grpo_step2.pth").exists()
    with pytest.raises(FileExistsError):
        _run_grpo(tmp_path, monkeypatch, "--snapshot_steps", "1")


def test_snapshot_steps_must_be_in_range(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="snapshot"):
        _run_grpo(tmp_path, monkeypatch, "--snapshot_steps", "0", "3")


def test_grpo_warmup_and_rollout_use_training_precision(tmp_path, monkeypatch):
    original = grpo.run_rollouts
    states = []

    def traced(*args, **kwargs):
        states.append(torch.is_autocast_enabled("cpu"))
        return original(*args, **kwargs)

    monkeypatch.setattr(grpo, "run_rollouts", traced)
    monkeypatch.setattr(grpo, "build_autocast_scaler", lambda *_: (torch.autocast("cpu"), None))
    rows = _run_grpo(tmp_path, monkeypatch, "--warmup_ratio", "1", "--eval_every", "0")
    assert [row["lr"] for row in rows] == pytest.approx([5e-7, 1e-6])
    assert states == [True, True]


@pytest.mark.parametrize("filtered", [False, True])
def test_log_actual_optimizer_steps_and_informative_groups(tmp_path, monkeypatch, filtered):
    rows = _run_grpo(tmp_path, monkeypatch, "--filter_zero_variance", str(filtered), "--ppo_epochs", "2")
    for row in rows:
        assert row["informative_groups"] == row["informative_tokens"] == 0
        assert row["optimizer_steps"] == (0 if filtered else 2)
        assert row["sampled_tokens"] > 0
