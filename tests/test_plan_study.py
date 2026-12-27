from pathlib import Path
import shlex
import subprocess

import pytest

from scripts import plan_study


def option(cmd, key):
    return cmd[cmd.index("--" + key) + 1]


def test_dry_run_keeps_one_trajectory_and_only_scores_dev(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(plan_study, "execute", lambda job: pytest.fail("dry run executed a job"))
    assert plan_study.main(["--out_dir", str(tmp_path / "output"), "--data_dir", str(tmp_path / "data"),
                            "--seed", "19"]) == 0
    assert not list(tmp_path.iterdir())
    commands = [shlex.split(x) for x in capsys.readouterr().out.splitlines()]
    assert Path(commands[0][1]).name == "plan_tasks.py" and option(commands[0], "seed") == "2026"
    assert not any("test.jsonl" in x or "ood.jsonl" in x for cmd in commands for x in cmd)
    assert len(commands) == 1 + 10 * 3
    seeds = set()
    for i, arm in enumerate(("mixed", "coarse", "fine")):
        sft, base, rl, early, mid, late, repeat, main, within, null = commands[1 + i * 10:11 + i * 10]
        assert Path(sft[1]).name == "sft.py" and Path(rl[1]).name == "grpo.py"
        assert Path(option(sft, "data_path")).name == f"sft_{arm}.jsonl"
        assert Path(option(sft, "save_dir")).parent == tmp_path / "output" / "seed19" / arm
        assert option(sft, "seed") == option(rl, "seed") == "19"
        assert option(rl, "policy_path") == option(base, "checkpoint")
        assert Path(option(rl, "data_path")).name == "rl.jsonl"
        assert option(rl, "filter_zero_variance") == "True"
        assert option(rl, "format_weight") == option(rl, "truncated_reward") == "0"
        assert option(rl, "strict_answer") == "True" and option(rl, "kl_coeff") == "0"
        assert option(rl, "rl_steps") == "600" and option(rl, "micro_batch_size") == "8"
        idx = rl.index("--snapshot_steps")
        assert rl[idx + 1:idx + 3] == ["100", "300"]
        probes = (base, early, mid, late, repeat)
        assert [Path(option(p, "checkpoint")).name for p in probes] == [
            "sft_final.pth", "grpo_step100.pth", "grpo_step300.pth", "grpo_final.pth", "grpo_final.pth",
        ]
        for p in probes:
            assert option(p, "eval_path") == str(tmp_path / "data" / "dev.jsonl")
            assert "--sample_free" in p
            assert option(p, "draws") == "16" and option(p, "seed") == "19"
            assert option(p, "sampling_seed") not in seeds
            seeds.add(option(p, "sampling_seed"))
        assert option(main, "early") == option(base, "out")
        assert option(within, "early") == option(early, "out")
        assert option(main, "late") == option(within, "late") == option(null, "early") == option(late, "out")
        assert [Path(option(c, "out")).parent.name for c in (main, within, null)] == ["main", "within_rl", "null"]
        assert option(null, "late") == option(repeat, "out")
        assert option(late, "checkpoint") == option(repeat, "checkpoint")


def test_explicit_run_limits_and_isolates_smoke(monkeypatch):
    actions = []
    monkeypatch.setattr(plan_study, "execute", actions.append)
    monkeypatch.setenv("WORLD_SIZE", "1")
    plan_study.main(["--run", "--arms", "fine", "--through", "baseline", "--smoke", "--device", "cpu"])
    assert [Path(j.command[1]).name for j in actions] == ["plan_tasks.py", "sft.py", "eval_plans.py"]
    assert all("_smoke" in str(j.directory) for j in actions)
    assert option(actions[2].command, "draws") == "2"
    assert option(actions[2].command, "device") == "cpu"
    actions.clear()
    plan_study.main(["--run", "--through", "data"])
    assert len(actions) == 1 and "_smoke" not in str(actions[0].directory)
    for invalid in (["--draws", "3"], ["--arms", "mixed", "mixed"], ["--seed", "-1"], ["--dry-run", "--run"]):
        with pytest.raises(SystemExit):
            plan_study.main(invalid)
    monkeypatch.setenv("WORLD_SIZE", "4")
    with pytest.raises(SystemExit):
        plan_study.main(["--run"])


def test_execute_verifies_inputs_and_outputs_before_skipping(tmp_path, monkeypatch):
    original = tmp_path / "base"
    original.write_text("v1")
    folder = tmp_path / "sft"
    final = folder / "final"
    job = plan_study.Job(["train"], folder, (original,), (final,))
    calls = []

    def train(cmd, *, check, env):
        assert check and env["HF_HUB_OFFLINE"] == "1"
        calls.append(cmd)
        final.write_text("trained")

    monkeypatch.setattr(subprocess, "run", train)
    plan_study.execute(job)
    plan_study.execute(job)
    original.write_text("v2")
    with pytest.raises(ValueError, match="changed"):
        plan_study.execute(job)
    original.write_text("v1")
    final.write_text("corrupt")
    with pytest.raises(ValueError, match="changed"):
        plan_study.execute(job)
    assert calls == [["train"]]


def test_failed_trajectory_is_preserved_and_never_appended(tmp_path, monkeypatch):
    folder = tmp_path / "grpo"
    metrics = folder / "metrics"
    job = plan_study.Job(["train"], folder, (), (metrics,))

    def train(cmd, **kwargs):
        metrics.write_text("partial")
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", train)
    with pytest.raises(subprocess.CalledProcessError):
        plan_study.execute(job)
    assert not folder.exists() and next(tmp_path.glob("grpo.failed.*/metrics")).read_text() == "partial"
    folder.mkdir()
    with pytest.raises(FileExistsError):
        plan_study.execute(job)


def test_guarded_run_rechecks_after_another_user_arrives(tmp_path, monkeypatch):
    import launch_645m as queue

    calls = []
    waits = []
    folder = tmp_path / "sft"
    final = folder / "final"
    job = plan_study.Job(["python", "sft.py", "--device", "cuda"], folder, (), (final,))

    def attempt(cmd, log, stage, state):
        calls.append(cmd)
        log.write_text("started")
        if len(calls) == 1:
            raise queue.Occupied
        final.write_text("trained")

    monkeypatch.setattr(queue, "launch", attempt)
    monkeypatch.setattr(queue, "wait_idle", waits.append)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unguarded launch"))
    plan_study.execute_guarded(job)
    plan_study.execute_guarded(job)  # verified outputs skip GPU queries
    assert len(waits) == len(calls) == 2
    assert final.read_text() == "trained"
    assert len(list(tmp_path.glob("sft.failed.*/train.log"))) == 1


def test_guard_flag_routes_only_gpu_commands(monkeypatch):
    seen = []
    for name in ("execute", "execute_guarded"):
        monkeypatch.setattr(plan_study, name, lambda job, name=name: seen.append((Path(job.command[1]).name, name)))
    monkeypatch.setenv("WORLD_SIZE", "1")
    plan_study.main(["--run", "--arms", "mixed", "--wait_idle"])
    assert len(seen) == 11
    for script, method in seen:
        assert method == ("execute" if script in {"plan_tasks.py", "compare_plans.py"} else "execute_guarded")


def test_interrupted_idle_wait_leaves_no_unfinished_stage(tmp_path, monkeypatch):
    import launch_645m as queue
    folder = tmp_path / "step600_repeat"
    job = plan_study.Job(["python", "eval_plans.py"], folder, (), (folder / "scores",))

    def wait(_):
        assert not folder.exists()
        raise KeyboardInterrupt

    monkeypatch.setattr(queue, "wait_idle", wait)
    with pytest.raises(KeyboardInterrupt):
        plan_study.execute_guarded(job)
    assert not list(tmp_path.glob("step600_repeat*"))
