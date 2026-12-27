import json
from pathlib import Path
import shlex
import sys

import pytest


def flag(cmd, name):
    return cmd[cmd.index("--" + name) + 1]


def test_study_pairs_four_methods_and_arms_and_is_dry_by_default(tmp_path, capsys):
    from scripts import composition_study as study

    assert study.main(["--out_dir", str(tmp_path / "results"), "--data_dir", str(tmp_path / "data"),
                       "--cpt_dir", str(tmp_path / "cpt"), "--arms", "R", "C", "--seeds", "4", "7",
                       "--digits", "3", "--skill_fraction", ".4", "--target_tokens", "131072",
                       "--sft_max_steps", "70"]) == 0
    assert not list(tmp_path.iterdir())
    commands = [shlex.split(s) for s in capsys.readouterr().out.splitlines()]
    data, replay, *jobs = commands
    assert flag(data, "train_families") == flag(data, "eval_family") == "grid2_3d"
    assert flag(data, "seed") == flag(replay, "seed") == "2026"
    assert flag(replay, "digits") == "3" and flag(replay, "target_tokens") == "131072"
    assert flag(replay, "skill_fraction") == "0.4"
    assert len(jobs) == 4 * 7
    for i, (seed, arm) in enumerate((("4", "R"), ("4", "C"), ("7", "R"), ("7", "C"))):
        cpt, skills, sft, *rl = jobs[i*7:(i+1)*7]
        assert flag(cpt, "seed") == flag(sft, "seed") == seed
        assert flag(cpt, "resume_from") == "results/pretrain_v3/pretrain_final.pth"
        assert flag(cpt, "data_path").endswith(f"/{arm}.bin")
        assert flag(cpt, "max_seq_len") == flag(replay, "max_seq_len")
        assert flag(skills, "checkpoint") == flag(sft, "pretrained_path") == flag(cpt, "save_dir") + "/pretrain_final.pth"
        assert flag(sft, "max_steps") == "70"
        assert [flag(cmd, "method") for cmd in rl] == ["joint", "split", "explore", "split_explore"]
        for cmd in rl:
            assert flag(cmd, "policy_path") == flag(sft, "save_dir") + "/sft_final.pth"
            assert flag(cmd, "seed") == seed and flag(cmd, "rl_steps") == "300"
            assert flag(cmd, "group_size") == flag(cmd, "batch_size") == flag(cmd, "draws") == "8"
            assert flag(cmd, "max_new_tokens") == "24" and flag(cmd, "max_seq_len") == "160"
            assert flag(cmd, "val_data_path").endswith("/dev.jsonl")
            assert flag(cmd, "hard_path").endswith("/dev_hard.jsonl")
        assert len({flag(cmd, "save_dir") for cmd in rl}) == 4
    assert not any("test.jsonl" in x or "ood.jsonl" in x for cmd in jobs for x in cmd)


def test_late_start_reuses_external_weights_and_never_runs_cpt_or_sft(tmp_path, capsys):
    from scripts import composition_study as study

    study.main(["--start", "rl", "--weights_root", "pilot/seed{seed}/{arm}", "--arms", "R", "--seeds", "3",
                "--methods", "explore", "--train_families", "grid2", "stores", "--hard_families", "grid3",
                "--eval_family", "stores", "--rl_steps", "7", "--val_every", "3"])
    tasks, rl = [shlex.split(s) for s in capsys.readouterr().out.splitlines()]
    assert flag(tasks, "eval_family") == "stores" and flag(tasks, "hard_families") == "grid3"
    assert flag(rl, "policy_path") == "pilot/seed3/R/sft/sft_final.pth"
    assert flag(rl, "rl_steps") == "7" and flag(rl, "val_every") == "3"
    args = study.parse_args(["--start", "rl", "--arms", "R", "--seeds", "3",
                             "--methods", "explore", "--rl_steps", "7", "--val_every", "3"])
    job = list(study.jobs(args))[-1]
    for step in (0, 3, 6, 7):
        for split in ("dev", "hard"):
            assert (job.directory / f"{split}_{step}.jsonl.summary.json") in job.outputs
    assert (job.directory / "policy_final.config.json") in job.outputs


@pytest.mark.parametrize("args", [["--seeds", "2", "2"], ["--arms", "N", "N"], ["--methods", "joint", "joint"],
                                   ["--skill_fraction", "1.5"], ["--target_tokens", "0"], ["--sft_max_steps", "-1"],
                                   ["--floor", "5"], ["--draws", "1"], ["--start", "rl", "--through", "sft"],
                                   ["--run", "--dry-run"]])
def test_invalid_comparison_rejected_before_launch(args):
    from scripts import composition_study as study

    with pytest.raises(SystemExit):
        study.main(args)


def test_cuda_requires_final_checkpoint_and_sidecar_then_idle_and_yields(tmp_path, monkeypatch):
    from scripts import composition_study as study
    import launch_645m as queue

    ready = tmp_path / "final.pth"
    state = tmp_path / "state.json"
    stage = tmp_path / "rl"
    output = stage / "train.jsonl"
    job = study.Job([sys.executable, "composition_rl.py", "--device", "cuda"], stage, (), (output,))
    actions = []
    def supply(_):
        assert not stage.exists()
        if not ready.exists():
            ready.write_text("completed")
            state.write_text('{"stage":"training"}')
        elif not ready.with_suffix(".config.json").exists():
            ready.with_suffix(".config.json").write_text("{}")
        else:
            state.write_text('{"stage":"complete"}')
        actions.append("waiting")
        assert len(actions) <= 3

    def idle(report):
        assert not stage.exists() and json.loads(state.read_text())["stage"] == "complete"
        actions.append("idle")

    def guarded(cmd, log, name, report):
        assert actions[-1] == "idle"
        actions.append("launch")
        log.write_text("child")
        if actions.count("launch") == 1:
            raise queue.Occupied
        output.write_text("complete")

    monkeypatch.setattr(study.time, "sleep", supply)
    monkeypatch.setattr(queue, "wait_idle", idle)
    monkeypatch.setattr(queue, "launch", guarded)
    study.wait_pretrain(ready)
    study.run_job(job, "cuda")
    study.run_job(job, "cuda")
    assert actions == ["waiting"] * 3 + ["idle", "launch"] * 2
    assert len(list(tmp_path.glob("rl.failed.*/train.log"))) == 1
    output.write_text("corrupt")
    with pytest.raises(ValueError, match="changed"):
        study.run_job(job, "cuda")


def test_cached_cpt_must_match_budget_task_and_token_hashes(tmp_path):
    from scripts import composition_study as study
    from transformers import AutoTokenizer
    from datatools.records import write_jsonl
    from datatools.tokenize_corpus import tokenize_corpus
    import composition_tasks
    from datatools import composition_cpt

    raw, tasks, cpt = tmp_path / "docs.jsonl", tmp_path / "tasks", tmp_path / "cpt"
    write_jsonl(str(raw), ({"text": "training document " * 35} for _ in range(600)))
    tok = AutoTokenizer.from_pretrained("tokenizer/v1_32k", local_files_only=True)
    tokenize_corpus([str(raw)], tok, str(tmp_path / "train"))
    composition_tasks.build(tasks, sft=4, rl=8, dev=4, dev_hard=4, test=4, ood=4)
    args = study.parse_args(["--task_dir", str(tasks), "--cpt_dir", str(cpt), "--arms", "R",
                             "--train_bin", str(tmp_path / "train.bin"), "--target_tokens", "32768",
                             "--cpt_max_seq_len", "129", "--probe_tables", "4"])
    composition_cpt.build(args.train_bin, tasks, cpt, tok, target_tokens=32768, max_seq_len=129, probe_tables=4)
    study.verify_cpt(args)
    args.skill_fraction = 0.7
    with pytest.raises(ValueError, match="skill_fraction"):
        study.verify_cpt(args)
    args.skill_fraction = 0.1
    (cpt / "R.bin").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="R.bin"):
        study.verify_cpt(args)


def test_three_digit_hard_split_uses_other_width_unless_overridden():
    from scripts import composition_study as study

    args = study.parse_args(["--digits", "3"])
    assert "grid2" in args.hard_families and "grid2_3d" not in args.hard_families
    override = study.parse_args(["--digits", "3", "--hard_families", "grid2_3d", "grid3"])
    assert override.hard_families == ["grid2_3d", "grid3"]
    assert "grid2_3d" in study.parse_args([]).hard_families


def test_fixed_denominator_is_rl_only_and_invalidates_previous_receipt(tmp_path):
    from scripts import composition_study as study
    from scripts.plan_study import _digests

    args = ["--arms", "R", "--device", "cpu", "--out_dir", str(tmp_path / "out"),
            "--task_dir", str(tmp_path / "tasks"), "--tokenizer_path", str(tmp_path / "tokenizer")]
    original = list(study.jobs(study.parse_args(args)))
    fixed = list(study.jobs(study.parse_args([*args, "--fixed_denominator"])))
    assert original[:-4] == fixed[:-4]
    assert all("--fixed_denominator" in j.command for j in fixed[-4:])
    assert all("--fixed_denominator" not in j.command for j in original)
    job = original[-1]
    for p in (*job.inputs, *job.outputs):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("1")
    receipt = dict(command=job.command, inputs=_digests(job.inputs), outputs=_digests(job.outputs))
    (job.directory / "completed.json").write_text(json.dumps(receipt))
    study.run_job(job, "cpu")
    with pytest.raises(ValueError, match="changed"):
        study.run_job(fixed[-1], "cpu")
