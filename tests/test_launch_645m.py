"""The queue must never start a CUDA process on incomplete or ambiguous evidence."""
import json
import os
import subprocess
from pathlib import Path

import pytest

import launch_645m as job

IDLE = "\n".join(f"{i}, GPU-{i}, 7, 0" for i in range(4))


@pytest.mark.parametrize("gpus,apps", [
    (IDLE, "GPU-0, 341"),
    (IDLE, "[Not Supported]"),
    ("", ""),
    (IDLE.split("\n", 1)[1], ""),
    (IDLE.replace("GPU-3", "GPU-2"), ""),
    (IDLE.replace("7, 0", "7, N/A"), ""),
    (IDLE.replace("7, 0", "7, 80"), ""),
    (IDLE.replace("7, 0", "20000, 0"), ""),
])
def test_busy_or_unknown_is_never_idle(gpus, apps):
    assert not job.idle(gpus, apps)


def test_only_four_quiet_cards_with_no_compute_apps():
    assert job.idle(IDLE, "\n")


def test_activity_and_query_failure_reset_idle_timer(monkeypatch):
    observations = iter([True, True, False, True, OSError("smi"), True, True, True])
    sleeps = []
    def poll():
        item = next(observations)
        if isinstance(item, Exception):
            raise item
        return item
    monkeypatch.setattr(job, "quiet", poll)
    monkeypatch.setattr(job.time, "sleep", sleeps.append)
    job.wait_idle(lambda *a, **kw: None)
    assert sleeps == [60] * 7


def test_single_launcher_lock(tmp_path):
    with job.lock(tmp_path):
        with pytest.raises(BlockingIOError):
            with job.lock(tmp_path):
                pytest.fail("second instance entered")
    with job.lock(tmp_path):
        pass


def test_trial_training_and_study_cannot_pass_the_final_check_together(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "GPU_LOCK_DIR", tmp_path / "gpu", raising=False)
    def concurrent_study():
        with pytest.raises(job.Occupied):
            job.launch(["never-run"], tmp_path / "study.log", "study", lambda *a, **kw: None)
        return False
    monkeypatch.setattr(job, "quiet", concurrent_study)
    with pytest.raises(job.Occupied):
        job.launch(["never-run"], tmp_path / "training.log", "training", lambda *a, **kw: None)
    with job.lock(tmp_path / "gpu"):
        pass
    assert not list(tmp_path.glob("*.log"))


def test_trial_and_formal_settings():
    config = job.config()
    for micro in (8, 4, 2, 1):
        for pilot in (True, False):
            cmd = job.command(config, Path("output"), micro, pilot)
            def arg(name):
                return cmd[cmd.index("--" + name) + 1]
            assert int(arg("nproc_per_node")) == 4 and arg("device") == "cuda"
            assert int(arg("batch_size")) == micro
            assert 4 * micro * int(arg("accumulation_steps")) * (int(arg("max_seq_len")) - 1) == 524288
            assert (int(arg("max_steps")) == 20) == pilot
            assert arg("data_path") == "datasets/mixture_v3/train.bin"
            assert arg("val_data_path") == "datasets/mixture_v3/val.bin"
            assert float(arg("warmup_ratio")) == (0.1 if pilot else 0.02)
    with pytest.raises(ValueError):
        job.command(config, Path("x"), 3, False)


def test_model_count():
    import torch
    from config import LLMConfig
    from model import Whetstone
    with torch.device("meta"):
        model = Whetstone(LLMConfig(vocab_size=32768, **job.config()["model"]))
    assert sum(p.numel() for p in model.parameters()) == 644949504


def test_pilot_must_finish_and_be_finite(tmp_path):
    result = tmp_path / "runs/pretrain_a"
    result.mkdir(parents=True)
    for name in ["latest_checkpoint.pth", "pretrain_final.pth", "pretrain_final.config.json"]:
        (tmp_path / name).write_text("ok")
    summary = dict(status="completed", steps=20, tokens=524288*20,
                   last=dict(loss=8., grad_norm=1., val_loss=8.))
    path = result / "summary.json"
    path.write_text(json.dumps(summary))
    job.check_pilot(tmp_path)
    for key in summary["last"]:
        summary["last"][key] = float("nan")
        path.write_text(json.dumps(summary))
        with pytest.raises(ValueError):
            job.check_pilot(tmp_path)
        summary["last"][key] = 1.
    (tmp_path / "latest_checkpoint.pth").unlink()
    with pytest.raises(ValueError):
        job.check_pilot(tmp_path)


def test_resume_requires_layout_and_never_overwrites_final(tmp_path):
    final = tmp_path / "pretrain_final.pth"
    (tmp_path / "latest_checkpoint.pth").touch()
    with pytest.raises(ValueError):
        job.resume(tmp_path)
    (tmp_path / "layout.json").write_text('{"micro": 2}')
    assert job.resume(tmp_path) == (2, tmp_path / "latest_checkpoint.pth")
    final.touch()
    with pytest.raises(FileExistsError):
        job.resume(tmp_path)


def test_no_cuda_on_bad_data(tmp_path, monkeypatch):
    def fail_cpu(*args, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        raise subprocess.CalledProcessError(1, "verify")
    monkeypatch.setattr(job.subprocess, "run", fail_cpu)
    monkeypatch.setattr(job, "wait_idle", lambda *a: pytest.fail("bad data"))
    with pytest.raises(subprocess.CalledProcessError):
        job.run(tmp_path)
    assert json.loads((tmp_path / "state.json").read_text())["stage"] == "failed"


def test_build_uses_only_cpu_and_returns_to_offline_verify(monkeypatch):
    calls = []
    monkeypatch.setattr(job.subprocess, "run", lambda cmd, env, check: calls.append((cmd, env)))
    job.prepare(True, lambda *a, **kw: None)
    assert calls[0][0][-3:] == ["build", "--source_workers", "3"]
    assert "HF_HUB_OFFLINE" not in calls[0][1]
    assert calls[1][0][-1] == "verify" and calls[1][1]["HF_HUB_OFFLINE"] == "1"
    assert all(env["CUDA_VISIBLE_DEVICES"] == "" for _, env in calls)


def test_gpu_job_must_belong_to_our_torchrun_process(monkeypatch):
    with subprocess.Popen([job.sys.executable, "-c", "import time; time.sleep(20)"]) as ours:
        try:
            monkeypatch.setattr(job, "smi", lambda q: f"GPU-x, {ours.pid}")
            assert job.exclusive(os.getpid())
            assert not job.exclusive(ours.pid + 1)
            monkeypatch.setattr(job, "smi", lambda q: "GPU-x, [unknown]")
            assert not job.exclusive(os.getpid())
        finally:
            ours.terminate()


def test_partial_final_is_preserved_when_epoch_state_exists(tmp_path):
    final = tmp_path / "pretrain_final.pth"
    final.write_text("partial")
    epoch = tmp_path / "epoch_1_checkpoint.pth"
    epoch.touch()
    (tmp_path / "layout.json").write_text('{"micro": 4}')
    assert job.resume(tmp_path) == (4, epoch)
    assert not final.exists() and next(tmp_path.glob("pretrain_final.pth.incomplete.*")).read_text() == "partial"


def test_temporary_error_in_last_gpu_check_never_opens_log(tmp_path, monkeypatch):
    def timeout():
        raise subprocess.TimeoutExpired("nvidia-smi", 15)
    monkeypatch.setattr(job, "quiet", timeout)
    with pytest.raises(job.Occupied):
        job.launch(["train"], tmp_path / "log", "training", lambda *a, **kw: None)
    assert not (tmp_path / "log").exists()


def test_touch_after_verification_is_detected(tmp_path):
    for name in ("train.bin", "val.bin", "verified.json", "train.meta.json", "val.meta.json"):
        (tmp_path / name).write_text("unchanged")
    locked = job.data_signature(tmp_path)
    (tmp_path / "val.bin").write_text("modified")
    assert locked != job.data_signature(tmp_path)


def test_compatible_config_allows_execution_upgrades_only():
    base = job.config()
    upgraded = json.loads(json.dumps(base))
    upgraded["train"]["compile"] = not base["train"]["compile"]
    upgraded["train"]["attention_backend"] = "default"
    upgraded["train"]["num_workers"] = 4
    assert job.compatible_config(base, upgraded)

    bad_lr = json.loads(json.dumps(base))
    bad_lr["train"]["learning_rate"] = 0.001
    assert not job.compatible_config(base, bad_lr)

    bad_dim = json.loads(json.dumps(base))
    bad_dim["model"]["dim"] = 768
    assert not job.compatible_config(base, bad_dim)


def test_stop_at_step_command_and_pause(tmp_path):
    cmd = job.command(job.config(), tmp_path, 8, False, checkpoint=tmp_path / "latest_checkpoint.pth", stop_at_step=24000)
    assert cmd[cmd.index("--stop_at_step") + 1] == "24000"
    assert cmd[cmd.index("--max_steps") + 1] == "0"
    assert cmd[cmd.index("--batch_size") + 1] == "8"
    assert cmd[cmd.index("--accumulation_steps") + 1] == "8"
