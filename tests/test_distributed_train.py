"""CPU checks for sharding, DDP accumulation, rank-local RNG and resumable LM runs."""

import json
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from train_utils import get_lr, optimizer_step
from trainer import EpochSampler, TrainState, total_updates, train

FIXTURES = Path(__file__).parent / "fixtures"


def test_shards_disjoint_without_duplicate_padding_and_skip_local_batches():
    def shard(i, skip=0):
        return EpochSampler(23, seed=9, epoch=1, skip=skip, rank=i, world_size=4)

    full = list(EpochSampler(23, seed=9, epoch=1))
    for i in range(4):
        assert len(shard(i)) == 5
        assert list(shard(i)) == full[i:20:4]
        assert list(shard(i, 2)) == full[i:20:4][2:]
    args = SimpleNamespace(world_size=4, batch_size=2, accumulation_steps=2, epochs=2)
    assert total_updates(range(23), args) == 4
    with pytest.raises(ValueError, match="world_size"):
        total_updates(range(3), args)


@pytest.mark.parametrize(("stage", "option"), [("pretrain", "--resume_from"), ("sft", "--pretrained_path")])
def test_missing_checkpoint_never_silently_starts_randomly(monkeypatch, tmp_path, stage, option):
    import importlib
    monkeypatch.setattr(sys, "argv", [stage, option, str(tmp_path / "absent.pth"), "--save_dir", str(tmp_path)])
    with pytest.raises(FileNotFoundError, match="absent.pth"):
        importlib.import_module(stage).main()


@pytest.mark.parametrize("bad_field", ["loss", "gradient"])
def test_nonfinite_aborts_before_modifying_weights_or_moments(bad_field):
    model = torch.nn.Linear(3, 1)
    original = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters())
    loss = model(torch.ones(2, 3)).sum()
    if bad_field == "loss":
        loss = loss + float("nan")  # The derivative alone is still finite.
    loss.backward()
    if bad_field == "gradient":
        model.weight.grad[0, 0] = float("inf")
    with pytest.raises(FloatingPointError, match=bad_field):
        optimizer_step(model, optimizer, None, 1.0, loss=loss)
    assert not optimizer.state
    assert all(torch.equal(p, old) for p, old in zip(model.parameters(), original))


def test_warmup_schedule_and_resume_at_max_steps():
    assert get_lr(1, 100, 1.0) == pytest.approx(0.1)
    assert get_lr(1, 100, 1.0, 0.02) == pytest.approx(0.5)
    assert get_lr(1, 100, 1.0, 0) == pytest.approx(1)
    for ratio in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError, match="warmup_ratio"):
            get_lr(1, 100, 1.0, ratio)
    args = SimpleNamespace(total_steps=5, max_steps=5)
    state = TrainState(epoch=0, step=10, global_step=5)
    assert train(None, None, None, None, args, None, state=state) is state


def _worker(rank, port, tmp):
    import lm_training
    import pretrain
    import sft

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE="2",
                      RANK=str(rank), LOCAL_RANK=str(rank), HF_HUB_OFFLINE="1")
    torch.set_num_threads(1)
    common = [
        "--device", "cpu", "--dim", "32", "--n_layers", "1", "--n_heads", "4", "--n_kv_heads", "2",
        "--hidden_dim", "64", "--dropout", "0.25", "--max_seq_len", "128",
        "--batch_size", "1", "--accumulation_steps", "2", "--save_step", "3", "--log_step", "1",
        "--val_every", "1", "--val_batches", "1",
    ]
    data = str(FIXTURES / "pretrain_tiny.jsonl")
    train = [*common, "--data_path", data, "--val_data_path", data, "--epochs", "2",
             "--max_steps", "4", "--warmup_ratio", "0.5"]
    sys.argv = ["pretrain", *train, "--save_dir", str(tmp / "full")]
    pretrain.main()
    sys.argv = ["pretrain", *train, "--save_dir", str(tmp / "resumed"),
                "--resume_from", str(tmp / "full/latest_checkpoint.pth")]
    pretrain.main()
    # Execution-only settings (attention_backend) and sample-aligned micro-batch
    # rescaling (bsz=1,accum=2 -> bsz=2,accum=1 at consumed=6 examples) must match exactly.
    rescaled = [
        x for i, x in enumerate(train)
        if not (i > 0 and train[i - 1] in ("--batch_size", "--accumulation_steps"))
        and x not in ("--batch_size", "--accumulation_steps")
    ]
    sys.argv = [
        "pretrain", *rescaled, "--batch_size", "2", "--accumulation_steps", "1",
        "--attention_backend", "cudnn", "--save_dir", str(tmp / "rescaled"),
        "--resume_from", str(tmp / "full/latest_checkpoint.pth"),
    ]
    pretrain.main()
    with pytest.raises(ValueError, match="batch_size|accumulation_steps"):
        sys.argv = [
            "pretrain", *rescaled, "--batch_size", "2", "--accumulation_steps", "2",
            "--save_dir", str(tmp / "wrong_bs"),
            "--resume_from", str(tmp / "full/latest_checkpoint.pth"),
        ]
        pretrain.main()
    for field, changed in (("warmup_ratio", "0.1"), ("max_steps", "3"), ("seed", "55")):
        sys.argv = ["pretrain", *train, "--save_dir", str(tmp / "wrong"),
                    "--resume_from", str(tmp / "full/latest_checkpoint.pth"), f"--{field}", changed]
        with pytest.raises(ValueError, match=field):
            pretrain.main()

    # Simulate a bad loss on just one rank. Both processes must abort even
    # when the derivative of that rank's added constant is zero.
    original = lm_training.lm_step

    def broken_step(*args, **kwargs):
        fn = original(*args, **kwargs)

        def step(batch):
            loss, metrics, tokens = fn(batch)
            return (loss + float("nan") if rank == 1 else loss), metrics, tokens
        return step

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lm_training, "lm_step", broken_step)
        sys.argv = ["pretrain", *train, "--save_dir", str(tmp / "failed"), "--save_step", "1"]
        with pytest.raises(FloatingPointError, match="training loss"):
            pretrain.main()

    data = str(FIXTURES / "sft_tiny.jsonl")
    sys.argv = ["sft", *common, "--dropout", "0", "--data_path", data, "--val_data_path", data, "--save_dir", str(tmp / "sft"),
                "--pretrained_path", str(tmp / "resumed/pretrain_final.pth")]
    sft.main()


@pytest.mark.skipif(not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
                    reason="requires torch.distributed with Gloo")
def test_gloo_pretrain_and_sft_single_writer_global_tokens_and_exact_resume(tmp_path, monkeypatch):
    import sft
    from dataset import PretrainDataset
    from transformers import AutoTokenizer

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(_worker, args=(port, tmp_path), nprocs=2, join=True)
    (failed,) = (tmp_path / "failed/runs").iterdir()
    assert json.loads((failed / "summary.json").read_text())["status"] == "failed"
    assert not list((tmp_path / "failed").glob("*.pth"))
    data = PretrainDataset(FIXTURES / "pretrain_tiny.jsonl", AutoTokenizer.from_pretrained("tokenizer/zh_6400"),
                           max_length=128)
    for stage, steps in (("full", 4), ("resumed", 4), ("sft", 1)):
        (run,) = (tmp_path / stage / "runs").iterdir()
        meta = json.loads((run / "meta.json").read_text())
        assert meta["args"]["world_size"] == 2
        summary = json.loads((run / "summary.json").read_text())
        assert summary["steps"] == steps
        assert summary["status"] == "completed"
        rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows if r["split"] == "val"] == (
            [4] if stage == "resumed" else list(range(1, steps + 1))
        )
        if stage == "full":
            assert summary["tokens"] == sum(int(mask.sum()) for _, _, mask in data) * 2
            assert rows[0]["lr"] == pytest.approx(5e-4 / 2)

    checkpoint = torch.load(tmp_path / "full/latest_checkpoint.pth", map_location="cpu", weights_only=False)
    rng0, rng1 = checkpoint["distributed"]["rng_by_rank"]
    assert not torch.equal(rng0["torch"], rng1["torch"])
    assert checkpoint["distributed"]["signature"]["warmup_ratio"] == 0.5

    full = torch.load(tmp_path / "full/pretrain_final.pth", map_location="cpu", weights_only=True)
    resumed = torch.load(tmp_path / "resumed/pretrain_final.pth", map_location="cpu", weights_only=True)
    rescaled = torch.load(tmp_path / "rescaled/pretrain_final.pth", map_location="cpu", weights_only=True)
    assert "tok_embeddings.weight" in full
    assert full.keys() == resumed.keys() == rescaled.keys()
    for name in full:
        assert torch.equal(full[name], resumed[name]), name
        torch.testing.assert_close(rescaled[name], full[name], atol=1e-6, rtol=1e-5)

    # Different assistant-mask lengths across ranks and accumulation batches.
    # With dropout disabled, DDP must match one global masked-token objective.
    monkeypatch.setattr(sys, "argv", [
        "sft", "--device", "cpu", "--max_seq_len", "128", "--batch_size", "4", "--dropout", "0",
        "--data_path", str(FIXTURES / "sft_tiny.jsonl"), "--save_dir", str(tmp_path / "reference"),
        "--pretrained_path", str(tmp_path / "resumed/pretrain_final.pth"),
    ])
    sft.main()
    single = torch.load(tmp_path / "reference/sft_final.pth", map_location="cpu", weights_only=True)
    ddp = torch.load(tmp_path / "sft/sft_final.pth", map_location="cpu", weights_only=True)
    for name in single:
        torch.testing.assert_close(ddp[name], single[name], atol=1e-6, rtol=1e-5)

    # One process with a partial accumulation window must optimize the
    # same objective as a single full batch despite unequal target counts.
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--batch_size", "1", "--accumulation_steps", "5",
                                     "--save_dir", str(tmp_path / "partial")])
    sft.main()
    partial = torch.load(tmp_path / "partial/sft_final.pth", map_location="cpu", weights_only=True)
    for name in single:
        torch.testing.assert_close(partial[name], single[name], atol=1e-6, rtol=1e-5)

    # A rank-local cursor must not be reinterpreted as a one-process cursor.
    monkeypatch.setattr(sys, "argv", [
        "sft", "--device", "cpu", "--max_seq_len", "128", "--data_path", str(FIXTURES / "sft_tiny.jsonl"),
        "--save_dir", str(tmp_path / "wrong"), "--resume_from", str(tmp_path / "sft/epoch_1_checkpoint.pth"),
    ])
    with pytest.raises(ValueError, match="world_size"):
        sft.main()
