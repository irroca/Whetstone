"""Run one training seed of the arithmetic plan study on one device.

By default just print the commands. Use --run to execute, --through baseline
to inspect SFT before RL, or --smoke for a short, isolated pipeline check.
Only dev is scored. Run separate seeds on separate CUDA_VISIBLE_DEVICES.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("mixed", "coarse", "fine")
STAGES = ("data", "sft", "baseline", "grpo", "eval", "compare")


@dataclass
class Job:
    command: list[str]
    directory: Path
    inputs: tuple[Path, ...] = ()
    outputs: tuple[Path, ...] = ()


def _job(script, directory, args, inputs=(), outputs=()):
    return Job([sys.executable, str(ROOT / script), *map(str, args)], directory,
               tuple(inputs), tuple(outputs))


def _weights(path):
    return path, path.with_suffix(".config.json")


def _samples(path):
    return path, Path(str(path) + ".summary.json")


def jobs(args):
    """One SFT policy and one LR schedule per (seed, arm), never restart for snapshots."""
    data, out = args.data_dir, args.out_dir
    first, middle, last = (1, 2, 3) if args.smoke else (100, 300, 600)
    sizes = []
    if args.smoke:
        data = data.with_name(data.name + "_smoke")
        out = out.with_name(out.name + "_smoke")
        sizes = ["--sft", 4, "--rl", 8, "--dev", 2, "--test", 2, "--ood", 2]
    # The split seed is independent of the initialization and sampling seeds.
    yield _job("plan_tasks.py", data, ["--out_dir", data, "--seed", 2026, *sizes])
    if args.through == "data":
        return
    tokenizer = tuple(args.tokenizer_path / f for f in ("tokenizer.json", "tokenizer_config.json"))
    common = ["--tokenizer_path", args.tokenizer_path, "--device", args.device,
              "--dtype", args.dtype, "--seed", args.seed]
    train = [*common, "--save_step", 0, "--max_seq_len", 256]
    decode = ["--temperature", 1, "--top_p", 1, "--max_new_tokens", 128]
    dev = data / "dev.jsonl"
    for arm in args.arms:
        root = out / f"seed{args.seed}" / arm
        sft, rl = root / "sft", root / "grpo"
        init = sft / "sft_final.pth"
        sft_data = data / f"sft_{arm}.jsonl"
        yield _job("sft.py", sft, [
            *train, "--pretrained_path", args.pretrained_path, "--data_path", sft_data,
            "--epochs", 1, "--learning_rate", "5e-5", "--batch_size", 4 if args.smoke else 8,
            "--accumulation_steps", 1 if args.smoke else 4, "--save_dir", sft,
        ], (*_weights(args.pretrained_path), sft_data, *tokenizer), _weights(init))
        if args.through == "sft":
            continue

        def probe(label, checkpoint, offset):
            directory = root / "dev" / label
            path = directory / "samples.jsonl"
            # Keep samples independent across checkpoints, arms and training seeds.
            sampling_seed = 100 * args.seed + 10 * ARMS.index(arm) + offset
            return _job("eval_plans.py", directory, [
                *common, *decode, "--eval_path", dev, "--checkpoint", checkpoint,
                "--sampling_seed", sampling_seed, "--draws", args.draws, "--sample_free",
                "--max_rows", 32, "--out", path,
            ], (*_weights(checkpoint), dev, *tokenizer), _samples(path))

        baseline = probe("step0", init, 1)
        yield baseline
        if args.through == "baseline":
            continue
        early, mid, final = rl / f"grpo_step{first}.pth", rl / f"grpo_step{middle}.pth", rl / "grpo_final.pth"
        yield _job("grpo.py", rl, [
            *train, *decode, "--policy_path", init, "--env", "arithmetic",
            "--env_min_digits", 3, "--env_max_digits", 3, "--data_path", data / "rl.jsonl",
            "--eval_path", dev, "--eval_every", 0, "--format_weight", 0, "--strict_answer", "True",
            "--truncated_reward", 0, "--kl_coeff", 0, "--ppo_epochs", 1,
            "--filter_zero_variance", "True", "--aggregation", args.aggregation,
            "--batch_size", 1 if args.smoke else 16, "--group_size", 2 if args.smoke else 8,
            "--micro_batch_size", args.micro_batch_size, "--learning_rate", "5e-6",
            "--rl_steps", last, "--snapshot_steps", first, middle, "--save_dir", rl,
        ], (*_weights(init), data / "rl.jsonl", dev, *tokenizer),
            (*_weights(early), *_weights(mid), *_weights(final), rl / "grpo_metrics.jsonl"))
        if args.through == "grpo":
            continue
        before = probe(f"step{first}", early, 2)
        after = probe(f"step{last}", final, 4)
        repeat = probe(f"step{last}_repeat", final, 5)
        yield before
        yield probe(f"step{middle}", mid, 3)
        yield after
        yield repeat
        if args.through == "eval":
            continue
        for label, x, y in (("main", baseline, after), ("within_rl", before, after), ("null", after, repeat)):
            directory = root / "dev" / label
            report = directory / "comparison.json"
            yield _job("compare_plans.py", directory, [
                "--early", x.outputs[0], "--late", y.outputs[0], "--out", report,
            ], x.outputs + y.outputs, (report,))


def _digests(paths):
    values = {}
    for path in paths:
        with path.open("rb") as f:
            values[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    return values


def execute(job, *, guarded_run=None, wait_for_slot=None):
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    if not job.outputs:  # plan_tasks.py verifies all frozen splits on every run.
        subprocess.run(job.command, check=True, env=env)
        return
    receipt = job.directory / "completed.json"
    spec = dict(command=job.command, inputs=_digests(job.inputs))
    if receipt.exists():
        if json.loads(receipt.read_text("utf-8")) != dict(spec, outputs=_digests(job.outputs)):
            raise ValueError(f"settings or files changed at {job.directory}. Choose a fresh --out_dir")
        print(f"Verified completed stage {job.directory}", flush=True)
        return
    # A wait may last hours. Do not strand an empty job directory on reboot.
    if wait_for_slot is not None:
        wait_for_slot()
    # Never append GRPO metrics to a partial trajectory or race another worker.
    job.directory.mkdir(parents=True, exist_ok=False)
    try:
        if guarded_run is None:
            subprocess.run(job.command, check=True, env=env)
        else:
            guarded_run()
        spec["outputs"] = _digests(job.outputs)
        receipt.write_text(json.dumps(spec, indent=2) + "\n", "utf-8")
    except BaseException:
        job.directory.rename(job.directory.with_name(f"{job.directory.name}.failed.{time.time_ns()}"))
        raise


def execute_guarded(job):
    """Supervise the GPU worker directly. A stopped stage is archived and retried."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import launch_645m as queue

    def state(stage, **data):
        print(time.strftime("%FT%T"), stage, data, flush=True)

    def start():
        queue.launch(job.command, job.directory / "train.log", Path(job.command[1]).stem, state)

    while True:
        try:
            return execute(job, guarded_run=start, wait_for_slot=lambda: queue.wait_idle(state))
        except queue.Occupied:
            state("yielding_gpu")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="execute the printed commands")
    mode.add_argument("--dry-run", action="store_true", help="print commands only (default)")
    parser.add_argument("--smoke", action="store_true", help="tiny data and three RL steps, dirs suffixed _smoke")
    parser.add_argument("--through", choices=STAGES, default="compare")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--pretrained_path", type=Path, default=Path("results/pretrain_v3/pretrain_final.pth"))
    parser.add_argument("--tokenizer_path", type=Path, default=Path("tokenizer/v1_32k"))
    parser.add_argument("--data_dir", type=Path, default=Path("datasets/arith_v3"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/plan_v3"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--draws", type=int, help="even number per plan (default 16, smoke 2)")
    parser.add_argument("--micro_batch_size", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--aggregation", choices=("seq_mean", "dr_grpo", "token_mean"), default="seq_mean")
    parser.add_argument("--wait_idle", action="store_true",
                        help="require all four GPUs idle before each CUDA stage and yield if a foreign job appears")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args(argv)
    if args.draws is None:
        args.draws = 2 if args.smoke else 16
    if args.draws < 2 or args.draws % 2:
        parser.error("--draws must be even and at least 2")
    if len(set(args.arms)) != len(args.arms):
        parser.error("--arms must be distinct")
    if not 0 <= args.seed <= (2**32 - 26) // 100:
        parser.error("--seed outside the supported sampling seed range")
    if args.run and int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("single-process only. Launch different --seed values on separate GPUs")
    if args.wait_idle and not args.device.startswith("cuda"):
        parser.error("--wait_idle requires CUDA")
    if args.run and args.wait_idle:
        def stop(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, stop)
        if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
            signal.signal(signal.SIGHUP, stop)
    for job in jobs(args):
        print(shlex.join(job.command), flush=True)
        if args.run:
            if args.wait_idle and "--device" in job.command:
                execute_guarded(job)
            else:
                execute(job)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
