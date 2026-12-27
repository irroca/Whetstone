"""Single-device, matched-budget composition experiment. Dry run by default.

    python scripts/composition_study.py --arms R C --seeds 1 2 3 --digits 3 \
        --holdout_probe_sums --data_dir datasets/grid3d --cpt_dir datasets/grid3d_cpt
    python scripts/composition_study.py --start rl --weights_root 'pilot/seed{seed}/{arm}' \
        --seeds 1 --arms R C --methods joint split --run

Run from the project root. CUDA always waits for the formal checkpoint and
all four cards to be idle, then runs one single-device worker at a time.
Existing externally supplied weights are explicit initializers. Their hashes
are pinned in the downstream receipts, but their training history must be
checked separately. Only the two dev splits are passed to RL.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shlex
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import launch_645m as queue
from composition_tasks import FAMILIES, HARD, SIZES
from plan_tasks import sha256
from scripts.plan_study import Job, _job, _samples, _weights, execute, execute_guarded

ARMS = ("N", "B", "R", "C", "XR", "XC", "J")
METHODS = ("joint", "split", "explore", "split_explore")
STAGES = ("data", "cpt", "skills", "sft", "rl")
FORMAL = Path("results/pretrain_v3/pretrain_final.pth")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    p.add_argument("--start", choices=STAGES[1:], default="cpt", help="earlier weights must already exist")
    p.add_argument("--through", choices=STAGES, default="rl")
    p.add_argument("--arms", nargs="+", choices=(*ARMS, "base"), default=ARMS,
                   help="base skips CPT and is a separate, unmatched diagnostic")
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--out_dir", type=Path, default=Path("results/composition_study"))
    p.add_argument("--data_dir", "--task_dir", dest="task_dir", type=Path, default=Path("datasets/composition_v1"))
    p.add_argument("--cpt_dir", type=Path, default=Path("datasets/composition_cpt_v1"))
    p.add_argument("--train_bin", type=Path, default=Path("datasets/mixture_v3/train.bin"))
    p.add_argument("--pretrained_path", type=Path, default=FORMAL)
    p.add_argument("--wait_for", type=Path, default=FORMAL, help="CUDA prerequisite final weights")
    p.add_argument("--weights_root", help="external per-arm directory pattern, e.g. 'pilot/seed{seed}/{arm}'")
    p.add_argument("--tokenizer_path", type=Path, default=Path("tokenizer/v1_32k"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=("float32", "bfloat16"))
    p.add_argument("--digits", type=int, choices=(2, 3), default=2)
    p.add_argument("--holdout_probe_sums", action="store_true")
    p.add_argument("--fixed_denominator", action="store_true",
                   help="normalize RL loss by max_new_tokens in all methods")
    p.add_argument("--train_families", nargs="+", choices=FAMILIES)
    p.add_argument("--eval_family", choices=FAMILIES)
    p.add_argument("--hard_families", nargs="+", choices=FAMILIES)
    p.add_argument("--skill_fraction", type=float, default=.1)
    p.add_argument("--cpt_lr", type=float, default=1e-4)
    p.add_argument("--sft_lr", type=float, default=1e-4)
    p.add_argument("--rl_lr", type=float, default=5e-6)
    sizes = dict(**SIZES, data_seed=2026, target_tokens=20_000_000, probe_tables=128,
                 cpt_max_seq_len=2049, cpt_batch_size=2, cpt_accumulation=16, sft_max_seq_len=160,
                 sft_batch_size=8, sft_accumulation=4, sft_max_steps=0, rl_steps=300, val_every=100,
                 draws=8, batch_size=8, group_size=8, floor=2, max_rows=64, micro_batch_size=16,
                 max_new_tokens=24, max_seq_len=160)
    for key, default in sizes.items():
        p.add_argument("--" + key, type=int, default=default)
    a = p.parse_args(argv)
    a.dtype = a.dtype or ("float32" if a.device == "cpu" else "bfloat16")
    family = "grid2" if a.digits == 2 else "grid2_3d"
    a.train_families = a.train_families or [family]
    a.eval_family = a.eval_family or family
    if a.hard_families is None:
        a.hard_families = ["grid2" if a.digits == 3 and f == "grid2_3d" else f for f in HARD]
    for group in (a.arms, a.methods, a.seeds, a.train_families, a.hard_families):
        if len(set(group)) != len(group):
            p.error(f"duplicate entry in {group}")
    if a.through != "data" and STAGES.index(a.start) > STAGES.index(a.through):
        p.error("--start cannot follow --through")
    for k in sizes:
        if getattr(a, k) < (0 if k in ("sft_max_steps", "val_every", "data_seed") else 1):
            p.error(f"invalid --{k}")
    if (any(getattr(a, k) % 2 for k in ("probe_tables", "draws", "dev", "dev_hard", "test", "ood"))
            or not 0 < a.skill_fraction < 1 or 2 * a.floor > a.group_size or a.rl < a.batch_size
            or min(a.cpt_max_seq_len, a.max_new_tokens) < 2 or min(a.cpt_lr, a.sft_lr, a.rl_lr) <= 0
            or min(a.seeds) < 0 or max(a.seeds) + 500_000 + a.rl_steps >= 2**32):
        p.error("invalid sizes, seed, learning rate or exploration budget")
    if a.device not in ("cpu", "mps", "cuda", *[f"cuda:{i}" for i in range(4)]):
        p.error("choose one cpu, mps or cuda device")
    if a.run and int(os.getenv("WORLD_SIZE", "1")) != 1:
        p.error("run one process, without torchrun")
    if a.weights_root and (a.start == "cpt" or (len(a.arms) > 1 and "{arm}" not in a.weights_root)
                           or (len(a.seeds) > 1 and "{seed}" not in a.weights_root)):
        p.error("external weights need --start skills/sft/rl and distinct directories per arm and seed")
    return a


def jobs(a):
    tasks, cpt = a.task_dir, a.cpt_dir
    yield _job("composition_tasks.py", tasks, [
        "--out_dir", tasks, "--seed", a.data_seed, "--train_families", *a.train_families,
        "--eval_family", a.eval_family, "--hard_families", *a.hard_families,
        *(v for name in SIZES for v in ("--" + name, getattr(a, name))),
    ])
    if a.through == "data" or a.start in ("cpt", "skills"):
        cmd = [sys.executable, "-m", "datatools.composition_cpt", "--task_dir", tasks,
               "--train_bin", a.train_bin, "--out_dir", cpt, "--tokenizer", a.tokenizer_path,
               "--target_tokens", a.target_tokens, "--max_seq_len", a.cpt_max_seq_len,
               "--skill_fraction", a.skill_fraction, "--probe_tables", a.probe_tables,
               "--digits", a.digits, "--seed", a.data_seed]
        if a.holdout_probe_sums:
            cmd.append("--holdout_probe_sums")
        yield Job(list(map(str, cmd)), cpt)
    if a.through == "data":
        return
    stages = STAGES[STAGES.index(a.start):STAGES.index(a.through) + 1]
    tokenizer = tuple(a.tokenizer_path / f for f in ("tokenizer.json", "tokenizer_config.json"))
    device = ["--tokenizer_path", a.tokenizer_path, "--device", a.device, "--dtype", a.dtype]
    for seed in a.seeds:
        train = [*device, "--seed", seed, "--epochs", 1, "--save_step", 0]
        for arm in a.arms:
            root = a.out_dir / f"seed{seed}" / arm
            prior = Path(a.weights_root.format(arm=arm, seed=seed)) if a.weights_root else root
            init = prior / "cpt/pretrain_final.pth" if arm != "base" else a.pretrained_path
            if arm != "base" and "cpt" in stages:
                folder = root / "cpt"
                data = cpt / (arm + ".bin")
                yield _job("pretrain.py", folder, [
                    *train, "--resume_from", a.pretrained_path, "--data_path", data,
                    "--max_seq_len", a.cpt_max_seq_len, "--batch_size", a.cpt_batch_size,
                    "--accumulation_steps", a.cpt_accumulation, "--learning_rate", a.cpt_lr,
                    "--warmup_ratio", .05, "--save_dir", folder,
                ], (*_weights(a.pretrained_path), data, data.with_suffix(".meta.json"),
                    data.with_suffix(".idx"), cpt / "manifest.json", *tokenizer), _weights(init))
            if "skills" in stages:
                probe, output = cpt / "skill_eval.jsonl", root / "skills/samples.jsonl"
                yield _job("eval_composition_skills.py", output.parent, [
                    *device, "--eval_path", probe, "--checkpoint", init, "--out", output, "--max_rows", a.max_rows,
                ], (*_weights(init), probe, cpt / "manifest.json", *tokenizer), _samples(output))
            sft = (root if "sft" in stages else prior) / "sft/sft_final.pth"
            if "sft" in stages:
                yield _job("sft.py", sft.parent, [
                    *train, "--pretrained_path", init, "--data_path", tasks / "sft.jsonl",
                    "--max_seq_len", a.sft_max_seq_len, "--batch_size", a.sft_batch_size,
                    "--accumulation_steps", a.sft_accumulation, "--learning_rate", a.sft_lr,
                    "--max_steps", a.sft_max_steps, "--save_dir", sft.parent,
                ], (*_weights(init), tasks / "sft.jsonl", tasks / "manifest.json", *tokenizer), _weights(sft))
            if "rl" not in stages:
                continue
            data, dev, hard = (tasks / f"{k}.jsonl" for k in ("rl", "dev", "dev_hard"))
            options = ("max_seq_len", "max_new_tokens", "batch_size", "group_size", "floor",
                       "rl_steps", "val_every", "draws", "max_rows", "micro_batch_size")
            steps = [0, *(range(a.val_every, a.rl_steps, a.val_every) if a.val_every else []), a.rl_steps]
            for method in a.methods:
                folder = root / method
                samples = [p for i in steps for name in ("dev", "hard")
                           for p in _samples(folder / f"{name}_{i}.jsonl")]
                yield _job("composition_rl.py", folder, [
                    *device, "--seed", seed, "--method", method, "--policy_path", sft,
                    "--data_path", data, "--val_data_path", dev, "--hard_path", hard,
                    *(v for key in options for v in ("--" + key, getattr(a, key))),
                    *(["--fixed_denominator"] if a.fixed_denominator else []),
                    "--learning_rate", a.rl_lr, "--save_dir", folder,
                ], (*_weights(sft), data, dev, hard, tasks / "manifest.json", *tokenizer),
                    (*_weights(folder / "policy_final.pth"), folder / "train.jsonl", *samples))


def verify_cpt(a):
    from transformers import AutoTokenizer
    from datatools.composition_cpt import VERSION
    from datatools.tokenize_corpus import tokenizer_fingerprint

    report = json.loads((a.cpt_dir / "manifest.json").read_text("utf-8"))
    tok = AutoTokenizer.from_pretrained(a.tokenizer_path, local_files_only=True)
    expected = dict(version=VERSION, requested_targets=a.target_tokens, seed=a.data_seed,
                    max_seq_len=a.cpt_max_seq_len, digits=a.digits, skill_fraction=a.skill_fraction,
                    holdout_probe_sums=a.holdout_probe_sums, probe_tables=a.probe_tables,
                    task_manifest_sha256=sha256(a.task_dir / "manifest.json"),
                    tokenizer_fingerprint=tokenizer_fingerprint(tok))
    report.setdefault("digits", 2)
    report.setdefault("holdout_probe_sums", False)
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"cached CPT {key} changed, choose a fresh --cpt_dir")
    if set(report["task_sha256"]) != {p.name for p in a.task_dir.glob("*.jsonl")}:
        raise ValueError("CPT exclusions changed")
    required = {"skill_eval.jsonl", "replay.jsonl"} | {arm + ext for arm in ARMS for ext in (".bin", ".idx", ".meta.json")}
    if not required <= report["sha256"].keys() or set(report["train_sha256"]) != {"train.bin", "train.idx", "train.meta.json"}:
        raise ValueError("incomplete CPT receipts")
    for directory, key in ((a.task_dir, "task_sha256"), (a.cpt_dir, "sha256"), (a.train_bin.parent, "train_sha256")):
        for name, digest in report[key].items():
            if Path(name).name != name or sha256(directory / name) != digest:
                raise ValueError(f"cached CPT input or output changed: {name}")


def wait_pretrain(checkpoint):
    state = checkpoint.parent / "state.json"
    while True:
        if all(path.is_file() and path.stat().st_size for path in _weights(checkpoint)):
            if not state.exists() or json.loads(state.read_text("utf-8"))["stage"] == "complete":
                return
        print(f"Waiting for completed pretraining at {checkpoint}", flush=True)
        time.sleep(60)


def run_job(job, device):
    if device.startswith("cuda"):
        execute_guarded(job)
    else:
        execute(job)


def main(argv=None):
    a = parse_args(argv)
    if a.run and a.device.startswith("cuda"):
        def stop(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, stop)
        if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
            signal.signal(signal.SIGHUP, stop)
        wait_pretrain(a.wait_for)
    with queue.lock(a.out_dir) if a.run else nullcontext():
        for job in jobs(a):
            print(shlex.join(job.command), flush=True)
            if not a.run:
                continue
            if job.command[1] == "-m":
                if not (a.cpt_dir / "manifest.json").exists():
                    execute(job)
                verify_cpt(a)
            elif not job.outputs:
                execute(job)
            else:
                run_job(job, a.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
