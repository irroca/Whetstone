"""Parallel multi-GPU orchestrator for Whetstone v5 Phase 1 white-box breakthrough experiments.

Covers:
  - Exp 1.1: Representation artifact disentanglement (label swap A<->B + row/column locality on 2x2)
  - Exp 1.2: Breaking the weak-skill zero-variance deadlock (5-method factorial with annealed subtotal credit)
  - Exp 1.3: Asymmetric rectangular generalization (SFT with 2x2+2x3+3x3 grammar, RL on 2x3 only -> unseen 3x2)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PY = sys.executable
BASE_CKPT = Path("results/pretrain_v2/pretrain_final.pth")
REPLAY_BIN = Path("datasets/preflight_v3/train.bin")
TOK = Path("tokenizer/v1_32k")
SEEDS = (1, 2, 3)

RL_VARIANTS = {
    "joint": ("--method", "joint", "--exec_shaping", "none"),
    "split_explore": ("--method", "split_explore", "--floor", "2", "--exec_shaping", "none"),
    "joint_anneal": ("--method", "joint", "--exec_shaping", "subtotal_anneal"),
    "split_explore_format_anneal": ("--method", "split_explore", "--floor", "2", "--exec_shaping", "format_anneal"),
    "split_explore_anneal": ("--method", "split_explore", "--floor", "2", "--exec_shaping", "subtotal_anneal"),
}


def run_cpu(cmd: list[str], desc: str):
    env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    print(f"[CPU] {desc}: {shlex.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def prepare_datasets():
    # 1. Square 2x2 normal & label-swapped datasets (identical underlying multisets via seed 2026)
    sq_norm = Path("datasets/v5_sq_normal")
    if not (sq_norm / "manifest.json").exists():
        run_cpu([PY, "composition_tasks.py", "--out_dir", str(sq_norm), "--seed", "2026"], "build v5_sq_normal")
    sq_swap = Path("datasets/v5_sq_swapped")
    if not (sq_swap / "manifest.json").exists():
        run_cpu([PY, "composition_tasks.py", "--out_dir", str(sq_swap), "--seed", "2026", "--swap_labels"],
                "build v5_sq_swapped")
    sq_cpt = Path("datasets/v5_sq_cpt")
    if not (sq_cpt / "manifest.json").exists():
        run_cpu([
            PY, "-m", "datatools.composition_cpt",
            "--task_dir", str(sq_norm), "--train_bin", str(REPLAY_BIN), "--out_dir", str(sq_cpt),
            "--tokenizer", str(TOK), "--target_tokens", "1048576", "--max_seq_len", "129",
            "--skill_fraction", "0.75", "--probe_tables", "128", "--digits", "2",
            "--seed", "2026", "--holdout_probe_sums",
        ], "build v5_sq_cpt")

    # 2. Asymmetric rectangular dataset: SFT sees 2x2, 2x3, 3x3 (never 3x2); RL sees only 2x3; eval pairs 2x3 & 3x2
    rect_asym = Path("datasets/v5_rect_asym")
    if not (rect_asym / "manifest.json").exists():
        run_cpu([
            PY, "composition_tasks.py", "--out_dir", str(rect_asym), "--seed", "2027",
            "--train_families", "grid2", "grid2x3", "grid3",
            "--rl_families", "grid2x3", "--eval_family", "grid2x3",
            "--sft", "18000", "--rl", "20000", "--dev", "256", "--dev_hard", "256",
            "--test", "1000", "--ood", "500",
        ], "build v5_rect_asym")
    rect_cpt = Path("datasets/v5_rect_cpt")
    if not (rect_cpt / "manifest.json").exists():
        run_cpu([
            PY, "-m", "datatools.composition_cpt",
            "--task_dir", str(rect_asym), "--train_bin", str(REPLAY_BIN), "--out_dir", str(rect_cpt),
            "--tokenizer", str(TOK), "--target_tokens", "1048576", "--max_seq_len", "129",
            "--skill_fraction", "0.75", "--probe_tables", "128", "--digits", "2",
            "--seed", "2027", "--holdout_probe_sums",
        ], "build v5_rect_cpt")
    print("[CPU] All Phase 1 datasets built and verified.", flush=True)


def run_gpu_pool(jobs: list[tuple[str, Path, Path, list[str]]], gpus: list[int]):
    """Execute independent GPU jobs across a fixed pool of GPU indices.

    Each job is (name, done_marker, log_path, cmd_without_device).
    """
    pending = [(name, marker, log_path, cmd) for name, marker, log_path, cmd in jobs if not marker.exists()]
    print(f"[GPU POOL {gpus}] {len(pending)}/{len(jobs)} jobs to run ({len(jobs) - len(pending)} cached).", flush=True)
    if not pending:
        return
    gpu_q: queue.Queue[int] = queue.Queue()
    for g in gpus:
        gpu_q.put(g)

    def worker(item):
        name, marker, log_path, cmd = item
        g = gpu_q.get()
        t0 = time.time()
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            full_cmd = [*cmd, "--device", "cuda"]
            env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES=str(g))
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(f"# Command (GPU {g}): {shlex.join(full_cmd)}\n")
                lf.flush()
                subprocess.run(full_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
            if not marker.exists():
                raise RuntimeError(f"Job {name} exited 0 but missing marker {marker}")
            dt = time.time() - t0
            print(f"  [DONE gpu={g} {dt:5.1f}s] {name}", flush=True)
        except Exception as exc:
            dt = time.time() - t0
            print(f"  [FAIL gpu={g} {dt:5.1f}s] {name}: {exc} (see {log_path})", flush=True)
            raise
        finally:
            gpu_q.put(g)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, item) for item in pending]
        for fut in as_completed(futures):
            fut.result()


def run_cpt_and_probes(gpus: list[int]):
    out_sq = Path("results/v5_sq")
    out_rect = Path("results/v5_rect")
    cpt_jobs = []
    probe_jobs = []

    for seed in SEEDS:
        for arm in ("R", "C", "B"):
            d = out_sq / f"seed{seed}" / arm / "cpt"
            cpt_jobs.append((
                f"sq_cpt/s{seed}/{arm}", d / "pretrain_final.pth", d / "train.log",
                [PY, "pretrain.py", "--resume_from", str(BASE_CKPT), "--tokenizer_path", str(TOK),
                 "--data_path", f"datasets/v5_sq_cpt/{arm}.bin", "--dtype", "bfloat16",
                 "--epochs", "1", "--max_seq_len", "129", "--batch_size", "16", "--accumulation_steps", "1",
                 "--learning_rate", "1e-4", "--warmup_ratio", "0.05", "--save_step", "0",
                 "--seed", str(seed), "--save_dir", str(d)],
            ))
            p_out = out_sq / f"seed{seed}" / arm / "skills" / "samples.jsonl"
            probe_jobs.append((
                f"sq_probe/s{seed}/{arm}", Path(str(p_out) + ".summary.json"), p_out.parent / "eval.log",
                [PY, "eval_composition_skills.py", "--tokenizer_path", str(TOK), "--dtype", "bfloat16",
                 "--eval_path", "datasets/v5_sq_cpt/skill_eval.jsonl",
                 "--checkpoint", str(d / "pretrain_final.pth"), "--out", str(p_out), "--max_rows", "64"],
            ))

        for arm in ("C", "R"):
            d = out_rect / f"seed{seed}" / arm / "cpt"
            cpt_jobs.append((
                f"rect_cpt/s{seed}/{arm}", d / "pretrain_final.pth", d / "train.log",
                [PY, "pretrain.py", "--resume_from", str(BASE_CKPT), "--tokenizer_path", str(TOK),
                 "--data_path", f"datasets/v5_rect_cpt/{arm}.bin", "--dtype", "bfloat16",
                 "--epochs", "1", "--max_seq_len", "129", "--batch_size", "16", "--accumulation_steps", "1",
                 "--learning_rate", "1e-4", "--warmup_ratio", "0.05", "--save_step", "0",
                 "--seed", str(seed), "--save_dir", str(d)],
            ))
            p_out = out_rect / f"seed{seed}" / arm / "skills" / "samples.jsonl"
            probe_jobs.append((
                f"rect_probe/s{seed}/{arm}", Path(str(p_out) + ".summary.json"), p_out.parent / "eval.log",
                [PY, "eval_composition_skills.py", "--tokenizer_path", str(TOK), "--dtype", "bfloat16",
                 "--eval_path", "datasets/v5_rect_cpt/skill_eval.jsonl",
                 "--checkpoint", str(d / "pretrain_final.pth"), "--out", str(p_out), "--max_rows", "64"],
            ))

    run_gpu_pool(cpt_jobs, gpus)
    run_gpu_pool(probe_jobs, gpus)


def run_sft_and_step0(gpus: list[int]):
    out_sq = Path("results/v5_sq")
    out_swap = Path("results/v5_sq_swapped")
    out_rect = Path("results/v5_rect")
    sft_jobs = []
    step0_jobs = []

    for seed in SEEDS:
        for arm in ("R", "C", "B"):
            cpt_ckpt = out_sq / f"seed{seed}" / arm / "cpt" / "pretrain_final.pth"
            # Normal 2x2 SFT
            sft_dir = out_sq / f"seed{seed}" / arm / "sft"
            sft_jobs.append((
                f"sq_sft/s{seed}/{arm}", sft_dir / "sft_final.pth", sft_dir / "train.log",
                [PY, "sft.py", "--pretrained_path", str(cpt_ckpt), "--tokenizer_path", str(TOK),
                 "--data_path", "datasets/v5_sq_normal/sft.jsonl", "--dtype", "bfloat16",
                 "--epochs", "1", "--max_steps", "120", "--max_seq_len", "80",
                 "--batch_size", "16", "--accumulation_steps", "2", "--learning_rate", "1e-4",
                 "--warmup_ratio", "0.1", "--save_step", "0", "--seed", str(seed), "--save_dir", str(sft_dir)],
            ))
            s0_dir = out_sq / f"seed{seed}" / arm / "step0_eval"
            step0_jobs.append((
                f"sq_step0/s{seed}/{arm}", s0_dir / "dev_0.jsonl.summary.json", s0_dir / "train.log",
                [PY, "composition_rl.py", "--policy_path", str(sft_dir / "sft_final.pth"),
                 "--tokenizer_path", str(TOK), "--dtype", "bfloat16",
                 "--data_path", "datasets/v5_sq_normal/rl.jsonl",
                 "--val_data_path", "datasets/v5_sq_normal/dev.jsonl",
                 "--rl_steps", "0", "--draws", "8", "--max_new_tokens", "24", "--max_seq_len", "160",
                 "--seed", str(seed), "--save_dir", str(s0_dir)],
            ))

            # Label-swapped 2x2 SFT (Exp 1.1)
            sw_dir = out_swap / f"seed{seed}" / arm / "sft"
            sft_jobs.append((
                f"swap_sft/s{seed}/{arm}", sw_dir / "sft_final.pth", sw_dir / "train.log",
                [PY, "sft.py", "--pretrained_path", str(cpt_ckpt), "--tokenizer_path", str(TOK),
                 "--data_path", "datasets/v5_sq_swapped/sft.jsonl", "--dtype", "bfloat16",
                 "--epochs", "1", "--max_steps", "120", "--max_seq_len", "80",
                 "--batch_size", "16", "--accumulation_steps", "2", "--learning_rate", "1e-4",
                 "--warmup_ratio", "0.1", "--save_step", "0", "--seed", str(seed), "--save_dir", str(sw_dir)],
            ))
            sw0_dir = out_swap / f"seed{seed}" / arm / "step0_eval"
            step0_jobs.append((
                f"swap_step0/s{seed}/{arm}", sw0_dir / "dev_0.jsonl.summary.json", sw0_dir / "train.log",
                [PY, "composition_rl.py", "--policy_path", str(sw_dir / "sft_final.pth"),
                 "--tokenizer_path", str(TOK), "--dtype", "bfloat16",
                 "--data_path", "datasets/v5_sq_swapped/rl.jsonl",
                 "--val_data_path", "datasets/v5_sq_swapped/dev.jsonl",
                 "--rl_steps", "0", "--draws", "8", "--max_new_tokens", "24", "--max_seq_len", "160",
                 "--seed", str(seed), "--save_dir", str(sw0_dir)],
            ))

        # Rectangular Asymmetric SFT (Exp 1.3): base, C, and R arms
        for arm in ("base", "C", "R"):
            init_ckpt = BASE_CKPT if arm == "base" else (out_rect / f"seed{seed}" / arm / "cpt" / "pretrain_final.pth")
            rsft_dir = out_rect / f"seed{seed}" / arm / "sft"
            sft_jobs.append((
                f"rect_sft/s{seed}/{arm}", rsft_dir / "sft_final.pth", rsft_dir / "train.log",
                [PY, "sft.py", "--pretrained_path", str(init_ckpt), "--tokenizer_path", str(TOK),
                 "--data_path", "datasets/v5_rect_asym/sft.jsonl", "--dtype", "bfloat16",
                 "--epochs", "1", "--max_steps", "360", "--max_seq_len", "128",
                 "--batch_size", "16", "--accumulation_steps", "2", "--learning_rate", "1e-4",
                 "--warmup_ratio", "0.1", "--save_step", "0", "--seed", str(seed), "--save_dir", str(rsft_dir)],
            ))
            rs0_dir = out_rect / f"seed{seed}" / arm / "step0_eval"
            step0_jobs.append((
                f"rect_step0/s{seed}/{arm}", rs0_dir / "dev_0.jsonl.summary.json", rs0_dir / "train.log",
                [PY, "composition_rl.py", "--policy_path", str(rsft_dir / "sft_final.pth"),
                 "--tokenizer_path", str(TOK), "--dtype", "bfloat16",
                 "--data_path", "datasets/v5_rect_asym/rl.jsonl",
                 "--val_data_path", "datasets/v5_rect_asym/dev.jsonl",
                 "--rl_steps", "0", "--draws", "8", "--max_new_tokens", "28", "--max_seq_len", "160",
                 "--seed", str(seed), "--save_dir", str(rs0_dir)],
            ))

    run_gpu_pool(sft_jobs, gpus)
    run_gpu_pool(step0_jobs, gpus)


def run_rl_experiments(gpus: list[int]):
    out_sq = Path("results/v5_sq")
    out_swap = Path("results/v5_sq_swapped")
    out_rect = Path("results/v5_rect")
    rl_jobs = []

    # Exp 1.1: Label-swapped joint RL on R, C, B x 3 seeds (80 steps)
    for seed in SEEDS:
        for arm in ("R", "C", "B"):
            sft_ckpt = out_swap / f"seed{seed}" / arm / "sft" / "sft_final.pth"
            d = out_swap / f"seed{seed}" / arm / "joint"
            rl_jobs.append((
                f"swap_rl/s{seed}/{arm}/joint", d / "policy_final.pth", d / "train.log",
                [PY, "composition_rl.py", "--policy_path", str(sft_ckpt), "--tokenizer_path", str(TOK),
                 "--dtype", "bfloat16", "--data_path", "datasets/v5_sq_swapped/rl.jsonl",
                 "--val_data_path", "datasets/v5_sq_swapped/dev.jsonl",
                 "--method", "joint", "--rl_steps", "80", "--val_every", "40",
                 "--batch_size", "8", "--group_size", "8", "--learning_rate", "5e-6",
                 "--draws", "8", "--max_new_tokens", "24", "--max_seq_len", "160",
                 "--skip_initial", "--seed", str(seed), "--save_dir", str(d)],
            ))

    # Exp 1.2: 5-method zero-variance breakthrough on sq_normal (C, R, B x 3 seeds, 120 steps, anneal 50)
    for seed in SEEDS:
        for arm in ("C", "R", "B"):
            sft_ckpt = out_sq / f"seed{seed}" / arm / "sft" / "sft_final.pth"
            for vname, vflags in RL_VARIANTS.items():
                d = out_sq / f"seed{seed}" / arm / vname
                rl_jobs.append((
                    f"sq_rl/s{seed}/{arm}/{vname}", d / "policy_final.pth", d / "train.log",
                    [PY, "composition_rl.py", "--policy_path", str(sft_ckpt), "--tokenizer_path", str(TOK),
                     "--dtype", "bfloat16", "--data_path", "datasets/v5_sq_normal/rl.jsonl",
                     "--val_data_path", "datasets/v5_sq_normal/dev.jsonl",
                     *vflags, "--shaping_weight", "0.6", "--shaping_steps", "50",
                     "--rl_steps", "120", "--val_every", "60",
                     "--batch_size", "8", "--group_size", "8", "--learning_rate", "5e-6",
                     "--draws", "8", "--max_new_tokens", "24", "--max_seq_len", "160",
                     "--skip_initial", "--seed", str(seed), "--save_dir", str(d)],
                ))

    # Exp 1.3: Asymmetric 2x3 RL -> unseen 3x2 compositional generalization (base, C, R x 3 seeds, 150 steps, anneal 60)
    for seed in SEEDS:
        for arm in ("base", "C", "R"):
            sft_ckpt = out_rect / f"seed{seed}" / arm / "sft" / "sft_final.pth"
            for vname, vflags in RL_VARIANTS.items():
                d = out_rect / f"seed{seed}" / arm / vname
                rl_jobs.append((
                    f"rect_rl/s{seed}/{arm}/{vname}", d / "policy_final.pth", d / "train.log",
                    [PY, "composition_rl.py", "--policy_path", str(sft_ckpt), "--tokenizer_path", str(TOK),
                     "--dtype", "bfloat16", "--data_path", "datasets/v5_rect_asym/rl.jsonl",
                     "--val_data_path", "datasets/v5_rect_asym/dev.jsonl",
                     *vflags, "--shaping_weight", "0.6", "--shaping_steps", "60",
                     "--rl_steps", "150", "--val_every", "75",
                     "--batch_size", "8", "--group_size", "8", "--learning_rate", "5e-6",
                     "--draws", "8", "--max_new_tokens", "28", "--max_seq_len", "160",
                     "--skip_initial", "--seed", str(seed), "--save_dir", str(d)],
                ))

    run_gpu_pool(rl_jobs, gpus)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("data", "cpt", "sft", "rl", "all"), default="all")
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    args = p.parse_args()
    if args.stage in ("data", "all"):
        prepare_datasets()
    if args.stage in ("cpt", "all"):
        run_cpt_and_probes(args.gpus)
    if args.stage in ("sft", "all"):
        run_sft_and_step0(args.gpus)
    if args.stage in ("rl", "all"):
        run_rl_experiments(args.gpus)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
