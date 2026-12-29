"""4-GPU parallel orchestrator for Stage C (Whetstone-645M 3-branch RLVR) and Stage D (Qwen2.5-3B RLVR).

Executes independent single-GPU SFT, evaluation, rollout benchmark, and 3-seed RLVR jobs across
``CUDA_VISIBLE_DEVICES=0..3`` using ``/opt/conda/envs/mc-search-r1/bin/python``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import queue
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONDA_PY = "/opt/conda/envs/mc-search-r1/bin/python"
PY = CONDA_PY if os.path.exists(CONDA_PY) else sys.executable
SEEDS = (1, 2, 3)
METHODS = ("grpo_joint", "grpo_dapo", "strategy_split_anneal")


def run_gpu_pool(jobs: list[tuple[str, Path, Path, list[str]]], gpus: list[int]) -> None:
    pending = [(name, marker, log_p, cmd) for name, marker, log_p, cmd in jobs if not marker.exists()]
    print(f"[GPU POOL {gpus}] {len(pending)}/{len(jobs)} jobs to run ({len(jobs) - len(pending)} cached).", flush=True)
    if not pending:
        return
    gpu_q: queue.Queue[int] = queue.Queue()
    for g in gpus:
        gpu_q.put(g)

    def worker(item):
        name, marker, log_p, cmd = item
        g = gpu_q.get()
        t0 = time.time()
        try:
            log_p.parent.mkdir(parents=True, exist_ok=True)
            env = dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                VLLM_USE_V1="1",
                CUDA_VISIBLE_DEVICES=str(g),
            )
            with log_p.open("a", encoding="utf-8") as lf:
                lf.write(f"# [GPU {g}] {shlex.join(cmd)}\n")
                lf.flush()
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
            if not marker.exists():
                raise RuntimeError(f"Job {name} exited 0 without creating {marker}")
            print(f"  [DONE gpu={g} {time.time()-t0:6.1f}s] {name}", flush=True)
        except Exception as exc:
            print(f"  [FAIL gpu={g} {time.time()-t0:6.1f}s] {name}: {exc} (log: {log_p})", flush=True)
            raise
        finally:
            gpu_q.put(g)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futs = [pool.submit(worker, it) for it in pending]
        for f in as_completed(futs):
            f.result()


def run_stage_c_645m(gpus: list[int], sft_steps: int = 10, sft_lr: float = 3e-5, rl_steps: int = 60) -> None:
    """Stage C:
      1) Causal mid-training audit: identical symmetric 50/50 SFT (10 steps, lr=3e-5) across all 3 mid-trained 645M branches x 3 seeds.
      2) Matched cross-scale protocol: 12-step biased SFT (85I/15F, lr=3.5e-5) on iter_bias x 3 seeds (matching Qwen2.5-1.5B & 3B).
      3) Bidirectional 3-seed RLVR:
         - iter_biased12 (F-minority ~12%): grpo_joint, grpo_dapo, strategy_split_anneal
         - func_bias symmetric SFT (I-minority ~4.4%): grpo_joint, grpo_dapo, strategy_split_anneal
         - iter_bias symmetric SFT & bal symmetric SFT controls: grpo_joint, strategy_split_anneal
    """
    out_root = ROOT / "results/v6_645m_code"
    rec_root = ROOT / "records/v6_unified"
    rec_root.mkdir(parents=True, exist_ok=True)

    sft_jobs = []
    eval_jobs = []
    # 1a) Symmetric 50/50 SFT across all 3 mid-trained branches
    for arm in ("bal", "iter_bias", "func_bias"):
        hf_base = ROOT / f"results/hf_whetstone_645m_{arm}"
        if not (hf_base / "config.json").exists():
            raise FileNotFoundError(f"Missing exported HF model {hf_base}; finish Stage B first")
        for s in SEEDS:
            sft_dir = out_root / f"sft_{arm}_s{s}"
            sft_jobs.append((
                f"645m_sft/{arm}/s{s}",
                sft_dir / "config.json",
                sft_dir / "sft.log",
                [PY, "scripts/qwen_code_rlvr.py", "sft",
                 "--model_path", str(hf_base),
                 "--data_dir", "datasets/pyfunc_compose_v5_bal",
                 "--save_dir", str(sft_dir),
                 "--seed", str(s),
                 "--lr", str(sft_lr),
                 "--max_steps", str(sft_steps)],
            ))
            ev_json = rec_root / f"whetstone_645m_{arm}_sft_s{s}_eval.json"
            eval_jobs.append((
                f"645m_sft_eval/{arm}/s{s}",
                ev_json,
                out_root / f"logs/eval_sft_{arm}_s{s}.log",
                [PY, "scripts/qwen_code_rlvr.py", "eval",
                 "--policy_path", str(sft_dir),
                 "--data_dir", "datasets/pyfunc_compose_v5",
                 "--out_json", str(ev_json),
                 "--seed", str(s)],
            ))

    # 1b) Matched 12-step biased SFT (85I/15F) on iter_bias (matching Qwen2.5-1.5B / 3B cross-scale protocol)
    hf_iter = ROOT / "results/hf_whetstone_645m_iter_bias"
    for s in SEEDS:
        sft_dir = out_root / f"sft_iter_biased12_s{s}"
        sft_jobs.append((
            f"645m_sft/iter_biased12/s{s}",
            sft_dir / "config.json",
            sft_dir / "sft.log",
            [PY, "scripts/qwen_code_rlvr.py", "sft",
             "--model_path", str(hf_iter),
             "--data_dir", "datasets/pyfunc_compose_v5",
             "--save_dir", str(sft_dir),
             "--seed", str(s),
             "--lr", "3.5e-5",
             "--max_steps", "12"],
        ))
        ev_json = rec_root / f"whetstone_645m_iter_biased12_sft_s{s}_eval.json"
        eval_jobs.append((
            f"645m_sft_eval/iter_biased12/s{s}",
            ev_json,
            out_root / f"logs/eval_sft_iter_biased12_s{s}.log",
            [PY, "scripts/qwen_code_rlvr.py", "eval",
             "--policy_path", str(sft_dir),
             "--data_dir", "datasets/pyfunc_compose_v5",
             "--out_json", str(ev_json),
             "--seed", str(s)],
        ))

    run_gpu_pool(sft_jobs, gpus)
    run_gpu_pool(eval_jobs, gpus)

    # 2) 3-seed RLVR across both collapse directions + controls
    rl_jobs = []
    arm_methods = {
        "iter_biased12": METHODS,  # Direction 1: F-minority (~12% F / 87% I), cross-scale matched with Qwen2.5
        "func_bias": METHODS,      # Direction 2: I-minority (~4.4% I / 95% F), pure mid-training reverse bias
        "iter_bias": ("grpo_joint", "strategy_split_anneal"),
        "bal": ("grpo_joint", "strategy_split_anneal"),
    }
    for arm, methods in arm_methods.items():
        for s in SEEDS:
            sft_dir = out_root / f"sft_{arm}_s{s}"
            for m in methods:
                rl_dir = out_root / f"rl_{arm}_s{s}" / m
                rl_jobs.append((
                    f"645m_rl/{arm}/s{s}/{m}",
                    rl_dir / "final_eval.json",
                    rl_dir / "rl.log",
                    [PY, "scripts/qwen_code_rlvr.py", "rl",
                     "--policy_path", str(sft_dir),
                     "--data_dir", "datasets/pyfunc_compose_v5",
                     "--save_dir", str(rl_dir),
                     "--method", m,
                     "--seed", str(s),
                     "--lr", "5e-6",
                     "--rl_steps", str(rl_steps),
                     "--shaping_steps", str(max(1, rl_steps * 2 // 5))],
                ))
    run_gpu_pool(rl_jobs, gpus)


def run_stage_d_qwen3b(gpus: list[int], rl_steps: int = 75) -> None:
    """Stage D: Qwen2.5-3B Base zero-shot, rollout bench, light SFT, and 3-seed RLVR."""
    qwen3b = ROOT / ".hf-cache/Qwen2.5-3B"
    if not (qwen3b / "config.json").exists():
        raise FileNotFoundError(f"Missing {qwen3b}/config.json")

    out_root = ROOT / "results/v6_qwen3b_code"
    rec_root = ROOT / "records/v6_unified"
    rec_root.mkdir(parents=True, exist_ok=True)

    # 1) Zero-shot + rollout benchmark + 3-seed light_biased & light_bal SFT
    prep_jobs = [
        (
            "qwen3b/zeroshot",
            rec_root / "qwen25_3b_zeroshot.json",
            out_root / "logs/zeroshot.log",
            [PY, "scripts/qwen_code_rlvr.py", "eval",
             "--policy_path", str(qwen3b),
             "--data_dir", "datasets/pyfunc_compose_v5",
             "--out_json", str(rec_root / "qwen25_3b_zeroshot.json"),
             "--seed", "1"],
        ),
        (
            "qwen3b/rollout_bench",
            rec_root / "qwen25_3b_rollout_bench.json",
            out_root / "logs/rollout_bench.log",
            [PY, "scripts/qwen_code_rlvr.py", "bench_rollout",
             "--model_path", str(qwen3b),
             "--data_dir", "datasets/pyfunc_compose_v5",
             "--out_json", str(rec_root / "qwen25_3b_rollout_bench.json"),
             "--engine", "both"],
        ),
    ]
    eval_sft_jobs = []
    for tag, ds_dir in (("biased", "datasets/pyfunc_compose_v5"), ("bal", "datasets/pyfunc_compose_v5_bal")):
        for s in SEEDS:
            sft_dir = out_root / f"light_{tag}_sft_s{s}"
            prep_jobs.append((
                f"qwen3b_sft/{tag}/s{s}",
                sft_dir / "config.json",
                sft_dir / "sft.log",
                [PY, "scripts/qwen_code_rlvr.py", "sft",
                 "--model_path", str(qwen3b),
                 "--data_dir", ds_dir,
                 "--save_dir", str(sft_dir),
                 "--seed", str(s),
                 "--lr", "1.5e-5",
                 "--max_steps", "12"],
            ))
            ev_json = rec_root / f"qwen25_3b_light_{tag}_sft_s{s}_eval.json"
            eval_sft_jobs.append((
                f"qwen3b_sft_eval/{tag}/s{s}",
                ev_json,
                out_root / f"logs/eval_sft_{tag}_s{s}.log",
                [PY, "scripts/qwen_code_rlvr.py", "eval",
                 "--policy_path", str(sft_dir),
                 "--data_dir", "datasets/pyfunc_compose_v5",
                 "--out_json", str(ev_json),
                 "--seed", str(s)],
            ))

    run_gpu_pool(prep_jobs, gpus)
    run_gpu_pool(eval_sft_jobs, gpus)

    # 2) 3-seed RLVR on Qwen2.5-3B (biased -> joint, dapo, strategy_split_anneal; bal -> joint)
    rl_jobs = []
    for s in SEEDS:
        biased_sft = out_root / f"light_biased_sft_s{s}"
        for m in METHODS:
            rl_dir = out_root / f"rl_light_biased_s{s}" / m
            rl_jobs.append((
                f"qwen3b_rl/biased/s{s}/{m}",
                rl_dir / "final_eval.json",
                rl_dir / "rl.log",
                [PY, "scripts/qwen_code_rlvr.py", "rl",
                 "--policy_path", str(biased_sft),
                 "--data_dir", "datasets/pyfunc_compose_v5",
                 "--save_dir", str(rl_dir),
                 "--method", m,
                 "--seed", str(s),
                 "--lr", "3e-6",
                 "--micro_batch_size", "2",
                 "--rl_steps", str(rl_steps),
                 "--shaping_steps", str(max(1, rl_steps * 2 // 5))],
            ))
        bal_sft = out_root / f"light_bal_sft_s{s}"
        bal_rl_dir = out_root / f"rl_light_bal_s{s}" / "grpo_joint"
        rl_jobs.append((
            f"qwen3b_rl/bal/s{s}/grpo_joint",
            bal_rl_dir / "final_eval.json",
            bal_rl_dir / "rl.log",
            [PY, "scripts/qwen_code_rlvr.py", "rl",
             "--policy_path", str(bal_sft),
             "--data_dir", "datasets/pyfunc_compose_v5",
             "--save_dir", str(bal_rl_dir),
             "--method", "grpo_joint",
             "--seed", str(s),
             "--lr", "3e-6",
             "--micro_batch_size", "2",
             "--rl_steps", str(rl_steps)],
        ))
    run_gpu_pool(rl_jobs, gpus)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=("c_645m", "d_qwen3b", "both"), required=True)
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--sft_steps_645m", type=int, default=10)
    p.add_argument("--sft_lr_645m", type=float, default=3e-5)
    p.add_argument("--rl_steps_645m", type=int, default=60)
    p.add_argument("--rl_steps_3b", type=int, default=75)
    args = p.parse_args()

    if args.stage in ("c_645m", "both"):
        run_stage_c_645m(args.gpus, sft_steps=args.sft_steps_645m, sft_lr=args.sft_lr_645m, rl_steps=args.rl_steps_645m)
    if args.stage in ("d_qwen3b", "both"):
        run_stage_d_qwen3b(args.gpus, rl_steps=args.rl_steps_3b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
