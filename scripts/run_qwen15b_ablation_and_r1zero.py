"""4-GPU parallel runner for Qwen2.5-1.5B component ablations (2b) and R1-Zero base RLVR (2c).

Matches the exact hyperparameters of the existing 3-seed Qwen2.5-1.5B runs:
  rl_steps=60, lr=5e-6, batch_size=8, micro_batch_size=8, group_size=8,
  floor=2, shaping_weight=0.5, shaping_steps=25, max_new_tokens=160,
  eval_items=90, eval_draws=8.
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


def run_gpu_pool(jobs: list[tuple[str, Path, Path, list[str]]], gpus: list[int]) -> None:
    pending = [(n, m, lp, c) for n, m, lp, c in jobs if not m.exists()]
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
                CUDA_VISIBLE_DEVICES=str(g),
            )
            with log_p.open("a", encoding="utf-8") as lf:
                lf.write(f"# [GPU {g}] {shlex.join(cmd)}\n")
                lf.flush()
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
            if not marker.exists():
                raise RuntimeError(f"Job {name} exited 0 without creating {marker}")
            print(f"  [DONE gpu={g} {time.time() - t0:6.1f}s] {name}", flush=True)
        except Exception as exc:
            print(f"  [FAIL gpu={g} {time.time() - t0:6.1f}s] {name}: {exc} (log: {log_p})", flush=True)
            raise
        finally:
            gpu_q.put(g)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futs = [pool.submit(worker, it) for it in pending]
        for f in as_completed(futs):
            f.result()


def _rl_cmd(policy_path: Path, save_dir: Path, method: str, seed: int, floor: int = 2) -> list[str]:
    return [
        PY, "scripts/qwen_code_rlvr.py", "rl",
        "--policy_path", str(policy_path),
        "--data_dir", "datasets/pyfunc_compose_v5",
        "--save_dir", str(save_dir),
        "--method", method,
        "--seed", str(seed),
        "--lr", "5e-6",
        "--rl_steps", "60",
        "--batch_size", "8",
        "--micro_batch_size", "8",
        "--group_size", "8",
        "--floor", str(floor),
        "--shaping_weight", "0.5",
        "--shaping_steps", "25",
        "--max_new_tokens", "160",
        "--eval_items", "90",
        "--eval_draws", "8",
    ]


def build_jobs(include_ablation: bool = True, include_r1zero: bool = True) -> list[tuple[str, Path, Path, list[str]]]:
    q15_root = ROOT / "results/v5_qwen_code"
    q15_base = ROOT / ".hf-cache/Qwen2.5-1.5B"
    jobs: list[tuple[str, Path, Path, list[str]]] = []

    # LPT ordering: launch longest quota-enabled jobs first to minimize tail latency across 4 GPUs.
    if include_r1zero:
        for s in SEEDS:
            save_dir = q15_root / f"rl_base_s{s}" / "strategy_split_anneal"
            jobs.append((
                f"r1zero/s{s}/strategy_split_anneal",
                save_dir / "final_eval.json",
                save_dir / "rl.log",
                _rl_cmd(q15_base, save_dir, "strategy_split_anneal", s, floor=2),
            ))
    if include_ablation:
        for s in SEEDS:
            sft_dir = q15_root / f"light_biased_sft_s{s}"
            save_dir = q15_root / f"rl_light_biased_s{s}" / "strategy_split_only"
            jobs.append((
                f"ablation/s{s}/strategy_split_only",
                save_dir / "final_eval.json",
                save_dir / "rl.log",
                _rl_cmd(sft_dir, save_dir, "strategy_split_only", s, floor=2),
            ))
        for s in SEEDS:
            sft_dir = q15_root / f"light_biased_sft_s{s}"
            save_dir = q15_root / f"rl_light_biased_s{s}" / "strategy_split_no_quota_anneal"
            jobs.append((
                f"ablation/s{s}/strategy_split_no_quota_anneal",
                save_dir / "final_eval.json",
                save_dir / "rl.log",
                _rl_cmd(sft_dir, save_dir, "strategy_split_no_quota_anneal", s, floor=0),
            ))
        for s in SEEDS:
            sft_dir = q15_root / f"light_biased_sft_s{s}"
            save_dir = q15_root / f"rl_light_biased_s{s}" / "grpo_joint_anneal"
            jobs.append((
                f"ablation/s{s}/grpo_joint_anneal",
                save_dir / "final_eval.json",
                save_dir / "rl.log",
                _rl_cmd(sft_dir, save_dir, "grpo_joint_anneal", s, floor=0),
            ))
    if include_r1zero:
        for s in SEEDS:
            for m in ("grpo_dapo", "grpo_joint"):
                save_dir = q15_root / f"rl_base_s{s}" / m
                jobs.append((
                    f"r1zero/s{s}/{m}",
                    save_dir / "final_eval.json",
                    save_dir / "rl.log",
                    _rl_cmd(q15_base, save_dir, m, s, floor=0),
                ))
    return jobs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--skip_ablation", action="store_true")
    p.add_argument("--skip_r1zero", action="store_true")
    args = p.parse_args()

    t0 = time.time()
    jobs = build_jobs(include_ablation=not args.skip_ablation, include_r1zero=not args.skip_r1zero)
    run_gpu_pool(jobs, args.gpus)
    print(f"[ALL DONE] Completed in {time.time() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
