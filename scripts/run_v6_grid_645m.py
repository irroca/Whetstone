"""Stage E: Whetstone-645M Deconfounded Rectangular Grid Composition (2x3 RL -> Unseen 3x2 Transpose).

Tests whether scaling from 99.5M to Whetstone-645M (12.58B trunk) combined with explicit
``rows=H cols=W`` headers (``--explicit_dims``, eliminating the 17-token RoPE length collision)
crosses the 3-addend arithmetic threshold and unlocks compositional generalization to unseen 3x2
transposes under ``joint``, ``split_explore``, and ``split_explore_anneal`` (plus ``--swap_labels``).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import shlex
from statistics import mean
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TRUNK_CKPT = Path("results/midtrain_645m/trunk_24000_weights.pth")
TOK = Path("tokenizer/v1_32k")
SEEDS = (1, 2, 3)

RL_VARIANTS = {
    "joint": ("--method", "joint", "--exec_shaping", "none"),
    "split_explore": ("--method", "split_explore", "--floor", "2", "--exec_shaping", "none"),
    "split_explore_anneal": ("--method", "split_explore", "--floor", "2", "--exec_shaping", "subtotal_anneal"),
}


def run_cpu(cmd: list[str], desc: str) -> None:
    env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    print(f"[CPU] {desc}: {shlex.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def run_gpu_pool(jobs: list[tuple[str, Path, Path, list[str]]], gpus: list[int]) -> None:
    pending = [(n, m, lp, c) for n, m, lp, c in jobs if not m.exists()]
    print(f"[GPU POOL {gpus}] {len(pending)}/{len(jobs)} jobs to run.", flush=True)
    if not pending:
        return
    q: queue.Queue[int] = queue.Queue()
    for g in gpus:
        q.put(g)

    def worker(item):
        name, marker, log_p, cmd = item
        g = q.get()
        t0 = time.time()
        try:
            log_p.parent.mkdir(parents=True, exist_ok=True)
            full_cmd = [*cmd, "--device", "cuda"]
            env = dict(os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES=str(g))
            with log_p.open("a", encoding="utf-8") as lf:
                lf.write(f"# [GPU {g}] {shlex.join(full_cmd)}\n")
                lf.flush()
                subprocess.run(full_cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
            if not marker.exists():
                raise RuntimeError(f"Job {name} missing {marker}")
            print(f"  [DONE gpu={g} {time.time()-t0:5.1f}s] {name}", flush=True)
        finally:
            q.put(g)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futs = [pool.submit(worker, it) for it in pending]
        for f in as_completed(futs):
            f.result()


def summarize_orientations(jsonl_path: Path) -> dict:
    """Split paired dev/test records into seen 2x3 (orientation 0) vs unseen 3x2 (orientation 1)."""
    rows = [json.loads(line) for line in jsonl_path.read_text("utf-8").splitlines() if line.strip()]
    by_ori = {0: [], 1: []}
    for r in rows:
        ori = 0 if len(r["values"]) == 2 else 1
        by_ori[ori].append(r)

    out = {}
    for ori, label in ((0, "seen_2x3"), (1, "unseen_3x2")):
        sub = by_ori[ori]
        if not sub:
            continue
        out[label] = {
            "items": len(sub),
            "p_a": round(mean(r["p_a"] for r in sub), 4),
            "free_verified": round(mean(s["verified"] for r in sub for s in r["samples"]["free"]), 4),
            "free_format_ok": round(mean(s["format_ok"] for r in sub for s in r["samples"]["free"]), 4),
            "A_verified": round(mean(s["verified"] for r in sub for s in r["samples"]["A"]), 4),
            "A_format_ok": round(mean(s["format_ok"] for r in sub for s in r["samples"]["A"]), 4),
            "B_verified": round(mean(s["verified"] for r in sub for s in r["samples"]["B"]), 4),
            "B_format_ok": round(mean(s["format_ok"] for r in sub for s in r["samples"]["B"]), 4),
        }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    args = p.parse_args()

    ds_norm = Path("datasets/v6_rect_645m_deconf")
    if not (ds_norm / "manifest.json").exists():
        run_cpu([
            PY, "composition_tasks.py", "--out_dir", str(ds_norm), "--seed", "2028",
            "--train_families", "grid2", "grid2x3", "grid3", "grid4x2",
            "--rl_families", "grid2x3", "--eval_family", "grid2x3",
            "--explicit_dims",
            "--sft", "16000", "--rl", "20000", "--dev", "256", "--dev_hard", "256",
            "--test", "1000", "--ood", "500",
        ], "build v6_rect_645m_deconf")

    ds_swap = Path("datasets/v6_rect_645m_deconf_swap")
    if not (ds_swap / "manifest.json").exists():
        run_cpu([
            PY, "composition_tasks.py", "--out_dir", str(ds_swap), "--seed", "2028",
            "--train_families", "grid2", "grid2x3", "grid3", "grid4x2",
            "--rl_families", "grid2x3", "--eval_family", "grid2x3",
            "--explicit_dims", "--swap_labels",
            "--sft", "16000", "--rl", "20000", "--dev", "256", "--dev_hard", "256",
            "--test", "1000", "--ood", "500",
        ], "build v6_rect_645m_deconf_swap")

    out_root = Path("results/v6_grid_645m")
    sft_jobs = []
    step0_jobs = []

    for tag, ds in (("normal", ds_norm), ("swapped", ds_swap)):
        for s in SEEDS:
            sft_dir = out_root / tag / f"seed{s}" / "sft"
            sft_jobs.append((
                f"grid645_sft/{tag}/s{s}",
                sft_dir / "sft_final.pth",
                sft_dir / "train.log",
                [PY, "sft.py", "--pretrained_path", str(TRUNK_CKPT), "--tokenizer_path", str(TOK),
                 "--data_path", str(ds / "sft.jsonl"), "--dtype", "bfloat16",
                 "--epochs", "1", "--max_steps", "240", "--max_seq_len", "144",
                 "--batch_size", "16", "--accumulation_steps", "2", "--learning_rate", "5e-5",
                 "--warmup_ratio", "0.1", "--save_step", "0", "--seed", str(s), "--save_dir", str(sft_dir)],
            ))
            s0_dir = out_root / tag / f"seed{s}" / "step0_eval"
            step0_jobs.append((
                f"grid645_step0/{tag}/s{s}",
                s0_dir / "dev_0.jsonl.summary.json",
                s0_dir / "train.log",
                [PY, "composition_rl.py", "--policy_path", str(sft_dir / "sft_final.pth"),
                 "--tokenizer_path", str(TOK), "--dtype", "bfloat16",
                 "--data_path", str(ds / "rl.jsonl"), "--val_data_path", str(ds / "dev.jsonl"),
                 "--rl_steps", "0", "--draws", "8", "--max_new_tokens", "28", "--max_seq_len", "176",
                 "--seed", str(s), "--save_dir", str(s0_dir)],
            ))

    run_gpu_pool(sft_jobs, args.gpus)
    run_gpu_pool(step0_jobs, args.gpus)

    rl_jobs = []
    test_jobs = []
    for s in SEEDS:
        sft_ckpt = out_root / "normal" / f"seed{s}" / "sft" / "sft_final.pth"
        for vname, vflags in RL_VARIANTS.items():
            d = out_root / "normal" / f"seed{s}" / vname
            rl_jobs.append((
                f"grid645_rl/normal/s{s}/{vname}",
                d / "policy_final.pth",
                d / "train.log",
                [PY, "composition_rl.py", "--policy_path", str(sft_ckpt), "--tokenizer_path", str(TOK),
                 "--dtype", "bfloat16", "--data_path", str(ds_norm / "rl.jsonl"),
                 "--val_data_path", str(ds_norm / "dev.jsonl"),
                 *vflags, "--shaping_weight", "0.6", "--shaping_steps", "50",
                 "--rl_steps", "120", "--val_every", "60",
                 "--batch_size", "8", "--group_size", "8", "--learning_rate", "3e-6",
                 "--draws", "8", "--max_new_tokens", "28", "--max_seq_len", "176",
                 "--skip_initial", "--seed", str(s), "--save_dir", str(d)],
            ))
            ft_dir = d / "frozen_test"
            test_jobs.append((
                f"grid645_test/normal/s{s}/{vname}",
                ft_dir / "dev_0.jsonl.summary.json",
                ft_dir / "train.log",
                [PY, "composition_rl.py", "--policy_path", str(d / "policy_final.pth"),
                 "--tokenizer_path", str(TOK), "--dtype", "bfloat16",
                 "--data_path", str(ds_norm / "rl.jsonl"),
                 "--val_data_path", str(ds_norm / "test.jsonl"),
                 "--rl_steps", "0", "--draws", "4", "--max_new_tokens", "28", "--max_seq_len", "176",
                 "--seed", str(s), "--save_dir", str(ft_dir)],
            ))

    run_gpu_pool(rl_jobs, args.gpus)
    run_gpu_pool(test_jobs, args.gpus)

    # Compile Stage E orientation-split summary
    summary = {"step0": {}, "rl_120_dev": {}, "rl_120_frozen_test": {}}
    for tag in ("normal", "swapped"):
        per_s = [summarize_orientations(out_root / tag / f"seed{s}" / "step0_eval" / "dev_0.jsonl") for s in SEEDS]
        summary["step0"][tag] = {
            ori: {k: round(mean(x[ori][k] for x in per_s), 4) for k in per_s[0][ori] if k != "items"}
            for ori in ("seen_2x3", "unseen_3x2")
        }
    for vname in RL_VARIANTS:
        dev_s = [summarize_orientations(out_root / "normal" / f"seed{s}" / vname / "dev_120.jsonl") for s in SEEDS]
        tst_s = [summarize_orientations(out_root / "normal" / f"seed{s}" / vname / "frozen_test" / "dev_0.jsonl") for s in SEEDS]
        summary["rl_120_dev"][vname] = {
            ori: {k: round(mean(x[ori][k] for x in dev_s), 4) for k in dev_s[0][ori] if k != "items"}
            for ori in ("seen_2x3", "unseen_3x2")
        }
        summary["rl_120_frozen_test"][vname] = {
            ori: {k: round(mean(x[ori][k] for x in tst_s), 4) for k in tst_s[0][ori] if k != "items"}
            for ori in ("seen_2x3", "unseen_3x2")
        }

    out_json = Path("records/v6_unified/whetstone_645m_deconf_grid_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print("Saved Stage E summary to", out_json)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
