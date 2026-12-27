"""Recompute the single-seed dev trajectory and paired diagnostics without any GPU."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from compare_plans import compare
from plan_decomposition import decompose
from plan_tasks import sha256


def _stage(folder, temp, phase, seed=1):
    name = f"step{phase}.jsonl"
    path = temp / name
    path.write_bytes(gzip.decompress((folder / (name + ".gz")).read_bytes()))
    sidecar = folder / (name + ".summary.json")
    (temp / sidecar.name).write_bytes(sidecar.read_bytes())
    meta = json.loads(sidecar.read_text())
    manifest = json.loads((HERE.parent / "arith_manifest.json").read_text())
    if (sha256(path) != meta["samples_sha256"] or meta["eval_sha256"] != manifest["files"]["dev.jsonl"]
            or not meta["sample_free"] or (meta["seed"], meta["items"], meta["draws"]) != (seed, 256, 16)):
        raise ValueError(f"sample or dev split mismatch for {phase}")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    n = len(rows)
    result = {"free": sum(r["free"]["success"] for r in rows) / n}
    for key, mode in (("free_sampled", "free"), ("coarse", "coarse"), ("fine", "fine")):
        draws = [s for row in rows for s in row["samples"][mode]]
        result[key] = sum(s["success"] for s in draws) / len(draws)
        if mode == "free":
            result["fine_share"] = sum(s["selected"] == "fine" for s in draws) / len(draws)
            result["pass@16"] = sum(any(s["success"] for s in r["samples"]["free"]) for r in rows) / n
    if (any(result[k] != meta["metrics"][k]["success"] for k in ("free", "free_sampled", "coarse", "fine"))
            or result["fine_share"] != meta["metrics"]["free_sampled"]["selected"]["fine"]):
        raise ValueError(f"summary does not match {phase} samples")
    return path, result, meta["checkpoint_sha256"]


def summarize(folder=HERE, *, phases=("0", "100", "300", "600"), samples=2000, seed=1):
    logs = [json.loads(line) for line in (folder / "grpo_metrics.jsonl").read_text().splitlines()]
    train = json.loads((folder / "grpo_summary.json").read_text())
    if [r["step"] for r in logs] != list(range(1, 601)) or train["status"] != "completed" or train["steps"] != 600:
        raise ValueError("incomplete rollout history")
    costs = {k: sum(r[k] for r in logs) for k in
             ("sampled_tokens", "updated_tokens", "optimizer_steps", "informative_groups")}
    if costs["sampled_tokens"] != train["tokens"] or any(
        r["updated_tokens"] != r["informative_tokens"] or r["groups_used"] != r["informative_groups"]
        or r["optimizer_steps"] != int(r["groups_used"] > 0) for r in logs
    ):
        raise ValueError("inconsistent rollout costs or ineffective updates")
    comparisons, trajectory, paths, checkpoints = {}, {}, {}, {}
    with TemporaryDirectory() as tmp:
        for phase in phases:
            paths[phase], trajectory[phase], checkpoints[phase] = _stage(folder, Path(tmp), phase, seed)
        if "600_repeat" in phases and checkpoints["600"] != checkpoints["600_repeat"]:
            raise ValueError("null must reuse the final checkpoint")
        for a, b in (("0", "100"), ("100", "300"), ("300", "600"), ("0", "600"),
                     ("100", "600"), ("600", "600_repeat")):
            if a not in paths or b not in paths:
                continue
            change = decompose(paths[a], paths[b], bootstrap_samples=samples)
            refresh = compare(paths[a], paths[b], bootstrap_samples=samples)
            result = {"significant_reversals": refresh["reversals"]["count_at_0.05"]}
            for report, keys in (
                (change, ("free_change", "selection", "execution", "residual", "late_free_minus_fine",
                          "early_uncovered", "late_uncovered")),
                (refresh, ("late_gain", "symmetric_gain", "late_vs_fine", "naive_strict_flip")),
            ):
                for k in keys:
                    result[k] = {"mean": report["metrics"][k], "ci95": report["metrics_ci95"][k],
                                 "verified_mean": report["verified"]["metrics"][k]}
            comparisons[f"{a}_to_{b}"] = result
    return {"costs": costs, "trajectory": trajectory, "comparisons": comparisons,
            "bootstrap": {"unit": "paired question", "samples": samples, "seed": 2026}}


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
