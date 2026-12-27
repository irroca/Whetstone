"""Independently reproduce each dev seed and the same-checkpoint resampling control."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))
from records.v3_pilot.rl.summarize import summarize


def replicate(samples=2000):
    result = []
    phases = ("0", "100", "300", "600", "600_repeat")
    for seed in (1, 2, 3):
        folder = ROOT if seed == 1 else ROOT / f"seed{seed}"
        report = summarize(folder, phases=phases, samples=samples, seed=seed)
        traj, comp = report["trajectory"], report["comparisons"]
        logs = [json.loads(l) for l in (folder / "grpo_metrics.jsonl").read_text().splitlines()]
        assert all(x["informative_groups"] == 16*(1-x["silent_group_frac"]) for x in logs)
        result.append(dict(seed=seed, sample_hashes={
            p: json.loads((folder / f"step{p}.jsonl.summary.json").read_text())["samples_sha256"]
            for p in phases}, costs=report["costs"], trajectory=traj,
            free600=traj["600"]["free_sampled"], fine_share100=traj["100"]["fine_share"],
            informative_first100=sum(x["informative_groups"] for x in logs[:100])/1600,
            informative_last100=sum(x["informative_groups"] for x in logs[-100:])/1600,
            early=comp["0_to_100"], late=comp["100_to_600"], full=comp["0_to_600"],
            null=comp["600_to_600_repeat"], bootstrap=report["bootstrap"]))
    return result


if __name__ == "__main__":
    print(json.dumps(replicate(), indent=2))
