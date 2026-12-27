"""Regrade the archived mixed-SFT pilot and compute paired development statistics.

Run from the repository root with python records/v3_pilot/summarize.py.
No weights, generated evaluation files, accelerators or network are required.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envs import Task
from eval_plans import diagnose, metrics, operands
from plan_tasks import PLANS, prefix, sha256


def paired(left, right):
    """Two-sided exact McNemar test, with a signed difference over all questions."""
    joint = Counter(zip(left, right, strict=True))
    wins, losses = joint[1, 0], joint[0, 1]
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return dict(wins=wins, losses=losses, both=joint[1, 1], neither=joint[0, 0],
                difference=(wins - losses) / len(left), p_exact=min(1.0, 2 * tail))


def bootstrap(differences, *, samples, seed):
    """Each row contains all paired differences for one development question."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 2 or not values.size or samples <= 0:
        raise ValueError("expected nonempty questions, draws and bootstrap samples")
    per_item = values.mean(axis=1)
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for i in range(0, samples, 256):
        batch = means[i:i + 256]
        batch[:] = rng.choice(per_item, size=(len(batch), len(per_item))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def _read(root, name, manifest, draws, temperature):
    path = root / f"dev_{name}.jsonl"
    meta = json.loads((root / (path.name + ".summary.json")).read_text("utf-8"))
    if sha256(path) != meta["samples_sha256"]:
        raise ValueError(f"{path}: checksum mismatch")
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    if (len(rows) != meta["items"] or len({r["item"] for r in rows}) != manifest["sizes"]["dev"]
            or meta["items"] != manifest["sizes"]["dev"] or meta["eval_sha256"] != manifest["files"]["dev.jsonl"]
            or meta["draws"] != draws or meta["temperature"] != temperature):
        raise ValueError(f"{path}: invalid dev sample size, split or decoding settings")
    for row in rows:
        task = Task(row["item"], row["answer"])
        _, _, b = operands(task)
        if row["seed"] != meta["seed"] or row["prefixes"] != {p: prefix(b, p) for p in PLANS}:
            raise ValueError(f"{task.question}: unexpected seed or prefix")
        for mode in (*PLANS, "free"):
            outputs = [row["free"]] if mode == "free" else row["samples"][mode]
            if mode != "free" and (len(outputs) != draws or row[mode] != [int(s["success"]) for s in outputs]):
                raise ValueError(f"{task.question}: invalid outcome array")
            for s in outputs:
                if (not s["completion"].startswith(row["prefixes"].get(mode, ""))
                        or s["generated_tokens"] + s["prefix_tokens"] > meta["max_new_tokens"]):
                    raise ValueError(f"{task.question}: prefix or token budget inconsistent")
                result = diagnose(task, s["completion"], mode, s["eos"])
                if any(s[k] != value for k, value in result.items()):
                    raise ValueError(f"{task.question}: archived label disagrees with text")
    if metrics(rows) != meta["metrics"]:
        raise ValueError(f"{path}: inconsistent aggregate metrics")
    return rows, meta


def summarize(root, *, samples=10_000, seed=2026):
    manifest = json.loads((root / "arith_manifest.json").read_text("utf-8"))
    greedy, gm = _read(root, "greedy", manifest, 1, 0)
    sampled, sm = _read(root, "pilot", manifest, 4, 1)
    for key in ("seed", "checkpoint_sha256", "prompts_sha256", "tokenizer_sha256", "device", "dtype",
                "max_rows", "max_new_tokens", "top_p"):
        if gm[key] != sm[key]:
            raise ValueError(f"unpaired metadata field {key}")
    if any((a["item"], a["answer"], a["free"]) != (b["item"], b["answer"], b["free"])
           for a, b in zip(greedy, sampled, strict=True)):
        raise ValueError("unpaired questions or different free greedy runs")
    sft = json.loads((root / "sft_summary.json").read_text("utf-8"))
    logs = [json.loads(line) for line in (root / "sft_metrics.jsonl").read_text("utf-8").splitlines()]
    if (sft["status"] != "completed" or logs[-1]["step"] != sft["steps"] or logs[-1]["tokens"] != sft["tokens"]
            or len(logs) != sft["logged_points"] or logs[-1]["loss"] != sft["last"]["loss"]):
        raise ValueError("SFT training summary disagrees with logs")

    n = len(greedy)
    scores = {p: [r[p][0] for r in greedy] for p in PLANS}
    scores["free"] = [int(r["free"]["success"]) for r in greedy]
    comparisons = {}
    for x, y in (("fine", "coarse"), ("fine", "free"), ("coarse", "free")):
        result = paired(scores[x], scores[y])
        result["ci95"] = bootstrap([[a - b] for a, b in zip(scores[x], scores[y])], samples=samples, seed=seed)
        comparisons[f"{x}_minus_{y}"] = result
    successes = {k: sum(v) for k, v in scores.items()}
    oracle = n - comparisons["fine_minus_coarse"]["neither"]
    selected = Counter(r["free"]["selected"] for r in greedy)
    examples, mismatches = {}, []
    same_success = replay_correct = 0
    for r in greedy:
        forced = {p: r["samples"][p][0] for p in PLANS}
        chosen = forced[r["free"]["selected"]]
        replay_correct += chosen["success"]
        same_success += chosen["success"] == r["free"]["success"]
        example = {"item": r["item"], "answer": r["answer"], "free": r["free"]["completion"],
                   **{p: forced[p]["completion"] for p in PLANS}}
        if chosen["completion"] != r["free"]["completion"]:
            mismatches.append(r["item"])
            examples.setdefault("replay_mismatch", example)
        if r["fine"][0] != r["coarse"][0]:
            examples.setdefault("fine_only" if r["fine"][0] else "coarse_only", example)

    diffs = np.array([r["fine"] for r in sampled]) - np.array([r["coarse"] for r in sampled])
    totals = diffs.sum(axis=1)
    outcomes = {p: [s for r in sampled for s in r["samples"][p]] for p in PLANS}
    counts = {key: {p: sum(s[key] for s in outcomes[p]) for p in PLANS}
              for key in ("success", "adherent", "verified", "eos")}
    return {
        "questions": n, "checkpoint_sha256": gm["checkpoint_sha256"],
        "sft": {"steps": sft["steps"], "tokens": sft["tokens"], "last_loss": sft["last"]["loss"]},
        "bootstrap": {"unit": "paired_question", "samples": samples, "seed": seed},
        "greedy": {"successes": successes, "selected": selected, "paired": comparisons,
                   "oracle_correct": oracle, "oracle_over_fixed_fine": (oracle - successes["fine"]) / n,
                   "oracle_over_free": (oracle - successes["free"]) / n, "metrics": gm["metrics"]},
        "replay": {"same_text": n - len(mismatches), "same_success": same_success,
                   "chosen_prefix_correct": replay_correct, "different_items": mismatches},
        "sampled": {"draws_per_plan": n * sm["draws"], "successes": counts.pop("success"), **counts,
                    "fine_minus_coarse": float(diffs.mean()), "ci95": bootstrap(diffs, samples=samples, seed=seed),
                    "question_counts": {"fine_higher": int((totals > 0).sum()),
                                        "coarse_higher": int((totals < 0).sum()), "tied": int((totals == 0).sum())}},
        "examples": examples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    print(json.dumps(summarize(args.dir, samples=args.samples, seed=args.seed), ensure_ascii=False, indent=2))
