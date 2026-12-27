"""Queue the matched 645M development study after formal pretraining.

Print the conditional protocol unless --run is supplied. Never start the
post-training comparison when the directional manipulation failed. Keep all
three seeds, including weak seeds, together in the decision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from composition_contrasts import skill_contrast
from plan_tasks import sha256
from scripts import composition_study as study

OUT = Path("results/confirm_composition_645m")
SEEDS = (1, 2, 3)
COMMON = [
    "--device", "cuda", "--out_dir", str(OUT), "--task_dir", "datasets/rect_v4",
    "--cpt_dir", "datasets/rect_cpt_v4", "--train_families", "grid2", "grid2x3",
    "--eval_family", "grid2x3", "--hard_families", "grid2", "grid2_3d", "grid3", "stores", "products",
    "--sft", "18000", "--digits", "2", "--holdout_probe_sums", "--target_tokens", "20000000",
    "--skill_fraction", ".1", "--probe_tables", "128", "--cpt_lr", "5e-5",
    "--cpt_batch_size", "2", "--cpt_accumulation", "2", "--sft_lr", "5e-5",
    "--rl_steps", "300", "--val_every", "100", "--draws", "8", "--micro_batch_size", "8",
    "--max_rows", "32", "--max_seq_len", "160", "--max_new_tokens", "24",
]
PRIMARY = ["--arms", "R", "C", "B", "--seeds", *map(str, SEEDS)]
PROBES = [PRIMARY + ["--through", "skills"],
          ["--arms","N","XR","XC","J","--seeds","1","--through","skills"]]
TRAIN = PRIMARY + ["--start","sft","--through","rl","--methods",*study.METHODS]


def gate(gains):
    """Gains are R over C on rows and C over R on columns, in fractions."""
    if len(gains) != len(SEEDS):
        raise ValueError("all three manipulation seeds required")
    return all(min(direction) > 0 and mean(direction) >= .05 for direction in zip(*gains, strict=True))


def measure():
    gains = []
    for seed in SEEDS:
        rows, scores = {}, {}
        for arm in ("R", "C"):
            folder = OUT/f"seed{seed}"/arm/"skills"
            path = folder/"samples.jsonl"
            meta = json.loads((folder/"samples.jsonl.summary.json").read_text())
            if sha256(path) != meta["samples_sha256"] or meta["coverage"] != 1:
                raise ValueError("incomplete skill probe or checksum mismatch")
            rows[arm] = list(map(json.loads, path.read_bytes().splitlines()))
            for axis in ("row", "column"):
                scores[arm,axis] = mean(x["success"] for x in rows[arm]
                                        if x["kind"] == "sum" and x["axis"] == axis)
        contrast = skill_contrast(rows["R"], rows["C"], "sum")
        if contrast["pairs"] != 64:
            raise ValueError("expected 64 matched probe pairs")
        gains.append((scores["R","row"] - scores["C","row"],
                      scores["C","column"] - scores["R","column"]))
    return gains


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if not args.run:
        for stage in [*PROBES, TRAIN]:
            cmd = COMMON + stage
            study.parse_args(cmd)
            print("conditional" if stage == TRAIN else "probe", shlex.join(cmd))
        return 0
    for probe in PROBES:
        study.main([*COMMON, *probe, "--run"])
    gains = measure()
    decision = dict(seeds=SEEDS, row_R_minus_C_column_C_minus_R=gains, proceed=gate(gains),
                    rule="Both directions positive in each seed and each direction averages >= 0.05")
    OUT.mkdir(parents=True, exist_ok=True)
    study.queue.write(OUT/"decision.json", decision)
    print(json.dumps(decision), flush=True)
    if decision["proceed"]:
        study.main([*COMMON, *TRAIN, "--run"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
