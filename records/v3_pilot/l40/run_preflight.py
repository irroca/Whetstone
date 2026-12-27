"""Reproduce the isolated 20-step four-GPU pilot. Run from the repository root."""
from pathlib import Path
import os
import subprocess
import sys
import time

import launch_645m as queue


def stamp(stage, **kwargs):
    print(time.strftime("%FT%T"), stage, kwargs, flush=True)


def main():
    spec = "records/v3_pilot/l40/spec.json"
    folder = Path("datasets/preflight_v3")
    subprocess.run([sys.executable, "-m", "datatools.build_corpus_v3", "verify", "--spec", spec,
                    "--out_dir", str(folder)], env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"),
                   check=True)
    cfg = queue.config()
    cfg["train"].update(data_path=str(folder / "train.bin"), val_data_path=str(folder / "val.bin"))
    root = Path("results/preflight_v3")
    with queue.lock(root):
        while True:
            queue.wait_idle(stamp)
            trial = root / str(time.time_ns())
            trial.mkdir()
            try:
                queue.launch(queue.command(cfg, trial, 4, True), trial / "train.log", "pilot", stamp)
            except queue.Occupied:
                continue
            queue.check_pilot(trial)
            stamp("verified", trial=str(trial))
            break


if __name__ == "__main__":
    main()
