"""Single-host four-L40 queue. Run from the project root. No torch import in the queue."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from contextlib import contextmanager

OUT = Path("results/pretrain_v3")
GPU_LOCK_DIR = Path(__file__).resolve().parent / "results" / ".gpu"
CONFIG = Path("configs/whetstone_645m.json")
DATA = Path("datasets/mixture_v3")
MICROS = (8, 4, 2, 1)
TRIAL_STEPS = 20
TARGETS = 524288
COMPAT_TRAIN_KEYS = {"compile", "attention_backend", "num_workers"}


def compatible_config(old_cfg, new_cfg):
    """Allow execution-only upgrades (compile / attention / workers) when resuming."""
    if old_cfg["model"] != new_cfg["model"]:
        return False
    old_t = {k: v for k, v in old_cfg["train"].items() if k not in COMPAT_TRAIN_KEYS}
    new_t = {k: v for k, v in new_cfg["train"].items() if k not in COMPAT_TRAIN_KEYS}
    return old_t == new_t


def config():
    return json.loads(CONFIG.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


@contextmanager
def lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".queue.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def idle(gpus, apps):
    """Reject malformed output, active processes (even at 0% utilization), or missing GPUs."""
    if apps.strip():
        return False
    indices, uuids = set(), set()
    rows = gpus.strip().splitlines()
    if len(rows) != 4:
        return False
    try:
        for row in rows:
            idx, uuid, used, util = map(str.strip, row.split(","))
            if not uuid.startswith("GPU-") or not 0 <= int(used) <= 256 or not 0 <= int(util) <= 2:
                return False
            indices.add(int(idx))
            uuids.add(uuid)
    except ValueError:
        return False
    return indices == {0, 1, 2, 3} and len(uuids) == 4


def smi(query):
    return subprocess.check_output(["nvidia-smi", "--query-" + query, "--format=csv,noheader,nounits"],
                                   text=True, stderr=subprocess.STDOUT, timeout=15)


def quiet():
    return idle(smi("gpu=index,uuid,memory.used,utilization.gpu"), smi("compute-apps=gpu_uuid,pid"))


def exclusive(root):
    """Only torchrun and its descendants may have active compute contexts."""
    try:
        apps = smi("compute-apps=gpu_uuid,pid")
        pids = {int(row.split(",")[1]) for row in apps.splitlines() if row.strip()}
        table = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True, timeout=10)
        parents = dict(tuple(map(int, row.split())) for row in table.splitlines())
        for pid in pids:
            while pid != root:
                if not pid or pid not in parents or parents[pid] == pid:
                    return False
                pid = parents[pid]
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return False
    return True


class Occupied(Exception):
    """A foreign compute job appeared or we could not identify the GPU processes."""


def wait_idle(state):
    streak = 0
    while streak < 3:
        try:
            streak = streak + 1 if quiet() else 0
            state("waiting_gpu", consecutive_idle=streak)
        except (OSError, subprocess.SubprocessError) as err:
            streak = 0
            state("waiting_gpu", consecutive_idle=0, error=str(err))
        if streak < 3:
            time.sleep(60)


def command(cfg, out, micro, pilot, checkpoint=None, stop_at_step=0):
    if micro not in MICROS:
        raise ValueError("unknown microbatch")
    opts = {**cfg["model"], **cfg["train"], "save_dir": out, "batch_size": micro,
            "accumulation_steps": 64 // micro, "max_steps": 0}
    if pilot:
        opts.update(max_steps=TRIAL_STEPS, save_step=TRIAL_STEPS, val_batches=4,
                    warmup_ratio=0.1, val_every=TRIAL_STEPS, log_step=1)
    else:
        if checkpoint:
            opts["resume_from"] = checkpoint
        if stop_at_step:
            opts["stop_at_step"] = stop_at_step
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes", "1", "--nproc_per_node", "4",
           "--master_addr", "127.0.0.1", "--master_port", os.getenv("MASTER_PORT", "29645"), "pretrain.py"]
    for name, value in opts.items():
        cmd.extend(["--" + name, str(value)])
    return cmd


def check_pilot(out):
    [path] = (out / "runs").glob("*/summary.json")
    result = json.loads(path.read_text())
    if (result["status"] != "completed" or result["steps"] != TRIAL_STEPS
            or result["tokens"] != TRIAL_STEPS * TARGETS
            or not all(math.isfinite(result["last"][k]) for k in ("loss", "grad_norm", "val_loss"))
            or not all((out / name).is_file() and (out / name).stat().st_size > 0 for name in
                       ["latest_checkpoint.pth", "pretrain_final.pth", "pretrain_final.config.json"])):
        raise ValueError(f"four-GPU trial failed checks in {out}")


def resume(out):
    layout = out / "layout.json"
    checkpoint = next((out / name for name in ("epoch_1_checkpoint.pth", "latest_checkpoint.pth")
                       if (out / name).exists()), None)
    finals = [p for p in (out / "pretrain_final.pth", out / "pretrain_final.config.json") if p.exists()]
    if finals:
        # Final weights and their sidecar are separately atomic. Preserve a lone
        # file if stopped between them and regenerate from the completed epoch.
        if len(finals) != 1 or checkpoint != out / "epoch_1_checkpoint.pth" or not layout.exists():
            raise FileExistsError(f"refusing to replace {finals}")
        finals[0].rename(f"{finals[0]}.incomplete.{time.time_ns()}")
    if checkpoint and not layout.exists():
        raise ValueError("cannot infer microbatch for existing checkpoint")
    micro = json.loads(layout.read_text())["micro"] if layout.exists() else None
    return micro, checkpoint


def launch(cmd, log, stage, state):
    # The training queue, pilot and plan study share one checkout. Serialize
    # their final idle check through child exit, including CUDA initialization.
    try:
        with lock(GPU_LOCK_DIR):
            _launch_exclusive(cmd, log, stage, state)
    except BlockingIOError as err:
        raise Occupied from err


def _launch_exclusive(cmd, log, stage, state):
    try:
        ready = quiet()
    except (OSError, subprocess.SubprocessError) as err:
        raise Occupied from err
    if not ready:
        raise Occupied
    print(shlex.join(cmd), flush=True)
    with log.open("a") as stream:
        state(stage, log=str(log))
        child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1"))
        try:
            while True:
                try:
                    rc = child.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    if not exclusive(child.pid):
                        raise Occupied
        except BaseException:
            # Let torchrun request a graceful shutdown of its own workers only.
            if child.poll() is None:
                child.terminate()
            child.wait()
            raise
    if rc:
        if not exclusive(child.pid):
            raise Occupied
        raise subprocess.CalledProcessError(rc, cmd)


def prepare(build, state):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    cmd = [sys.executable, "-m", "datatools.build_corpus_v3"]
    if build:
        online = env.copy()
        online.pop("HF_HUB_OFFLINE")
        for attempt in range(1, 7):
            state("preparing_data", attempt=attempt)
            try:
                subprocess.run([*cmd, "build", "--source_workers", "3"], env=online, check=True)
                break
            except subprocess.CalledProcessError:
                if attempt == 6:
                    raise
                time.sleep(min(60 * 2 ** (attempt - 1), 900))
    state("verifying_data")
    subprocess.run([*cmd, "verify"], env=env, check=True)


def data_signature(root):
    files = ("verified.json", "train.bin", "val.bin", "train.meta.json", "val.meta.json")
    return [(s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for s in ((root / name).stat() for name in files)]


def run(out, build=False, micro_override=None, stop_at_step=0):
    with lock(out):
        micro, checkpoint = resume(out)

        def state(stage, **fields):
            data = dict(stage=stage, pid=os.getpid(), updated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **fields)
            write(out / "state.json", data)
            print(json.dumps(data), flush=True)

        try:
            cfg = config()
            prepare(build, state)
            signature = data_signature(DATA)
            receipt = hashlib.sha256((DATA / "verified.json").read_bytes()).hexdigest()
            if micro:
                layout = json.loads((out / "layout.json").read_text())
                if not compatible_config(layout["config"], cfg) or layout["corpus"] != receipt:
                    raise ValueError("training configuration or corpus changed after the trial")
                target_micro = micro_override or micro
                if target_micro != micro or layout["config"] != cfg:
                    micro = target_micro
                    write(out / "layout.json", dict(micro=micro, trial=layout.get("trial", ""), config=cfg, corpus=receipt))
            elif micro_override is not None:
                micro = micro_override

            def ready():
                wait_idle(state)
                if signature != data_signature(DATA):
                    raise ValueError("corpus files changed after verification, rerun to verify again")

            size = MICROS[0]
            while not micro:
                ready()
                try:
                    trial = out / "trials" / f"b{size}-{time.time_ns()}"
                    trial.mkdir(parents=True)
                    log = trial / "train.log"
                    try:
                        launch(command(cfg, trial, size, True), log, "pilot", state)
                    except subprocess.CalledProcessError:
                        if size == MICROS[-1] or "cuda out of memory" not in log.read_text().lower():
                            raise
                        size = MICROS[MICROS.index(size) + 1]
                        continue
                    check_pilot(trial)
                    micro = size
                    write(out / "layout.json", dict(micro=micro, trial=str(trial), config=cfg, corpus=receipt))
                except Occupied:
                    state("yielding_gpu")
            while True:
                ready()
                try:
                    launch(command(cfg, out, micro, False, checkpoint, stop_at_step=stop_at_step),
                           out / "train.log", "training", state)
                    break
                except Occupied:
                    state("yielding_gpu")
                    micro, checkpoint = resume(out)
            if stop_at_step:
                snap = out / f"step_{stop_at_step}_checkpoint.pth"
                if not snap.is_file():
                    raise ValueError(f"missing paused snapshot {snap}")
                state("paused", target_step=stop_at_step, snapshot=str(snap), auto_resume=False)
                return
            if not all((out / name).is_file() for name in ("pretrain_final.pth", "pretrain_final.config.json")):
                raise ValueError("missing final weights or architecture")
            state("complete")
        except BaseException as err:
            state("failed", error=repr(err))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "status", "run"))
    p.add_argument("--build", action="store_true", help="prepare the v3 corpus first, with network on CPU only")
    p.add_argument("--micro", type=int, choices=MICROS, default=None,
                   help="override micro-batch size per GPU (e.g. upgrade paused run from 4 to 8)")
    p.add_argument("--stop_at_step", type=int, default=0,
                   help="pause cleanly and snapshot after reaching this global step (keeps LR schedule)")
    args = p.parse_args()
    if args.action == "plan":
        print(shlex.join(command(config(), OUT, args.micro or MICROS[0], False, stop_at_step=args.stop_at_step)))
    elif args.action == "status":
        path = OUT / "state.json"
        print(path.read_text() if path.exists() else "not started")
    else:
        # Python's default SIGTERM exits without cleaning up the torchrun child.
        def stop(signum, frame):
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, stop)
        if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
            signal.signal(signal.SIGHUP, stop)
        run(OUT, args.build, micro_override=args.micro, stop_at_step=args.stop_at_step)


if __name__ == "__main__":
    main()
