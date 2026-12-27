"""Create immutable, portable records from local runs. Exclude weights and private text."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path("results/composition_pilot")
ARMS = dict(R=("joint", "split", "explore", "split_explore"), C=("joint", "split_explore"),
            B=("joint", "split_explore"))


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"would replace a different record: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def store_samples(source, target):
    raw = source.read_bytes()
    receipt = Path(str(source) + ".summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads(receipt)["samples_sha256"]:
        raise ValueError(f"hash mismatch in {source}")
    put(Path(str(target)+".gz"), gzip.compress(raw, mtime=0))
    put(Path(str(target)+".summary.json"), receipt)


def stage(source, target, name):
    run, = (source / "runs").iterdir()
    cfg = json.loads((run / "meta.json").read_bytes())
    stats = json.loads((run / "summary.json").read_bytes())
    if stats["status"] != "completed" or cfg["run_id"] != stats["run_id"]:
        raise ValueError(f"incomplete run at {source}")
    args = cfg["args"]
    init = args[{"pretrain": "resume_from", "sft": "pretrained_path", "policy": "policy_path"}[name]]
    record = dict(args=args, git=cfg["git"], model=cfg["model"], summary=stats,
                  input_sha256=digest(init), output_sha256=digest(source / f"{name}_final.pth"),
                  data_sha256=digest(args["data_path"]),
                  environment={k: cfg["env"][k] for k in ("torch", "python", "device")})
    put(target / "stage.json", (json.dumps(record, indent=2, ensure_ascii=False)+"\n").encode())
    if name != "policy":
        put(target / "metrics.jsonl", (run / "metrics.jsonl").read_bytes())
    else:
        raw = (source / "train.jsonl").read_bytes()
        if list(map(json.loads, raw.splitlines())) != [
            r for r in map(json.loads, (run / "metrics.jsonl").read_bytes().splitlines()) if r["split"] == "train"
        ]:
            raise ValueError("training log mismatch")
        put(target / "train.jsonl", raw)
        for path in sorted(source.glob("*_*.jsonl")):
            if path.name.startswith(("dev_", "hard_")):
                store_samples(path, target / path.name)


def archive(group):
    if group == "strict_post":
        for arm in ARMS:
            root = Path("results/composition_strict/seed1") / arm
            methods = ARMS["R"] if arm == "C" and (root/"explore/policy_final.pth").exists() else ARMS["C"]
            for name in ("sft", *methods):
                stage(root / name, HERE / "strict" / arm / name, "sft" if name == "sft" else "policy")
        return
    if group == "pilot":
        put(HERE / "tasks.json", Path("datasets/composition_v1/manifest.json").read_bytes())
        stage(BASE / "base/sft", HERE / "base/sft", "sft")
        for split in ("dev", "hard"):
            name = split + "_0.jsonl"
            store_samples(BASE / "base/baseline" / name, HERE / "base" / name)
    if group == "rect":
        put(HERE / "rect/tasks.json", Path("datasets/composition_rect/manifest.json").read_bytes())
        root = Path("results/composition_rect/seed1/base")
        for name in ("sft", "joint", "split_explore"):
            stage(root / name, HERE / "rect" / name, "sft" if name == "sft" else "policy")
        return
    put(HERE / group / "cpt.json", Path(f"datasets/comp_cpt_{group}/manifest.json").read_bytes())
    for arm in ("N","B","R","C","XR","XC","J") if group=="pilot" else ARMS:
        source = BASE / arm if group=="pilot" else Path("results/composition_strict/seed1") / arm
        target = HERE / group / arm
        stage(source / "cpt", target / "cpt", "pretrain")
        sample = source / ("skills.jsonl" if group=="pilot" else "skills/samples.jsonl")
        store_samples(sample, target / "skills.jsonl")
        if group=="pilot" and arm in ARMS:
            stage(source / "sft", target / "sft", "sft")
            for method in ARMS[arm]:
                stage(source / method, target / method, "policy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("pilot", "strict", "rect", "strict_post"))
    archive(parser.parse_args().group)
