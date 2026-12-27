"""Matched arithmetic SFT variants and held-out tasks for the plan experiment.

Each question admits a two-part and a place-value decomposition of the RHS.
All splits reserve whole arithmetic facts (commutation and inverse operations).
Run once before SFT: python plan_tasks.py --out_dir datasets/arith_v3
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from envs import ArithmeticEnv, Task
from envs.arithmetic import _digit_parts, gold_completion
from envs.generate_data import write_jsonl

PLANS = ("coarse", "fine")


def fact(a: int, op: str, b: int) -> tuple[int, int]:
    """Unique unordered addends. 8-5, 8-3, 3+5 and 5+3 all map to (3,5)."""
    x = a if op == "+" else a - b
    return min(x, b), max(x, b)


def parts(b: int, plan: str) -> list[int]:
    digits = _digit_parts(b)
    if len(digits) < 3 or b % 10 == 0 or plan not in PLANS:
        raise ValueError(f"cannot construct distinct place-value plans for {b} ({plan})")
    return digits if plan == "fine" else [b - b % 10, b % 10]


def prefix(b: int, plan: str) -> str:
    return f"<think>把 {b} 拆成 " + " 和 ".join(map(str, parts(b, plan))) + "："


def completion(a: int, op: str, b: int, plan: str) -> str:
    if plan == "fine":
        return gold_completion(a, op, b)
    leading, units = parts(b, plan)
    mid = a + leading if op == "+" else a - leading
    result = mid + units if op == "+" else mid - units
    return (
        f"{prefix(b, plan)}{a} {op} {leading} = {mid}；{mid} {op} {units} = {result}。"
        f"</think><answer>{result}</answer>"
    )


def step_facts(a: int, op: str, b: int):
    for mode in PLANS:
        cur = a
        for part in parts(b, mode):
            yield fact(cur, op, part)
            cur = cur + part if op == "+" else cur - part


def generate(seed: int, *, sft: int, rl: int, dev: int, test: int, ood: int) -> dict[str, list[Task]]:
    """Three-digit pairs in distribution, four-digit pairs only in OOD.

    Reserve eval before training. Changing the training budget cannot move
    held-out questions. Also exclude held-out target facts from gold steps.
    """
    used, held_out = set(), set()
    splits = {}
    for name, n in (("test", test), ("ood", ood), ("dev", dev), ("sft", sft), ("rl", rl)):
        if n < 1:
            raise ValueError(f"{name} size must be positive")
        rng = random.Random(f"arith_v3:{seed}:{name}")
        width = 4 if name == "ood" else 3
        tasks = []
        for _ in range(100 * n + 100):
            op = "+" if len(tasks) % 2 == 0 else "-"
            a = rng.randrange(10 ** (width - 1), 10 ** width)
            b = int("".join(str(rng.randint(1, 9)) for _ in range(width)))
            if op == "-" and a < b:
                continue
            key = fact(a, op, b)
            if key in used or (held_out and not held_out.isdisjoint(step_facts(a, op, b))):
                continue
            used.add(key)
            answer = str(a + b if op == "+" else a - b)
            tasks.append(Task(f"{a} {op} {b}", answer, dict(a=a, op=op, b=b, n_digits=width)))
            if len(tasks) == n:
                break
        if len(tasks) < n:
            raise ValueError(f"insufficient distinct {width}-digit arithmetic facts for {name}")
        rng.shuffle(tasks)
        splits[name] = tasks
        if name == "dev":
            held_out = used.copy()
    return splits


def _demonstrations(tasks, modes):
    env = ArithmeticEnv()
    for task, mode in zip(tasks, modes, strict=True):
        m = task.meta
        yield {"conversations": [
            {"role": "system", "content": env.system_prompt},
            {"role": "user", "content": env.render(task)},
            {"role": "assistant", "content": completion(m["a"], m["op"], m["b"], mode)},
        ]}


def sha256(path: str | Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def build(directory: Path, seed: int, **sizes) -> dict:
    splits = generate(seed, **sizes)
    tasks = splits["sft"]
    mixed = [PLANS[i % 2] for i in range(len(tasks))]
    random.Random(f"mixed:{seed}").shuffle(mixed)
    manifest = {"version": "arith_v3", "seed": seed, "sizes": sizes, "files": {}}

    # Stage all files together. A different seed or corrupted split must never
    # silently update an established experiment's held-out questions.
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / "data"
        for name, rows in splits.items():
            filename = "sft_tasks" if name == "sft" else name
            write_jsonl(str(stage / f"{filename}.jsonl"), (
                {"question": t.question, "answer": t.answer, **t.meta} for t in rows
            ))
        for mode in (*PLANS, "mixed"):
            modes = mixed if mode == "mixed" else [mode] * len(tasks)
            write_jsonl(str(stage / f"sft_{mode}.jsonl"), _demonstrations(tasks, modes))
        manifest["files"] = {p.name: sha256(p) for p in sorted(stage.iterdir())}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8")
        try:
            stage.replace(directory)
        except OSError:
            # Another training seed may have atomically published the same set.
            if not directory.is_dir() or not any(directory.iterdir()):
                raise
            for p in stage.iterdir():
                target = directory / p.name
                if not target.is_file() or sha256(target) != sha256(p):
                    raise FileExistsError(f"{target} differs or is missing. Choose a fresh --out_dir")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    for split, count in dict(sft=12000, rl=20000, dev=256, test=2000, ood=1000).items():
        parser.add_argument("--" + split, type=int, default=count)
    args = vars(parser.parse_args(argv))
    directory = args.pop("out_dir")
    manifest = build(directory, **args)
    print(f"Wrote or verified {directory}/manifest.json {manifest['sizes']}")


if __name__ == "__main__":
    main()
