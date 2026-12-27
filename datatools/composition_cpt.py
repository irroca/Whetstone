"""Build matched table-skill interventions with shared natural replay.

    python -m datatools.composition_cpt --train_bin datasets/mixture_v3/train.bin \
        --task_dir datasets/composition_v1 --out_dir datasets/composition_cpt_v1

B/R/C train single row or column sums. XR/XC only retrieve a cell.
J predicts both subtotals along one axis. N replays natural text only.
Use --digits 3 for grid2_3d. Always supply the downstream study's task_dir.
--holdout_probe_sums excludes every probe addition (in either order) from
the rows and columns of all generated training tables, including lookups.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from plan_tasks import sha256
from .records import write_jsonl
from .skill_intervention import _replay, interleave
from .tokenize_corpus import encode_records, tokenizer_fingerprint, write_token_corpus

SHARES = {"B": 5, "R": 8, "C": 2, "XR": 8, "XC": 2}
AXES = ("row", "column")
VERSION = "composition_cpt_v1"


def key(values):
    """A multiset, independent of task family, shape, order or transposition."""
    if not isinstance(values, list) or not values:
        raise ValueError("expected task values")
    flat = [v for row in values for v in row] if isinstance(values[0], list) else values
    if not flat or any(type(v) is not int for v in flat):
        raise ValueError("expected integer task values")
    return tuple(sorted(flat))


def exclusions(directory):
    meta = json.loads((directory / "manifest.json").read_text("utf-8"))
    if meta["version"] != "composition_v1":
        raise ValueError("expected a composition_v1 task manifest")
    paths = {p.name: p for p in directory.glob("*.jsonl")}
    required = {"sft_tasks.jsonl", "rl.jsonl", "dev.jsonl", "test.jsonl", "ood.jsonl"}
    if not required.union(meta["files"]) <= paths.keys():
        raise ValueError("missing task split")
    blocked, hashes = set(), {}
    for name, path in sorted(paths.items()):
        hashes[name] = sha256(path)
        if name in meta["files"] and meta["files"][name] != hashes[name]:
            raise ValueError(f"task checksum mismatch for {name}")
        if name == "sft.jsonl":
            continue  # Paired conversations are already covered by sft_tasks.
        count = 0
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if "values" in row:
                    blocked.add(key(row["values"]))
                    count += 1
                elif name in required or path.stem.startswith("dev"):
                    raise ValueError(f"missing values in {name}")
        size = meta["sizes"].get("sft" if name == "sft_tasks.jsonl" else path.stem)
        if (size is not None and count != size) or (not count and name in required):
            raise ValueError(f"invalid task count in {name}")
    return blocked, hashes


def transpose(table):
    return [list(row) for row in zip(*table, strict=True)]


def _addends(table):
    return [tuple(sorted(line)) for line in (*table, *zip(*table))]


def _sample(rng, used, digits, reserved=None):
    for _ in range(1000):
        a, b, c, d = rng.sample(range(10**(digits - 1), 10**digits), 4)
        table = [[a, b], [c, d]]
        if key(table) not in used and (not reserved or reserved.isdisjoint(_addends(table))):
            used.add(key(table))
            return table
    raise ValueError("exhausted distinct table multisets")


def item(table, axis, index, op, long=False):
    oriented = table if axis == "row" else transpose(table)
    lines = [",".join(map(str, row)) for row in table]
    if op == "sums":
        return axis, "\n".join([*lines, axis + " sums = " + ",".join(str(sum(x)) for x in oriented)])
    pair = oriented[index]
    suffix = " value" if long else ""
    question = "\n".join([*lines, f"{axis} {index + 1} {op}{suffix}"])
    value = sum(pair) if op == "sum" else pair[int(op == "last")]
    return dict(values=table, axis=axis, index=index, operation=op, long=long,
                kind="sum" if op == "sum" else "lookup", question=question, answer=str(value))


def probe_rows(seed, count, used, digits=2):
    rng = random.Random(f"composition-probe:{seed}")
    rows = []
    for i in range(count // 2):
        base = _sample(rng, used, digits)
        for orientation, table in enumerate((base, transpose(base))):
            for axis in AXES:
                for j in range(2):
                    op = ("first", "last")[(i + j) % 2]
                    for case in (item(table, axis, j, "sum"), item(table, axis, j, op, bool(i % 2))):
                        rows.append(dict(case, pair_id=i, orientation=orientation))
    rng.shuffle(rows)
    return rows


def schedule(seed, used, budget, digits=2, reserved=None):
    """One 10-pair block per length stratum gives exact axis token shares.

    In v1_32k a single-answer document costs 22 (27 for three-digit
    operands) plus one if the sum has an extra digit. Transposes swap
    row and column answers. Their joint cost and answer multiset stay fixed.
    """
    rng = random.Random(f"composition-cpt:{seed}")
    pair_base = 44 + 10 * (digits - 2)
    groups = defaultdict(list)
    blocks, spent = [], 0
    while True:
        table = _sample(rng, used, digits, reserved)
        j = rng.randrange(2)
        width = sum(sum(t[j]) >= 10**digits for t in (table, transpose(table)))
        group = groups[width]
        group.append((table, j))
        if len(group) < 10:
            continue
        cost = 10 * (pair_base + width)
        if spent + cost > budget:
            break
        spent += cost
        blocks.append((width, groups.pop(width)))
    if len(blocks) < 5:
        raise ValueError(f"need at least {50 * (pair_base + 2)} treatment tokens")
    # Lookup prompt length is randomized independently of the table's
    # own sum. The word 'value' matches the extra token of a longer sum.
    widths = [w for w, _ in blocks]
    rng.shuffle(widths)
    pairs = []
    for (_, block), width in zip(blocks, widths, strict=True):
        for rank, (table, index) in enumerate(block):
            flags = [True] * width + [False] * (2 - width)
            rng.shuffle(flags)
            pairs.append(dict(table=table, index=index, rank=rank, long=flags,
                              op=rng.choice(("first", "last"))))
    return pairs, spent


def joint(pairs, budget, seed, used=None, digits=2, reserved=None):
    """Match the budget with whole tables, using extra disjoint tables only when necessary."""
    rng = random.Random(f"composition-joint:{seed}")
    base = 46 + 12 * (digits - 2)

    def cost(table):
        return base + sum(sum(row) >= 10**digits for row in table + transpose(table))

    buckets = defaultdict(list)
    for p in pairs:
        t = p["table"]
        t = t if rng.randrange(2) else transpose(t)
        buckets[cost(t)].append(t)
    # Choose a proportional subsample. Move tables between adjacent
    # length bins until the integer budget is exact.
    total = sum(k * len(v) for k, v in buckets.items())
    counts = {k: round(len(buckets[k]) * budget / total) for k in range(base, base + 5)}
    left = budget - sum(k * n for k, n in counts.items())
    # At exactly half the longest document pair, adding/removing
    # that pair could cycle forever between equal signed remainders.
    while abs(left) > (base + 4) // 2:
        delta = 1 if left > 0 else -1
        k = max(counts, key=lambda i: len(buckets[i]) - counts[i] if delta > 0 else counts[i])
        counts[k] += delta
        left -= delta * k
    while left:
        step = 1 if left > 0 else -1
        candidates = [k for k, n in counts.items() if n and k + step in counts
                      and counts[k + step] < len(buckets[k + step])]
        if not candidates:
            # Tiny budgets may admit no exact subset. Without a complete
            # exclusion set it is unsafe to draw any new table.
            options = [k for k, n in counts.items() if n and k + step in counts]
            if used is None or not options:
                raise ValueError("joint subtotal budget cannot be matched, increase treatment tokens")
            k = rng.choice(options)
            for _ in range(1000):
                t = _sample(rng, used, digits, reserved)
                if cost(t) == k + step:
                    buckets[k + step].append(t)
                    break
            else:
                raise ValueError("cannot draw a disjoint joint subtotal table")
            candidates = [k]
        k = rng.choice(candidates)
        counts[k] -= 1
        counts[k + step] += 1
        left -= step
    return [t for k, n in counts.items() for t in rng.sample(buckets[k], n)]


def _overlap(probe_sums, pairs, joint_tables):
    """Count actual training additions, as opposed to all available table pairs."""
    def stats(seen):
        return dict(unique_training_pairs=len(seen), seen_items=sum(f in seen for f in probe_sums),
                    seen_unique_pairs=len(seen.intersection(probe_sums)))

    # Every transposed pair trains both additions at its selected index,
    # regardless of which axis that arm uses for the two documents.
    single = {tuple(sorted(t[p["index"]])) for p in pairs for t in (p["table"], transpose(p["table"]))}
    combined = {f for t in joint_tables for f in _addends(t)}
    return dict(probe_items=len(probe_sums), unique_probe_pairs=len(set(probe_sums)),
                single=stats(single), joint=stats(combined))


def _texts(arm, pairs, joint_tables, seed):
    rng = random.Random(f"composition-shuffle:{seed}")
    if arm == "J":
        examples = [(t, axis) for t in joint_tables for axis in AXES]
        rng.shuffle(examples)
        for t, axis in examples:
            yield item(t, axis, None, "sums")
        return
    order = [(i, o) for i in range(len(pairs)) for o in range(2)]
    rng.shuffle(order)
    for i, o in order:
        p = pairs[i]
        table = transpose(p["table"]) if o else p["table"]
        axis = "row" if p["rank"] < SHARES[arm] else "column"
        lookup = arm.startswith("X")
        case = item(table, axis, p["index"], p["op"] if lookup else "sum", lookup and p["long"][o])
        yield axis, case["question"] + " = " + case["answer"]


def build(train_bin, task_dir, out_dir, tokenizer, *, tokenizer_path="", target_tokens=20_000_000,
          max_seq_len=2049, seed=2026, probe_tables=128, skill_fraction=0.1, digits=2, holdout_probe_sums=False):
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"choose a fresh output directory: {out_dir}")
    if max_seq_len < 2 or probe_tables < 2 or probe_tables % 2 or not 0 < skill_fraction < 1:
        raise ValueError("need positive even probe_tables, max_seq_len >= 2 and 0 < skill_fraction < 1")
    if digits not in (2, 3):
        raise ValueError("only two or three digits per cell are supported")
    stride = max_seq_len - 1
    targets = target_tokens // stride * stride
    wanted = int(targets * skill_fraction)
    if wanted < 2300 or targets - wanted < 3:
        raise ValueError("insufficient treatment or replay budget")
    used, hashes = exclusions(task_dir)
    n_excluded = len(used)
    probe = probe_rows(seed, probe_tables, used, digits)
    probe_sums = [_addends(r["values"])[2 * int(r["axis"] == "column") + r["index"]]
                  for r in probe if r["kind"] == "sum"]
    reserved = set(probe_sums) if holdout_probe_sums else None
    pairs, extra = schedule(seed, used, wanted, digits, reserved)
    joint_tables = joint(pairs, extra, seed, used, digits, reserved)
    overlap = _overlap(probe_sums, pairs, joint_tables)
    if holdout_probe_sums and any(overlap[g]["seen_items"] for g in ("single", "joint")):
        raise ValueError("held-out probe additions leaked into synthetic training")
    joint_only = {key(t) for t in joint_tables} - {key(p["table"]) for p in pairs}
    shared = targets + 1 - extra
    common, control, audit, train_hashes = _replay(train_bin, tokenizer, seed, shared, extra)
    report = dict(version=VERSION, seed=seed, digits=digits, joint_only_tables=len(joint_only),
                  holdout_probe_sums=holdout_probe_sums, probe_sum_overlap=overlap,
                  train_bin=str(train_bin), train_sha256=train_hashes,
                  task_sha256=hashes, task_manifest_sha256=sha256(task_dir / "manifest.json"),
                  excluded_task_multisets=n_excluded, probe_tables=probe_tables, probe_items=len(probe),
                  tokenizer_fingerprint=tokenizer_fingerprint(tokenizer), requested_targets=target_tokens,
                  effective_targets=targets, max_seq_len=max_seq_len, windows=targets // stride,
                  common_targets=shared-1, skill_fraction=skill_fraction, treatment_tokens=extra, arms={},
                  constraints=[
                      "Explicit row/column words change frequency with the practiced axis. XR/XC isolate lookup and wording, imperfectly.",
                      "B/R/C/XR/XC share ordered tables. J trains two joint subtotals, using fewer documents and exposing partial output structure.",
                      "Synthetic tables and probes exclude all task value multisets. Natural replay is not screened for incidental arithmetic.",
                      "Probe rows share tables and transposes. Resample pair_id, not individual questions.",
                      "Diagonal lookups use the short prompt and off-diagonal lookups include 'value'. Compare axes within a stratum.",
                      "Table-level exclusion does not prevent individual two-cell additions from recurring across splits.",
                  ])
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        write_jsonl(str(stage / "replay.jsonl"), audit)
        write_jsonl(str(stage / "skill_eval.jsonl"), probe)
        for arm in ("N", *SHARES, "J"):
            treatment = control if arm == "N" else encode_records(_texts(arm, pairs, joint_tables, seed), tokenizer)
            docs = interleave(common, list(treatment), shared, extra)
            meta = write_token_corpus(docs, tokenizer, str(stage / arm), tokenizer_path=str(tokenizer_path),
                                      inputs=[{"path": str(train_bin), "sha256": train_hashes["train.bin"]}])
            sources = meta["sources"]
            if (meta["num_tokens"] != targets + 1 or sources["common"]["tokens"] != shared
                    or (arm in SHARES and sources["row"]["tokens"] * 10 != extra * SHARES[arm])):
                raise ValueError(f"unexpected {arm} token budget. Use tokenizer/v1_32k")
            report["arms"][arm] = dict(sources=sources, synthetic_docs=0 if arm == "N" else
                                       sources["row"]["docs"] + sources["column"]["docs"])
        report["sha256"] = {p.name: sha256(p) for p in sorted(stage.iterdir())}
        (stage / "manifest.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", "utf-8")
        stage.replace(out_dir)
    return report


def main(argv=None):
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_bin", type=Path, default=Path("datasets/mixture_v3/train.bin"))
    parser.add_argument("--task_dir", type=Path, default=Path("datasets/composition_v1"))
    parser.add_argument("--out_dir", type=Path, default=Path("datasets/composition_cpt_v1"))
    parser.add_argument("--tokenizer", default="tokenizer/v1_32k")
    parser.add_argument("--target_tokens", type=int, default=20_000_000)
    parser.add_argument("--max_seq_len", type=int, default=2049)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--probe_tables", type=int, default=128)
    parser.add_argument("--digits", type=int, choices=(2, 3), default=2, help="decimal digits per table cell")
    parser.add_argument("--holdout_probe_sums", action="store_true",
                        help="exclude unordered probe additions from every synthetic training table")
    parser.add_argument("--skill_fraction", type=float, default=0.1)
    args = vars(parser.parse_args(argv))
    path = args.pop("tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    report = build(**args, tokenizer=tokenizer, tokenizer_path=path)
    print(json.dumps({k: report[k] for k in ("effective_targets", "treatment_tokens", "arms")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
