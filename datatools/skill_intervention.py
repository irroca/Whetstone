"""Build four matched continued-pretraining corpora from training data only.

    python -m datatools.skill_intervention --train_bin datasets/mixture_v3/train.bin \
        --arith_dir datasets/arith_v3 --out_dir datasets/skill_v1

This is a separate offline experiment. It never launches a training process.
One epoch at the declared window length gives the reported number of targets.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np

from plan_tasks import fact, sha256, step_facts
from .records import write_jsonl
from .tokenize_corpus import (
    DOC_TEMPLATE, check_tokenizer, encode_records, load_token_meta, token_paths, write_token_corpus,
)

COARSE = tuple(range(110, 1000, 10))
RHS = {"coarse": tuple(x for x in COARSE if x % 100),
       "hundreds": tuple(range(100, 1000, 100)), "tens": tuple(range(10, 100, 10)),
       "units": tuple(range(1, 10))}
SHARES = {"B": 5, "C": 8, "F": 2}


def exclusion_sets(directory):
    """Use arithmetic operands for decontamination only. Never score an evaluation split."""
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    if manifest["version"] != "arith_v3":
        raise ValueError("expected the frozen arith_v3 manifest")
    full, steps = set(), set()
    for split in ("sft", "rl", "dev", "test", "ood"):
        path = directory / ("sft_tasks.jsonl" if split == "sft" else split + ".jsonl")
        if sha256(path) != manifest["files"][path.name]:
            raise ValueError(f"split checksum mismatch: {path}")
        count = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                args = row["a"], row["op"], row["b"]
                full.add(fact(*args))
                if split in ("sft", "rl"):
                    steps.update(step_facts(*args))
                count += 1
        if count != manifest["sizes"][split] or not count:
            raise ValueError(f"unexpected row count for {split}")
    return full, steps


def has_carry(a, op, b):
    """Any carry/borrow, including addition across the thousands boundary."""
    if op == "+":
        return any(a % base + b % base >= base for base in (10, 100, 1000))
    return any(a % base < b % base for base in (10, 100, 1000))


def _row(a, op, b, kind):
    return dict(a=a, op=op, b=b, kind=kind, carry_or_borrow=has_carry(a, op, b),
                question=f"{a} {op} {b}", answer=str(a + b if op == "+" else a - b))


def reserve_eval(seed, per_type, excluded):
    """Freeze unseen equations before building either synthetic training pool."""
    rng = random.Random(f"probe:{seed}")
    used = set(excluded)
    rows = []
    for kind, values in RHS.items():
        for op in "+-":
            candidates = [(a, b) for a in range(100, 1000) for b in values if op == "+" or a >= b]
            rng.shuffle(candidates)
            n = 0
            for a, b in candidates:
                key = fact(a, op, b)
                if key in used:
                    continue
                used.add(key)
                rows.append(_row(a, op, b, kind))
                n += 1
                if n == per_type // 2:
                    break
            if n < per_type // 2:
                raise ValueError(f"not enough unseen {kind} {op} facts for the requested probe")
    rng.shuffle(rows)
    return rows


def pools(tokenizer, seed, excluded, budget):
    """One orientation per fact, interleaving signs and carry/borrow status."""
    rng = random.Random(f"training:{seed}")
    rows = [(a, op, b, kind) for kind, values in RHS.items() for b in values
            for a in range(100, 1000) for op in "+-" if op == "+" or a >= b]
    rng.shuffle(rows)
    groups = defaultdict(list)
    used = set(excluded)
    for a, op, b, kind in rows:
        key = fact(a, op, b)
        if key in used:
            continue
        used.add(key)
        skill = "coarse" if kind == "coarse" else "fine"
        groups[skill, op, has_carry(a, op, b)].append((a, op, b, kind))
    result = {}
    for skill in ("coarse", "fine"):
        strata = [groups[skill, op, carry] for op in "+-" for carry in (True, False)]
        # Small smoke runs need only a prefix. Full runs stop when the
        # smallest stratum is exhausted to avoid drifting toward easy facts.
        # The smallest valid quotas sometimes require several rare
        # one-digit subtraction results to hit the exact number of tokens.
        limit = min(min(map(len, strata)), max(1024, budget // 8))
        if not limit:
            raise ValueError(f"empty arithmetic stratum for {skill}")
        selected = [r for block in zip(*[s[:limit] for s in strata]) for r in block]
        texts = ((skill, f"{a} {op} {b} = {a+b if op=='+' else a-b}") for a, op, b, _ in selected)
        result[skill] = [(row, ids) for row, (_, ids) in zip(selected, encode_records(texts, tokenizer), strict=True)]
    return result


def exact_draw(pool, quota, passes):
    """Repeat a nested prefix evenly, then solve the small integer remainder with whole equations."""
    draws = []
    i = 0
    while i < len(pool):
        entry = pool[i]
        cost = passes * (len(entry[1]) + 2)
        if quota - cost < 128:
            break
        draws.extend([entry] * passes)
        quota -= cost
        i += 1
    # Each tail equation can appear at most once. No partial targets,
    # padding or filler text to make token quotas appear equal.
    solutions = {0: []}
    for entry in pool[i:]:
        cost = len(entry[1]) + 2
        for n in sorted(solutions, reverse=True):
            if n + cost <= quota and n + cost not in solutions:
                solutions[n + cost] = solutions[n] + [entry]
        if quota in solutions:
            return draws + solutions[quota]
    raise ValueError(f"cannot fill {quota} remaining tokens with whole equations. Increase the budget")


def _replay(train_bin, tokenizer, seed, shared, extra):
    paths = [Path(p) for p in token_paths(str(train_bin))]
    if train_bin.name != "train.bin" or any(p.resolve().name != p.name for p in paths):
        raise ValueError("expected train.bin with its training idx and meta")
    meta = load_token_meta(str(train_bin))
    check_tokenizer(meta, tokenizer, str(train_bin))
    if meta["doc_template"] != DOC_TEMPLATE or meta["num_tokens"] < shared + extra:
        raise ValueError("need a sufficiently large packed training corpus without replacement")
    offsets = np.memmap(paths[1], dtype=np.uint64, mode="r")
    if (len(offsets) != meta["num_docs"] + 1 or offsets[0] != 0 or offsets[-1] != meta["num_tokens"]
            or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("invalid train.idx offsets")
    tokens = np.memmap(train_bin, dtype=meta["dtype"], mode="r")

    def indices():
        # Lazy Fisher-Yates. Prepared documents can be grouped by source.
        rng = random.Random(f"replay:{seed}")
        swaps = {}
        for n in range(meta["num_docs"], 0, -1):
            pick = rng.randrange(n)
            index = swaps.get(pick, pick)
            swaps[pick] = swaps.get(n - 1, n - 1)
            yield index

    available = indices()
    audit = []

    def take(label, count):
        docs = []
        while count:
            i = next(available, None)
            if i is None:
                raise ValueError("not enough whole training documents for replay without replacement")
            start, stop = map(int, offsets[i:i + 2])
            if (stop - start < 3 or tokens[start] != tokenizer.bos_token_id
                    or tokens[stop - 1] != tokenizer.eos_token_id):
                raise ValueError(f"invalid packed training document {i}")
            length = min(count, stop - start)
            if 0 < count - length < 3:
                length = count - 3
            if length < 3:
                continue
            # Crop only a replay prefix at a quota boundary, restore its EOS.
            docs.append((label, tokens[start + 1:start + length - 1]))
            audit.append(dict(source=label, doc=i, original=stop-start, kept=length))
            count -= length
        return docs

    common = take("common", shared)
    control = take("natural_extra", extra)
    return common, control, audit, {p.name: sha256(p) for p in paths}


def interleave(common, treatment, shared, extra):
    """Distribute the treatment throughout replay at complete document boundaries."""
    i = j = a = b = 0
    while i < len(common) or j < len(treatment):
        if j == len(treatment) or (i < len(common) and a * extra <= b * shared):
            row = common[i]
            i += 1
            a += len(row[1]) + 2
        else:
            row = treatment[j]
            j += 1
            b += len(row[1]) + 2
        yield row


def _summary(draws):
    repeats = Counter(fact(a, op, b) for (a, op, b, _), _ in draws)
    stats = defaultdict(Counter)
    for (a, op, b, kind), _ in draws:
        stats["kind"][kind] += 1
        stats["op_carry"][f"{op}_{int(has_carry(a, op, b))}"] += 1
        z = a + b if op == "+" else a - b
        stats["digits"].update(f"{a}{b}{z}")
        for key, value in (("lhs", a), ("rhs", b), ("answer", z)):
            stats[key + "_hundred_bins"][value // 100] += 1
    return dict(equations=len(draws), unique_facts=len(repeats), repeats=len(draws)-len(repeats),
                max_repetitions=max(repeats.values(), default=0), multiplicity=Counter(repeats.values()), **stats)


def build(train_bin, arith_dir, out_dir, tokenizer, *, tokenizer_path="", target_tokens=20_000_000,
          max_seq_len=2049, seed=2026, eval_per_type=128):
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"choose a fresh output directory: {out_dir}")
    if max_seq_len < 2 or eval_per_type < 2 or eval_per_type % 2:
        raise ValueError("need max_seq_len >= 2 and a positive even eval_per_type")
    stride = max_seq_len - 1
    targets = target_tokens // stride * stride
    if targets < 4000:
        raise ValueError("use at least 4000 effective prediction targets for the four arms")
    extra = targets // 10
    shared = targets + 1 - extra  # First BOS is context only.
    common, control, audit, hashes = _replay(train_bin, tokenizer, seed, shared, extra)
    full, steps = exclusion_sets(arith_dir)
    probe = reserve_eval(seed, eval_per_type, full | steps)
    reserved = {fact(x["a"], x["op"], x["b"]) for x in probe}
    choices = pools(tokenizer, seed, full | reserved, extra)
    capacity = {skill: sum(len(ids) + 2 for _, ids in pool) for skill, pool in choices.items()}
    largest = extra - extra * SHARES["F"] // 10
    passes = math.ceil((largest + 256) / min(capacity.values()))
    report = dict(
        version="skill_v1", seed=seed, train_bin=str(train_bin), train_sha256=hashes,
        arith_manifest_sha256=sha256(arith_dir / "manifest.json"),
        excluded_target_facts=len(full), probe_excluded_training_steps=len(steps),
        probe_items=len(probe), probe_per_type=eval_per_type,
        tokenizer_fingerprint=load_token_meta(str(train_bin))["tokenizer"]["fingerprint"],
        requested_targets=target_tokens, effective_targets=targets, windows=targets // stride,
        max_seq_len=max_seq_len, common_targets=shared - 1, treatment_tokens=extra,
        balanced_pool_tokens=capacity, planned_passes=passes, arms={},
        constraints=[
            "Natural replay samples training documents without replacement. Crops are recorded in replay.jsonl.",
            "Full arithmetic target facts and reserved probes are excluded from generated equations, including inverses.",
            "The probe also excludes both plans' SFT and RL steps. Prior natural text is not screened for arithmetic.",
            "Token counts include BOS/EOS, excluding the initial BOS from prediction targets.",
            "Signs and carries are interleaved. Exact tail fitting, digits, magnitudes and fine subtypes may differ.",
            "One epoch with the declared window and no distributed window drops is required for the stated targets.",
        ],
    )
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as tmp:
        stage = Path(tmp) / "study"
        write_jsonl(str(stage / "single_step_eval.jsonl"), probe)
        write_jsonl(str(stage / "replay.jsonl"), audit)
        for arm in ("N", *SHARES):
            treatment = control
            draws = []
            if arm != "N":
                coarse = extra * SHARES[arm] // 10
                draws = exact_draw(choices["coarse"], coarse, passes)
                draws.extend(exact_draw(choices["fine"], extra - coarse, passes))
                random.Random(f"mix:{seed}").shuffle(draws)
                treatment = [("coarse" if row[-1] == "coarse" else "fine", ids) for row, ids in draws]
            docs = interleave(common, treatment, shared, extra)
            meta = write_token_corpus(docs, tokenizer, str(stage / arm), tokenizer_path=str(tokenizer_path),
                                      inputs=[{"path": str(train_bin), "sha256": hashes["train.bin"]}])
            if meta["num_tokens"] != targets + 1 or meta["sources"]["common"]["tokens"] != shared:
                raise ValueError(f"incorrect token budget for {arm}")
            report["arms"][arm] = dict(sources=meta["sources"], **_summary(draws))
        report["sha256"] = {p.name: sha256(p) for p in sorted(stage.iterdir())}
        (stage / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", "utf-8")
        stage.replace(out_dir)
    return report


def main(argv=None):
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_bin", type=Path, default=Path("datasets/mixture_v3/train.bin"))
    parser.add_argument("--arith_dir", type=Path, default=Path("datasets/arith_v3"))
    parser.add_argument("--out_dir", type=Path, default=Path("datasets/skill_v1"))
    parser.add_argument("--tokenizer", default="tokenizer/v1_32k")
    parser.add_argument("--target_tokens", type=int, default=20_000_000)
    parser.add_argument("--max_seq_len", type=int, default=2049)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--eval_per_type", type=int, default=128)
    args = vars(parser.parse_args(argv))
    path = args.pop("tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    report = build(**args, tokenizer=tokenizer, tokenizer_path=path)
    for arm, item in report["arms"].items():
        print(f"{arm} targets={report['effective_targets']} unique={item['unique_facts']} repeats={item['repeats']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
