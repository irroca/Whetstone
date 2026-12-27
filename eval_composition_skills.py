"""Measure single subtotals and cell retrieval on held-out transpose pairs.

    python eval_composition_skills.py --checkpoint results/pretrain_v3/pretrain_final.pth \
        --eval_path datasets/composition_cpt_v1/skill_eval.jsonl --out results/skills/grid.jsonl

Scores include greedy answers and teacher-forced digit NLL in nats. For
row_minus_column a positive accuracy gap or a negative NLL gap favors rows.
Use pair_id for uncertainty estimates because probes reuse cells and tables.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from datatools.composition_cpt import AXES, VERSION, item, key, transpose
from datatools.records import write_jsonl
from datatools.tokenize_corpus import tokenizer_fingerprint
from eval_skills import digit_inputs, evaluate, score_digits
from plan_tasks import sha256


def prepare(rows, tokenizer, digits=2):
    """Verify the task facts, complete paired design and exact pretraining prefixes."""
    cases, pairs, used = [], defaultdict(dict), {}
    for i, row in enumerate(rows, 1):
        table, axis, j, op, long = (row[k] for k in ("values", "axis", "index", "operation", "long"))
        pair, orientation = row["pair_id"], row["orientation"]
        if (axis not in AXES or j not in (0, 1) or orientation not in (0, 1)
                or op not in ("sum", "first", "last") or type(long) is not bool or (long and op == "sum")
                or len(table) != 2 or any(len(line) != 2 for line in table)
                or len(set(key(table))) != 4 or any(len(str(x)) != digits or x <= 0 for x in key(table))):
            raise ValueError(f"invalid probe at row {i}")
        canonical = item(table, axis, j, op, long)
        slot = orientation, axis, j, row["kind"]
        if (not (canonical.items() <= row.items()) or slot in pairs[pair]
                or used.setdefault(key(table), pair) != pair):
            raise ValueError(f"wrong or duplicate probe at row {i}")
        pairs[pair][slot] = row
        text = row["question"] + " ="
        prefix = tokenizer(text, add_special_tokens=False).input_ids
        full = tokenizer(text + " " + row["answer"], add_special_tokens=False).input_ids
        if not prefix or full[:len(prefix)] != prefix:
            raise ValueError(f"equation cannot be split after '=' at row {i}")
        cases.append(dict(row, prompt_ids=[tokenizer.bos_token_id, *prefix]))
    if not pairs or any(len(group) != 16 for group in pairs.values()):
        raise ValueError("missing or incomplete probe pairs")
    for group in pairs.values():
        base = group[0, "row", 0, "sum"]["values"]
        for (orientation, axis, j, kind), r in group.items():
            ref = group[0, "row", j, kind]
            if (r["values"] != (transpose(base) if orientation else base) or r["operation"] != ref["operation"]
                    or r["long"] != ref["long"]):
                raise ValueError("mismatched probe orientations")
    return cases


def _summary(rows):
    digits = [d for r in rows for d in r["teacher_forced"]]
    tf = {"digits": len(digits)}
    for space in ("vocab", "digit"):
        tf[space + "_accuracy"] = mean(d[space + "_correct"] for d in digits)
        tf[space + "_nll"] = mean(d[space + "_nll"] for d in digits)
    return dict(items=len(rows), numeric_coverage=mean(r["numeric"] for r in rows),
                teacher_forced=tf, **{k: mean(r[k] for r in rows)
                for k in ("exact_match", "success", "eos", "verbatim", "generated_tokens")})


def metrics(rows):
    by_kind, joint, lookup = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        by_kind[row["kind"]].append(row)
        joint[row["kind"] + "/" + row["axis"]].append(row)
        if row["kind"] == "lookup":
            diagonal = row["index"] == int(row["operation"] == "last")
            label = "diagonal" if diagonal else "off_diagonal"
            lookup[label + "/" + row["axis"]].append(row)
    scores = {k: _summary(group) for k, group in sorted(joint.items())}
    gaps = {}
    for kind in sorted(by_kind):
        r, c = [scores[kind + "/" + axis] for axis in AXES]
        gap = {k: r[k] - c[k] for k in ("success", "exact_match", "numeric_coverage", "eos")}
        for k in ("vocab_accuracy", "digit_accuracy", "vocab_nll", "digit_nll"):
            gap[k] = r["teacher_forced"][k] - c["teacher_forced"][k]
        gaps[kind] = gap
    return dict(overall=_summary(rows), by_kind={k: _summary(group) for k, group in sorted(by_kind.items())},
                lookup_by_position_and_axis={k: _summary(group) for k, group in sorted(lookup.items())},
                by_kind_and_axis=scores, row_minus_column=gaps)


def main(argv=None):
    from transformers import AutoTokenizer
    from probes import load_model
    from train_utils import build_autocast_scaler, config_sidecar_path, resolve_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eval_path", default="datasets/composition_cpt_v1/skill_eval.jsonl")
    parser.add_argument("--tokenizer_path", default="tokenizer/v1_32k")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=resolve_device())
    parser.add_argument("--dtype", choices=("float32", "bfloat16"))
    parser.add_argument("--max_rows", type=int, default=64)
    parser.add_argument("--max_new_tokens", type=int, default=8)
    args = parser.parse_args(argv)
    args.dtype = args.dtype or ("float32" if args.device.startswith("cpu") else "bfloat16")
    out, summary = Path(args.out), Path(args.out + ".summary.json")
    if out.exists() or summary.exists():
        parser.error("choose a fresh --out to preserve previous samples")
    if min(args.max_rows, args.max_new_tokens) < 1:
        parser.error("positive decoding budgets required")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    path = Path(args.eval_path)
    digest = sha256(path)
    manifest = path.with_name("manifest.json")
    meta = json.loads(manifest.read_text("utf-8"))
    digits = meta.get("digits", 2)  # First two-digit pilot predates this field.
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    if (meta["version"] != VERSION or digits not in (2, 3) or meta["sha256"].get(path.name) != digest
            or meta["tokenizer_fingerprint"] != tokenizer_fingerprint(tokenizer)
            or meta["probe_items"] != len(rows) or meta["probe_tables"] * 8 != len(rows)):
        raise ValueError("probe, tokenizer or coverage differs from the skill manifest")
    cases = prepare(rows, tokenizer, digits)
    digit_ids, buckets = digit_inputs(tokenizer, cases)
    context = max(max(len(r["prompt_ids"]) for r in cases) + args.max_new_tokens, max(buckets))
    checkpoint_hash = sha256(args.checkpoint)
    sidecar = Path(config_sidecar_path(args.checkpoint))
    model = load_model(args.checkpoint, tokenizer, context, args.device)
    ctx, _ = build_autocast_scaler(args.device, args.dtype)
    with ctx:
        rows = evaluate(model, tokenizer, cases, device=args.device, max_rows=args.max_rows,
                        max_new_tokens=args.max_new_tokens)
        score_digits(model, rows, digit_ids, buckets, device=args.device, max_rows=args.max_rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged, report = Path(tmp) / "samples.jsonl", Path(tmp) / "summary.json"
        write_jsonl(str(staged), rows)
        result = dict(vars(args), digits=digits, checkpoint_sha256=checkpoint_hash, eval_sha256=digest,
                      manifest_sha256=sha256(manifest), config_sha256=sha256(sidecar) if sidecar.exists() else None,
                      tokenizer_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
                      samples_sha256=sha256(staged), items=len(rows), expected_items=meta["probe_items"],
                      coverage=len(rows) / meta["probe_items"], pair_count=meta["probe_tables"] // 2,
                      metrics=metrics(rows))
        report.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
        staged.replace(out)
        report.replace(summary)
    print(json.dumps(result["metrics"]["row_minus_column"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
