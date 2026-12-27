"""Greedy single-step arithmetic probe for a bare pretraining checkpoint.

    python eval_skills.py --checkpoint results/pretrain_v3/pretrain_final.pth \
        --out results/skills/base.jsonl

The prompt is BOS + 'a op b ='. Exact match compares the entire continuation
before the first EOS, ignoring surrounding whitespace. Success also requires
EOS. Verbatim reproduction requires the training space before the answer and
EOS. Generated lengths include the first EOS and exclude subsequent padding.
Coverage of the expected question set is unknown without its manifest.
--score_digits adds teacher-forced next-digit NLL (nats) and top-1 accuracy
over both the full vocabulary and the ten digits. Every target digit counts
once. The prefix includes the training space, and EOS is never a target.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from datatools.records import write_jsonl
from datatools.skill_intervention import RHS, _row
from datatools.tokenize_corpus import tokenizer_fingerprint
from plan_tasks import fact, sha256
from rollout import completion_masks, generate_group


def prepare(rows, tokenizer):
    """Check arithmetic metadata and retain the exact training prefix, without chat formatting."""
    cases, seen = [], set()
    for i, row in enumerate(rows, 1):
        a, op, b, kind = (row.get(k) for k in ("a", "op", "b", "kind"))
        if (type(a) is not int or not 100 <= a <= 999 or type(b) is not int or b not in RHS.get(kind, ())
                or op not in ("+", "-") or (op == "-" and a < b)
                or not (_row(a, op, b, kind).items() <= row.items()) or fact(a, op, b) in seen):
            raise ValueError(f"invalid or duplicate probe fact at row {i}")
        seen.add(fact(a, op, b))
        prefix = f"{a} {op} {b} ="
        ids = tokenizer(prefix, add_special_tokens=False).input_ids
        full = tokenizer(f"{prefix} {row['answer']}", add_special_tokens=False).input_ids
        if not ids or full[:len(ids)] != ids:
            raise ValueError(f"training equation cannot be split after '=' at row {i}")
        cases.append({**row, "prompt_ids": [tokenizer.bos_token_id, *ids]})
    if not cases:
        raise ValueError("empty skill probe")
    return cases


def evaluate(model, tokenizer, cases, *, device, max_new_tokens, max_rows):
    if min(max_rows, max_new_tokens) < 1:
        raise ValueError("positive decoding budgets required")
    buckets = defaultdict(list)
    for i, case in enumerate(cases):
        buckets[len(case["prompt_ids"])].append(i)
    rows = [None] * len(cases)
    model.eval()
    for indices in buckets.values():
        for start in range(0, len(indices), max_rows):
            chunk = indices[start:start + max_rows]
            prompts = torch.tensor([cases[i]["prompt_ids"] for i in chunk], device=device)
            generated = generate_group(model, prompts, 1, max_new_tokens=max_new_tokens,
                                       temperature=0.0, top_p=1.0, eos_token_id=tokenizer.eos_token_id,
                                       pad_token_id=tokenizer.pad_token_id).cpu()
            mask, truncated = completion_masks(generated, tokenizer.eos_token_id)
            for j, i in enumerate(chunk):
                ids = generated[j, mask[j].bool()].tolist()
                eos = not bool(truncated[j])
                text = tokenizer.decode(ids[:-1] if eos else ids, skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
                answer = cases[i]["answer"]
                exact = text.strip() == answer
                rows[i] = dict(cases[i], completion=text, generated_ids=ids, generated_tokens=len(ids),
                               numeric=bool(re.fullmatch("[0-9]+", text.strip())), exact_match=exact,
                               eos=eos, success=exact and eos, verbatim=eos and text == " " + answer)
    return rows


def digit_inputs(tokenizer, cases):
    """Group exact prefixes by length, leaving the predicted digit and all future tokens out."""
    def encode(text):
        return tokenizer(text, add_special_tokens=False).input_ids

    tokens = [encode(str(d)) for d in range(10)]
    if any(len(ids) != 1 for ids in tokens) or len({ids[0] for ids in tokens}) != 10:
        raise ValueError("need ten distinct single-token digits")
    digit_ids = [ids[0] for ids in tokens]
    buckets = defaultdict(list)
    for i, case in enumerate(cases):
        text = case["question"] + " = "
        prefix = encode(text)
        targets = [int(d) for d in case["answer"]]
        if encode(text + case["answer"]) != prefix + [digit_ids[d] for d in targets]:
            raise ValueError(f"answer digits are not separate tokens at row {i + 1}")
        prefix = [tokenizer.bos_token_id, *prefix]
        for j, digit in enumerate(targets):
            buckets[len(prefix)].append((i, j, prefix, digit))
            prefix = [*prefix, digit_ids[digit]]
    return digit_ids, buckets


@torch.inference_mode()
def score_digits(model, rows, digit_ids, buckets, *, device, max_rows):
    """Attach per-position scores, with and without conditioning on a digit being emitted."""
    model.eval()
    for row in rows:
        row["teacher_forced"] = [None] * len(row["answer"])
    ids = torch.tensor(digit_ids, device=device)
    for bucket in buckets.values():
        for start in range(0, len(bucket), max_rows):
            chunk = bucket[start:start + max_rows]
            prefixes = torch.tensor([x[2] for x in chunk], device=device)
            targets = torch.tensor([x[3] for x in chunk], device=device)
            logits = model(input_ids=prefixes).logits[:, -1, :].float()
            digits = logits.index_select(1, ids)
            vocab_nll = F.cross_entropy(logits, ids[targets], reduction="none")
            digit_nll = F.cross_entropy(digits, targets, reduction="none")
            scores = torch.stack((vocab_nll, digit_nll, logits.argmax(-1), digits.argmax(-1)), dim=1)
            for (i, j, _, target), (vn, dn, vp, dp) in zip(chunk, scores.tolist(), strict=True):
                rows[i]["teacher_forced"][j] = dict(target=target, vocab_nll=vn, digit_nll=dn,
                                                     vocab_argmax_id=int(vp), digit_argmax=int(dp),
                                                     vocab_correct=vp == digit_ids[target], digit_correct=dp == target)


def metrics(rows):
    def summary(group):
        result = dict(items=len(group), numeric_coverage=mean(r["numeric"] for r in group),
                      **{k: mean(r[k] for r in group)
                         for k in ("exact_match", "eos", "success", "verbatim", "generated_tokens")})
        if "teacher_forced" in group[0]:
            digits = [d for row in group for d in row["teacher_forced"]]
            stats = {"digits": len(digits)}
            for label in ("vocab", "digit"):
                stats[label + "_nll"] = mean(d[label + "_nll"] for d in digits)
                stats[label + "_accuracy"] = mean(d[label + "_correct"] for d in digits)
            result["teacher_forced"] = stats
        return result

    kinds, carries, joint = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        label = ("carry" if row["op"] == "+" else "borrow")
        if not row["carry_or_borrow"]:
            label = "no_" + label
        kinds[row["kind"]].append(row)
        carries[label].append(row)
        joint[f"{row['kind']}/{label}"].append(row)
    result = {"overall": summary(rows)}
    for name, groups in (("by_kind", kinds), ("by_carry_or_borrow", carries), ("by_kind_and_carry", joint)):
        result[name] = {k: summary(group) for k, group in sorted(groups.items())}
    return result


def main(argv=None):
    from transformers import AutoTokenizer
    from probes import load_model
    from train_utils import build_autocast_scaler, config_sidecar_path, resolve_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eval_path", default="datasets/skill_v1/single_step_eval.jsonl")
    parser.add_argument("--tokenizer_path", default="tokenizer/v1_32k")
    parser.add_argument("--out", required=True, help="per-item JSONL, with a companion .summary.json")
    parser.add_argument("--device", default=resolve_device())
    parser.add_argument("--dtype", choices=("float32", "bfloat16"))
    parser.add_argument("--max_rows", type=int, default=64)
    parser.add_argument("--max_new_tokens", type=int, default=8)
    parser.add_argument("--score_digits", action="store_true",
                        help="also score each true answer digit under its correct prefix")
    args = parser.parse_args(argv)
    out, summary = Path(args.out), Path(args.out + ".summary.json")
    if out.exists() or summary.exists():
        parser.error("choose a fresh --out to preserve previous samples")
    if min(args.max_rows, args.max_new_tokens) < 1:
        parser.error("positive decoding budgets required")
    args.dtype = args.dtype or ("float32" if args.device.startswith("cpu") else "bfloat16")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    path = Path(args.eval_path)
    digest = sha256(path)
    cases = prepare([json.loads(line) for line in path.read_text("utf-8").splitlines()], tokenizer)
    manifest = path.with_name("manifest.json")
    expected = None
    if manifest.exists():
        meta = json.loads(manifest.read_text("utf-8"))
        expected = meta["probe_items"]
        if (meta["version"] != "skill_v1" or meta["sha256"].get(path.name) != digest
                or meta["tokenizer_fingerprint"] != tokenizer_fingerprint(tokenizer)
                or expected != len(cases)
                or Counter(r["kind"] for r in cases) != {k: meta["probe_per_type"] for k in RHS}):
            raise ValueError("probe, tokenizer or coverage differs from the skill manifest")
    context = max(len(r["prompt_ids"]) for r in cases) + args.max_new_tokens
    if args.score_digits:
        digit_ids, buckets = digit_inputs(tokenizer, cases)
        context = max(context, max(buckets))
    sidecar = Path(config_sidecar_path(args.checkpoint))
    checkpoint_hash = sha256(args.checkpoint)
    model = load_model(args.checkpoint, tokenizer, context, args.device)
    ctx, _ = build_autocast_scaler(args.device, args.dtype)
    with ctx:
        rows = evaluate(model, tokenizer, cases, device=args.device, max_rows=args.max_rows,
                        max_new_tokens=args.max_new_tokens)
        if args.score_digits:
            score_digits(model, rows, digit_ids, buckets, device=args.device, max_rows=args.max_rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged, report = Path(tmp) / "samples.jsonl", Path(tmp) / "summary.json"
        write_jsonl(str(staged), rows)
        result = dict(vars(args), checkpoint_sha256=checkpoint_hash, eval_sha256=digest,
                      manifest_sha256=sha256(manifest) if manifest.exists() else None,
                      config_sha256=sha256(sidecar) if sidecar.exists() else None,
                      tokenizer_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
                      samples_sha256=sha256(staged), items=len(rows), expected_items=expected,
                      coverage=len(rows) / expected if expected is not None else None, metrics=metrics(rows))
        report.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
        staged.replace(out)
        report.replace(summary)
    print(json.dumps(result["metrics"]["overall"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
