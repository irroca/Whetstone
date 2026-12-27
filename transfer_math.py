"""Natural-language math transfer with and without matched GSM8K adaptation.

Prepare a common SFT file and an independent dev split from the official
GSM8K training release. Evaluation always generates from the question alone.
See records/v4_transfer/README.md for commands and the scoring contract.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import torch

from datatools.records import write_jsonl
from datatools.tokenize_corpus import tokenizer_fingerprint
from plan_tasks import sha256
from rollout import completion_masks, generate_group
from scripts.audit_gsm8k_plans import TRAIN_SHA

SYSTEM = ("Solve the math problem step by step. End with one numeric answer "
          "in <answer>...</answer> without units.")
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"


def _messages(question: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def prompt_ids(tokenizer, question: str) -> list[int]:
    text = tokenizer.apply_chat_template(_messages(question), tokenize=False, add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False).input_ids


def _key(question: str) -> str:
    normalized = " ".join(question.casefold().split())
    if not normalized:
        raise ValueError("empty question")
    return hashlib.sha256(normalized.encode()).hexdigest()


def split_train(rows, dev_size: int):
    """Lowest hashes are held out. Assignment never depends on difficulty or answers."""
    if not 0 < dev_size < len(rows):
        raise ValueError("need nonempty adaptation and development subsets")
    by_question = {_key(row["question"]): row for row in rows}
    if len(by_question) != len(rows):
        raise ValueError("duplicate GSM8K training question")
    ordered = [by_question[k] for k in sorted(by_question)]
    return ordered[dev_size:], ordered[:dev_size]


def _gsm_answer(row: dict) -> str:
    answer = row["answer"].rsplit("####", 1)[-1].strip()
    if not re.fullmatch(NUMBER, answer):
        raise ValueError("expected a numeric GSM answer")
    return answer.replace(",", "")


def _demo(row: dict) -> dict:
    reasoning, marker, _ = row["answer"].rpartition("####")
    if not marker:
        raise ValueError("missing GSM8K training rationale")
    reasoning = re.sub(r"<<[^<>]*>>", "", reasoning).strip()
    target = f"<think>{reasoning}</think><answer>{_gsm_answer(row)}</answer>"
    return {"conversations": [*_messages(row["question"]), {"role": "assistant", "content": target}]}


def build(rows, out_dir: Path, tokenizer, *, dev_size: int, source_sha256=None) -> dict:
    if out_dir.exists():
        raise FileExistsError(out_dir)
    train, dev = split_train(rows, dev_size)
    examples = [_demo(row) for row in train]
    lengths = [len(tokenizer(tokenizer.apply_chat_template(
        ex["conversations"], tokenize=False, add_generation_prompt=False)).input_ids) for ex in examples]
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as tmp:
        stage = Path(tmp) / "data"
        write_jsonl(str(stage / "sft.jsonl"), examples)
        write_jsonl(str(stage / "dev.jsonl"), (
            {"question": row["question"], "answer": _gsm_answer(row)} for row in dev))
        report = {
            "version": "gsm8k_transfer_v1", "train_sha256": source_sha256,
            "train_items": len(train), "dev_items": len(dev), "max_sft_tokens": max(lengths),
            "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
            "files": {p.name: sha256(p) for p in sorted(stage.iterdir())},
        }
        (stage / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
        stage.rename(out_dir)
    return report


def _jsonl(path: Path) -> list[dict]:
    # str.splitlines() also splits U+2028 inside two official training strings.
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# Lock raw releases so a train file or a filtered subset cannot be relabelled as test.
RELEASES = {
    "gsm8k": {"3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14": "test"},
    "svamp": {"5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e": "all"},
    "asdiv": {"ef8904068482919ac48c8eeaaf6df344b8a308ba66d048c2d4d87eab82dc4929": "all"},
    "gsm_symbolic": {
        "945055837b232bd9b56827b1e3a5aa019075f29e8ba4669d9a9df8b4439a291f": "main",
        "5478fe81b9cdc5d9447514ca68b0dfbb6cb01b7227fefadf143469b103b592ac": "p1",
        "00496e6c36bd746d56b28cffcd9385f78f0568a5fe1543650ddf9b55d398251c": "p2",
    },
}


def read_cases(dataset: str, path: Path) -> list[dict]:
    """Whitelist question fields. Never propagate solutions, equations or original templates."""
    if dataset == "asdiv":
        rows = [{node.tag: node.text for node in problem} for problem in ET.parse(path).iter("Problem")]
    elif dataset == "svamp":
        rows = json.loads(path.read_text("utf-8"))
    else:
        rows = _jsonl(path)
    cases = []
    for i, row in enumerate(rows, 1):
        meta = {}
        if dataset in ("asdiv", "svamp"):
            question = " ".join((row["Body"].strip(), row["Question"].strip())).strip()
            raw = str(row["Answer"]).strip()
            if dataset == "asdiv":
                # Single scalar, with an optional label. Keep times, vectors, etc.
                # in the evaluation pool and flag their references as unsupported.
                m = re.fullmatch(rf"({NUMBER})(?:\s*\([^()]*\))?", raw)
                answer = m[1].replace(",", "") if m else None
            else:
                answer = _gsm_answer({"answer": raw})
        else:
            question = row["question"]
            answer = _gsm_answer(row)
            if dataset == "gsm_symbolic":
                meta = dict(template_id=row["id"], instance=row["instance"])
        if not question.strip():
            raise ValueError(f"empty question at row {i}")
        cases.append(dict(item=i, question=question, answer=answer, **meta))
    if not cases:
        raise ValueError("empty evaluation set")
    return cases


def grade(text: str, answer: str | None, eos: bool) -> dict:
    """Require exactly one terminal numeric tag. Missing EOS fails independently."""
    match = re.search(rf"<answer>\s*({NUMBER})\s*</answer>\s*\Z", text)
    unique = text.count("<answer>") == text.count("</answer>") == 1
    pred = match[1].replace(",", "") if match and unique else None
    hit = answer is not None and pred is not None and Decimal(pred) == Decimal(answer)
    return dict(prediction=pred, invalid=pred is None, truncated=not eos, scorable=answer is not None,
                answer_match=hit, correct=hit and eos)


def evaluate(model, tokenizer, cases, *, device, max_new_tokens, max_rows):
    if min(max_new_tokens, max_rows) < 1 or not cases:
        raise ValueError("positive generation budget and nonempty data required")
    prompts = [prompt_ids(tokenizer, c["question"]) for c in cases]
    buckets = defaultdict(list)
    for i, prompt in enumerate(prompts):
        buckets[len(prompt)].append(i)
    rows = [None] * len(cases)
    model.eval()
    for indices in buckets.values():
        for start in range(0, len(indices), max_rows):
            chunk = indices[start:start + max_rows]
            ids = torch.tensor([prompts[i] for i in chunk], device=device)
            generated = generate_group(
                model, ids, 1, max_new_tokens=max_new_tokens, temperature=0.0, top_p=1.0,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            ).cpu()
            mask, truncated = completion_masks(generated, tokenizer.eos_token_id)
            for j, i in enumerate(chunk):
                tokens = generated[j, mask[j].bool()].tolist()
                eos = not bool(truncated[j])
                text = tokenizer.decode(tokens[:-1] if eos else tokens, skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
                rows[i] = dict(cases[i], completion=text, generated_tokens=len(tokens),
                               **grade(text, cases[i]["answer"], eos))
    return rows


def metrics(rows):
    count = len(rows)
    scorable = sum(r["scorable"] for r in rows)
    correct = sum(r["correct"] for r in rows)
    return dict(items=count, scorable=scorable, correct=correct,
                accuracy=correct / count, scorable_accuracy=correct / scorable if scorable else None,
                answer_match_rate=sum(r["answer_match"] for r in rows) / count,
                invalid_rate=sum(r["invalid"] for r in rows) / count,
                truncated_rate=sum(r["truncated"] for r in rows) / count,
                mean_generated_tokens=sum(r["generated_tokens"] for r in rows) / count)


def _check_inputs(args, tokenizer):
    dev = args.dataset == "gsm8k_dev"
    digest = sha256(args.eval_path)
    variant = "dev" if dev else RELEASES[args.dataset].get(digest)
    if not variant:
        raise ValueError(f"expected official {args.dataset} release, wrong SHA-256")
    if (args.protocol == "adapted") != bool(args.adaptation_dir):
        raise ValueError("specify --adaptation_dir exactly for adapted evaluations")
    train_sha = None
    if dev or args.adaptation_dir:
        directory = args.adaptation_dir or args.eval_path.parent
        manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
        if manifest["version"] != "gsm8k_transfer_v1" or manifest["tokenizer_fingerprint"] != tokenizer_fingerprint(tokenizer):
            raise ValueError("wrong adaptation split version or tokenizer")
        if dev and digest != manifest["files"]["dev.jsonl"]:
            raise ValueError("dev data differs from the prepared split")
        if args.adaptation_dir:
            train_sha = sha256(directory / "sft.jsonl")
            if train_sha != manifest["files"]["sft.jsonl"]:
                raise ValueError("adaptation data differs from the prepared split")
    cases = read_cases(args.dataset, args.eval_path)
    if args.adaptation_dir:
        train = {_key(r["conversations"][1]["content"]) for r in _jsonl(args.adaptation_dir / "sft.jsonl")}
        if any(_key(c["question"]) in train for c in cases):
            raise ValueError("evaluation questions overlap with adaptation data")
    return cases, variant, digest, train_sha


def _run_eval(args, tokenizer):
    from model import Whetstone
    from train_utils import build_autocast_scaler, load_weights, resolve_model_config

    cases, variant, digest, train_sha = _check_inputs(args, tokenizer)
    subset = cases[:args.limit or None]
    prompts = [prompt_ids(tokenizer, c["question"]) for c in subset]
    ctx_len = max(map(len, prompts)) + args.max_new_tokens
    config = resolve_model_config(argparse.Namespace(), tokenizer.vocab_size,
                                  checkpoint_path=str(args.checkpoint), max_seq_len=ctx_len)
    model = Whetstone(config)
    load_weights(str(args.checkpoint), model, "cpu", strict=True)
    ctx, _ = build_autocast_scaler(args.device, args.dtype)
    with ctx:
        rows = evaluate(model.to(args.device), tokenizer, subset, device=args.device,
                        max_new_tokens=args.max_new_tokens, max_rows=args.max_rows)
    sidecar = args.checkpoint.with_suffix(".config.json")
    report = {
        "dataset": args.dataset, "variant": variant, "protocol": args.protocol, "eval_sha256": digest,
        "checkpoint_sha256": sha256(args.checkpoint), "adaptation_sha256": train_sha,
        "config_sha256": sha256(sidecar) if sidecar.exists() else None,
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "prompts_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        "device": args.device, "dtype": args.dtype, "max_new_tokens": args.max_new_tokens,
        "max_rows": args.max_rows, "greedy": True, "total_items": len(cases),
        "coverage": len(rows) / len(cases), "metrics": metrics(rows), "per_item": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return report["metrics"]


def main(argv=None):
    from transformers import AutoTokenizer
    from train_utils import resolve_device

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--train", type=Path, required=True)
    prep.add_argument("--out_dir", type=Path, required=True)
    run = sub.add_parser("eval")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--eval_path", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--dataset", choices=["gsm8k_dev", *RELEASES], required=True)
    run.add_argument("--protocol", choices=["direct", "adapted"], required=True)
    run.add_argument("--adaptation_dir", type=Path, help="prepared SFT directory for adapted runs only")
    run.add_argument("--limit", type=int, default=0, help="first N rows, zero uses all")
    run.add_argument("--device", default=resolve_device())
    run.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    run.add_argument("--max_new_tokens", type=int, default=256)
    run.add_argument("--max_rows", type=int, default=16)
    for cmd in (prep, run):
        cmd.add_argument("--tokenizer_path", default="tokenizer/v1_32k")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if sha256(args.train) != TRAIN_SHA:
            raise ValueError("expected the original GSM8K train.jsonl, wrong SHA-256")
    elif args.out.exists() or args.limit < 0 or min(args.max_rows, args.max_new_tokens) < 1:
        parser.error("choose a new output path, nonnegative limit and positive decoding budgets")
    tok = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    if args.command == "prepare":
        report = build(_jsonl(args.train), args.out_dir, tok, dev_size=512, source_sha256=TRAIN_SHA)
    else:
        report = _run_eval(args, tok)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
