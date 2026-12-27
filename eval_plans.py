"""Evaluate free greedy output and repeated, plan-conditioned continuations.

For each task, the supplied assistant prefix contains just a decomposition.
It consumes part of the same total assistant-token budget as free generation.
Every assigned draw is retained. Outcome arrays count a correct tagged answer
and an emitted EOS, independent of whether the model actually followed the plan.
With --sample_free, compare equally many unprefixed draws under the same
sampling settings. The existing free greedy result is always kept separately.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from envs import ArithmeticEnv, Task, load_tasks
from envs.arithmetic import extract_tag, parse_answer
from plan_tasks import PLANS, parts, prefix, sha256
from rollout import build_prompt_ids, completion_masks, generate_group

_DECLARATION = re.compile(r"\s*把\s*(\d+)\s*拆成\s*(\d+(?:\s*和\s*\d+)+)\s*[：:]")
_EQUATION = re.compile(r"\s*(-?\d+)\s*([+-])\s*(\d+)\s*=\s*(-?\d+)\s*")


def operands(task: Task) -> tuple[int, str, int]:
    m = re.fullmatch(r"(\d+)\s*([+-])\s*(\d+)", task.question)
    if m is None:
        raise ValueError(f"expected an arithmetic question, got {task.question!r}")
    a, op, b = int(m[1]), m[2], int(m[3])
    if str(a + b if op == "+" else a - b) != task.answer:
        raise ValueError(f"invalid answer for {task.question}")
    return a, op, b


def diagnose(task: Task, text: str, mode: str, eos: bool) -> dict:
    """Check the visible trace separately from final correctness and EOS.

    'adherent' checks operands, signs and state handoffs, allowing a wrong
    intermediate value. 'verified' additionally requires all the math, final
    copy and termination to be correct. A different legal split is 'other'.
    """
    a, op, b = operands(task)
    answer = parse_answer(text)
    correct = answer == task.answer
    think = extract_tag(text, "think") or ""
    declaration = _DECLARATION.match(think)
    declared = []
    equations = []
    if declaration:
        declared = [int(x) for x in declaration[2].split("和")]
        steps = think[declaration.end():].strip().rstrip("。.")
        equations = [_EQUATION.fullmatch(s) for s in re.split("[；;]", steps)]
    legal = bool(declaration and int(declaration[1]) == b and min(declared) > 0 and sum(declared) == b)
    selected = "invalid"
    if legal:
        selected = next((p for p in PLANS if declared == parts(b, p)), "other")
    linked = legal and len(equations) == len(declared)
    current = a
    truths = []
    for i, eq in enumerate(equations):
        if not eq:
            linked = False
            truths.append(False)
            continue
        x, sign, y, z = int(eq[1]), eq[2], int(eq[3]), int(eq[4])
        linked = linked and (x, sign, y) == (current, op, declared[i])
        truths.append((x + y if sign == "+" else x - y) == z)
        current = z
    adherent = linked and (mode == "free" or mode == selected)
    valid_format = re.fullmatch(r"\s*<think>[^<>]*</think>\s*<answer>\s*-?\d+\s*</answer>\s*", text)
    return {
        "completion": text, "eos": eos, "correct": correct, "success": correct and eos,
        "selected": selected, "adherent": adherent, "step_correct": truths,
        "verified": bool(adherent and all(truths) and valid_format and str(current) == answer and correct and eos),
    }


def evaluate(model, tokenizer, tasks, *, device, seed, draws, max_rows, max_new_tokens, temperature, top_p,
             sample_free=False):
    if not tasks or len({t.question for t in tasks}) != len(tasks):
        raise ValueError("need unique nonempty evaluation tasks")
    if min(draws, max_rows, max_new_tokens) < 1 or not 0 <= temperature < float("inf") or not 0 < top_p <= 1:
        raise ValueError("expected positive budgets, nonnegative temperature and 0 < top_p <= 1")
    if temperature == 0 and draws != 1:
        raise ValueError("matched greedy decoding requires --draws 1")
    env = ArithmeticEnv()
    rows = []
    buckets = defaultdict(list)
    modes = (*PLANS, "free") if sample_free else PLANS
    for i, task in enumerate(tasks):
        _, _, b = operands(task)
        prompt = build_prompt_ids(tokenizer, env, task)
        prefixes = {p: prefix(b, p) for p in PLANS}
        rows.append({
            "seed": seed, "item": task.question, "answer": task.answer, "prefixes": prefixes,
            "samples": {p: [] for p in modes}, "coarse": [], "fine": [],
        })
        for mode, head in {"greedy": "", **prefixes}.items():
            extra = tokenizer(head, add_special_tokens=False).input_ids if head else []
            if len(extra) >= max_new_tokens:
                raise ValueError(f"--max_new_tokens must exceed the {len(extra)} prefix tokens for {task.question}")
            ids = torch.cat((prompt, torch.tensor(extra, dtype=torch.long)))
            # Equal total prompt length and equal remaining generation budget.
            buckets[mode, len(ids), len(extra)].append((i, ids))

    if sample_free:
        # Sample last so enabling this control leaves all earlier RNG draws intact.
        for (mode, length, supplied), batch in list(buckets.items()):
            if mode == "greedy":
                buckets["free", length, supplied] = batch

    # Flatten only one microbatch at a time. In particular max_rows < draws
    # is allowed, and prompts of different lengths are never padded together.
    model.eval()
    for (mode, _, supplied), batch in buckets.items():
        greedy = mode == "greedy"
        repeats = 1 if greedy else draws
        total = len(batch) * repeats
        for start in range(0, total, max_rows):
            chunk = [batch[j // repeats] for j in range(start, min(start + max_rows, total))]
            generated = generate_group(
                model, torch.stack([ids for _, ids in chunk]).to(device), 1,
                max_new_tokens=max_new_tokens - supplied, temperature=0 if greedy else temperature,
                top_p=top_p, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            ).cpu()
            mask, truncated = completion_masks(generated, tokenizer.eos_token_id)
            for j, (i, _) in enumerate(chunk):
                row = rows[i]
                ids = generated[j, mask[j].bool()].tolist()
                suffix = tokenizer.decode(ids, skip_special_tokens=True)
                text = row["prefixes"].get(mode, "") + suffix
                result = diagnose(tasks[i], text, "free" if greedy else mode, not bool(truncated[j]))
                result.update(generated_tokens=len(ids), prefix_tokens=supplied)
                if greedy:
                    row["free"] = result
                else:
                    row["samples"][mode].append(result)
                    if mode in PLANS:
                        row[mode].append(int(result["success"]))
    return rows


def metrics(rows):
    def summary(samples):
        return {k: mean(float(s[k]) for s in samples)
                for k in ("correct", "eos", "success", "adherent", "verified", "generated_tokens", "prefix_tokens")}
    result = {
        "free": summary([r["free"] for r in rows]),
        **{p: summary([s for r in rows for s in r["samples"][p]]) for p in PLANS},
    }
    if "free" in rows[0]["samples"]:
        samples = [s for r in rows for s in r["samples"]["free"]]
        result["free_sampled"] = summary(samples)
        result["free_sampled"]["selected"] = {
            p: mean(s["selected"] == p for s in samples) for p in (*PLANS, "other", "invalid")
        }
    return result


def main(argv=None):
    from transformers import AutoTokenizer

    from probes import load_model
    from train_utils import build_autocast_scaler, resolve_device, set_seed

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "eval_path", "tokenizer_path", "out"):
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--device", default=resolve_device())
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=1, help="training seed ID, held fixed for paired comparisons")
    parser.add_argument("--sampling_seed", type=int, default=11, help="use independent seeds at different checkpoints")
    parser.add_argument("--limit", type=int, default=0, help="first N items, 0 for all")
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--sample_free", action="store_true",
                        help="also sample --draws free completions per item with the same decoding settings")
    parser.add_argument("--max_rows", type=int, default=32)
    parser.add_argument("--max_new_tokens", type=int, default=128, help="total assistant budget, including forced prefix")
    parser.add_argument("--temperature", type=float, default=1.0, help="use 0 with --draws 1 for matched greedy")
    parser.add_argument("--top_p", type=float, default=1.0)
    args = parser.parse_args(argv)
    out = Path(args.out)
    summary = Path(str(out) + ".summary.json")
    if args.limit < 0 or args.max_new_tokens < 1:
        parser.error("expected --limit >= 0 and --max_new_tokens >= 1")
    if out.exists() or summary.exists():
        parser.error("choose a new --out to preserve the original samples")
    tasks = load_tasks(args.eval_path)[:args.limit or None]
    if not tasks:
        parser.error("no tasks")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    tokenizer_bytes = json.dumps([tokenizer.backend_tokenizer.to_str(), tokenizer.chat_template,
                                  tokenizer.eos_token_id, tokenizer.pad_token_id], sort_keys=True).encode()
    env = ArithmeticEnv()
    prompts = [build_prompt_ids(tokenizer, env, task).tolist() for task in tasks]
    longest = max(map(len, prompts))
    prompts_sha256 = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    model = load_model(args.checkpoint, tokenizer, longest + args.max_new_tokens, args.device)
    set_seed(args.sampling_seed)
    ctx, _ = build_autocast_scaler(args.device, args.dtype)
    with ctx:
        rows = evaluate(model, tokenizer, tasks, device=args.device, seed=args.seed, draws=args.draws,
                        max_rows=args.max_rows, max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature, top_p=args.top_p, sample_free=args.sample_free)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "samples.jsonl"
        with staged.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        report = dict(vars(args), checkpoint_sha256=sha256(args.checkpoint), eval_sha256=sha256(args.eval_path),
                      tokenizer_sha256=hashlib.sha256(tokenizer_bytes).hexdigest(), samples_sha256=sha256(staged),
                      prompts_sha256=prompts_sha256, items=len(rows), metrics=metrics(rows))
        staged_summary = Path(tmp) / "summary.json"
        staged_summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
        staged.replace(out)
        staged_summary.replace(summary)
    print(json.dumps(report["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
