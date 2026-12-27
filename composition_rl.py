"""One-update RLVR with a binary plan token, then an unconstrained execution.

All arms sample plan A/B from the same restricted softmax. The exploration
arms minimally clip *counts* per prompt, using analytic plan probabilities to
correct the plan gradient. A quota deliberately redistributes execution practice.
By default every arm uses only the final-outcome verifier; optional annealed
verifiable sub-step shaping acts strictly on execution credit during warmup
and decays linearly to zero so late training is pure terminal-outcome RLVR.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

import torch
from transformers import AutoTokenizer

from composition_tasks import PLANS, grade, messages
from losses import grpo_advantages, token_logprobs
from model import Whetstone
from plan_tasks import sha256
from rollout import completion_masks, generate_group
from runlog import RunRecorder
from train_utils import (add_common_train_args, add_model_args, build_autocast_scaler, build_optimizer,
                         get_lr, load_weights, optimizer_step, resolve_model_config,
                         save_final_weights, set_seed)

METHODS = ("joint", "split", "explore", "split_explore")
SHAPING_MODES = ("none", "subtotal_anneal", "format_anneal")


def stream_seed(seed, phase, step):
    digest = hashlib.sha256(f"{seed}:{phase}:{step}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def allocate(p_a, group, floor):
    """Sample intended actions, then switch only enough to meet the per-plan floor."""
    if group < 2 or floor < 0 or floor * 2 > group:
        raise ValueError("invalid group or exploration floor")
    actions = (torch.rand((len(p_a), group)) >= p_a.detach().cpu()[:, None]).long()
    if floor:
        for row in actions:
            count = int(row.sum())
            delta = min(max(count, floor), group - floor) - count
            if delta:
                src = int(delta < 0)
                row[(row == src).nonzero().flatten()[:abs(delta)]] = 1 - src
    return actions


@torch.no_grad()
def credits(reward, choices, p_a, *, split, quota):
    """Between/within-plan decomposition in units of the pooled population SD.

    With no quota, the two terms sum to the ordinary sequence advantage.
    With a quota, only the policy's plan gradient is reweighted. For the
    execution objective, rare plans keep the extra training budget.
    """
    if reward.ndim != 2 or reward.shape != choices.shape or p_a.shape != reward.shape[:1]:
        raise ValueError("group shape mismatch")
    r = reward.float()
    z = grpo_advantages(r)
    counts = torch.zeros((len(r), 2), device=r.device).scatter_add_(1, choices, torch.ones_like(r))
    values = torch.zeros_like(counts).scatter_add_(1, choices, r) / counts.clamp_min(1)
    pooled = r.mean(1, keepdim=True)
    scale = r.std(1, keepdim=True, unbiased=False) + 1e-6
    conditional = values.gather(1, choices)
    execution = (r - conditional) / scale if split else z
    if not quota:
        return ((conditional - pooled) / scale if split else z), execution
    if (counts == 0).any():
        raise ValueError("quota estimator needs both plans")
    pi = torch.stack((p_a, 1 - p_a), 1)
    center = (pi * values).sum(1, keepdim=True)
    weight = (pi * r.shape[1] / counts).gather(1, choices)
    return weight * ((conditional if split else r) - center) / scale, execution


def shaping_lambda(step: int, args) -> float:
    mode = getattr(args, "exec_shaping", "none")
    if mode == "none" or step <= 0:
        return 0.0
    horizon = getattr(args, "shaping_steps", 0)
    if horizon <= 0:
        horizon = max(1, args.rl_steps // 2)
    if step > horizon:
        return 0.0
    return float(getattr(args, "shaping_weight", 0.5)) * (1.0 - (step - 1) / horizon)


def aux_progress(score: dict, mode: str) -> float:
    if mode == "none" or not score.get("format_ok"):
        return 0.0
    if mode == "format_anneal":
        return 1.0
    if mode == "subtotal_anneal":
        checks = score.get("step_correct") or []
        return sum(bool(x) for x in checks) / len(checks) if checks else 0.0
    raise ValueError(f"unknown exec_shaping mode: {mode}")


def block_loss(logits, targets, mask, plan_ids, plan_adv, exec_adv, *, denominator=None):
    """Sum over rows. First action uses the two-action distribution used to draw it.

    Exactly one on-policy update, no reference or re-use of the batch. At ratio
    one this is the gradient of the unclipped GRPO surrogate with sequence means.
    """
    valid = mask.bool()
    first = valid & (valid.long().cumsum(1) == 1)
    rest = valid & ~first
    plan_logits = logits[first][:, list(plan_ids)].float()
    action = (targets[first] == plan_ids[1]).long()
    selected = plan_logits.log_softmax(-1).gather(1, action[:, None]).squeeze(1)
    # Only response tokens enter the expensive fp32 vocabulary reduction.
    logp = token_logprobs(logits[rest], targets[rest])
    scale = mask.sum(1).clamp_min(1)
    if denominator is not None:
        scale = torch.full_like(scale, denominator)
    weights = (exec_adv / scale)[:, None].expand_as(rest)[rest]
    return -(selected * plan_adv / scale).sum() - (logp * weights).sum()


def encode(tok, row):
    prompt = tok.apply_chat_template(messages(row), tokenize=False, add_generation_prompt=True)
    return tok.encode(prompt, add_special_tokens=False)


def load_rows(path, tok, args, limit=0):
    path = Path(path)
    manifest = path.with_name('manifest.json')
    if manifest.exists():
        spec = json.loads(manifest.read_text())
        if spec['files'].get(path.name) != sha256(path):
            raise ValueError(f"split fingerprint mismatch: {path}")
    rows = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            row["prompt"] = encode(tok, row)
            if len(row["prompt"]) + args.max_new_tokens > args.max_seq_len:
                raise ValueError("prompt and generation budget exceed context")
            rows.append(row)
            if limit and len(rows) == limit:
                break
    if not rows or len({x["id"] for x in rows}) != len(rows):
        raise ValueError("empty or duplicate split")
    return rows


def plan_ids(tok):
    ids = tuple(tok.convert_tokens_to_ids(p) for p in PLANS)
    if len(set(ids)) != 2 or any(tok.encode(p + ":", add_special_tokens=False)[:1] != [idx]
                               or tok.decode([idx]) != p for idx, p in zip(ids, PLANS)):
        raise ValueError("expected single-token A/B plans")
    return ids


def buckets(prompts, cap):
    by_length = defaultdict(list)
    for i, prompt in enumerate(prompts):
        by_length[len(prompt)].append(i)
    for group in by_length.values():
        for start in range(0, len(group), cap):
            yield group[start:start + cap]


@torch.no_grad()
def probabilities(model, prompts, ids, args):
    info = torch.empty((len(prompts), 2))
    for idx in buckets(prompts, args.max_rows):
        x = torch.tensor([prompts[i] for i in idx], device=args.device)
        last = model(x).logits[:, -1].float()
        ab = last[:, list(ids)]
        info[idx] = torch.stack((ab.softmax(-1)[:, 0],
                                 (ab.logsumexp(-1) - last.logsumexp(-1)).exp()), dim=1).cpu()
    if not torch.isfinite(info).all():
        raise FloatingPointError("non-finite plan probabilities")
    return info[:, 0], info[:, 1]


@torch.no_grad()
def complete(model, tok, rows, choices, ids, args):
    """Flat row-major continuations, including the sampled plan and first EOS."""
    n = choices.size(1)
    flat = choices.flatten().tolist()
    prefixes = [rows[i // n]["prompt"] + [ids[c]] for i, c in enumerate(flat)]
    result = [None] * len(flat)
    for idx in buckets(prefixes, args.max_rows):
        prompts = torch.tensor([prefixes[i] for i in idx], device=args.device)
        generated = generate_group(model, prompts, 1, max_new_tokens=args.max_new_tokens-1,
                                   temperature=1., top_p=1., eos_token_id=tok.eos_token_id,
                                   pad_token_id=tok.pad_token_id).cpu()
        mask, cut = completion_masks(generated, tok.eos_token_id)
        for j, i in enumerate(idx):
            action = flat[i]
            tokens = [ids[action], *generated[j, mask[j].bool()].tolist()]
            eos = not bool(cut[j])
            text = tok.decode(tokens[:-1] if eos else tokens, skip_special_tokens=False,
                              clean_up_tokenization_spaces=False)
            result[i] = (tokens, dict(text=text, choice=PLANS[action], tokens=len(tokens),
                                       **grade(rows[i // n], text, eos)))
    return result


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, tok, rows, ids, args, out, step, split, ctx):
    model.eval()
    n = args.draws
    records = []
    # Evaluation is seeded identically between methods and never consumes
    # the training stream: each training step is independently reseeded.
    draw_seed = stream_seed(args.seed, split, step)
    set_seed(draw_seed)
    with ctx:
        for start in range(0, len(rows), args.max_rows):
            chunk = rows[start:start + args.max_rows]
            prob, mass = probabilities(model, [r["prompt"] for r in chunk], ids, args)
            free = allocate(prob, n, 0)
            choices = torch.cat([free, torch.zeros_like(free), torch.ones_like(free)], dim=1)
            draws = complete(model, tok, chunk, choices, ids, args)
            for i, r in enumerate(chunk):
                record = {k: r[k] for k in ("id", "family", "pair_id", "question", "answer", "values")}
                if r.get("swap_labels"):
                    record["swap_labels"] = True
                samples = {p: [s for _, s in draws[(3*i+j)*n:(3*i+j+1)*n]]
                           for j, p in enumerate(("free", *PLANS))}
                records.append(dict(record, p_a=float(prob[i]), plan_mass=float(mass[i]), samples=samples))
    path = out / f"{split}_{step}.jsonl"
    with path.open("x") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    scores = {f"{mode}_{k}": mean(s[k] for row in records for s in row["samples"][mode])
              for mode in ("free", *PLANS) for k in ("success", "verified", "format_ok", "tokens")}
    scores.update(p_a=mean(r["p_a"] for r in records), plan_mass=mean(r["plan_mass"] for r in records))
    save_json(str(path)+".summary.json", dict(step=step, split=split, items=len(rows), draws=n,
              draw_seed=draw_seed, max_new_tokens=args.max_new_tokens,
              tokenizer_sha256=sha256(Path(args.tokenizer_path) / "tokenizer.json"),
              input_sha256=sha256(Path(args.val_data_path if split == "dev" else args.hard_path)),
              samples_sha256=sha256(path), metrics=scores))
    print(split, step, scores, flush=True)
    return scores


def training_batch(rows, completions, group_size, pad_id):
    """Right-pad after the sampled EOS. Mask the label (next token), not the input."""
    if len(completions) != len(rows) * group_size:
        raise ValueError("incomplete rollout group")
    seqs = [rows[i // group_size]["prompt"] + tokens for i, (tokens, _) in enumerate(completions)]
    width = max(map(len, seqs))
    padded = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(padded, dtype=torch.bool)
    for i, seq in enumerate(seqs):
        padded[i, :len(seq)] = torch.tensor(seq)
        mask[i, len(rows[i // group_size]["prompt"]):len(seq)] = True
    return padded[:, :-1], padded[:, 1:], mask[:, 1:]


def update(model, optimizer, scaler, ctx, args, rows, completions, ids, pad_id, plan, execution):
    x, y, mask = training_batch(rows, completions, args.group_size, pad_id)
    plan, execution = plan.flatten(), execution.flatten()
    live = ((plan != 0) | (execution != 0)).nonzero().flatten()
    total = torch.zeros((), device=args.device)
    for idx in live.split(args.micro_batch_size):
        # Keep the original batch denominator even when skipping zero gradients.
        values, targets, active, a, b = (v[idx].to(args.device) for v in (x, y, mask, plan, execution))
        with ctx:
            length = args.max_new_tokens if getattr(args, "fixed_denominator", False) else None
            loss = block_loss(model(values).logits, targets, active, ids, a, b, denominator=length) / len(x)
        (scaler.scale(loss) if scaler is not None else loss).backward()
        total += loss.detach()
    return optimizer_step(model, optimizer, scaler, args.grad_clip, loss=total)


def run_step(model, tok, ids, train, args, step, optimizer, ctx, scaler):
    # Model stays in eval mode for both sampling and scoring. Gradients are
    # enabled for the scoring pass only, outside the sampling autocast cache.
    set_seed(stream_seed(args.seed, "train", step))
    rows = random.sample(train, args.batch_size)
    g = args.group_size
    quota = args.method in ("explore", "split_explore")
    split = args.method in ("split", "split_explore")
    with ctx:
        p, mass = probabilities(model, [r["prompt"] for r in rows], ids, args)
        state = torch.get_rng_state()
        iid = allocate(p, g, 0)
        if quota:
            torch.set_rng_state(state)
            actions = allocate(p, g, args.floor)
        else:
            actions = iid
        draws = complete(model, tok, rows, actions, ids, args)
    rewards = torch.tensor([s["success"] for _, s in draws], dtype=torch.float32).reshape_as(actions)
    lam = shaping_lambda(step, args)
    shaping_mode = getattr(args, "exec_shaping", "none")
    if lam > 0.0:
        aux = torch.tensor([aux_progress(s, shaping_mode) for _, s in draws],
                           dtype=torch.float32).reshape_as(actions)
        exec_rewards = rewards + lam * aux
        if split:
            a, _ = credits(rewards, actions, p, split=True, quota=quota)
            _, b = credits(exec_rewards, actions, p, split=True, quota=quota)
        else:
            a, b = credits(exec_rewards, actions, p, split=False, quota=quota)
    else:
        exec_rewards = rewards
        a, b = credits(rewards, actions, p, split=split, quota=quota)
    live = ((a != 0) | (b != 0)).any(dim=1)
    lr = get_lr(step, args.rl_steps, args.learning_rate, args.warmup_ratio)
    for group in optimizer.param_groups:
        group["lr"] = lr
    norm = 0.
    if live.any():
        norm = update(model, optimizer, scaler, ctx, args, rows, draws, ids, tok.pad_token_id, a, b)
    group_ids = "\n".join(r["id"] for r in rows)
    metrics = dict(lr=lr, grad_norm=norm, generated_tokens=sum(len(t) for t, _ in draws),
                   prompts_sha256=hashlib.sha256(group_ids.encode()).hexdigest(),
                   groups_used=int(live.sum()), effective_group_rate=float(live.float().mean()),
                   plan_signal_rate=float((a != 0).any(1).float().mean()),
                   execution_signal_rate=float((b != 0).any(1).float().mean()),
                   quota_rate=float((actions != iid).any(1).float().mean()),
                   quota_changes=int((actions != iid).sum()),
                   p_a=float(p.mean()), plan_mass=float(mass.mean()),
                   sampled_a=float((actions == 0).float().mean()),
                   success=float(rewards.mean()), verified=mean(s["verified"] for _, s in draws),
                   format_ok=mean(s["format_ok"] for _, s in draws),
                   eos=mean(s["eos"] for _, s in draws))
    if shaping_mode != "none":
        metrics["shaping_lambda"] = lam
        for i, label in enumerate(PLANS):
            plan_mask = actions == i
            active_exec = ((b.abs() > 1e-12) & plan_mask).any(1)
            metrics[label + "_exec_signal_groups"] = int(active_exec.sum())
    for i, label in enumerate(PLANS):
        selected = rewards[actions == i]
        counts = (actions == i).sum(1)
        hits = (rewards * (actions == i)).sum(1)
        metrics[label + "_no_draws"] = int((counts == 0).sum())
        metrics[label + "_single_draw"] = int((counts == 1).sum())
        metrics[label + "_mixed_groups"] = int(((hits > 0) & (hits < counts)).sum())
        metrics[label + "_draws"] = selected.numel()
        metrics[label + "_successes"] = int(selected.sum())
    return metrics


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_train_args(parser, save_dir="results/composition_rl", seed=1, max_seq_len=160,
                          dtype="bfloat16", learning_rate=5e-6, weight_decay=0., val_every=100,
                          data_path="datasets/composition_v1/rl.jsonl",
                          val_data_path="datasets/composition_v1/dev.jsonl",
                          skip=("epochs", "num_workers", "accumulation_steps", "max_steps", "val_batches",
                                "use_wandb", "wandb_project", "resume_from", "save_step"))
    add_model_args(parser)
    parser.set_defaults(tokenizer_path="tokenizer/v1_32k")
    parser.add_argument("--policy_path", required=True)
    parser.add_argument("--hard_path", default="")
    parser.add_argument("--method", choices=METHODS, default="joint")
    parser.add_argument("--rl_steps", type=int, default=300, help="0 evaluates the initial policy only")
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--floor", type=int, default=2)
    parser.add_argument("--max_new_tokens", type=int, default=24)
    parser.add_argument("--max_rows", type=int, default=64)
    parser.add_argument("--micro_batch_size", type=int, default=16)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--eval_limit", type=int, default=0, help="First N items per dev split, full pairs")
    parser.add_argument("--skip_initial", action="store_true", help="Use a common precomputed step 0")
    parser.add_argument("--fixed_denominator", action="store_true", help="Normalize by max_new_tokens")
    parser.add_argument("--exec_shaping", choices=SHAPING_MODES, default="none",
                        help="Annealed verifiable sub-step credit for execution tokens during warmup")
    parser.add_argument("--shaping_weight", type=float, default=0.5,
                        help="Initial weight lambda_0 for execution shaping at step 1")
    parser.add_argument("--shaping_steps", type=int, default=0,
                        help="Steps over which shaping decays linearly to 0 (0 = rl_steps // 2)")
    args = parser.parse_args(argv)
    if (args.rl_steps < 0 or args.val_every < 0 or args.eval_limit < 0 or args.eval_limit % 2
            or min(args.max_rows, args.batch_size, args.micro_batch_size, args.log_step) < 1
            or min(args.group_size, args.max_new_tokens, args.draws) < 2 or args.draws % 2
            or args.method in ("explore", "split_explore") and not 1 <= args.floor <= args.group_size // 2
            or not args.rl_steps and args.skip_initial
            or args.shaping_weight < 0 or args.shaping_steps < 0):
        parser.error("check step counts, even evaluation size/draws, group size, floor and shaping")
    if args.dtype not in ("float32", "bfloat16", "float16"):
        parser.error("unsupported dtype")
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != "train.log" for p in out.iterdir()):
        raise FileExistsError(f"choose a fresh --save_dir: {out}")
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    ids = plan_ids(tok)
    cfg = resolve_model_config(args, len(tok), checkpoint_path=args.policy_path)
    model = Whetstone(cfg)
    load_weights(args.policy_path, model, "cpu", strict=True)
    model.to(args.device).eval()
    optimizer = build_optimizer(model, args)
    ctx, scaler = build_autocast_scaler(args.device, args.dtype)
    train = load_rows(args.data_path, tok, args) if args.rl_steps else []
    if args.rl_steps and len(train) < args.batch_size:
        raise ValueError("training pool smaller than a prompt batch")
    splits = {"dev": load_rows(args.val_data_path, tok, args, args.eval_limit)}
    if args.hard_path:
        splits["hard"] = load_rows(args.hard_path, tok, args, args.eval_limit)
    paths = [args.policy_path, args.data_path, args.val_data_path, args.hard_path]
    fingerprints = {path: sha256(Path(path)) for path in paths if path and Path(path).is_file()}
    with (out / "train.jsonl").open("x") as log, RunRecorder.start(
            "composition_rl", args, cfg, model, data_paths=paths, extra=dict(sha256=fingerprints)) as run:
        updates = 0
        for step in range(args.rl_steps + 1):
            if step:
                metrics = run_step(model, tok, ids, train, args, step, optimizer, ctx, scaler)
                updates += int(metrics["groups_used"] > 0)
                run.add_tokens(metrics["generated_tokens"])
                entry = run.log(step, updates=updates, **metrics)
                print(json.dumps(entry, allow_nan=False), file=log, flush=True)
                if step % args.log_step == 0 or step in (1, args.rl_steps):
                    print(f"{step} updates={updates} success={metrics['success']:.3f}"
                          f" p(A)={metrics['p_a']:.3f} grad={metrics['grad_norm']:.3f}", flush=True)
            if step == 0 and args.skip_initial:
                continue
            if step in (0, args.rl_steps) or args.val_every and step % args.val_every == 0:
                for name, rows in splits.items():
                    scores = evaluate(model, tok, rows, ids, args, out, step, name, ctx)
                    run.log(step, split=name, **scores)
        if args.rl_steps:
            save_final_weights(str(out / "policy_final.pth"), model, cfg)
        run.finish(updates=updates, rollout_steps=args.rl_steps)


if __name__ == "__main__":
    main()
