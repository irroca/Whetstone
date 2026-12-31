"""Phase 2: Qwen2.5-1.5B Dual-Paradigm Code Synthesis RLVR & vLLM Rollout Benchmark.

Bridges Whetstone's white-box mechanism findings to an open-weight 1.5B pretrained
base model on verifiable Python synthesis (10 In-Domain sequence families -> 6
Held-Out OOD nested/tree/matrix compositional families), with AST paradigm tracking
and a vLLM vs PyTorch HF rollout engine benchmark.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import comb
import os
from pathlib import Path
import random
from statistics import mean
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import envs.pyfunc_compose as pc

DEFAULT_MODEL = Path(".hf-cache/Qwen2.5-1.5B")
DEFAULT_DATA = Path("datasets/pyfunc_compose_v5")
METHODS = (
    "grpo_joint",
    "grpo_dapo",
    "grpo_joint_anneal",
    "strategy_split_only",
    "strategy_split_no_quota_anneal",
    "strategy_split_anneal",
)
SPLIT_METHODS = ("strategy_split_anneal", "strategy_split_only", "strategy_split_no_quota_anneal")
QUOTA_METHODS = ("strategy_split_anneal", "strategy_split_only")
ANNEAL_METHODS = ("strategy_split_anneal", "grpo_joint_anneal", "strategy_split_no_quota_anneal")


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def load_tokenizer(model_path: str | Path):
    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def format_prompt(tok, row: dict, mode: str = "free") -> str:
    msgs = pc.build_messages(row, mode=mode)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def run_sft(args):
    set_all_seeds(args.seed)
    out = Path(args.save_dir)
    if (out / "config.json").exists():
        print(f"[SFT] Cached at {out}", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.model_path)
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_path), torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True, use_kernels=False,
    ).to(args.device)
    model.train()

    rows = load_jsonl(Path(args.data_dir) / "sft.jsonl")
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    examples = []
    for r in rows:
        conv = r["conversations"]
        prompt_txt = tok.apply_chat_template(conv[:-1], tokenize=False, add_generation_prompt=True)
        full_txt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        p_ids = tok.encode(prompt_txt, add_special_tokens=False)
        f_ids = tok.encode(full_txt, add_special_tokens=False)[:args.max_seq_len]
        if len(f_ids) <= len(p_ids) + 2:
            continue
        examples.append((p_ids, f_ids))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    bs = args.batch_size
    accum = args.accum_steps
    total_steps = args.max_steps
    ptr = 0
    t0 = time.time()
    metrics_log = []

    for step in range(1, total_steps + 1):
        # Cosine schedule with 10% warmup
        if step <= max(1, total_steps // 10):
            lr = args.lr * step / max(1, total_steps // 10)
        else:
            prog = (step - total_steps // 10) / max(1, total_steps - total_steps // 10)
            lr = args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1.0 + np.cos(np.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum):
            batch = [examples[(ptr + j) % len(examples)] for j in range(bs)]
            ptr += bs
            max_len = max(len(f) for _, f in batch)
            input_ids = torch.full((bs, max_len), tok.pad_token_id, dtype=torch.long, device=args.device)
            labels = torch.full((bs, max_len), -100, dtype=torch.long, device=args.device)
            attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=args.device)
            for j, (p_ids, f_ids) in enumerate(batch):
                L = len(f_ids)
                input_ids[j, :L] = torch.tensor(f_ids, device=args.device)
                attn_mask[j, :L] = 1
                labels[j, len(p_ids):L] = torch.tensor(f_ids[len(p_ids):L], device=args.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_m = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = out_m.loss / accum
            loss.backward()
            step_loss += float(loss.detach())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        metrics_log.append(dict(step=step, loss=step_loss, lr=lr, grad_norm=grad_norm, elapsed_s=round(time.time() - t0, 2)))
        if step % 15 == 0 or step == 1 or step == total_steps:
            print(f"[SFT s={args.seed}] step {step}/{total_steps} loss={step_loss:.4f} grad={grad_norm:.3f} ({time.time()-t0:.1f}s)", flush=True)

    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "sft_metrics.json").write_text(json.dumps(metrics_log, indent=2) + "\n", "utf-8")
    print(f"[SFT s={args.seed}] Saved checkpoint to {out} in {time.time()-t0:.1f}s", flush=True)


@torch.no_grad()
def batched_generate(model, tok, prompts: list[str], max_new_tokens: int, temperature: float,
                     batch_size: int = 64) -> list[tuple[list[int], list[int], str]]:
    """Left-padded batched generation returning (prompt_ids, response_ids, decoded_text)."""
    model.eval()
    tok.padding_side = "left"
    results = []
    eos_ids = [tok.eos_token_id]
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end > 0 and im_end not in eos_ids:
        eos_ids.append(im_end)

    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        in_len = enc.input_ids.size(1)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.pad_token_id,
            eos_token_id=eos_ids,
            use_cache=True,
        )
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            seqs = model.generate(**enc, **gen_kwargs)
        for j in range(len(chunk)):
            p_mask = enc.attention_mask[j].bool()
            p_ids = enc.input_ids[j][p_mask].tolist()
            raw_gen = seqs[j, in_len:].tolist()
            # Truncate cleanly after first EOS
            r_ids = []
            for tid in raw_gen:
                r_ids.append(tid)
                if tid in eos_ids:
                    break
            txt = tok.decode(r_ids, skip_special_tokens=True)
            results.append((p_ids, r_ids, txt))
    return results


def grade_batch_parallel(tasks_and_texts: list[tuple[dict, str, str]], workers: int = 16) -> list[dict]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda item: pc.grade_completion(item[0], item[1], mode=item[2]), tasks_and_texts))


def sequence_policy_step(model, optimizer, pad_id: int, samples: list[tuple[list[int], list[int], float]],
                         micro_batch_size: int = 8, ent_coef: float = 0.0, max_grad_norm: float = 1.0) -> tuple[float, float]:
    """Single on-policy update with sequence-mean normalization (exact ratio=1 GRPO gradient)."""
    live = [(p, r, adv) for p, r, adv in samples if abs(adv) > 1e-8 and len(r) > 0]
    if not live:
        return 0.0, 0.0
    model.train()
    optimizer.zero_grad(set_to_none=True)
    denom = float(len(samples))
    ent_vals = []

    for start in range(0, len(live), micro_batch_size):
        sub = live[start:start + micro_batch_size]
        max_len = max(len(p) + len(r) for p, r, _ in sub)
        bs = len(sub)
        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=model.device)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=model.device)
        resp_mask = torch.zeros((bs, max_len - 1), dtype=torch.float32, device=model.device)
        adv_vec = torch.zeros((bs,), dtype=torch.float32, device=model.device)

        for j, (p, r, adv) in enumerate(sub):
            seq = p + r
            L = len(seq)
            input_ids[j, :L] = torch.tensor(seq, device=model.device)
            attn_mask[j, :L] = 1
            # Next-token predictions for response positions p_len .. L-1 live at logits indices p_len-1 .. L-2
            resp_mask[j, len(p) - 1:L - 1] = 1.0
            adv_vec[j] = adv

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits[:, :-1, :].float()
            targets = input_ids[:, 1:]
            log_probs = F.log_softmax(logits, dim=-1)
            tok_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            lengths = resp_mask.sum(dim=1).clamp_min(1.0)
            seq_logp = (tok_logp * resp_mask).sum(dim=1) / lengths
            pg_loss = -(seq_logp * adv_vec).sum() / denom

            if ent_coef > 0.0:
                probs = log_probs.exp()
                tok_ent = -(probs * log_probs).sum(dim=-1)
                seq_ent = (tok_ent * resp_mask).sum(dim=1) / lengths
                ent_vals.append(float(seq_ent.detach().mean()))
                loss = pg_loss - ent_coef * seq_ent.sum() / denom
            else:
                with torch.no_grad():
                    # Cheap sampled-token surprisal proxy for logging when ent_coef == 0
                    ent_vals.append(float((-(tok_logp.detach() * resp_mask).sum(dim=1) / lengths).mean()))
                loss = pg_loss
        loss.backward()

    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm))
    optimizer.step()
    model.eval()
    return grad_norm, (mean(ent_vals) if ent_vals else 0.0)


def evaluate_code_model(model, tok, rows: list[dict], draws: int = 8, max_new_tokens: int = 176) -> dict:
    free_prompts = [format_prompt(tok, r, "free") for r in rows for _ in range(draws)]
    free_outs = batched_generate(model, tok, free_prompts, max_new_tokens=max_new_tokens, temperature=0.8, batch_size=64)
    free_grades = grade_batch_parallel(
        [(rows[idx // draws], txt, "free") for idx, (_, _, txt) in enumerate(free_outs)]
    )

    forced_results = {}
    for mode in ("I", "F"):
        m_prompts = [format_prompt(tok, r, mode) for r in rows]
        m_outs = batched_generate(model, tok, m_prompts, max_new_tokens=max_new_tokens, temperature=0.0, batch_size=64)
        m_grades = grade_batch_parallel([(rows[idx], txt, mode) for idx, (_, _, txt) in enumerate(m_outs)])
        forced_results[mode] = m_grades

    per_item = []
    for i, r in enumerate(rows):
        g_slice = free_grades[i * draws:(i + 1) * draws]
        passed = sum(g["success"] for g in g_slice)
        f_count = sum(g["paradigm"] == "F" for g in g_slice)
        i_count = sum(g["paradigm"] == "I" for g in g_slice)
        valid_p = f_count + i_count
        pass_at_1 = passed / draws
        pass_at_k = 1.0 - (comb(draws - passed, min(draws, 8)) / comb(draws, min(draws, 8))) if draws >= 2 else pass_at_1
        per_item.append(dict(
            id=r["id"],
            family=r["family"],
            pass_at_1=pass_at_1,
            pass_at_8=pass_at_k,
            f_share_all=f_count / draws,
            f_share_valid=(f_count / valid_p) if valid_p > 0 else 0.0,
            i_share_all=i_count / draws,
            format_rate=sum(g["format_ok"] for g in g_slice) / draws,
            forced_I_success=float(forced_results["I"][i]["success"]),
            forced_I_all_passed=float(forced_results["I"][i]["all_passed"]),
            forced_F_success=float(forced_results["F"][i]["success"]),
            forced_F_all_passed=float(forced_results["F"][i]["all_passed"]),
        ))

    summary = {
        k: round(mean(x[k] for x in per_item), 5)
        for k in ("pass_at_1", "pass_at_8", "f_share_all", "f_share_valid", "i_share_all",
                  "format_rate", "forced_I_success", "forced_I_all_passed",
                  "forced_F_success", "forced_F_all_passed")
    }
    return dict(summary=summary, items=per_item)


def run_rl(args):
    set_all_seeds(args.seed + 1000)
    out = Path(args.save_dir)
    if (out / "final_eval.json").exists():
        print(f"[RL {args.method} s={args.seed}] Cached at {out}", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(args.policy_path)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.policy_path), torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True, use_kernels=False,
    ).to(args.device)
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    train_pool = load_jsonl(Path(args.data_dir) / "rl.jsonl")
    dev_rows = load_jsonl(Path(args.data_dir) / "dev.jsonl")[:args.eval_items]
    ood_rows = load_jsonl(Path(args.data_dir) / "ood.jsonl")[:args.eval_items]

    rng = random.Random(f"qwen_rl:{args.seed}")
    history = []
    t0 = time.time()

    for step in range(1, args.rl_steps + 1):
        # Cosine LR
        lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / max(1, args.rl_steps))))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch_rows = rng.sample(train_pool, args.batch_size)
        G = args.group_size
        prompts = [format_prompt(tok, r, "free") for r in batch_rows for _ in range(G)]
        rollouts = batched_generate(model, tok, prompts, max_new_tokens=args.max_new_tokens,
                                    temperature=0.9, batch_size=64)
        grades = grade_batch_parallel(
            [(batch_rows[idx // G], txt, "free") for idx, (_, _, txt) in enumerate(rollouts)]
        )

        # Rare-paradigm quota replenishment for quota-enabled split methods
        quota_replacements = 0
        steered_flags = [False] * len(rollouts)
        if args.method in QUOTA_METHODS and args.floor > 0:
            resample_jobs = []
            for b_idx, r in enumerate(batch_rows):
                g_sub = grades[b_idx * G:(b_idx + 1) * G]
                f_idxs = [j for j, g in enumerate(g_sub) if g["paradigm"] == "F"]
                i_idxs = [j for j, g in enumerate(g_sub) if g["paradigm"] == "I"]
                if len(f_idxs) < args.floor:
                    need = args.floor - len(f_idxs)
                    # Replace excess I / invalid slots from the tail
                    candidates = [j for j in reversed(range(G)) if j not in f_idxs][:need]
                    for c_j in candidates:
                        resample_jobs.append((b_idx * G + c_j, r, "F"))
                elif len(i_idxs) < args.floor:
                    need = args.floor - len(i_idxs)
                    candidates = [j for j in reversed(range(G)) if j not in i_idxs][:need]
                    for c_j in candidates:
                        resample_jobs.append((b_idx * G + c_j, r, "I"))
            if resample_jobs:
                quota_replacements = len(resample_jobs)
                # Keep original free prompt ids for on-policy sequence updates, or steered prompt ids for execution practice!
                s_prompts = [format_prompt(tok, item[1], item[2]) for item in resample_jobs]
                s_outs = batched_generate(model, tok, s_prompts, max_new_tokens=args.max_new_tokens,
                                          temperature=0.85, batch_size=64)
                s_grades = grade_batch_parallel(
                    [(item[1], s_outs[k][2], item[2]) for k, item in enumerate(resample_jobs)]
                )
                for (flat_idx, r, target_p), s_out, s_g in zip(resample_jobs, s_outs, s_grades, strict=True):
                    # Re-wrap under the standard free prompt so the policy internalizes writing target_p on free prompts!
                    free_p_ids = tok.encode(format_prompt(tok, r, "free"), add_special_tokens=False)
                    rollouts[flat_idx] = (free_p_ids, s_out[1], s_out[2])
                    grades[flat_idx] = s_g
                    steered_flags[flat_idx] = True

        # Annealed partial-test shaping decay (strictly 0 after horizon!)
        horizon = args.shaping_steps if args.shaping_steps > 0 else max(1, args.rl_steps * 2 // 5)
        lam = (args.shaping_weight * (1.0 - (step - 1) / horizon)) if (
            args.method in ANNEAL_METHODS and step <= horizon
        ) else 0.0

        train_samples: list[tuple[list[int], list[int], float]] = []
        active_groups = 0
        f_mixed_groups = 0

        for b_idx in range(args.batch_size):
            sl = slice(b_idx * G, (b_idx + 1) * G)
            r_sub = rollouts[sl]
            g_sub = grades[sl]
            st_sub = steered_flags[sl]

            term_r = np.array([float(g["all_passed"]) for g in g_sub], dtype=np.float32)
            exec_r = np.array([
                float(g["all_passed"]) + (lam * float(g["pass_fraction"]) if g["format_ok"] else 0.0)
                for g in g_sub
            ], dtype=np.float32)

            f_hits = [term_r[j] for j, g in enumerate(g_sub) if g["paradigm"] == "F"]
            if f_hits and (0.0 < sum(f_hits) < len(f_hits)):
                f_mixed_groups += 1

            if args.method in ("grpo_joint", "grpo_dapo"):
                std = float(term_r.std())
                if std < 1e-6:
                    advs = np.zeros_like(term_r)
                else:
                    advs = (term_r - float(term_r.mean())) / (std + 1e-6)
                    active_groups += 1
            elif args.method == "grpo_joint_anneal":
                std = float(exec_r.std())
                if std < 1e-6:
                    advs = np.zeros_like(exec_r)
                else:
                    advs = (exec_r - float(exec_r.mean())) / (std + 1e-6)
                    active_groups += 1
            elif args.method in SPLIT_METHODS:
                # Between-paradigm outcome credit on unsteered samples + within-paradigm execution credit on all samples!
                pooled_std = float(exec_r.std()) + 1e-6
                free_mask = np.array([not flag for flag in st_sub], dtype=bool)
                free_mean = float(term_r[free_mask].mean()) if free_mask.any() else float(term_r.mean())
                term_std = float(term_r.std()) + 1e-6

                advs = np.zeros_like(exec_r)
                by_p: dict[str, list[int]] = {}
                for j, g in enumerate(g_sub):
                    by_p.setdefault(g["paradigm"], []).append(j)

                for p_key, idxs in by_p.items():
                    p_exec_mean = float(exec_r[idxs].mean())
                    free_idxs = [j for j in idxs if not st_sub[j]]
                    p_term_mean = float(term_r[free_idxs].mean()) if free_idxs else float(term_r[idxs].mean())
                    between = (p_term_mean - free_mean) / term_std if term_r.std() > 1e-6 else 0.0
                    for j in idxs:
                        within = (exec_r[j] - p_exec_mean) / pooled_std if exec_r[idxs].std() > 1e-6 else 0.0
                        # Steered quota samples receive only within-paradigm execution advantage (preventing forced selection bias),
                        # unless within-paradigm variance is zero and steered sample succeeded where free mean was lower!
                        if st_sub[j]:
                            bonus = max(0.0, (term_r[j] - free_mean) / term_std) * 0.5 if term_r.std() > 1e-6 else 0.0
                            advs[j] = within + bonus
                        else:
                            advs[j] = 0.5 * between + within
                if np.any(np.abs(advs) > 1e-6):
                    active_groups += 1
            else:
                raise ValueError(args.method)

            for (p_ids, r_ids, _), adv in zip(r_sub, advs, strict=True):
                train_samples.append((p_ids, r_ids, float(adv)))

        ent_coef = 0.005 if args.method == "grpo_dapo" else 0.0
        grad_norm, ent_proxy = sequence_policy_step(
            model, optimizer, tok.pad_token_id, train_samples,
            micro_batch_size=args.micro_batch_size, ent_coef=ent_coef,
        )

        f_free_share = mean(g["paradigm"] == "F" for g, st in zip(grades, steered_flags) if not st) if any(not s for s in steered_flags) else 0.0
        acc = mean(g["all_passed"] for g in grades)
        rec = dict(
            step=step, acc=round(acc, 4), f_free_share=round(f_free_share, 4),
            active_groups=active_groups, f_mixed_groups=f_mixed_groups,
            quota_replacements=quota_replacements, shaping_lambda=round(lam, 4),
            grad_norm=round(grad_norm, 4), entropy_proxy=round(ent_proxy, 4),
            elapsed_s=round(time.time() - t0, 2),
        )
        history.append(rec)
        if step % 10 == 0 or step in (1, args.rl_steps):
            print(f"[RL {args.method} s={args.seed}] step {step}/{args.rl_steps} acc={acc:.3f} "
                  f"P_free(F)={f_free_share:.3f} active={active_groups}/{args.batch_size} "
                  f"lam={lam:.2f} grad={grad_norm:.3f} ({time.time()-t0:.1f}s)", flush=True)

        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.rl_steps:
            py_rng, np_rng, th_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
            cu_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            d_mid = evaluate_code_model(model, tok, dev_rows, draws=args.mid_eval_draws, max_new_tokens=args.max_new_tokens)
            o_mid = evaluate_code_model(model, tok, ood_rows, draws=args.mid_eval_draws, max_new_tokens=args.max_new_tokens)
            (out / f"eval_step{step}.json").write_text(
                json.dumps(dict(step=step, dev_summary=d_mid["summary"], ood_summary=o_mid["summary"]), indent=2) + "\n",
                "utf-8",
            )
            print(f"  [MID-EVAL step {step}] ID p1={d_mid['summary']['pass_at_1']:.3f} P(F)={d_mid['summary']['f_share_all']:.3f} FF={d_mid['summary']['forced_F_success']:.3f} | "
                  f"OOD p1={o_mid['summary']['pass_at_1']:.3f} p8={o_mid['summary']['pass_at_8']:.3f} P(F)={o_mid['summary']['f_share_all']:.3f}", flush=True)
            random.setstate(py_rng)
            np.random.set_state(np_rng)
            torch.set_rng_state(th_rng)
            if cu_rng is not None:
                torch.cuda.set_rng_state_all(cu_rng)

    (out / "train_history.jsonl").write_text("\n".join(json.dumps(x) for x in history) + "\n", "utf-8")
    print(f"[RL {args.method} s={args.seed}] Running final ID dev & Held-out OOD evaluation...", flush=True)
    dev_res = evaluate_code_model(model, tok, dev_rows, draws=args.eval_draws, max_new_tokens=args.max_new_tokens)
    ood_res = evaluate_code_model(model, tok, ood_rows, draws=args.eval_draws, max_new_tokens=args.max_new_tokens)
    final_payload = dict(
        method=args.method, seed=args.seed, rl_steps=args.rl_steps, duration_s=round(time.time() - t0, 2),
        dev_summary=dev_res["summary"], ood_summary=ood_res["summary"],
        dev_items=dev_res["items"], ood_items=ood_res["items"],
    )
    (out / "final_eval.json").write_text(json.dumps(final_payload, indent=2, ensure_ascii=False) + "\n", "utf-8")
    if args.save_weights:
        model.save_pretrained(out / "policy_final")
        tok.save_pretrained(out / "policy_final")
    print(f"[RL {args.method} s={args.seed}] DONE! ID Pass@1={dev_res['summary']['pass_at_1']:.3f} P(F)={dev_res['summary']['f_share_all']:.3f} | "
          f"OOD Pass@1={ood_res['summary']['pass_at_1']:.3f} Pass@8={ood_res['summary']['pass_at_8']:.3f} P(F)={ood_res['summary']['f_share_all']:.3f}", flush=True)


def run_eval_only(args):
    set_all_seeds(args.seed + 2000)
    out = Path(args.out_json)
    if out.exists():
        print(f"[EVAL] Cached at {out}", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.policy_path)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.policy_path), torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True, use_kernels=False,
    ).to(args.device)
    dev_rows = load_jsonl(Path(args.data_dir) / "dev.jsonl")[:args.eval_items]
    ood_rows = load_jsonl(Path(args.data_dir) / "ood.jsonl")[:args.eval_items]
    dev_res = evaluate_code_model(model, tok, dev_rows, draws=args.eval_draws, max_new_tokens=args.max_new_tokens)
    ood_res = evaluate_code_model(model, tok, ood_rows, draws=args.eval_draws, max_new_tokens=args.max_new_tokens)
    payload = dict(checkpoint=str(args.policy_path), seed=args.seed,
                   dev_summary=dev_res["summary"], ood_summary=ood_res["summary"],
                   dev_items=dev_res["items"], ood_items=ood_res["items"])
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"[EVAL {args.policy_path}] ID Pass@1={dev_res['summary']['pass_at_1']:.3f} P(F)={dev_res['summary']['f_share_all']:.3f} | "
          f"OOD Pass@1={ood_res['summary']['pass_at_1']:.3f} P(F)={ood_res['summary']['f_share_all']:.3f}", flush=True)


def run_bench_rollout(args):
    """Compare PyTorch HF Batched Rollout vs vLLM PagedAttention Engine (verl stack) on L40."""
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.model_path)
    rows = load_jsonl(Path(args.data_dir) / "dev.jsonl")[:64]
    prompts = [format_prompt(tok, r, "free") for r in rows]

    results = {}
    if args.engine in ("hf", "both"):
        torch.cuda.reset_peak_memory_stats()
        model = AutoModelForCausalLM.from_pretrained(
            str(args.model_path), torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True, use_kernels=False,
        ).to("cuda")
        # Warmup
        _ = batched_generate(model, tok, prompts[:8], max_new_tokens=64, temperature=0.9, batch_size=8)
        torch.cuda.synchronize()
        t0 = time.time()
        expanded = [p for p in prompts for _ in range(8)]
        outs = batched_generate(model, tok, expanded, max_new_tokens=160, temperature=0.9, batch_size=64)
        torch.cuda.synchronize()
        dt = time.time() - t0
        gen_toks = sum(len(r_ids) for _, r_ids, _ in outs)
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        results["hf_sdpa_batched"] = dict(
            prompts=len(prompts), group_size=8, completions=len(outs),
            generated_tokens=gen_toks, elapsed_s=round(dt, 3),
            tokens_per_s=round(gen_toks / dt, 1), completions_per_s=round(len(outs) / dt, 2),
            peak_memory_gb=round(peak_gb, 2),
        )
        del model
        torch.cuda.empty_cache()

    if args.engine in ("vllm", "both"):
        from vllm import LLM, SamplingParams
        llm = LLM(model=str(args.model_path), dtype="bfloat16", tensor_parallel_size=1,
                  gpu_memory_utilization=0.75, max_model_len=1024, enforce_eager=False)
        sp_warm = SamplingParams(n=2, temperature=0.9, top_p=0.95, max_tokens=64)
        _ = llm.generate(prompts[:4], sp_warm, use_tqdm=False)
        sp = SamplingParams(n=8, temperature=0.9, top_p=0.95, max_tokens=160)
        t0 = time.time()
        v_outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.time() - t0
        gen_toks = sum(len(o.token_ids) for req in v_outs for o in req.outputs)
        n_comp = sum(len(req.outputs) for req in v_outs)
        results["vllm_paged_attention"] = dict(
            prompts=len(prompts), group_size=8, completions=n_comp,
            generated_tokens=gen_toks, elapsed_s=round(dt, 3),
            tokens_per_s=round(gen_toks / dt, 1), completions_per_s=round(n_comp / dt, 2),
        )

    out.write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    print(json.dumps(results, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--data_dir", default=str(DEFAULT_DATA))
    p_prep.add_argument("--seed", type=int, default=2026)
    p_prep.add_argument("--sft_i_share", type=float, default=0.85)

    p_sft = sub.add_parser("sft")
    p_sft.add_argument("--model_path", default=str(DEFAULT_MODEL))
    p_sft.add_argument("--data_dir", default=str(DEFAULT_DATA))
    p_sft.add_argument("--save_dir", required=True)
    p_sft.add_argument("--seed", type=int, default=1)
    p_sft.add_argument("--device", default="cuda")
    p_sft.add_argument("--lr", type=float, default=2e-5)
    p_sft.add_argument("--batch_size", type=int, default=8)
    p_sft.add_argument("--accum_steps", type=int, default=2)
    p_sft.add_argument("--max_steps", type=int, default=80)
    p_sft.add_argument("--max_seq_len", type=int, default=512)

    p_rl = sub.add_parser("rl")
    p_rl.add_argument("--policy_path", required=True)
    p_rl.add_argument("--data_dir", default=str(DEFAULT_DATA))
    p_rl.add_argument("--save_dir", required=True)
    p_rl.add_argument("--method", choices=METHODS, required=True)
    p_rl.add_argument("--seed", type=int, default=1)
    p_rl.add_argument("--device", default="cuda")
    p_rl.add_argument("--lr", type=float, default=5e-6)
    p_rl.add_argument("--rl_steps", type=int, default=75)
    p_rl.add_argument("--batch_size", type=int, default=8)
    p_rl.add_argument("--micro_batch_size", type=int, default=8)
    p_rl.add_argument("--group_size", type=int, default=8)
    p_rl.add_argument("--floor", type=int, default=2)
    p_rl.add_argument("--shaping_weight", type=float, default=0.5)
    p_rl.add_argument("--shaping_steps", type=int, default=30)
    p_rl.add_argument("--max_new_tokens", type=int, default=160)
    p_rl.add_argument("--eval_items", type=int, default=90)
    p_rl.add_argument("--eval_draws", type=int, default=8)
    p_rl.add_argument("--eval_every", type=int, default=0)
    p_rl.add_argument("--mid_eval_draws", type=int, default=4)
    p_rl.add_argument("--save_weights", action="store_true")

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--policy_path", required=True)
    p_ev.add_argument("--data_dir", default=str(DEFAULT_DATA))
    p_ev.add_argument("--out_json", required=True)
    p_ev.add_argument("--seed", type=int, default=1)
    p_ev.add_argument("--device", default="cuda")
    p_ev.add_argument("--max_new_tokens", type=int, default=160)
    p_ev.add_argument("--eval_items", type=int, default=90)
    p_ev.add_argument("--eval_draws", type=int, default=8)

    p_bn = sub.add_parser("bench_rollout")
    p_bn.add_argument("--model_path", default=str(DEFAULT_MODEL))
    p_bn.add_argument("--data_dir", default=str(DEFAULT_DATA))
    p_bn.add_argument("--out_json", default="records/v5_qwen_code/rollout_engine_bench.json")
    p_bn.add_argument("--engine", choices=("hf", "vllm", "both"), default="both")

    args = p.parse_args()
    if args.cmd == "prepare":
        m = pc.build_dataset(Path(args.data_dir), seed=args.seed, sft_i_share=args.sft_i_share)
        print("Prepared dataset:", json.dumps(m), flush=True)
    elif args.cmd == "sft":
        run_sft(args)
    elif args.cmd == "rl":
        run_rl(args)
    elif args.cmd == "eval":
        run_eval_only(args)
    elif args.cmd == "bench_rollout":
        run_bench_rollout(args)


if __name__ == "__main__":
    main()
