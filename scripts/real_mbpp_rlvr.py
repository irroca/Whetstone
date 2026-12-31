"""Dual-paradigm RLVR on REAL MBPP train (374) -> held-out MBPP val/test (90/500) & HumanEval (164).

Applies the exact same strategy_split_anneal algorithm (AST I/F classification, floor=2
steered resampling re-wrapped under neutral prompt, free_mask baseline isolation, linearly
annealed partial-test pass_fraction shaping) to official Qwen2.5-3B-Instruct with ZERO
synthetic SFT.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from math import comb
import os
from pathlib import Path
import random
import re
import signal
from statistics import mean
import subprocess
import sys
import time

import datasets
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.pyfunc import extract_code

METHODS = ("grpo_joint", "grpo_dapo", "strategy_split_anneal", "strategy_split_only")
CACHE_DIR = str(ROOT / ".hf-cache/datasets")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def classify_paradigm_real(code: str | None) -> str:
    """Classify Python code into 'I' (loops only), 'F' (declarative/comp/HOF/recursion), 'mixed', or 'invalid'."""
    if not code:
        return "invalid"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "invalid"
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    if not fns:
        return "invalid"
    has_loop = has_comp_or_rec = False
    for fn in fns:
        for n in ast.walk(fn):
            if n is fn:
                continue
            if isinstance(n, (ast.For, ast.AsyncFor, ast.While)):
                has_loop = True
            elif isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)):
                has_comp_or_rec = True
            elif isinstance(n, ast.Call):
                callee = n.func.id if isinstance(n.func, ast.Name) else (n.func.attr if isinstance(n.func, ast.Attribute) else None)
                if callee in {"map", "filter", "reduce"}:
                    has_comp_or_rec = True
                if isinstance(n.func, ast.Name) and n.func.id == fn.name:
                    has_comp_or_rec = True
    if has_loop and not has_comp_or_rec:
        return "I"
    if not has_loop:
        return "F"
    return "mixed"


def build_prompt_text(tok, ex: dict, bench: str, mode: str = "free") -> str:
    if bench == "mbpp":
        hint = ex["test_list"][0]
        m = re.search(r"assert\s+([A-Za-z_]\w*)\s*\(", hint)
        fn_hint = f" Define function `{m.group(1)}`." if m else ""
        base_q = f"Write a Python function to solve this task.{fn_hint} Return only a ```python code block.\n\n{ex['text']}\nExample test:\n{hint}"
    elif bench == "humaneval":
        base_q = f"Complete the following Python function. Return only the full function in a ```python code block.\n\n```python\n{ex['prompt']}```"
    else:
        raise ValueError(bench)

    if mode == "I":
        base_q += "\n\nStyle requirement: use explicit `for`/`while` loops (avoid comprehensions, lambda, map/filter/reduce, or recursion)."
    elif mode == "F":
        base_q += "\n\nStyle requirement: use a functional/declarative style (comprehensions, map/filter/zip, recursion, or built-in expressions; avoid explicit `for`/`while` loops)."

    return tok.apply_chat_template([{"role": "user", "content": base_q}], tokenize=False, add_generation_prompt=True)


def run_asserts_isolated(code: str | None, setup_code: str, asserts: list[str], timeout_s: float = 2.0) -> tuple[int, int]:
    """Return (num_passed, num_total) for a list of assert statements."""
    total = len(asserts)
    if not code or total == 0:
        return 0, total
    parts = [code]
    if setup_code:
        parts.append(setup_code)
    parts.append("_passed = 0")
    for a in asserts:
        a_clean = a.strip()
        parts.append(f"try:\n    {a_clean}\n    _passed += 1\nexcept Exception:\n    pass")
    parts.append("print(f'__PASSED__={_passed}')")
    script = "\n\n".join(parts) + "\n"
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", script],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            start_new_session=True,
        )
        try:
            out, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return 0, total
        m = re.search(r"__PASSED__=(\d+)", out or "")
        return (int(m.group(1)), total) if m else (0, total)
    except Exception:
        return 0, total


def grade_mbpp_one(ex: dict, text: str) -> dict:
    code = extract_code(text)
    paradigm = classify_paradigm_real(code)
    format_ok = paradigm in ("I", "F", "mixed")
    if not format_ok:
        return dict(paradigm="invalid", format_ok=False, all_passed=False, pass_fraction=0.0, success=False)
    passed, total = run_asserts_isolated(code, ex.get("test_setup_code") or "", ex["test_list"])
    all_ok = (passed == total and total > 0)
    return dict(
        paradigm=paradigm,
        format_ok=True,
        all_passed=all_ok,
        pass_fraction=passed / max(1, total),
        success=all_ok,
    )


def grade_humaneval_one(ex: dict, text: str) -> dict:
    code = extract_code(text)
    paradigm = classify_paradigm_real(code)
    if paradigm not in ("I", "F", "mixed"):
        return dict(paradigm="invalid", format_ok=False, all_passed=False)
    m_def = re.search(rf"^def\s+{re.escape(ex['entry_point'])}\b", ex["prompt"], re.M)
    prefix = ""
    if m_def:
        hdr = ex["prompt"][:m_def.start()]
        missing_imports = [
            ln for ln in hdr.splitlines()
            if ln.strip().startswith(("import ", "from ")) and ln.strip() not in code
        ]
        if missing_imports:
            prefix = "\n".join(missing_imports) + "\n\n"
    script = prefix + code + "\n\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n"
    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", script],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=2.5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            return dict(paradigm=paradigm, format_ok=True, all_passed=False)
        return dict(paradigm=paradigm, format_ok=True, all_passed=(rc == 0))
    except Exception:
        return dict(paradigm=paradigm, format_ok=True, all_passed=False)


@torch.no_grad()
def batched_generate(model, tok, prompts: list[str], max_new_tokens: int, temperature: float,
                     batch_size: int = 32) -> list[tuple[list[int], list[int], str]]:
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
        gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=eos_ids, use_cache=True)
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            seqs = model.generate(**enc, **gen_kwargs)
        for j in range(len(chunk)):
            p_ids = enc.input_ids[j][enc.attention_mask[j].bool()].tolist()
            r_ids = []
            for tid in seqs[j, in_len:].tolist():
                r_ids.append(tid)
                if tid in eos_ids:
                    break
            results.append((p_ids, r_ids, tok.decode(r_ids, skip_special_tokens=True)))
    return results


def sequence_policy_step(model, optimizer, pad_id: int, samples: list[tuple[list[int], list[int], float]],
                         micro_batch_size: int = 2, ent_coef: float = 0.0, max_grad_norm: float = 1.0) -> tuple[float, float]:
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
                    ent_vals.append(float((-(tok_logp.detach() * resp_mask).sum(dim=1) / lengths).mean()))
                loss = pg_loss
        loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm))
    optimizer.step()
    model.eval()
    return gn, (mean(ent_vals) if ent_vals else 0.0)


def eval_benchmarks(model, tok, mbpp_test: list[dict], he_test: list[dict], draws: int = 8, max_new_tokens: int = 256) -> dict:
    out = {}
    for bench, rows, grader in (("mbpp_test", mbpp_test, grade_mbpp_one), ("humaneval", he_test, grade_humaneval_one)):
        prompts = [build_prompt_text(tok, r, "mbpp" if bench == "mbpp_test" else "humaneval", "free")
                   for r in rows for _ in range(draws)]
        gens = batched_generate(model, tok, prompts, max_new_tokens=max_new_tokens, temperature=0.8, batch_size=64)
        with ThreadPoolExecutor(max_workers=16) as pool:
            grades = list(pool.map(lambda item: grader(rows[item[0] // draws], item[1][2]), enumerate(gens)))
        per_item = []
        ctr = Counter()
        for i in range(len(rows)):
            sl = grades[i * draws:(i + 1) * draws]
            passed = sum(bool(g["all_passed"]) for g in sl)
            for g in sl:
                ctr[g["paradigm"]] += 1
            p1 = passed / draws
            p8 = 1.0 - (comb(draws - passed, min(draws, 8)) / comb(draws, min(draws, 8))) if draws >= 2 else p1
            p_ok = {g["paradigm"] for g in sl if g["all_passed"]}
            per_item.append(dict(
                id=i, pass_at_1=p1, pass_at_8=p8,
                i_share=sum(g["paradigm"] == "I" for g in sl) / draws,
                f_share=sum(g["paradigm"] == "F" for g in sl) / draws,
                mixed_share=sum(g["paradigm"] == "mixed" for g in sl) / draws,
                both_if_pass=float("I" in p_ok and "F" in p_ok),
            ))
        out[bench] = {
            "summary": {
                "n": len(rows),
                "pass_at_1": round(mean(x["pass_at_1"] for x in per_item), 5),
                "pass_at_8": round(mean(x["pass_at_8"] for x in per_item), 5),
                "i_share": round(mean(x["i_share"] for x in per_item), 5),
                "f_share": round(mean(x["f_share"] for x in per_item), 5),
                "mixed_share": round(mean(x["mixed_share"] for x in per_item), 5),
                "both_if_pass_rate": round(mean(x["both_if_pass"] for x in per_item), 5),
                "counts": dict(ctr),
            },
            "items": per_item,
        }
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--policy_path", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--rl_steps", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--micro_batch_size", type=int, default=2)
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument("--floor", type=int, default=2)
    p.add_argument("--shaping_weight", type=float, default=0.5)
    p.add_argument("--shaping_steps", type=int, default=24)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--eval_draws", type=int, default=8)
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument("--save_final_model", default="")
    p.add_argument("--eval_mbpp_n", type=int, default=200)
    args = p.parse_args()

    out = Path(args.save_dir)
    if (out / "final_eval.json").exists():
        print(f"[MBPP {args.method} s={args.seed}] Cached at {out}", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    set_all_seeds(args.seed + 3000)

    mbpp = datasets.load_dataset("google-research-datasets/mbpp", "full", cache_dir=CACHE_DIR, download_mode="reuse_dataset_if_exists")
    mbpp_train = list(mbpp["train"])
    mbpp_test = list(mbpp["test"])[:args.eval_mbpp_n]
    he_test = list(datasets.load_dataset("openai/openai_humaneval", cache_dir=CACHE_DIR, download_mode="reuse_dataset_if_exists")["test"])

    tok = AutoTokenizer.from_pretrained(args.policy_path, local_files_only=True, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.policy_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, use_kernels=False,
    ).to("cuda")

    if args.eval_only:
        res = eval_benchmarks(model, tok, mbpp_test, he_test, draws=args.eval_draws, max_new_tokens=args.max_new_tokens)
        (out / "final_eval.json").write_text(json.dumps(dict(method="zeroshot", **res), indent=2) + "\n", "utf-8")
        print(json.dumps({k: v["summary"] for k, v in res.items()}, indent=2), flush=True)
        return 0

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(f"mbpp_rl:{args.seed}")
    history = []
    t0 = time.time()
    quota_on = args.method in ("strategy_split_anneal", "strategy_split_only") and args.floor > 0
    split_on = args.method in ("strategy_split_anneal", "strategy_split_only")
    anneal_on = args.method == "strategy_split_anneal"

    for step in range(1, args.rl_steps + 1):
        lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / max(1, args.rl_steps))))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        batch_rows = rng.sample(mbpp_train, args.batch_size)
        G = args.group_size
        prompts = [build_prompt_text(tok, r, "mbpp", "free") for r in batch_rows for _ in range(G)]
        rollouts = batched_generate(model, tok, prompts, max_new_tokens=args.max_new_tokens, temperature=0.9, batch_size=32)
        with ThreadPoolExecutor(max_workers=16) as pool:
            grades = list(pool.map(lambda it: grade_mbpp_one(batch_rows[it[0] // G], it[1][2]), enumerate(rollouts)))

        steered = [False] * len(rollouts)
        qrep = 0
        if quota_on:
            rjobs = []
            for bi, r in enumerate(batch_rows):
                gs = grades[bi * G:(bi + 1) * G]
                f_idxs = [j for j, g in enumerate(gs) if g["paradigm"] == "F"]
                i_idxs = [j for j, g in enumerate(gs) if g["paradigm"] == "I"]
                need_f = max(0, args.floor - len(f_idxs))
                need_i = max(0, args.floor - len(i_idxs))
                protected = set(f_idxs[:args.floor]) | set(i_idxs[:args.floor])
                cands = [j for j in reversed(range(G)) if j not in protected]
                for _ in range(need_f):
                    if cands:
                        rjobs.append((bi * G + cands.pop(0), r, "F"))
                for _ in range(need_i):
                    if cands:
                        rjobs.append((bi * G + cands.pop(0), r, "I"))
            if rjobs:
                qrep = len(rjobs)
                sp = [build_prompt_text(tok, r, "mbpp", tp) for _, r, tp in rjobs]
                so = batched_generate(model, tok, sp, max_new_tokens=args.max_new_tokens, temperature=0.85, batch_size=32)
                with ThreadPoolExecutor(max_workers=16) as pool:
                    sg = list(pool.map(lambda it: grade_mbpp_one(rjobs[it[0]][1], it[1][2]), enumerate(so)))
                for (fi, r, _), sout, sgr in zip(rjobs, so, sg, strict=True):
                    free_ids = tok.encode(build_prompt_text(tok, r, "mbpp", "free"), add_special_tokens=False)
                    rollouts[fi] = (free_ids, sout[1], sout[2])
                    grades[fi] = sgr
                    steered[fi] = True

        lam = (args.shaping_weight * (1.0 - (step - 1) / args.shaping_steps)) if (anneal_on and step <= args.shaping_steps) else 0.0
        samples = []
        active = 0
        for bi in range(args.batch_size):
            sl = slice(bi * G, (bi + 1) * G)
            rs, gs, st = rollouts[sl], grades[sl], steered[sl]
            term_r = np.array([float(g["all_passed"]) for g in gs], dtype=np.float32)
            exec_r = np.array([float(g["all_passed"]) + (lam * float(g["pass_fraction"]) if g["format_ok"] else 0.0) for g in gs], dtype=np.float32)
            if not split_on:
                sd = float(term_r.std())
                advs = np.zeros_like(term_r) if sd < 1e-6 else (term_r - float(term_r.mean())) / (sd + 1e-6)
                if sd >= 1e-6:
                    active += 1
            else:
                pooled_sd = float(exec_r.std()) + 1e-6
                fmask = np.array([not fl for fl in st], dtype=bool)
                fmean = float(term_r[fmask].mean()) if fmask.any() else float(term_r.mean())
                tsd = float(term_r.std()) + 1e-6
                advs = np.zeros_like(exec_r)
                by_p: dict[str, list[int]] = {}
                for j, g in enumerate(gs):
                    by_p.setdefault(g["paradigm"], []).append(j)
                for pk, idxs in by_p.items():
                    pm_exec = float(exec_r[idxs].mean())
                    f_idxs = [j for j in idxs if not st[j]]
                    pm_term = float(term_r[f_idxs].mean()) if f_idxs else float(term_r[idxs].mean())
                    between = (pm_term - fmean) / tsd if term_r.std() > 1e-6 else 0.0
                    for j in idxs:
                        within = (exec_r[j] - pm_exec) / pooled_sd if exec_r[idxs].std() > 1e-6 else 0.0
                        if st[j]:
                            bonus = max(0.0, (term_r[j] - fmean) / tsd) * 0.5 if term_r.std() > 1e-6 else 0.0
                            advs[j] = within + bonus
                        else:
                            advs[j] = 0.5 * between + within
                if np.any(np.abs(advs) > 1e-6):
                    active += 1
            for (p_ids, r_ids, _), a in zip(rs, advs, strict=True):
                samples.append((p_ids, r_ids, float(a)))

        gn, ent = sequence_policy_step(model, optimizer, tok.pad_token_id, samples,
                                       micro_batch_size=args.micro_batch_size,
                                       ent_coef=0.005 if args.method == "grpo_dapo" else 0.0)
        acc = mean(g["all_passed"] for g in grades)
        free_i = mean(g["paradigm"] == "I" for g, s in zip(grades, steered) if not s)
        free_f = mean(g["paradigm"] == "F" for g, s in zip(grades, steered) if not s)
        history.append(dict(step=step, acc=round(acc, 4), i_free=round(free_i, 4), f_free=round(free_f, 4),
                            active=active, qrep=qrep, lam=round(lam, 4), grad=round(gn, 4), ent=round(ent, 4),
                            elapsed_s=round(time.time() - t0, 1)))
        if step % 10 == 0 or step in (1, args.rl_steps):
            print(f"[MBPP {args.method} s={args.seed}] step {step}/{args.rl_steps} acc={acc:.3f} I={free_i:.3f} F={free_f:.3f} active={active}/{args.batch_size} qrep={qrep} lam={lam:.2f} ({time.time()-t0:.1f}s)", flush=True)

    (out / "train_history.jsonl").write_text("\n".join(json.dumps(x) for x in history) + "\n", "utf-8")
    meta = dict(method=args.method, seed=args.seed, rl_steps=args.rl_steps, duration_s=round(time.time() - t0, 1))
    if args.save_final_model:
        save_m = Path(args.save_final_model)
        save_m.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_m)
        tok.save_pretrained(save_m)
        (out / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
        print(f"[MBPP {args.method} s={args.seed}] TRAIN DONE ({meta['duration_s']}s), saved model to {save_m}", flush=True)
        return 0
    if args.skip_eval:
        (out / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", "utf-8")
        return 0
    res = eval_benchmarks(model, tok, mbpp_test, he_test, draws=args.eval_draws, max_new_tokens=args.max_new_tokens)
    payload = dict(**meta, **res)
    (out / "final_eval.json").write_text(json.dumps(payload, indent=2) + "\n", "utf-8")
    print(f"[MBPP {args.method} s={args.seed}] DONE! mbpp_test={res['mbpp_test']['summary']} | humaneval={res['humaneval']['summary']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
