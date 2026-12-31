"""Fast vLLM evaluator for real MBPP test (500) + HumanEval (164) + optional forced-I/F checks."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from math import comb
from pathlib import Path
from statistics import mean
import sys
import time

import datasets
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from real_mbpp_rlvr import (
    CACHE_DIR,
    build_prompt_text,
    grade_humaneval_one,
    grade_mbpp_one,
)


def eval_split_vllm(llm: LLM, tok, rows: list[dict], bench: str, grader, draws: int, max_new_tokens: int) -> dict:
    sp = SamplingParams(n=draws, temperature=0.8, top_p=0.95, max_tokens=max_new_tokens, stop=["<|im_end|>"])
    prompts = [build_prompt_text(tok, r, bench, "free") for r in rows]
    outs = llm.generate(prompts, sp, use_tqdm=False)
    flat = [(i, o.text) for i, req in enumerate(outs) for o in req.outputs]
    with ThreadPoolExecutor(max_workers=16) as pool:
        grades = list(pool.map(lambda it: grader(rows[it[0]], it[1]), flat))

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
            id=i,
            pass_at_1=p1,
            pass_at_8=p8,
            i_share=sum(g["paradigm"] == "I" for g in sl) / draws,
            f_share=sum(g["paradigm"] == "F" for g in sl) / draws,
            mixed_share=sum(g["paradigm"] == "mixed" for g in sl) / draws,
            both_if_pass=float("I" in p_ok and "F" in p_ok),
        ))

    # Also measure forced-I / forced-F greedy capability (1 draw each, fast!)
    sp_g = SamplingParams(n=1, temperature=0.0, max_tokens=max_new_tokens, stop=["<|im_end|>"])
    fi_prompts = [build_prompt_text(tok, r, bench, "I") for r in rows]
    ff_prompts = [build_prompt_text(tok, r, bench, "F") for r in rows]
    fi_outs = llm.generate(fi_prompts, sp_g, use_tqdm=False)
    ff_outs = llm.generate(ff_prompts, sp_g, use_tqdm=False)
    with ThreadPoolExecutor(max_workers=16) as pool:
        fi_gr = list(pool.map(lambda it: grader(rows[it[0]], it[1].outputs[0].text), enumerate(fi_outs)))
        ff_gr = list(pool.map(lambda it: grader(rows[it[0]], it[1].outputs[0].text), enumerate(ff_outs)))
    for i in range(len(rows)):
        per_item[i]["forced_I_success"] = float(fi_gr[i]["all_passed"] and fi_gr[i]["paradigm"] == "I")
        per_item[i]["forced_I_all_passed"] = float(fi_gr[i]["all_passed"])
        per_item[i]["forced_F_success"] = float(ff_gr[i]["all_passed"] and ff_gr[i]["paradigm"] == "F")
        per_item[i]["forced_F_all_passed"] = float(ff_gr[i]["all_passed"])

    return {
        "summary": {
            "n": len(rows),
            "draws": draws,
            "pass_at_1": round(mean(x["pass_at_1"] for x in per_item), 5),
            "pass_at_8": round(mean(x["pass_at_8"] for x in per_item), 5),
            "i_share": round(mean(x["i_share"] for x in per_item), 5),
            "f_share": round(mean(x["f_share"] for x in per_item), 5),
            "mixed_share": round(mean(x["mixed_share"] for x in per_item), 5),
            "both_if_pass_rate": round(mean(x["both_if_pass"] for x in per_item), 5),
            "forced_I_success": round(mean(x["forced_I_success"] for x in per_item), 5),
            "forced_I_all_passed": round(mean(x["forced_I_all_passed"] for x in per_item), 5),
            "forced_F_success": round(mean(x["forced_F_success"] for x in per_item), 5),
            "forced_F_all_passed": round(mean(x["forced_F_all_passed"] for x in per_item), 5),
            "counts": dict(ctr),
        },
        "items": per_item,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--save_path", required=True)
    p.add_argument("--meta_json", default="")
    p.add_argument("--eval_mbpp_n", type=int, default=500)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=384)
    p.add_argument("--gpu_mem_util", type=float, default=0.80)
    args = p.parse_args()

    t0 = time.time()
    mbpp = datasets.load_dataset("google-research-datasets/mbpp", "full", cache_dir=CACHE_DIR, download_mode="reuse_dataset_if_exists")
    mbpp_test = list(mbpp["test"])[:args.eval_mbpp_n]
    he_test = list(datasets.load_dataset("openai/openai_humaneval", cache_dir=CACHE_DIR, download_mode="reuse_dataset_if_exists")["test"])
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    llm = LLM(model=args.model_path, dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=args.gpu_mem_util, trust_remote_code=True, seed=1)

    res = {
        "mbpp_test": eval_split_vllm(llm, tok, mbpp_test, "mbpp", grade_mbpp_one, args.draws, args.max_new_tokens),
        "humaneval": eval_split_vllm(llm, tok, he_test, "humaneval", grade_humaneval_one, args.draws, args.max_new_tokens),
        "eval_duration_s": round(time.time() - t0, 1),
    }
    if args.meta_json and Path(args.meta_json).exists():
        meta = json.loads(Path(args.meta_json).read_text("utf-8"))
        meta.update(res)
        payload = meta
    else:
        payload = res
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.save_path).write_text(json.dumps(payload, indent=2) + "\n", "utf-8")
    print("[VLLM EVAL DONE %.1fs]" % res["eval_duration_s"], flush=True)
    print(json.dumps({k: res[k]["summary"] for k in ("mbpp_test", "humaneval")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
