"""Recompute public rates, or audit two private reports and print an anonymized aggregate."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from transfer_math import grade, metrics, sha256


def recompute(counts):
    n = counts["items"]
    return dict(items=n, scorable=n, correct=counts["correct"],
                accuracy=counts["correct"] / n, scorable_accuracy=counts["correct"] / n,
                answer_match_rate=counts["matches"] / n, invalid_rate=counts["invalid"] / n,
                truncated_rate=counts["truncated"] / n, mean_generated_tokens=counts["generated_tokens"] / n)


def summarize(base, arith_sft):
    result = {"models": {}}
    fields = ("dataset", "variant", "protocol", "total_items", "eval_sha256", "prompts_sha256",
              "tokenizer_fingerprint", "max_new_tokens", "max_rows", "device", "dtype", "greedy")
    for name, path in (("base", base), ("arith_sft", arith_sft)):
        report = json.loads(path.read_text("utf-8"))
        rows = report["per_item"]
        shared = {k: report[k] for k in fields}
        tasks = [(r["question"], r["answer"]) for r in rows]
        if name == "base":
            if (shared["dataset"], shared["protocol"]) != ("gsm8k_dev", "direct"):
                raise ValueError("expected direct transfer on GSM8K dev")
            result.update(shared)
            common = tasks
        elif tasks != common or not shared.items() <= result.items():
            raise ValueError("mismatched questions or decoding settings")
        counts = Counter(items=len(rows))
        for row in rows:
            scoring = grade(row["completion"], row["answer"], not row["truncated"])
            if not scoring.items() <= row.items() or not scoring["scorable"]:
                raise ValueError("wrong per-item grade")
            counts.update(correct=int(row["correct"]), matches=int(row["answer_match"]),
                          invalid=int(row["invalid"]), truncated=int(row["truncated"]),
                          invalid_and_truncated=int(row["invalid"] and row["truncated"]),
                          generated_tokens=row["generated_tokens"])
        if recompute(counts) != report["metrics"] or metrics(rows) != report["metrics"]:
            raise ValueError("inconsistent aggregate")
        result["models"][name] = dict(checkpoint_sha256=report["checkpoint_sha256"],
                                     config_sha256=report["config_sha256"], report_sha256=sha256(path),
                                     counts=dict(counts), metrics=recompute(counts))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", nargs=2, type=Path, metavar=("BASE", "ARITH_SFT"))
    args = parser.parse_args()
    if args.raw:
        print(json.dumps(summarize(*args.raw), indent=2))
    else:
        public = json.loads(Path(__file__).with_name("pilot.json").read_text("utf-8"))
        for name, model in public["models"].items():
            stats = recompute(model["counts"])
            if stats != model["metrics"]:
                raise ValueError("archived metrics do not match counts")
            print(name, json.dumps(stats))
