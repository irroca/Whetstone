"""Post-hoc CPU diagnostic, on the first 40 transpose pairs of the rectangle dev split."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from composition_tasks import grade, subtotals
from plan_tasks import sha256


def probe_prefix(row, plan, oracle):
    if row["family"] != "grid2x3" or plan not in ("A","B"):
        raise ValueError("expected a rectangle and an A/B action")
    if not oracle:
        return plan
    return plan + ":" + ",".join(map(str, subtotals(row,plan))) + "="


def count(rows):
    counts = {}
    for r in rows:
        prefix = probe_prefix(r, r["plan"], r["oracle"])
        mode = r["plan"] + ("_oracle" if r["oracle"] else "_only")
        shape = f"{len(r['values'])}x{len(r['values'][0])}"
        cell = counts.setdefault(shape,{}).setdefault(mode,dict(passed=0,draws=0))
        cell["draws"] += 1
        cell["passed"] += int(grade(r, prefix+r["completion"],r["eos"])["verified"])
    return counts


def main():
    from composition_rl import encode
    from eval_skills import evaluate
    from transformers import AutoTokenizer
    from probes import load_model
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = Path("datasets/composition_rect/dev.jsonl")
    if sha256(source) != json.loads(Path("records/composition_pilot/rect/tasks.json").read_text())["files"][source.name]:
        raise ValueError("different development split")
    tok = AutoTokenizer.from_pretrained("tokenizer/v1_32k", local_files_only=True)
    model = load_model(str(args.checkpoint), tok, 160, "cpu")
    tasks = list(map(json.loads,source.read_bytes().splitlines()[:80]))
    cases = []
    for r in tasks:
        prompt = encode(tok,r)
        for plan in ("A","B"):
            for oracle in (False, True):
                suffix = tok.encode(probe_prefix(r,plan,oracle),add_special_tokens=False)
                cases.append(dict(r,plan=plan,oracle=oracle,prompt_ids=prompt+suffix))
    rows = evaluate(model,tok,cases,device="cpu",max_new_tokens=24,max_rows=16)
    # Regrade from the full trace. The digit-only parser in evaluate is not the rectangle verifier.
    raw = "".join(json.dumps({k:r[k] for k in (*tasks[0], "plan","oracle","completion","eos","generated_tokens")},
                             ensure_ascii=False)+"\n" for r in rows).encode()
    info = dict(checkpoint_sha256=sha256(args.checkpoint),input_sha256=sha256(source),items=len(tasks),
                samples_sha256=hashlib.sha256(raw).hexdigest(), device="cpu", dtype="float32",
                decoding="greedy", max_new_tokens=24, metrics=count(rows))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"samples.jsonl.gz").write_bytes(gzip.compress(raw,mtime=0))
    (args.out/"summary.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info["metrics"])


if __name__ == "__main__":
    main()
