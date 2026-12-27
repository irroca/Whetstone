"""Re-grade the archived development samples and reconstruct paired method effects."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from composition_contrasts import costs, factorial, skill_contrast, transfer, trace_errors
from composition_report import compare, summarize
from composition_tasks import grade
from scripts.rect_probe import count as count_oracle
from records.composition_pilot.archive import ARMS, digest


SPLITS = dict(dev="dev.jsonl", hard="dev_hard.jsonl")


def read(path):
    return json.loads(path.read_bytes())


def samples(path, expected):
    meta = read(Path(str(path)+".summary.json"))
    raw = gzip.decompress(Path(str(path)+".gz").read_bytes())
    if (hashlib.sha256(raw).hexdigest() != meta["samples_sha256"]
            or meta.get("input_sha256", meta.get("eval_sha256")) != expected):
        raise ValueError(f"invalid hashes for {path}")
    rows = list(map(json.loads, raw.splitlines()))
    if len(rows) != meta["items"]:
        raise ValueError(f"incomplete evaluation at {path}")
    if "draws" in meta:
        for row in rows:
            for draws in row["samples"].values():
                for draw in draws:
                    if "values" in row and not grade(row, draw["text"], draw["eos"]).items() <= draw.items():
                        raise ValueError(f"incorrect grade at {row['id']}")
        scores = summarize(rows)["overall"]
        if any(abs(scores[k] - meta["metrics"][k]) > 1.e-8 for k in ("free_success","free_verified","p_a")):
            raise ValueError("evaluation summary inconsistent")
    return rows


def history(folder, data, init=None):
    stage = read(folder/"stage.json")
    if (stage["summary"]["status"] != "completed" or stage["data_sha256"] != data
            or (init is not None and stage["input_sha256"] != init)):
        raise ValueError(f"inconsistent lineage at {folder}")
    return stage


def skill_results(path, init):
    manifest = read(path/"cpt.json")
    if manifest["task_manifest_sha256"] != digest(HERE/"tasks.json"):
        raise ValueError("wrong task exclusions")
    results, inputs = {}, {}
    for arm in sorted(p.name for p in path.iterdir() if p.is_dir()):
        info = history(path/arm/"cpt", manifest["sha256"][arm+".bin"], init)
        meta = read(path/arm/"skills.jsonl.summary.json")
        if (info["summary"]["tokens"] != manifest["effective_targets"]
            or info["output_sha256"] != meta["checkpoint_sha256"]
            or meta["manifest_sha256"] != digest(path/"cpt.json")):
            raise ValueError("different CPT budget, manifest or checkpoint")
        rows = samples(path/arm/"skills.jsonl", manifest["sha256"]["skill_eval.jsonl"])
        inputs[arm] = rows
        results[arm] = {}
        for kind in ("sum","lookup"):
            results[arm][kind] = {}
            for axis in ("row","column"):
                success = [r["success"] for r in rows if r["kind"] == kind and r["axis"] == axis]
                results[arm][kind][axis] = mean(success)
                expected = meta["metrics"]["by_kind_and_axis"][kind+"/"+axis]
                if expected["success"] != mean(success) or expected["items"] != len(success):
                    raise ValueError("probe totals disagree")
    results["sum_contrast"] = skill_contrast(inputs["R"],inputs["C"],"sum")
    if "XR" in inputs:
        results["lookup_contrast"] = skill_contrast(inputs["XR"], inputs["XC"], "lookup")
    return results


def paired(early, late):
    with TemporaryDirectory() as directory:
        paths = []
        for i, path in enumerate((early, late)):
            staged = Path(directory)/f"{i}.jsonl"
            staged.write_bytes(gzip.decompress(Path(str(path)+".gz").read_bytes()))
            Path(str(staged)+".summary.json").write_bytes(Path(str(path)+".summary.json").read_bytes())
            paths.append(staged)
        result = compare(*paths)
    fields = ("free_success","free_verified","p_a","item_concentration","population_concentration")
    def compact(x):
        return {key: dict(effect=x["delta"][key], ci95=x["delta_ci95"][key]) for key in fields}
    out = compact(result["overall"])
    if "by_orientation" in result:
        out["by_orientation"] = {k:compact(v) for k,v in result["by_orientation"].items()}
    return out


def post_study(result, files, label, design, supervised, steps):
    logs, transfers = {}, {}
    prefix = "" if label == "pilot" else label+"_"
    comparisons = {}
    totals = {}
    for arm, methods in design.items():
        folder = HERE/label/arm
        totals[arm] = {}
        model = history(folder/"sft",files["sft.jsonl"],read(folder/"cpt/stage.json")["output_sha256"])
        if model["summary"]["steps"] != supervised:
            raise ValueError("SFT update mismatch")
        for method in methods:
            d = folder/method
            meta = history(d, files["rl.jsonl"], model["output_sha256"])
            if meta["args"]["method"] != method or meta["summary"]["rollout_steps"] != steps:
                raise ValueError("wrong training arm")
            logs[arm+"/"+method] = list(map(json.loads,(d/"train.jsonl").read_bytes().splitlines()))
        for split, name in SPLITS.items():
            groups = {}
            for method in ("sft", *methods):
                path = folder/"joint"/f"{split}_0.jsonl" if method=="sft" else folder/method/f"{split}_{steps}.jsonl"
                rows = samples(path,files[name])
                totals[arm].setdefault(method,{})[split] = summarize(rows)["overall"]
                if method != "sft":
                    groups[method] = rows
            if len(groups)==4:
                result.setdefault(prefix+"factorial",{})[split] = factorial(groups)
            comparisons.setdefault(arm, {})[split] = paired(
                folder/"joint"/f"{split}_{steps}.jsonl", folder/"split_explore"/f"{split}_{steps}.jsonl")
    for method in ("sft","joint","split_explore"):
        name = "joint/dev_0.jsonl" if method=="sft" else f"{method}/dev_{steps}.jsonl"
        transfers[method] = transfer(*(samples(HERE/label/arm/name, files["dev.jsonl"]) for arm in ("R","C")))
    result["transfer"][label] = transfers
    budget = costs(logs,steps,8,8)
    for name, rows in logs.items():
        for plan in ("A","B"):
            for key in ("draws", "no_draws", "single_draw", "mixed_groups", "successes"):
                field = plan+"_"+key
                budget[name][field] = sum(r[field] for r in rows)
    result[prefix+"costs"] = budget
    result[prefix+"rl"] = totals
    result[prefix+"contrasts"] = comparisons


def reproduce():
    files = read(HERE/"tasks.json")["files"]
    init = history(HERE/"base/sft", files["sft.jsonl"])["input_sha256"]
    result = dict(calibration={}, skills={}, rl={}, factorial={}, contrasts={})
    for split, name in SPLITS.items():
        result["calibration"][split] = summarize(samples(HERE/"base"/f"{split}_0.jsonl",files[name]))
    for label in ("pilot", "strict"):
        if (HERE/label/"cpt.json").exists():
            result["skills"][label] = skill_results(HERE/label, init)
    result["transfer"] = {}
    post_study(result, files, "pilot", ARMS, 210, 24)
    if (HERE/"strict/B/split_explore/stage.json").exists():
        design = {a: ("joint", "split_explore") for a in ARMS}
        if (HERE/"strict/C/explore/stage.json").exists():
            design["C"] = ARMS["R"]
        post_study(result, files, "strict", design, 120, 40)
    rect = HERE/"rect"
    if (rect/"tasks.json").exists():
        files = read(rect/"tasks.json")["files"]
        sft = history(rect/"sft",files["sft.jsonl"],init)
        logs = {}
        result["rectangle"] = info = {"contrast":{}}
        for method in ("joint","split_explore"):
            stage = history(rect/method,files["rl.jsonl"],sft["output_sha256"])
            oracle = rect/method/"oracle"
            meta = read(oracle/"summary.json")
            raw = gzip.decompress((oracle/"samples.jsonl.gz").read_bytes())
            counts = count_oracle(map(json.loads,raw.splitlines()))
            if (meta["input_sha256"] != files["dev.jsonl"] or meta["checkpoint_sha256"] != stage["output_sha256"]
                    or hashlib.sha256(raw).hexdigest() != meta["samples_sha256"] or counts != meta["metrics"]):
                raise ValueError("wrong subtotal diagnostic")
            info[method] = dict(oracle=counts)
            logs[method] = list(map(json.loads,(rect/method/"train.jsonl").read_bytes().splitlines()))
        info["costs"] = costs(logs,40,8,8)
        for split, name in SPLITS.items():
            for method in ("sft","joint","split_explore"):
                path = rect/"joint"/f"{split}_0.jsonl" if method=="sft" else rect/method/f"{split}_40.jsonl"
                rows = samples(path, files[name])
                info.setdefault(method,{})[split] = summarize(rows)
                if split == "dev":
                    info[method]["trace_checks"] = trace_errors(rows)
            info["contrast"][split] = paired(rect/"joint"/f"{split}_40.jsonl",rect/"split_explore"/f"{split}_40.jsonl")
    return result


if __name__ == "__main__":
    print(json.dumps(reproduce(), ensure_ascii=False, indent=2, allow_nan=False))
