"""Compile 3-seed paired summaries and zero-variance breakthrough tables for Phase 1 v5."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from composition_report import compare, summarize

SEEDS = (1, 2, 3)
VARIANTS_5 = ("joint", "split_explore", "joint_anneal", "split_explore_format_anneal", "split_explore_anneal")


def load_rows(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text("utf-8").splitlines() if line.strip()]


def summarize_exp1_1():
    """Exp 1.1: Label-swap & layout locality disentanglement on 2x2 across 3 seeds."""
    out = {}
    for cond, root, swapped in (("normal", Path("results/v5_sq"), False),
                                ("swapped", Path("results/v5_sq_swapped"), True)):
        out[cond] = {}
        for arm in ("R", "B", "C"):
            s0_list, s80_list = [], []
            for s in SEEDS:
                m0 = json.loads((root / f"seed{s}" / arm / "step0_eval/dev_0.jsonl.summary.json").read_text())["metrics"]
                m80 = json.loads((root / f"seed{s}" / arm / "joint/dev_80.jsonl.summary.json").read_text())["metrics"]
                for m, dst in ((m0, s0_list), (m80, s80_list)):
                    p_row = (1.0 - m["p_a"]) if swapped else m["p_a"]
                    v_row = m["B_verified"] if swapped else m["A_verified"]
                    v_col = m["A_verified"] if swapped else m["B_verified"]
                    dst.append(dict(p_token_a=m["p_a"], p_row=p_row, row_ver=v_row, col_ver=v_col,
                                    free_ver=m["free_verified"]))
            out[cond][arm] = {
                "sft_step0": {k: round(mean(x[k] for x in s0_list), 4) for k in s0_list[0]},
                "joint_step80": {k: round(mean(x[k] for x in s80_list), 4) for k in s80_list[0]},
                "per_seed_step80_p_row": [round(x["p_row"], 4) for x in s80_list],
            }
    return out


def summarize_exp1_2_rect():
    """Exp 1.2: 5-method zero-variance breakthrough on 2x3 (3-addend row A vs 2-addend col B) across 3 seeds."""
    root = Path("results/v5_rect")
    report = {}
    for arm in ("C", "R"):
        report[arm] = {"step0": {}, "methods": {}, "paired_vs_joint": {}, "paired_vs_split_explore": {}}
        s0_23 = []
        for s in SEEDS:
            r0 = summarize(load_rows(root / f"seed{s}" / arm / "step0_eval/dev_0.jsonl"))["by_orientation"]["2x3"]
            s0_23.append(r0)
        report[arm]["step0"] = {
            k: round(mean(x[k] for x in s0_23), 4)
            for k in ("p_a", "free_verified", "A_verified", "B_verified", "selector_verified")
        }

        for v in VARIANTS_5:
            per_seed_23 = []
            train_diag = []
            for s in SEEDS:
                d = root / f"seed{s}" / arm / v
                rep120 = summarize(load_rows(d / "dev_120.jsonl"))["by_orientation"]["2x3"]
                rep60 = summarize(load_rows(d / "dev_60.jsonl"))["by_orientation"]["2x3"]
                tlog = load_rows(d / "train.jsonl")
                warmup = tlog[:50]
                late = tlog[50:]
                train_diag.append(dict(
                    A_draws=sum(x["A_draws"] for x in tlog),
                    A_term_mixed_total=sum(x["A_mixed_groups"] for x in tlog),
                    A_term_mixed_late=sum(x["A_mixed_groups"] for x in late),
                    A_exec_signal_warmup=sum(x.get("A_exec_signal_groups", x["A_mixed_groups"]) for x in warmup),
                    step60_A_ver=rep60["A_verified"],
                ))
                per_seed_23.append(rep120)

            report[arm]["methods"][v] = {
                "mean_2x3": {
                    k: round(mean(x[k] for x in per_seed_23), 4)
                    for k in ("p_a", "free_verified", "A_verified", "B_verified", "uniform_verified", "selector_verified")
                },
                "sd_A_verified": round(pstdev([x["A_verified"] for x in per_seed_23]), 4),
                "per_seed_A_verified": [round(x["A_verified"], 4) for x in per_seed_23],
                "per_seed_free_verified": [round(x["free_verified"], 4) for x in per_seed_23],
                "train_diagnostics_mean": {
                    k: round(mean(x[k] for x in train_diag), 2) for k in train_diag[0]
                },
            }

        # Within-seed paired comparisons on seed 1..3
        for ref_name, target_key in (("joint", "paired_vs_joint"), ("split_explore", "paired_vs_split_explore")):
            comp = compare(root / f"seed1/{arm}/{ref_name}/dev_120.jsonl",
                           root / f"seed1/{arm}/split_explore_anneal/dev_120.jsonl")["by_orientation"]["2x3"]
            seed_deltas_A = []
            seed_deltas_free = []
            for s in SEEDS:
                c_s = compare(root / f"seed{s}/{arm}/{ref_name}/dev_120.jsonl",
                              root / f"seed{s}/{arm}/split_explore_anneal/dev_120.jsonl")["by_orientation"]["2x3"]
                seed_deltas_A.append(round(c_s["delta"]["A_verified"], 4))
                seed_deltas_free.append(round(c_s["delta"]["free_verified"], 4))
            report[arm][target_key] = dict(
                per_seed_delta_A_verified=seed_deltas_A,
                mean_delta_A_verified=round(mean(seed_deltas_A), 4),
                per_seed_delta_free_verified=seed_deltas_free,
                mean_delta_free_verified=round(mean(seed_deltas_free), 4),
                seed1_ci95_A_verified=[round(v, 4) for v in comp["delta_ci95"]["A_verified"]],
                seed1_ci95_free_verified=[round(v, 4) for v in comp["delta_ci95"]["free_verified"]],
            )
    return report


def summarize_sq_methods():
    root = Path("results/v5_sq")
    out = {}
    for arm in ("C", "R", "B"):
        out[arm] = {}
        for v in ("joint", "split_explore", "split_explore_anneal"):
            ms = [json.loads((root / f"seed{s}/{arm}/{v}/dev_80.jsonl.summary.json").read_text())["metrics"] for s in SEEDS]
            out[arm][v] = {
                k: round(mean(m[k] for m in ms), 4)
                for k in ("p_a", "free_verified", "A_verified", "B_verified")
            }
    return out


def main():
    out_dir = Path("records/v5_whitebox")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(
        exp1_1_label_and_locality=summarize_exp1_1(),
        exp1_2_sq_replication=summarize_sq_methods(),
        exp1_2_zero_variance_breakthrough=summarize_exp1_2_rect(),
    )
    (out_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
