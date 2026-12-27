"""Render the audited trajectory from report.json. Matplotlib is optional."""
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import Image

ROOT = Path(__file__).resolve().parent
INK, MUTED = "#132B41", "#425669"
BLUE, ORANGE, GREEN = "#005890", "#A63D00", "#00705A"


def draw(report):
    xs = [0, 100, 300, 600]
    rows = [report["trajectory"][str(x)] for x in xs]
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                         "axes.labelcolor": MUTED, "axes.edgecolor": "#B9C7CE",
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.axisbelow": True,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False}):
        fig = plt.figure(figsize=(12.6, 5.4), facecolor="white")
        fig.text(.045, .93, "W H E T S T O N E    /    99.5M     •     GRPO     /     TRAINING SEED 1", color=BLUE,
                 fontsize=10, weight="bold")
        fig.text(.045, .835, "The model shifts to three steps before it gets better at using them",
                 size=18, weight="bold")
        a, b, c = [fig.add_axes(box) for box in ((.079, .25, .306, .425), (.463, .25, .185, .425),
                                                (.763, .25, .205, .425))]
        for ax, title in zip((a, b, c), ("A    Success by prompt", "B    Three-step share", "C    Change in success")):
            ax.set_title(title, loc="left", pad=25, fontweight="bold", fontsize=12, color=INK)
            ax.tick_params(axis="both", length=0, pad=6)
        for ax in (a, b):
            ax.set_xlim(-30, 630)
            ax.set_xticks(xs)
            ax.set_xlabel("GRPO round", labelpad=9)
            ax.grid(axis="y", color="#DDE4E8", linewidth=.8)
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        a.set_ylim(59, 102)
        a.set_yticks([60, 70, 80, 90, 100])
        for key, label, color, marker, style, size in [
            ("fine", "Three steps", GREEN, "s", "--", 10),
            ("free_sampled", "Free", BLUE, "o", "-", 5.5),
            ("coarse", "Two steps", ORANGE, "^", ":", 7)]:
            a.plot(xs, [r[key] * 100 for r in rows], marker=marker, ms=size, color=color, linestyle=style,
                   lw=2, label=label, mfc="white" if key == "fine" else color, mew=1.5)
        a.legend(loc="lower center", bbox_to_anchor=(.47, -.018), ncol=3, columnspacing=.9,
                 handlelength=1.7, handletextpad=.4, fontsize=9.1, frameon=False)
        b.set_ylim(0, 104)
        b.set_yticks([0, 25, 50, 75, 100])
        shares = [100 * r["fine_share"] for r in rows]
        b.plot(xs, shares, lw=2, color=GREEN, marker="D", ms=6)
        for i in (0, 1, 3):
            b.annotate(f"{shares[i]:.2f}%", (xs[i], shares[i]), xytext=(0, -21),
                       textcoords="offset points", ha="right" if i == 3 else "left",
                       weight="bold", fontsize=10, color=GREEN)
        c.set(xlim=(-4, 13), ylim=(-.5, 5.5), xticks=[-4, 0, 4, 8, 12])
        c.grid(axis="x", color="#DDE4E8", linewidth=.8)
        c.axvline(0, color=INK, lw=1)
        c.set_xlabel("Percentage points", labelpad=9)
        c.set_yticks([4.2, 3.25, 1.2, .25], ["Choice", "Execution"] * 2)
        for idx, (key, label) in enumerate([("0_to_100", "Rounds 0–100"), ("100_to_600", "Rounds 100–600")]):
            c.text(-3.7, 5.07 - 3 * idx, label, weight="bold", fontsize=10,
                   bbox=dict(facecolor="white", edgecolor="none", pad=1.4))
            for name, y, col, mark in (("selection", 4.2, BLUE, "o"), ("execution", 3.25, ORANGE, "s")):
                metric = report["comparisons"][key][name]
                val = 100 * metric["mean"]
                lo, hi = [100 * x for x in metric["ci95"]]
                c.errorbar(val, y - 3 * idx, xerr=[[val - lo], [hi - val]], color=col, fmt=mark, ms=7,
                           capsize=4, lw=1.75)
        fig.text(.046, .079, "256 development questions  ·  16 samples per condition and question  ·  Temperature 1  ·  Success requires a correct answer and EOS.",
                 color=MUTED, size=9.6)
        fig.text(.046, .036, "C shows standardized components with 95% paired question bootstrap intervals. Residuals appear in the table. No between-seed uncertainty.",
                 color=MUTED, size=9.6)
        fig.savefig(ROOT / "trajectory.png", dpi=180, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    source = ROOT / "report.json"
    draw(json.loads(source.read_text()))
    with Image.open(ROOT / "trajectory.png") as im:
        assert im.size == (2268, 972)
        im.convert("RGB").save(ROOT / "trajectory.png", dpi=(180, 180))
    manifest = {"source": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "output": "trajectory.png", "size_px": [2268, 972], "dpi": 180, "matplotlib": mpl.__version__,
                "points": [0, 100, 300, 600], "intervals": "paired-question percentile bootstrap, n=256",
                "display": "Raw means at checkpoints. Segments are visual guides. No smoothed or imputed values."}
    (ROOT / "figure.json").write_text(json.dumps(manifest, indent=2) + "\n")
