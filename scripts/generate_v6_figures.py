"""Generate publication-grade figures and core data-structure visualizations for Whetstone v6.

Pure-Python data loading (``load_figure_data``) is kept separate from ``matplotlib``
so unit tests run cleanly in minimal offline environments. Run rendering via::

    uv run --with matplotlib python3 scripts/generate_v6_figures.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIRS = (
    ROOT / "records/v6_unified/figures",
)

# Clean publication palette
NAVY = "#1E3A8A"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
SLATE = "#64748B"
INDIGO = "#4F46E5"
LIGHT_BG = "#F8FAFC"
LIGHT_BLUE = "#DBEAFE"
LIGHT_TEAL = "#CCFBF1"
LIGHT_AMBER = "#FEF3C7"
LIGHT_RED = "#FEE2E2"
LIGHT_SLATE = "#E2E8F0"
DARK_TEXT = "#0F172A"
MUTED_TEXT = "#475569"
BORDER = "#CBD5E1"


def load_figure_data(root: Path = ROOT) -> dict:
    """Load all verified JSON records required by the 5 Whetstone v6 figures."""
    v6 = json.loads((root / "records/v6_unified/unified_metrics.json").read_text("utf-8"))
    grid = json.loads((root / "records/v6_unified/whetstone_645m_deconf_grid_summary.json").read_text("utf-8"))
    v5 = json.loads((root / "records/v5_summary/all_metrics.json").read_text("utf-8"))
    s_opt = json.loads((root / "records/v3_pilot/l40_mfu_bench/single_gpu_opt_v2.json").read_text("utf-8"))
    d_opt = json.loads((root / "records/v3_pilot/l40_mfu_bench/ddp_4gpu_opt_v2.json").read_text("utf-8"))
    return {
        "v6": v6,
        "grid": grid,
        "v5": v5,
        "single_opt_v2": s_opt,
        "ddp_opt_v2": d_opt,
    }


def _save_fig(fig, name: str, out_dirs: Sequence[Path], dpi: int = 240) -> None:
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / name, dpi=dpi, bbox_inches="tight", pad_inches=0.18, facecolor="white")


def _box(ax, x, y, w, h, text="", fc="white", ec=BORDER, lw=1.1, tc=DARK_TEXT, fs=7.8,
         bold=False, radius=0.015, ha="center", va="center", zorder=3):
    from matplotlib.patches import FancyBboxPatch
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        ax.text(
            x + w / 2 if ha == "center" else x + 0.015,
            y + h / 2,
            text,
            ha=ha, va=va, fontsize=fs,
            fontweight="bold" if bold else "normal",
            color=tc, zorder=zorder + 1, linespacing=1.28,
        )
    return patch


def _arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.2, style="-|>", rad=0.0):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                        connectionstyle=f"arc3,rad={rad}"),
        zorder=4,
    )


def plot_fig1_core_data_structures(data: dict, out_dirs: Sequence[Path]) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.8))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 1  Whetstone 四大核心数据结构与内存布局蓝图（Pretrain → RLVR → Infra → Symbolic Grid）",
        fontsize=14.5, fontweight="bold", color=DARK_TEXT, y=0.985,
    )

    for ax in axes.flat:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ---- Panel A: whetstone-tokens/1 Memmap & Equal-Quota Interleave ----
    ax = axes[0, 0]
    _box(ax, 0.01, 0.02, 0.98, 0.94, fc=LIGHT_BG, ec=BORDER, lw=1.2, radius=0.02, zorder=1)
    ax.text(0.04, 0.915, "A.  whetstone-tokens/1  磁盘 Memmap 与三分支等量交织流",
            fontsize=10.5, fontweight="bold", color=NAVY, va="center")

    # .idx array
    ax.text(0.04, 0.80, "train.idx (uint64[N+1])", fontsize=7.6, fontweight="bold", color=MUTED_TEXT)
    idx_vals = ["0", "512", "1,408", "2,049", "...", "31.7B"]
    for i, val in enumerate(idx_vals):
        _box(ax, 0.30 + i * 0.11, 0.755, 0.10, 0.095, val,
             fc=LIGHT_SLATE if i < 5 else LIGHT_BLUE, ec=SLATE, fs=7.2, bold=(i == 5))

    # .bin packed docs
    ax.text(0.04, 0.64, "train.bin (uint16)", fontsize=7.6, fontweight="bold", color=MUTED_TEXT)
    segs = [
        (0.30, 0.20, "BOS=1 | Doc 0 | EOS=2", LIGHT_BLUE, NAVY),
        (0.51, 0.23, "BOS=1 | Doc 1 | EOS=2", LIGHT_TEAL, TEAL),
        (0.75, 0.20, "BOS=1 | Doc 2 | EOS=2", LIGHT_AMBER, AMBER),
    ]
    for sx, sw, lbl, fc, ec in segs:
        _box(ax, sx, 0.59, sw, 0.10, lbl, fc=fc, ec=ec, fs=6.7, bold=True)
    for i, sx in enumerate([0.35, 0.55, 0.79]):
        _arrow(ax, sx, 0.752, sx, 0.695, color=SLATE, lw=0.9)

    # MemmapPretrainDataset overlap window
    ax.text(0.04, 0.45, "滑窗 stride = L-1 = 2048\n(all_targets_valid = True)",
            fontsize=7.3, fontweight="bold", color=MUTED_TEXT, va="center")
    _box(ax, 0.30, 0.425, 0.46, 0.085, "Window k: tokens[k·2048 : k·2048 + 2049]", fc="#EEF2FF", ec=INDIGO, fs=7.1, bold=True)
    _box(ax, 0.30, 0.32, 0.22, 0.075, "X = window[:-1] (2048)", fc="white", ec=INDIGO, fs=6.8)
    _box(ax, 0.54, 0.32, 0.22, 0.075, "Y = window[1:]  (2048)", fc="white", ec=TEAL, fs=6.8)
    _box(ax, 0.78, 0.32, 0.17, 0.19, "尾部共享\n1 token\n零填充\n免掩码归约", fc=LIGHT_TEAL, ec=TEAL, fs=6.5, tc=DARK_TEXT)
    _arrow(ax, 0.41, 0.423, 0.41, 0.398, color=INDIGO, lw=1.0)
    _arrow(ax, 0.65, 0.423, 0.65, 0.398, color=TEAL, lw=1.0)

    # Stage B exact equal-token interleave bar
    ax.text(0.04, 0.21, "Stage B 退火分支\n157,286,401 tokens\n(300 steps × 4×L40)",
            fontsize=7.2, fontweight="bold", color=DARK_TEXT, va="center")
    _box(ax, 0.30, 0.145, 0.325, 0.115, "50% 共享自然回放\n78.64M (256-doc 连续块)", fc=LIGHT_SLATE, ec=SLATE, fs=6.6, bold=True)
    _box(ax, 0.63, 0.145, 0.22, 0.115, "35% AST 纯代码\n55.05M (Stack V2 Edu)", fc=LIGHT_BLUE, ec=NAVY, fs=6.5, bold=True)
    _box(ax, 0.855, 0.145, 0.095, 0.115, "15% 双语\n原语\n23.59M", fc=LIGHT_AMBER, ec=AMBER, fs=6.1, bold=True)
    ax.text(0.30, 0.075, "严格交织约束: a·extra ≤ b·shared  |  iter_bias (90I:10F) · bal (50I:50F) · func_bias (10I:90F)",
            fontsize=6.8, color=MUTED_TEXT, va="center")

    # ---- Panel B: RolloutGroup[B=8, G=8] Tensor & Split Credit ----
    ax = axes[0, 1]
    _box(ax, 0.01, 0.02, 0.98, 0.94, fc=LIGHT_BG, ec=BORDER, lw=1.2, radius=0.02, zorder=1)
    ax.text(0.04, 0.915, "B.  RolloutGroup[B=8, G=8]  配额掩码与分层信用分解",
            fontsize=10.5, fontweight="bold", color=TEAL, va="center")

    ax.text(0.04, 0.805, "示例单题组 (G=8, 稀缺配额 floor=2, 偏置起点 I 为多数派):",
            fontsize=7.6, color=MUTED_TEXT)
    slots = [
        ("g=0\nI\nr=1", LIGHT_BLUE, NAVY),
        ("g=1\nI\nr=1", LIGHT_BLUE, NAVY),
        ("g=2\nI\nr=1", LIGHT_BLUE, NAVY),
        ("g=3\nI\nr=1", LIGHT_BLUE, NAVY),
        ("g=4\nI\nr=1", LIGHT_BLUE, NAVY),
        ("g=5\nI\nr=0", "#E0E7FF", INDIGO),
        ("g=6\nF\nr=0\n(5/8)", LIGHT_TEAL, TEAL),
        ("g=7\nF*\n(配额)\n(6/8)", LIGHT_AMBER, AMBER),
    ]
    for i, (txt, fc, ec) in enumerate(slots):
        _box(ax, 0.04 + i * 0.116, 0.59, 0.105, 0.175, txt, fc=fc, ec=ec, fs=6.6, bold=True)

    # Standard GRPO row
    _box(ax, 0.04, 0.37, 0.92, 0.155,
         "", fc=LIGHT_RED, ec=CRIMSON, lw=1.1, radius=0.015)
    ax.text(0.06, 0.48, "标准 GRPO / DAPO（全组混合基线 μ = 5/8 = 0.625）",
            fontsize=7.7, fontweight="bold", color=CRIMSON)
    ax.text(0.06, 0.415, "g=6 (F, r=0) 承受强负优势  Â = (0 − 0.625)/σ < 0   -->   同时压制「选 F」与「F 内部执行」\n"
                        "若 π(F) < 1/G，F 采样常归零 (零方差吸收态)，Token 级熵正则无法恢复结构级探索",
            fontsize=6.9, color=DARK_TEXT, va="center", linespacing=1.32)

    # strategy_split_anneal row
    _box(ax, 0.04, 0.075, 0.92, 0.255,
         "", fc="#F0FDFA", ec=TEAL, lw=1.2, radius=0.015)
    ax.text(0.06, 0.295, "strategy_split_anneal（AST 分层基线 + free_mask 隔离 + 退火子步塑造）",
            fontsize=7.7, fontweight="bold", color=TEAL)
    _box(ax, 0.06, 0.18, 0.41, 0.088, "策略间选择 (仅 free_mask: g=0..6)\nμ_free 排除配额样本 g=7，无偏评估 P(F)", fc="white", ec=NAVY, fs=6.5)
    _box(ax, 0.50, 0.18, 0.44, 0.088, "策略内执行 (Within-I / Within-F)\ng=6 仅与 g=7 竞争，r_exec = r_term + λ(t)·pass_frac", fc="white", ec=TEAL, fs=6.5)
    ax.text(0.06, 0.125, "预热期 (t ≤ H = 40% 步): λ(t) 线性衰减提供子步梯度打破零方差   |   后半程 (t > H): λ(t) ≡ 0 纯二元 RLVR",
            fontsize=6.7, fontweight="bold", color=DARK_TEXT, va="center")

    # ---- Panel C: RoPE Row Permutation & L2-Tiled Chunked CE ----
    ax = axes[1, 0]
    _box(ax, 0.01, 0.02, 0.98, 0.94, fc=LIGHT_BG, ec=BORDER, lw=1.2, radius=0.02, zorder=1)
    ax.text(0.04, 0.915, "C.  RoPE Q/K 无损重排桥接  &  L2-分块 Chunked Cross-Entropy",
            fontsize=10.5, fontweight="bold", color=INDIGO, va="center")

    ax.text(0.04, 0.805, "1) export_whetstone_to_hf.py  (权重行置换, prefill + KV cache atol < 1e-5)",
            fontsize=7.6, fontweight="bold", color=MUTED_TEXT)
    _box(ax, 0.04, 0.665, 0.37, 0.11, "Whetstone wq / wk (相邻配对)\n[r0, i0,  r1, i1,  r2, i2, ...]",
         fc=LIGHT_BLUE, ec=NAVY, fs=7.0, bold=True)
    _box(ax, 0.59, 0.665, 0.37, 0.11, "HF Llama / vLLM (半分裂布局)\n[r0, r1, r2, ... | i0, i1, i2, ...]",
         fc=LIGHT_TEAL, ec=TEAL, fs=7.0, bold=True)
    _arrow(ax, 0.415, 0.72, 0.585, 0.72, color=INDIGO, lw=1.5)
    ax.text(0.50, 0.755, "transpose(1,2)\n(2i,2i+1)→(i,i+d/2)", ha="center", va="bottom", fontsize=6.4, color=INDIGO, fontweight="bold")

    ax.text(0.04, 0.54, "2) losses.py: chunked_cross_entropy(chunk_size=2048) 贴合 L40 96MB L2 Cache",
            fontsize=7.6, fontweight="bold", color=MUTED_TEXT)
    # Unchunked vs Chunked visual
    _box(ax, 0.04, 0.33, 0.39, 0.175,
         "原未分块 (bsz=8, seq=2048)\n物化 [16384, 32768] logits\nBF16: 1.07 GB + FP32 梯度: 2.15 GB\n总计 ~3.22 GB (反复击穿 96MB L2)",
         fc=LIGHT_RED, ec=CRIMSON, fs=6.6, bold=True)
    _arrow(ax, 0.435, 0.415, 0.515, 0.415, color=TEAL, lw=1.5)
    ax.text(0.475, 0.45, "切 8 块", ha="center", fontsize=6.6, color=TEAL, fontweight="bold")

    for k in range(4):
        _box(ax, 0.525 + k * 0.11, 0.385, 0.098, 0.115, f"Tile {k}\n2048×V\n128 MB",
             fc="#EEF2FF" if k == 0 else LIGHT_TEAL, ec=INDIGO if k == 0 else TEAL, fs=6.1, bold=(k == 0))
    ax.text(0.74, 0.34, "... 共 8 个分块逐块反传，BF16 数值误差仅 6.87e-5",
            ha="center", fontsize=6.5, color=DARK_TEXT)

    _box(ax, 0.04, 0.085, 0.92, 0.18,
         "叠加 F.rms_norm + BF16 残差流对齐（消除 49 次 fp32↔bf16 隐式转换，单卡直省 2.25 GB 显存）\n"
         "+ 内层 torch.compile 保留 DDP C++ hooks + bf16_compress_hook (bucket=64MB) + num_workers=2\n"
         "--> 单卡 bsz=8: 20,764 tok/s (49.6% 标称 MFU)  |  4×L40 真实数据稳态: 77,670–80,007 tok/s",
         fc="#F8FAFC", ec=INDIGO, lw=1.1, fs=6.8, bold=True)

    # ---- Panel D: 17-Token RoPE Grid Collision vs --explicit_dims ----
    ax = axes[1, 1]
    _box(ax, 0.01, 0.02, 0.98, 0.94, fc=LIGHT_BG, ec=BORDER, lw=1.2, radius=0.02, zorder=1)
    ax.text(0.04, 0.915, "D.  17-Token RoPE 网格长度碰撞  vs  --explicit_dims 修复",
            fontsize=10.5, fontweight="bold", color=AMBER, va="center")

    ax.text(0.04, 0.805, "tokenizer/v1_32k 逐数字分词下，2×3 与 3×2 网格总长完全相同（均为 17 tokens）:",
            fontsize=7.3, color=MUTED_TEXT)

    # 2x3 tape
    ax.text(0.04, 0.70, "已见 2×3:", fontsize=7.4, fontweight="bold", color=NAVY, va="center")
    t_2x3 = ["8", "3", ",", "3", "5", ",", "7", "6", "\\n", "4", "4", ",", "2", "8", ",", "6", "6"]
    for i, ch in enumerate(t_2x3):
        _box(ax, 0.165 + i * 0.045, 0.655, 0.041, 0.085, ch,
             fc=LIGHT_AMBER if ch == "\\n" else LIGHT_BLUE, ec=AMBER if ch == "\\n" else NAVY, fs=6.3)

    # 3x2 tape
    ax.text(0.04, 0.56, "未见 3×2:", fontsize=7.4, fontweight="bold", color=CRIMSON, va="center")
    t_3x2 = ["8", "3", ",", "4", "4", "\\n", "3", "5", ",", "2", "8", "\\n", "7", "6", ",", "6", "6"]
    for i, ch in enumerate(t_3x2):
        _box(ax, 0.165 + i * 0.045, 0.515, 0.041, 0.085, ch,
             fc=LIGHT_AMBER if ch == "\\n" else LIGHT_RED, ec=AMBER if ch == "\\n" else CRIMSON, fs=6.3)

    ax.text(0.55, 0.455, "↑  pos 0..16 长度完全碰撞！99.5M 学到「长 17 + 方案 A --> 输出 2 个小计」捷径（合法率仅 1.4%）",
            ha="center", fontsize=6.6, fontweight="bold", color=CRIMSON)

    # explicit_dims fix
    _box(ax, 0.04, 0.255, 0.92, 0.145,
         "加入 --explicit_dims 显式表头:\n"
         "2×3:  \"rows=2 cols=3\\n83,35,76\\n44,28,66\"       |       3×2:  \"rows=3 cols=2\\n83,44\\n35,28\\n76,66\"",
         fc=LIGHT_TEAL, ec=TEAL, lw=1.1, fs=7.0, bold=True)

    _box(ax, 0.04, 0.085, 0.92, 0.125,
         "Whetstone-645M + --explicit_dims 冻结测试集 (3 seeds) 成效:\n"
         "未见 3×2 格式合法率:  1.4% → 99.82%   |   3 加数 A_verified:  3.29% → 19.57% (3×2) / 23.00% (2×3)\n"
         "正反标签 Step-0 p_a:  0.5142 vs 0.5195（彻底消除 99.5M 上 +16 pp 首字符 'A' 偏置）",
         fc="white", ec=TEAL, lw=1.0, fs=6.7, bold=True)

    plt.subplots_adjust(left=0.02, right=0.98, top=0.925, bottom=0.025, wspace=0.04, hspace=0.06)
    _save_fig(fig, "fig1_core_data_structures.png", out_dirs)
    plt.close(fig)


def plot_fig2_pretrain_audit_and_midtrain_causal(data: dict, out_dirs: Sequence[Path]) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    b = data["v6"]["stage_b_midtrain_645m_branches"]
    audit = b["natural_code_audit"]
    branches = b["branches"]
    q15_zs = data["v5"]["phase2_qwen25_15b_code"]["base_zeroshot"]["dev"]["f_share_all"] * 100

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 2  真实预训练代码源 AST 普查与 Whetstone-645M 三分支等量受控退火因果证明",
        fontsize=13.5, fontweight="bold", color=DARK_TEXT, y=1.02,
    )

    # Panel A: Natural AST distribution vs Qwen2.5-1.5B zero-shot
    ax = axes[0]
    cats = ["文档级\n(74,627 篇纯文档)", "函数级\n(212,203 个纯函数)", "Qwen2.5-1.5B\n零样本 Dev"]
    i_vals = [audit["natural_i_doc_share"] * 100, audit["natural_i_fn_share"] * 100, 100 - q15_zs]
    f_vals = [audit["natural_f_doc_share"] * 100, audit["natural_f_fn_share"] * 100, q15_zs]
    x = np.arange(len(cats))
    b1 = ax.bar(x, i_vals, width=0.56, label="命令式循环 (I)", color=NAVY, edgecolor="white")
    b2 = ax.bar(x, f_vals, width=0.56, bottom=i_vals, label="函数式/推导/递归 (F)", color=TEAL, edgecolor="white")
    for i in range(len(cats)):
        ax.text(x[i], i_vals[i] / 2, f"{i_vals[i]:.1f}%", ha="center", va="center",
                color="white", fontsize=8.8, fontweight="bold")
        ax.text(x[i], i_vals[i] + f_vals[i] / 2, f"{f_vals[i]:.1f}%", ha="center", va="center",
                color="white", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, 114)
    ax.set_ylabel("范式占比 (%)", fontsize=9.5)
    ax.set_title("A. Stack V2 Edu 天然配比 vs 开源基座先验", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=8.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: WSD val_ppl matched across 3 branches
    ax = axes[1]
    labels_b = ["主干\nstep 2,000", "主干\nstep 24,000\n(12.58B)", "iter_bias\n(90I:10F)", "bal\n(50I:50F)", "func_bias\n(10I:90F)"]
    ppls = [
        17.08,
        8.5011,
        branches["iter_bias"]["val_history"][-1]["ppl"],
        branches["bal"]["val_history"][-1]["ppl"],
        branches["func_bias"]["val_history"][-1]["ppl"],
    ]
    colors_b = [SLATE, INDIGO, NAVY, AMBER, TEAL]
    xb = np.arange(len(labels_b))
    bars = ax.bar(xb, ppls, width=0.58, color=colors_b, edgecolor="white")
    for bar, v in zip(bars, ppls):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color=DARK_TEXT)
    ax.annotate("三分支 PPL 极差 < 0.03\n(157.29M tokens 等量)", xy=(3, 8.65), xytext=(2.85, 13.6),
                ha="center", fontsize=7.8, color=DARK_TEXT,
                bbox=dict(boxstyle="round,pad=0.3", fc=LIGHT_AMBER, ec=AMBER, lw=0.9),
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.1))
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=7.7)
    ax.set_ylim(0, 19.8)
    ax.set_ylabel("验证集困惑度 (val_ppl ↓)", fontsize=9.5)
    ax.set_title("B. 主干收敛与三分支通用语言建模持平", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: Downstream P(F) after identical 10-step 50/50 SFT (3 seeds)
    ax = axes[2]
    arm_order = ["iter_bias", "bal", "func_bias"]
    arm_labels = ["iter_bias\n(90I : 10F)", "bal\n(50I : 50F)", "func_bias\n(10I : 90F)"]
    xc = np.arange(len(arm_order))
    w = 0.33
    id_means = [branches[a]["after_symmetric_50_50_sft_3seed"]["dev_mean"]["f_share_all"] * 100 for a in arm_order]
    ood_means = [branches[a]["after_symmetric_50_50_sft_3seed"]["ood_mean"]["f_share_all"] * 100 for a in arm_order]
    ax.bar(xc - w / 2, id_means, width=w, color=NAVY, label="域内 Dev P(F)", edgecolor="white")
    ax.bar(xc + w / 2, ood_means, width=w, color=TEAL, label="未见 OOD P(F)", edgecolor="white")

    # Overlay individual 3-seed points
    for i, a in enumerate(arm_order):
        ps_id = [v * 100 for v in branches[a]["after_symmetric_50_50_sft_3seed"]["per_seed"]["dev_f_share"]]
        ps_ood = [v * 100 for v in branches[a]["after_symmetric_50_50_sft_3seed"]["per_seed"]["ood_f_share"]]
        ax.scatter(np.full(3, xc[i] - w / 2), ps_id, color="#93C5FD", edgecolor=DARK_TEXT, s=22, zorder=5, lw=0.6)
        ax.scatter(np.full(3, xc[i] + w / 2), ps_ood, color="#99F6E4", edgecolor=DARK_TEXT, s=22, zorder=5, lw=0.6)
        ax.text(xc[i] - w / 2, max(id_means[i], max(ps_id)) + 3.0, f"{id_means[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
        ax.text(xc[i] + w / 2, max(ood_means[i], max(ps_ood)) + 3.0, f"{ood_means[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=TEAL)

    # Shift callout
    ax.annotate("", xy=(2 + w / 2, 92.6), xytext=(0 + w / 2, 55.3),
                arrowprops=dict(arrowstyle="<->", color=CRIMSON, lw=1.2, ls="--"))
    ax.text(1.05, 42.5, "纯中训练配比因果偏移\nID: +27.5 pp  |  OOD: +37.2 pp", ha="center", fontsize=7.5,
            fontweight="bold", color=CRIMSON, bbox=dict(boxstyle="round,pad=0.25", fc=LIGHT_RED, ec=CRIMSON, lw=0.8))

    ax.set_xticks(xc)
    ax.set_xticklabels(arm_labels, fontsize=8.4)
    ax.set_ylim(0, 112)
    ax.set_ylabel("对称 50/50 SFT 后 P(F) (%)", fontsize=9.5)
    ax.set_title("C. 100% 对称 SFT 后中训练先验仍显著留存", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=8.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout(w_pad=2.2)
    _save_fig(fig, "fig2_pretrain_audit_and_midtrain_causal.png", out_dirs)
    plt.close(fig)


def plot_fig3_qwen15b_rlvr_and_ood_families(data: dict, out_dirs: Sequence[Path]) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    q15 = data["v5"]["phase2_qwen25_15b_code"]
    rl = q15["rl_3seed"]
    sft_b = q15["sft_baselines"]["light_12step_biased_3seed"]
    comps = q15["paired_comparisons"]
    fams = q15["per_family_ood_3seed"]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 3  Qwen2.5-1.5B 双范式代码 RLVR 主结果、Bootstrap 95% 置信区间与 OOD 函数族互补机理（3 seeds）",
        fontsize=13.5, fontweight="bold", color=DARK_TEXT, y=1.02,
    )

    # Panel A: ID P(F) & OOD Pass@1
    ax = axes[0]
    m_keys = ["sft_b", "biased_grpo_joint", "biased_grpo_dapo", "balanced_grpo_joint", "biased_strategy_split_anneal"]
    m_lbls = ["偏置 SFT\n(起点)", "grpo_joint\n(偏置)", "grpo_dapo\n(熵正则)", "grpo_joint\n(平衡起点)", "strategy_\nsplit_anneal"]
    id_pf = [sft_b["dev_mean"]["f_share_all"] * 100] + [rl[k]["dev_mean"]["f_share_all"] * 100 for k in m_keys[1:]]
    ood_p1 = [sft_b["ood_mean"]["pass_at_1"] * 100] + [rl[k]["ood_mean"]["pass_at_1"] * 100 for k in m_keys[1:]]
    x = np.arange(len(m_keys))
    w = 0.36
    ax.bar(x - w / 2, id_pf, width=w, color=SLATE, label="域内 P(F) (%)", edgecolor="white")
    ax.bar(x + w / 2, ood_p1, width=w, color=TEAL, label="未见 OOD Pass@1 (%)", edgecolor="white")
    ax.patches[4].set_facecolor(NAVY)  # highlight ours ID P(F)
    ax.patches[9].set_facecolor(AMBER)  # highlight ours OOD Pass@1
    for i in range(len(m_keys)):
        ax.text(x[i] - w / 2, id_pf[i] + 1.3, f"{id_pf[i]:.1f}", ha="center", fontsize=7.0, fontweight="bold", color=DARK_TEXT)
        ax.text(x[i] + w / 2, ood_p1[i] + 1.3, f"{ood_p1[i]:.1f}", ha="center", fontsize=7.0, fontweight="bold", color=TEAL if i < 4 else AMBER)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=7.4)
    ax.set_ylim(0, 74)
    ax.set_ylabel("百分比 (%)", fontsize=9.5)
    ax.set_title("A. 域内函数式保留 P(F) 与 OOD Pass@1", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=7.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Paired Bootstrap 95% CI forest plot (OOD Pass@1)
    ax = axes[1]
    comp_items = [
        ("vs balanced_grpo_joint", comps["strategy_split_anneal_minus_balanced_grpo_joint"], INDIGO),
        ("vs biased_grpo_dapo", comps["strategy_split_anneal_minus_biased_grpo_dapo"], CRIMSON),
        ("vs biased_grpo_joint", comps["strategy_split_anneal_minus_biased_grpo_joint"], TEAL),
    ]
    y_pos = np.arange(len(comp_items))
    ax.axvline(0.0, color=SLATE, ls="--", lw=1.2, zorder=1)
    for idx, (lbl, cdict, col) in enumerate(comp_items):
        d_pp = cdict["ood_pass1_delta"] * 100
        lo, hi = cdict["ood_pass1_ci95"][0] * 100, cdict["ood_pass1_ci95"][1] * 100
        ax.errorbar(d_pp, idx, xerr=[[d_pp - lo], [hi - d_pp]], fmt="o", color=col,
                    ecolor=col, elinewidth=2.4, capsize=5.5, markersize=8.5, zorder=4)
        ax.text(d_pp, idx + 0.22, f"+{d_pp:.2f} pp  [{lo:+.2f}, {hi:+.2f}]",
                ha="center", fontsize=8.0, fontweight="bold", color=col)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in comp_items], fontsize=8.8, fontweight="bold")
    ax.set_xlim(-0.8, 8.2)
    ax.set_ylim(-0.6, 2.75)
    ax.set_xlabel("未见 OOD Pass@1 增益 (pp, 2,000 次配对 Bootstrap)", fontsize=9.0)
    ax.set_title("B. 配对置信区间（n=270, 95% CI 全部 > 0）", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    # Panel C: Per-family OOD Pass@1 breakdown
    ax = axes[2]
    fam_keys = [
        "nested_flatten_divisible",
        "cartesian_divisible_sums",
        "matrix_transpose_zero_min",
        "tree_weighted_sum",
    ]
    fam_lbls = ["嵌套展平过滤\n(循环栈 I)", "笛卡尔积整除\n(集合推导 F)", "矩阵转置归零\n(zip 推导 F)", "二叉树加权和\n(双范式均可)"]
    xf = np.arange(len(fam_keys))
    fw = 0.20
    method_cfg = [
        ("biased_grpo_joint", "grpo_joint", SLATE),
        ("biased_grpo_dapo", "grpo_dapo", CRIMSON),
        ("balanced_grpo_joint", "balanced_joint", INDIGO),
        ("biased_strategy_split_anneal", "split_anneal (本文)", AMBER),
    ]
    for j, (mk, ml, mc) in enumerate(method_cfg):
        vals = [fams[mk][fk]["pass_at_1"] * 100 for fk in fam_keys]
        ax.bar(xf + (j - 1.5) * fw, vals, width=fw, color=mc, label=ml, edgecolor="white")
    ax.set_xticks(xf)
    ax.set_xticklabels(fam_lbls, fontsize=7.6)
    ax.set_ylim(0, 82)
    ax.set_ylabel("OOD Pass@1 (%)", fontsize=9.5)
    ax.set_title("C. 四类核心 OOD 函数族互补机制拆解", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper right", frameon=False, fontsize=7.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout(w_pad=2.2)
    _save_fig(fig, "fig3_qwen15b_rlvr_and_ood_families.png", out_dirs)
    plt.close(fig)


def plot_fig4_four_scale_regime_and_grid_transfer(data: dict, out_dirs: Sequence[Path]) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    v6 = data["v6"]
    v5_p1 = data["v5"]["phase1_whitebox_99m"]
    v5_p2 = data["v5"]["phase2_qwen25_15b_code"]
    grid = data["grid"]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 4  四尺度能力相图（0.1B → 0.65B → 1.5B → 3B）与去混淆符号网格组合验证",
        fontsize=13.5, fontweight="bold", color=DARK_TEXT, y=1.02,
    )

    # Panel A: 3-Scale Regime Map
    ax = axes[0]
    scales = ["0.65B\nWhetstone-645M\n(地板区)", "1.5B\nQwen2.5-1.5B\n(坍缩敏感甜蜜区)", "3.0B\nQwen2.5-3B\n(高能力内化区)"]
    xs = np.arange(len(scales))
    forced_f_start = [
        v6["stage_c_whetstone_645m_rlvr_and_verl"]["iter_biased12_sft_3seed"]["dev_mean"]["forced_F_success"] * 100,
        v5_p2["sft_baselines"]["light_12step_biased_3seed"]["dev_mean"]["forced_F_success"] * 100,
        v6["stage_d_qwen25_3b_scaling"]["sft_3seed"]["light_12step_biased_3seed"]["dev_mean"]["forced_F_success"] * 100,
    ]
    delta_pf_dapo = [
        v6["stage_c_whetstone_645m_rlvr_and_verl"]["paired_bootstrap_comparisons"]["iter_biased12_strategy_split_anneal_minus_grpo_dapo"]["dev_f_share_delta"] * 100,
        v5_p2["paired_comparisons"]["strategy_split_anneal_minus_biased_grpo_dapo"]["dev_f_share_delta"] * 100,
        v6["stage_d_qwen25_3b_scaling"]["paired_bootstrap_comparisons"]["strategy_split_anneal_minus_biased_grpo_dapo"]["dev_f_share_delta"] * 100,
    ]
    ood_delta_joint = [
        v6["stage_c_whetstone_645m_rlvr_and_verl"]["paired_bootstrap_comparisons"]["iter_biased12_strategy_split_anneal_minus_grpo_joint"]["ood_pass1_delta"] * 100,
        v5_p2["paired_comparisons"]["strategy_split_anneal_minus_biased_grpo_joint"]["ood_pass1_delta"] * 100,
        v6["stage_d_qwen25_3b_scaling"]["paired_bootstrap_comparisons"]["strategy_split_anneal_minus_biased_grpo_joint"]["ood_pass1_delta"] * 100,
    ]

    ax.axvspan(0.55, 1.45, color=LIGHT_TEAL, alpha=0.55, zorder=0)
    ax.plot(xs, forced_f_start, marker="s", color=SLATE, lw=2.0, ls="--", label="RL 前 Forced-F (%) [左轴]", zorder=5)
    for i, v in enumerate(forced_f_start):
        dy = 7.5 if i == 0 else 5.5
        ax.text(xs[i], v + dy, f"{v:.1f}%", ha="center", fontsize=7.6, color=DARK_TEXT, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=SLATE, lw=0.7, alpha=0.95), zorder=6)
    ax.set_ylabel("RL 前 Forced-F 成功率 (%)", fontsize=9.0, color=SLATE)
    ax.set_ylim(-6, 112)
    ax.set_xticks(xs)
    ax.set_xticklabels(scales, fontsize=7.7)
    ax.spines["top"].set_visible(False)

    ax2 = ax.twinx()
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    w = 0.24
    ax2.bar(xs - w / 2, delta_pf_dapo, width=w, color=NAVY, label="Δ ID P(F) vs DAPO (pp) [右轴]", alpha=0.92)
    ax2.bar(xs + w / 2, ood_delta_joint, width=w, color=AMBER, label="Δ OOD Pass@1 vs Joint (pp) [右轴]", alpha=0.92)
    for i in range(len(xs)):
        ax2.text(xs[i] - w / 2, delta_pf_dapo[i] + 0.25, f"+{delta_pf_dapo[i]:.2f}", ha="center", fontsize=6.7, color=NAVY, fontweight="bold")
        ax2.text(xs[i] + w / 2, ood_delta_joint[i] + 0.25, f"+{ood_delta_joint[i]:.2f}", ha="center", fontsize=6.7, color=AMBER, fontweight="bold")
    ax2.set_ylabel("strategy_split_anneal 增益 (pp)", fontsize=9.0, color=NAVY)
    ax2.set_ylim(0, 10.6)
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False, fontsize=6.6)
    ax.set_title("A. 三尺度代码 RLVR 能力相图", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)

    # Panel B: 99.5M Label Swap & 2x2 Bridge Rescue
    ax = axes[1]
    fsq = v5_p1["frozen_sq_test"]
    br = v5_p1["bridge_factorial"]["targeted_A"]
    blbls = ["99.5M B\n默认 P('A')", "99.5M B\n反转 P('A')", "99.5M 桥接\njoint B", "99.5M 桥接\nsplit_explore B"]
    bvals = [
        fsq["B"]["joint"]["p_a"] * 100,
        fsq["B"]["swapped_joint"]["p_token_a"] * 100,
        br["joint"]["step80"]["B_verified"] * 100,
        br["split_explore"]["step80"]["B_verified"] * 100,
    ]
    bcols = [NAVY, INDIGO, SLATE, TEAL]
    xb = np.arange(len(blbls))
    bars = ax.bar(xb, bvals, width=0.56, color=bcols, edgecolor="white")
    for bar, v in zip(bars, bvals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color=DARK_TEXT)
    ax.axhline(50, color=CRIMSON, ls=":", lw=1.2, xmin=0.04, xmax=0.47, zorder=4)
    ax.text(0.5, 55.0, "剥离 +16 pp 'A' 偏置", ha="center", fontsize=6.9, color=CRIMSON, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=CRIMSON, lw=0.7, alpha=0.95), zorder=5)
    ax.annotate("+9.34 pp\n拯救效果", xy=(3, 19.2), xytext=(2.48, 34), ha="center",
                fontsize=7.6, fontweight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2))
    ax.set_xticks(xb)
    ax.set_xticklabels(blbls, fontsize=7.5)
    ax.set_ylim(0, 82)
    ax.set_ylabel("比例 / 验证通过率 (%)", fontsize=9.5)
    ax.set_title("B. 99.5M 标签解耦与 2×2 桥接拯救", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: 99.5M vs 645M + --explicit_dims on 2x3 -> unseen 3x2
    ax = axes[2]
    clbls = ["未见 3×2\n格式合法率", "已见 2×3\nA_verified", "未见 3×2\nA_verified", "未见 3×2\nfree_verified"]
    vals_99 = [1.4, 3.29, 0.81, 0.81]
    g_ft = grid["rl_120_frozen_test"]
    vals_645 = [
        g_ft["split_explore_anneal"]["unseen_3x2"]["free_format_ok"] * 100,
        g_ft["split_explore_anneal"]["seen_2x3"]["A_verified"] * 100,
        g_ft["split_explore_anneal"]["unseen_3x2"]["A_verified"] * 100,
        g_ft["split_explore_anneal"]["unseen_3x2"]["free_verified"] * 100,
    ]
    xc = np.arange(len(clbls))
    cw = 0.35
    ax.bar(xc - cw / 2, vals_99, width=cw, color=SLATE, label="99.5M (17-token 碰撞)", edgecolor="white")
    ax.bar(xc + cw / 2, vals_645, width=cw, color=TEAL, label="645M + --explicit_dims (split_anneal)", edgecolor="white")
    for i in range(len(clbls)):
        ax.text(xc[i] - cw / 2, vals_99[i] + 1.5, f"{vals_99[i]:.1f}%", ha="center", fontsize=7.0, color=SLATE, fontweight="bold")
        ax.text(xc[i] + cw / 2, vals_645[i] + 1.5, f"{vals_645[i]:.1f}%", ha="center", fontsize=7.0, color=TEAL, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(clbls, fontsize=7.7)
    ax.set_ylim(0, 114)
    ax.set_ylabel("冻结测试集指标 (%)", fontsize=9.5)
    ax.set_title("C. 去混淆 2×3 → 未见 3×2 飞跃（消除碰撞）", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper right", frameon=False, fontsize=7.1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout(w_pad=2.4)
    _save_fig(fig, "fig4_four_scale_regime_and_grid_transfer.png", out_dirs)
    plt.close(fig)


def plot_fig5_systems_mfu_and_verl_infra(data: dict, out_dirs: Sequence[Path]) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    v5_p2 = data["v5"]["phase2_qwen25_15b_code"]
    v5_p3 = data["v5"]["phase3_645m_l40_mfu"]
    v6_c = data["v6"]["stage_c_whetstone_645m_rlvr_and_verl"]
    v6_d = data["v6"]["stage_d_qwen25_3b_scaling"]
    ddp_v2 = data["ddp_opt_v2"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 5  全栈系统工程成果：4×L40 预训练功耗墙 Roofline、三尺度 vLLM 加速与 verl 0.10.0 剖析",
        fontsize=13.5, fontweight="bold", color=DARK_TEXT, y=1.02,
    )

    # Panel A: 4xL40 Pretraining Throughput vs 300W TDP Ceiling
    ax = axes[0]
    p_lbls = ["原停机基线\n(bsz=4,\ncompile=F)", "opt_v2 稳态\n(steps 2..12,\nbsz=8)", "opt_v2 冷启动\n(steps 2..4,\nbsz=8)", "300W TDP\n物理上限估算\n(~102.5T)"]
    p_vals = [
        v5_p3["pretrain_v3_paused_baseline_tps"] / 1000.0,
        ddp_v2["steady_tokens_per_s"] / 1000.0,
        80.007,
        94.9,
    ]
    p_cols = [SLATE, TEAL, NAVY, "#E2E8F0"]
    ecs = ["white", "white", "white", CRIMSON]
    xp = np.arange(len(p_lbls))
    bars = ax.bar(xp, p_vals, width=0.58, color=p_cols, edgecolor=ecs, linewidth=1.3)
    for i, (bar, v) in enumerate(zip(bars, p_vals)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}k", ha="center",
                fontsize=8.3, fontweight="bold", color=CRIMSON if i == 3 else DARK_TEXT)
    ax.annotate("+52.1%–56.7%\n吃满功耗墙 ~85%", xy=(1.5, 79.0), xytext=(1.0, 95.5),
                ha="center", fontsize=7.6, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.28", fc=LIGHT_BLUE, ec=NAVY, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1))
    ax.set_xticks(xp)
    ax.set_xticklabels(p_lbls, fontsize=7.6)
    ax.set_ylim(0, 114)
    ax.set_ylabel("4×L40 总吞吐 (k tok/s)", fontsize=9.5)
    ax.set_title("A. 645M 预训练提速与 300W TDP 墙", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: 3-Scale Rollout Speedup (HF SDPA vs vLLM PagedAttention)
    ax = axes[1]
    r_lbls = ["Whetstone-645M\n(0.65B, 自研导出)", "Qwen2.5-1.5B\n(1.5B)", "Qwen2.5-3B\n(3.0B)"]
    hf_k = [
        v6_c["rollout_benchmark"]["hf_sdpa_batched"]["tokens_per_s"] / 1000.0,
        v5_p2["rollout_benchmark"]["hf_sdpa_batched"]["tokens_per_s"] / 1000.0,
        v6_d["rollout_benchmark"]["hf_sdpa_batched"]["tokens_per_s"] / 1000.0,
    ]
    vl_k = [
        v6_c["rollout_benchmark"]["vllm_paged_attention"]["tokens_per_s"] / 1000.0,
        v5_p2["rollout_benchmark"]["vllm_paged_attention"]["tokens_per_s"] / 1000.0,
        v6_d["rollout_benchmark"]["vllm_paged_attention"]["tokens_per_s"] / 1000.0,
    ]
    spd = [vl / hf for vl, hf in zip(vl_k, hf_k)]
    xr = np.arange(len(r_lbls))
    rw = 0.35
    ax.bar(xr - rw / 2, hf_k, width=rw, color=SLATE, label="PyTorch HF SDPA", edgecolor="white")
    ax.bar(xr + rw / 2, vl_k, width=rw, color=INDIGO, label="vLLM PagedAttention", edgecolor="white")
    for i in range(len(xr)):
        ax.text(xr[i] - rw / 2, hf_k[i] + 0.3, f"{hf_k[i]:.2f}k", ha="center", fontsize=7.3, color=SLATE, fontweight="bold")
        ax.text(xr[i] + rw / 2, vl_k[i] + 0.3, f"{vl_k[i]:.2f}k\n({spd[i]:.2f}×)", ha="center", fontsize=7.3, color=INDIGO, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=7.9)
    ax.set_ylim(0, 18.6)
    ax.set_ylabel("单卡 L40 生成吞吐 (k tok/s)", fontsize=9.5)
    ax.set_title("B. 三尺度 Rollout 引擎加速比 (512 并发)", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper right", frameon=False, fontsize=7.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: 4xL40 verl 0.10.0 Latency Breakdown + Peak VRAM
    ax = axes[2]
    verl_645_std = v6_c["verl_4gpu_fsdp_vllm"]["standard_grpo"]
    verl_645_ann = v6_c["verl_4gpu_fsdp_vllm"]["strategy_anneal"]
    verl_q15 = v5_p2["verl_4gpu_fsdp_vllm"]
    vlbls = ["Whetstone-645M\nstandard_grpo", "Whetstone-645M\nstrategy_anneal", "Qwen2.5-1.5B\nstandard_grpo"]
    gen_s = np.array([verl_645_std["steady_gen_s"], verl_645_ann["steady_gen_s"], verl_q15["steady_gen_s"]])
    upd_s = np.array([verl_645_std["steady_update_s"], verl_645_ann["steady_update_s"], verl_q15["steady_update_s"]])
    tot_s = np.array([verl_645_std["steady_step_s"], verl_645_ann["steady_step_s"], verl_q15["steady_step_s"]])
    oth_s = np.maximum(0.0, tot_s - gen_s - upd_s)
    mems = [verl_645_std["max_mem_gb"], verl_645_ann["max_mem_gb"], verl_q15["max_mem_gb"]]

    xv = np.arange(len(vlbls))
    ax.bar(xv, gen_s, width=0.52, color=TEAL, label="vLLM 生成 (gen)", edgecolor="white")
    ax.bar(xv, upd_s, width=0.52, bottom=gen_s, color=NAVY, label="FSDP 更新 (update_actor)", edgecolor="white")
    ax.bar(xv, oth_s, width=0.52, bottom=gen_s + upd_s, color=LIGHT_SLATE, label="logprob / sync / 奖励", edgecolor=SLATE, lw=0.6)
    for i in range(len(xv)):
        ax.text(xv[i], tot_s[i] + 0.22, f"{tot_s[i]:.2f}s/step\n({mems[i]:.2f} GB)",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=DARK_TEXT)
    ax.set_xticks(xv)
    ax.set_xticklabels(vlbls, fontsize=7.8)
    ax.set_ylim(0, 10.6)
    ax.set_ylabel("单步稳态耗时 (s)", fontsize=9.5)
    ax.set_title("C. 4×L40 verl 0.10.0 耗时拆解与显存", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=7.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout(w_pad=2.2)
    _save_fig(fig, "fig5_systems_mfu_and_verl_infra.png", out_dirs)
    plt.close(fig)


def render_all(root: Path = ROOT, out_dirs: Sequence[Path] = DEFAULT_OUT_DIRS) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    data = load_figure_data(root)
    plot_fig1_core_data_structures(data, out_dirs)
    plot_fig2_pretrain_audit_and_midtrain_causal(data, out_dirs)
    plot_fig3_qwen15b_rlvr_and_ood_families(data, out_dirs)
    plot_fig4_four_scale_regime_and_grid_transfer(data, out_dirs)
    plot_fig5_systems_mfu_and_verl_infra(data, out_dirs)
    return [
        "fig1_core_data_structures.png",
        "fig2_pretrain_audit_and_midtrain_causal.png",
        "fig3_qwen15b_rlvr_and_ood_families.png",
        "fig4_four_scale_regime_and_grid_transfer.png",
        "fig5_systems_mfu_and_verl_infra.png",
    ]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out_dirs", type=Path, nargs="+", default=list(DEFAULT_OUT_DIRS))
    args = parser.parse_args(argv)
    names = render_all(args.root, args.out_dirs)
    for d in args.out_dirs:
        print(f"Rendered {len(names)} figures -> {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
