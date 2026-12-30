"""Generate publication-grade figures and vector schematics for Whetstone.

Pure-Python data loading (``load_figure_data``) is kept separate from ``matplotlib``,
``Pillow``, and headless Chrome so unit tests run cleanly in minimal offline environments.
Render all 6 figures via::

    uv run --with matplotlib,pillow python3 scripts/generate_v6_figures.py
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIRS = (
    ROOT / "records/v6_unified/figures",
)

FIGURE_NAMES = (
    "fig1_strategy_split_anneal_mechanism.png",
    "fig2_corpus_origin_and_causal_prior.png",
    "fig3_whitebox_disentanglement_and_grid.png",
    "fig4_multiscale_code_rlvr_and_regime_map.png",
    "fig_app1_system_data_structures.png",
    "fig_app2_pretrain_roofline_and_verl_infra.png",
)

# Clean publication palette
NAVY = "#1E3A8A"
BLUE = "#2563EB"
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
    """Load all verified JSON records required by the 6 Whetstone figures."""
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


def _find_chrome() -> str:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return str(cand)
    raise RuntimeError(
        "Headless Google Chrome/Chromium not found. Install Chrome to render vector HTML/SVG schematics."
    )


def _render_html_to_png(html_doc: str, name: str, out_dirs: Sequence[Path],
                        window_w: int = 1520, window_h: int = 2200, pad: int = 34) -> None:
    from PIL import Image, ImageChops

    chrome = _find_chrome()
    with tempfile.TemporaryDirectory(prefix="whetstone_fig_") as td:
        td_path = Path(td)
        html_path = td_path / "figure.html"
        raw_png = td_path / "raw.png"
        html_path.write_text(html_doc, encoding="utf-8")

        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--no-first-run",
            "--no-default-browser-check",
            "--force-device-scale-factor=2",
            f"--window-size={window_w},{window_h}",
            f"--screenshot={raw_png}",
            html_path.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        img = Image.open(raw_png).convert("RGB")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        diff = ImageChops.difference(img, bg)
        bbox = diff.getbbox()
        if bbox:
            left = max(0, bbox[0] - pad)
            top = max(0, bbox[1] - pad)
            right = min(img.width, bbox[2] + pad)
            bottom = min(img.height, bbox[3] + pad)
            img = img.crop((left, top, right, bottom))

        for out_dir in out_dirs:
            out_dir.mkdir(parents=True, exist_ok=True)
            img.save(out_dir / name, optimize=True)


def _save_fig(fig, name: str, out_dirs: Sequence[Path], dpi: int = 260) -> None:
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / name, dpi=dpi, bbox_inches="tight", pad_inches=0.18, facecolor="white")


def _worked_example_stats() -> dict:
    """Compute exact G=8 numerical example matching scripts/qwen_code_rlvr.py."""
    import math

    # Step t=1 -> lambda = 0.5
    lam = 0.5
    # Before quota: 7x I (5 pass 8/8, 1 pass 2/8, 1 pass 0/8) + 1x F (pass 5/8)
    term_std = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    mu_std = sum(term_std) / 8.0
    sd_std = math.sqrt(sum((x - mu_std) ** 2 for x in term_std) / 8.0) + 1e-6
    adv_std = [(x - mu_std) / sd_std for x in term_std]

    # After quota (floor=2): replace g=8 with steered F* passing 6/8 (term=0, frac=0.75)
    paradigms = ["I", "I", "I", "I", "I", "I", "F", "F"]
    steered = [False, False, False, False, False, False, False, True]
    pass_frac = [1.0, 1.0, 1.0, 1.0, 1.0, 0.25, 0.625, 0.75]
    term_r = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    exec_r = [t + lam * f for t, f in zip(term_r, pass_frac)]

    free_terms = [t for t, s in zip(term_r, steered) if not s]
    free_mean = sum(free_terms) / len(free_terms)
    term_mean = sum(term_r) / 8.0
    term_sd = math.sqrt(sum((t - term_mean) ** 2 for t in term_r) / 8.0) + 1e-6
    exec_mean = sum(exec_r) / 8.0
    exec_sd = math.sqrt(sum((e - exec_mean) ** 2 for e in exec_r) / 8.0) + 1e-6

    adv_split = []
    within_list = []
    between_list = []
    for j in range(8):
        p = paradigms[j]
        idxs = [k for k in range(8) if paradigms[k] == p]
        free_idxs = [k for k in idxs if not steered[k]]
        p_exec_mean = sum(exec_r[k] for k in idxs) / len(idxs)
        p_term_mean = sum(term_r[k] for k in free_idxs) / len(free_idxs)
        within = (exec_r[j] - p_exec_mean) / exec_sd
        between = (p_term_mean - free_mean) / term_sd
        if steered[j]:
            bonus = max(0.0, (term_r[j] - free_mean) / term_sd) * 0.5
            adv_split.append(within + bonus)
            between_list.append(bonus)
        else:
            adv_split.append(0.5 * between + within)
            between_list.append(0.5 * between)
        within_list.append(within)

    return dict(
        mu_std=mu_std,
        sd_std=sd_std,
        adv_std=adv_std,
        free_mean=free_mean,
        exec_sd=exec_sd,
        term_sd=term_sd,
        exec_r=exec_r,
        within=within_list,
        between=between_list,
        adv_split=adv_split,
    )


def plot_fig1_strategy_split_anneal_mechanism(out_dirs: Sequence[Path]) -> None:
    st = _worked_example_stats()
    grpo_f_adv = st["adv_std"][6]
    grpo_i_pass = st["adv_std"][0]
    w_f_free = st["within"][6]
    w_f_steer = st["within"][7]
    b_i = st["between"][0]
    b_f = st["between"][6]

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #FFFFFF;
    font-family: "PingFang SC", -apple-system, BlinkMacSystemFont, "SF Pro Display", "Hiragino Sans GB", sans-serif;
    color: #0F172A;
    padding: 20px;
  }}
  .board {{
    width: 1380px;
    background: #FFFFFF;
    padding: 26px 28px 24px;
  }}
  .title-block {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 16px;
    border-bottom: 2px solid #E2E8F0;
    margin-bottom: 20px;
  }}
  .title-block h1 {{
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #0F172A;
  }}
  .title-block .subtitle {{
    font-size: 13.5px;
    color: #475569;
    margin-top: 5px;
  }}
  .tag-pill {{
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 11.5px;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 999px;
    background: #EEF2FF;
    color: #3730A3;
    border: 1px solid #C7D2FE;
  }}
  .scenario-bar {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 14px;
    padding: 16px 20px 18px;
    margin-bottom: 18px;
  }}
  .section-label {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 13.5px;
    font-weight: 700;
    color: #1E293B;
    margin-bottom: 12px;
  }}
  .dot-num {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 22px;
    height: 22px;
    border-radius: 999px;
    background: #1E3A8A;
    color: #FFFFFF;
    font-size: 11.5px;
    font-weight: 700;
    font-family: "JetBrains Mono", Menlo, monospace;
  }}
  .slot-row {{
    display: grid;
    grid-template-columns: repeat(8, 1fr);
    gap: 10px;
  }}
  .slot {{
    border-radius: 11px;
    padding: 10px 8px;
    text-align: center;
    border: 1.5px solid;
    background: #FFFFFF;
  }}
  .slot-i-ok {{ border-color: #93C5FD; background: #EFF6FF; }}
  .slot-i-fail {{ border-color: #CBD5E1; background: #F1F5F9; }}
  .slot-f-free {{ border-color: #2DD4BF; background: #F0FDFA; }}
  .slot-i-drop {{ border-color: #FCA5A5; background: #FEF2F2; border-style: dashed; }}
  .slot .gid {{ font-family: "JetBrains Mono", Menlo, monospace; font-size: 11px; color: #64748B; font-weight: 600; }}
  .slot .par {{ font-size: 16px; font-weight: 800; margin: 4px 0 3px; }}
  .slot-i-ok .par {{ color: #1E3A8A; }}
  .slot-i-fail .par {{ color: #475569; }}
  .slot-f-free .par {{ color: #0F766E; }}
  .slot-i-drop .par {{ color: #B91C1C; }}
  .slot .metric {{ font-family: "JetBrains Mono", Menlo, monospace; font-size: 11px; color: #334155; line-height: 1.45; }}
  .slot .badge {{
    display: inline-block;
    margin-top: 6px;
    font-size: 10px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 999px;
  }}
  .b-ok {{ background: #DBEAFE; color: #1E40AF; }}
  .b-zero {{ background: #E2E8F0; color: #334155; }}
  .b-rare {{ background: #CCFBF1; color: #0F766E; }}
  .b-rep {{ background: #FEE2E2; color: #991B1B; }}

  .two-col {{
    display: grid;
    grid-template-columns: 440px 1fr;
    gap: 18px;
    align-items: stretch;
  }}
  .panel {{
    border-radius: 16px;
    padding: 20px 22px;
    border: 1.5px solid;
    display: flex;
    flex-direction: column;
  }}
  .panel-bad {{
    background: #FFFBFB;
    border-color: #FCA5A5;
  }}
  .panel-good {{
    background: #F8FFFD;
    border-color: #5EEAD4;
  }}
  .panel-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid rgba(15, 23, 42, 0.08);
  }}
  .panel-head h2 {{ font-size: 17px; font-weight: 800; }}
  .panel-bad .panel-head h2 {{ color: #991B1B; }}
  .panel-good .panel-head h2 {{ color: #0F766E; }}
  .pill-bad {{ background: #FEE2E2; color: #991B1B; font-size: 11px; font-weight: 700; padding: 3px 10px; border-radius: 999px; }}
  .pill-good {{ background: #CCFBF1; color: #0F766E; font-size: 11px; font-weight: 700; padding: 3px 10px; border-radius: 999px; }}

  .card-inner {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 13px 15px;
    margin-bottom: 12px;
  }}
  .card-inner:last-child {{ margin-bottom: 0; }}
  .card-inner h3 {{ font-size: 13px; font-weight: 700; margin-bottom: 6px; color: #0F172A; display: flex; align-items: center; gap: 7px; }}
  .card-inner p {{ font-size: 12px; color: #334155; line-height: 1.55; }}
  .mono {{
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 11.2px;
    background: #F1F5F9;
    padding: 2px 6px;
    border-radius: 5px;
    color: #0F172A;
  }}
  .formula-box {{
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 11.5px;
    background: #FEF2F2;
    border: 1px solid #FECACA;
    color: #7F1D1D;
    border-radius: 9px;
    padding: 10px 12px;
    margin: 8px 0;
    line-height: 1.6;
  }}
  .formula-good {{
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    color: #134E4A;
  }}
  .formula-blue {{
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #1E3A8A;
  }}

  .deadlock-bar {{
    margin-top: 10px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .dbar-track {{
    flex: 1;
    height: 22px;
    background: #F1F5F9;
    border-radius: 7px;
    position: relative;
    overflow: hidden;
    border: 1px solid #E2E8F0;
  }}
  .dbar-neg {{
    position: absolute;
    left: 10%;
    width: 40%;
    height: 100%;
    background: linear-gradient(90deg, #DC2626, #F87171);
    border-radius: 5px 0 0 5px;
  }}
  .dbar-pos {{
    position: absolute;
    left: 50%;
    width: 26%;
    height: 100%;
    background: linear-gradient(90deg, #60A5FA, #2563EB);
    border-radius: 0 5px 5px 0;
  }}
  .dbar-zero {{
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 2px;
    background: #0F172A;
  }}

  .step-tag {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 700;
    color: #FFFFFF;
    font-family: "JetBrains Mono", Menlo, monospace;
  }}
  .st-amber {{ background: #D97706; }}
  .st-blue {{ background: #1E3A8A; }}
  .st-teal {{ background: #0D9488; }}

  .flow-strip {{
    display: grid;
    grid-template-columns: 1fr 28px 1fr 28px 1fr;
    align-items: center;
    margin-top: 8px;
  }}
  .flow-node {{
    border-radius: 9px;
    padding: 9px 10px;
    text-align: center;
    font-size: 11.3px;
    line-height: 1.45;
    border: 1.2px solid;
  }}
  .fn-amber {{ background: #FFFBEB; border-color: #FCD34D; color: #78350F; }}
  .fn-indigo {{ background: #EEF2FF; border-color: #A5B4FC; color: #312E81; }}
  .fn-teal {{ background: #F0FDFA; border-color: #5EEAD4; color: #134E4A; }}

  .split-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 8px;
  }}
  .mini-pool {{
    border-radius: 10px;
    padding: 10px 12px;
    border: 1.2px solid;
  }}
  .mp-blue {{ background: #F8FAFF; border-color: #BFDBFE; }}
  .mp-teal {{ background: #F2FDFB; border-color: #99F6E4; }}
  .mp-title {{ font-size: 11.8px; font-weight: 700; margin-bottom: 5px; display: flex; justify-content: space-between; align-items: center; }}
  .mp-blue .mp-title {{ color: #1E3A8A; }}
  .mp-teal .mp-title {{ color: #0F766E; }}
  .chip-row {{ display: flex; gap: 5px; flex-wrap: wrap; margin: 6px 0; }}
  .chip {{
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 10.5px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 6px;
  }}
  .c-blue {{ background: #DBEAFE; color: #1E40AF; }}
  .c-slate {{ background: #E2E8F0; color: #334155; }}
  .c-teal {{ background: #CCFBF1; color: #0F766E; }}
  .c-amber {{ background: #FEF3C7; color: #92400E; border: 1px solid #F59E0B; }}
  .c-pos {{ background: #DCFCE7; color: #166534; }}
  .c-neg {{ background: #FEE2E2; color: #991B1B; }}

  .step3-grid {{
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 14px;
    align-items: center;
  }}
  .arrow-svg {{ display: block; margin: 0 auto; }}
  .note-footer {{
    margin-top: 16px;
    padding-top: 12px;
    border-top: 1px solid #E2E8F0;
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: #64748B;
  }}
  .note-footer strong {{ color: #0F172A; }}
</style>
</head>
<body>
<div class="board">
  <div class="title-block">
    <div>
      <h1>strategy_split_anneal 核心算法机理与稀缺范式配额 (floor = 2) 全解</h1>
      <div class="subtitle">以单个偏置采样组 (G = 8, 预热第 t = 1 步, λ₀ = 0.5) 为例：对比标准 GRPO/DAPO 死锁与三步正交解耦流水线</div>
    </div>
    <div class="tag-pill">AST Paradigm Split · Free-Mask Isolation · Annealed Shaping</div>
  </div>

  <!-- Shared G=8 Free Rollout Scenario -->
  <div class="scenario-bar">
    <div class="section-label">
      <span class="dot-num">0</span>
      <span>自由采样输入场景（中性提示词 x<sub>free</sub> 下采样 G = 8 条 Python 代码，经 AST 分类器与 8 个沙箱单测评分）：I 占多数派 (n<sub>I</sub> = 7)，F 处于稀缺态 (n<sub>F</sub> = 1 &lt; floor = 2)</span>
    </div>
    <div class="slot-row">
      <div class="slot slot-i-ok"><div class="gid">g = 1</div><div class="par">I</div><div class="metric">8/8 单测<br>r<sup>term</sup> = 1</div><span class="badge b-ok">free_mask = T</span></div>
      <div class="slot slot-i-ok"><div class="gid">g = 2</div><div class="par">I</div><div class="metric">8/8 单测<br>r<sup>term</sup> = 1</div><span class="badge b-ok">free_mask = T</span></div>
      <div class="slot slot-i-ok"><div class="gid">g = 3</div><div class="par">I</div><div class="metric">8/8 单测<br>r<sup>term</sup> = 1</div><span class="badge b-ok">free_mask = T</span></div>
      <div class="slot slot-i-ok"><div class="gid">g = 4</div><div class="par">I</div><div class="metric">8/8 单测<br>r<sup>term</sup> = 1</div><span class="badge b-ok">free_mask = T</span></div>
      <div class="slot slot-i-ok"><div class="gid">g = 5</div><div class="par">I</div><div class="metric">8/8 单测<br>r<sup>term</sup> = 1</div><span class="badge b-ok">free_mask = T</span></div>
      <div class="slot slot-i-fail"><div class="gid">g = 6</div><div class="par">I</div><div class="metric">2/8 单测<br>r<sup>term</sup> = 0</div><span class="badge b-zero">free_mask = T</span></div>
      <div class="slot slot-f-free"><div class="gid">g = 7</div><div class="par">F</div><div class="metric">5/8 单测<br>r<sup>term</sup> = 0</div><span class="badge b-rare">稀缺自由样本</span></div>
      <div class="slot slot-i-drop"><div class="gid">g = 8</div><div class="par">I</div><div class="metric">0/8 单测<br>r<sup>term</sup> = 0</div><span class="badge b-rep">配额替换槽位</span></div>
    </div>
  </div>

  <!-- Main Two-Column Comparison -->
  <div class="two-col">
    <!-- Left Column: Standard GRPO / DAPO -->
    <div class="panel panel-bad">
      <div class="panel-head">
        <h2>标准 GRPO / 加熵 DAPO</h2>
        <span class="pill-bad">双重正反馈死锁</span>
      </div>

      <div class="card-inner">
        <h3>① 跨范式混合基线压制</h3>
        <p>全组混合均值 <span class="mono">μ = 5/8 = {st["mu_std"]:.3f}</span> 被高胜率多数派 <strong>I</strong> 拉高，标量优势无差别施加于整条序列所有 Token：</p>
        <div class="formula-box">
          Â<sub>g</sub> = (r<sub>g</sub> − μ) / (σ + ε),  μ = 0.625, σ = {st["sd_std"]:.3f}<br>
          g = 1..5 (I, 8/8):  Â = <strong>{grpo_i_pass:+.2f}</strong><br>
          g = 7    (F, 5/8):  Â = <strong>{grpo_f_adv:+.2f}</strong>  ← 强负梯度！
        </div>
        <div class="deadlock-bar">
          <span style="font-size:10.5px;color:#991B1B;font-weight:700;">F(5/8): {grpo_f_adv:+.2f}</span>
          <div class="dbar-track"><div class="dbar-neg"></div><div class="dbar-pos"></div><div class="dbar-zero"></div></div>
          <span style="font-size:10.5px;color:#1E40AF;font-weight:700;">I(8/8): {grpo_i_pass:+.2f}</span>
        </div>
        <p style="margin-top:8px;">尽管 <span class="mono">g = 7</span> 已通过 5/8 单测、潜力远高于失败的 <span class="mono">g = 8</span>，混合基线仍同时惩罚<strong>「选择 F」</strong>与<strong>「F 内部代码执行」</strong>。</p>
      </div>

      <div class="card-inner">
        <h3>② 零方差吸收态（n<sub>F</sub> ≤ 1 无对比）</h3>
        <p>当 <span class="mono">n<sub>F</sub> = 0</span> 时无样本可更新；即便 <span class="mono">n<sub>F</sub> = 1</span>，单样本均值等于自身（<span class="mono">r<sub>7</sub> − r̄<sub>F</sub> ≡ 0</span>），<strong>范式内执行方差恒为 0</strong>。一旦 <span class="mono">π<sub>θ</sub>(F) &lt; 1/G</span>（如 G=8 时 12.5%），弱势范式永久冻结消失。</p>
      </div>

      <div class="card-inner">
        <h3>③ 为何 Token 级熵正则 (DAPO) 失效？</h3>
        <p><span class="mono">ent_coef = 0.005</span> 对所有 Token 均匀抬高词表熵，只在变量名、空格或局部表达式上注入语法噪声，<strong>既无法抵消跨范式负梯度，也无法触发整段函数结构从循环切向推导式/递归</strong>。</p>
      </div>
    </div>

    <!-- Right Column: strategy_split_anneal -->
    <div class="panel panel-good">
      <div class="panel-head">
        <h2>strategy_split_anneal（本文方法）</h2>
        <span class="pill-good">三步正交解耦</span>
      </div>

      <!-- Step 1 -->
      <div class="card-inner">
        <h3><span class="step-tag st-amber">STEP 1</span> 稀缺范式探索配额（为什么下限是 floor = 2？）</h3>
        <p>同范式内必须至少有 <strong>2 条样本</strong>才存在非零执行方差（<span class="mono">n<sub>F</sub> = 1 ⇒ r − r̄<sub>F</sub> ≡ 0</span>）。检测到 <span class="mono">n<sub>F</sub> = 1 &lt; 2</span>，仅替换尾部多数派槽位 <span class="mono" style="white-space:nowrap;">g = 8</span>：</p>
        <div class="flow-strip">
          <div class="flow-node fn-amber"><strong>受控提示重采样</strong><br>用 <span class="mono">x<sub>steer=F</sub></span> 生成<br>函数式代码 <strong>y<sub>8</sub>*</strong> (6/8)</div>
          <svg class="arrow-svg" width="24" height="16" viewBox="0 0 24 16"><path d="M2 8 H18 M13 3 L19 8 L13 13" stroke="#64748B" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
          <div class="flow-node fn-indigo"><strong>中性提示重包装</strong><br>丢弃引导前缀，重组为<br><strong>(x<sub>free</sub>, y<sub>8</sub>*)</strong> 内化能力</div>
          <svg class="arrow-svg" width="24" height="16" viewBox="0 0 24 16"><path d="M2 8 H18 M13 3 L19 8 L13 13" stroke="#64748B" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
          <div class="flow-node fn-teal"><strong>双掩码隔离标记</strong><br><span class="mono">steered_flag[8] = T</span><br>→ <strong>free_mask[8] = F</strong></div>
        </div>
      </div>

      <!-- Step 2 -->
      <div class="card-inner">
        <h3><span class="step-tag st-blue">STEP 2</span> free_mask 基线隔离 &amp; AST 分层信用分解（无人工刷高偏置）</h3>
        <div class="split-grid">
          <div class="mini-pool mp-blue">
            <div class="mp-title"><span>策略间选择信用 (Between)</span><span class="chip c-blue">仅 free_mask</span></div>
            <div class="chip-row">
              <span class="chip c-blue">g=1..6 (I)</span>
              <span class="chip c-teal">g=7 (F)</span>
              <span class="chip c-slate" style="text-decoration:line-through;opacity:0.7;">g=8* 已排除</span>
            </div>
            <p style="font-size:11.3px;line-height:1.5;">
              仅用自由样本算 <span class="mono">r̄<sup>free</sup> = 5/7 = {st["free_mean"]:.3f}</span>；<br>
              强塞槽位 <strong>g=8*</strong> 不拉高选择基线，仅当其<strong>全过单测且超均值</strong>时才触发单侧发现项：<br>
              <span class="mono">bonus = 0.5·max(0, (r<sup>term</sup><sub>8</sub> − r̄<sup>free</sup>)/σ)</span>
            </p>
          </div>
          <div class="mini-pool mp-teal">
            <div class="mp-title"><span>策略内执行信用 (Within)</span><span class="chip c-teal">同范式独立竞争</span></div>
            <div class="chip-row">
              <span class="chip c-blue">I 池: g=1..6</span>
              <span class="chip c-amber">F 池: g=7 vs g=8*</span>
            </div>
            <p style="font-size:11.3px;line-height:1.5;">
              在 <strong>F 池</strong>内（<span class="mono">exec_r: 0.313 vs 0.375</span>）：<br>
              <span class="chip c-neg">g=7 (5/8): {w_f_free:+.2f}</span>
              <span class="chip c-pos">g=8* (6/8): {w_f_steer:+.2f}</span><br>
              池内优势和严格为 0——<strong>只奖优惩劣打磨 F 内部实现</strong>，不受 I 多数派压制。
            </p>
          </div>
        </div>
        <div class="formula-box formula-blue" style="margin-top:9px;margin-bottom:0;">
          自由槽位 (g=1..7): Â<sub>g</sub> = 0.5 · (r̄<sup>free</sup><sub>z</sub> − r̄<sup>free</sup>)/σ<sub>term</sub> + (r<sup>exec</sup><sub>g</sub> − r̄<sup>exec</sup><sub>z</sub>)/σ<sub>exec</sub> &nbsp;(I: between={b_i:+.2f}, F: between={b_f:+.2f})<br>
          配额槽位 (g=8*): &nbsp;&nbsp;&nbsp;Â<sub>8</sub> = (r<sup>exec</sup><sub>8</sub> − r̄<sup>exec</sup><sub>F</sub>)/σ<sub>exec</sub> + 0.5 · max(0, (r<sup>term</sup><sub>8</sub> − r̄<sup>free</sup>)/σ<sub>term</sub>) &nbsp;(本例 r<sup>term</sup>=0 ⇒ bonus=0)
        </div>
      </div>

      <!-- Step 3 -->
      <div class="card-inner">
        <h3><span class="step-tag st-teal">STEP 3</span> 线性退火的可验证子步塑造（零永久奖励黑客）</h3>
        <div class="step3-grid">
          <div>
            <div class="formula-box formula-good" style="margin-top:0;">
              r<sup>exec</sup><sub>g</sub>(t) = r<sup>term</sup><sub>g</sub> + λ(t) · pass_fraction<sub>g</sub><br>
              λ(t) = λ<sub>0</sub>(1 − (t−1)/H) &nbsp;(1 ≤ t ≤ H)<br>
              λ(t) ≡ <strong>0</strong> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(t &gt; H, 纯二元 RLVR)
            </div>
            <p style="font-size:11.6px;">预热期（前 <strong>40% 步</strong>，如 H = 30/75）仅对<strong>执行项</strong>注入沙箱单测通过率打破全 0 死锁；后 60% 步严格归零，恢复 100% 终局二元验证。</p>
          </div>
          <svg width="295" height="122" viewBox="0 0 295 122" style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:9px;">
            <rect x="44" y="16" width="96" height="74" fill="#CCFBF1" opacity="0.45"/>
            <rect x="140" y="16" width="136" height="74" fill="#F8FAFC"/>
            <line x1="44" y1="90" x2="278" y2="90" stroke="#475569" stroke-width="1.3"/>
            <line x1="44" y1="14" x2="44" y2="90" stroke="#475569" stroke-width="1.3"/>
            <line x1="140" y1="16" x2="140" y2="90" stroke="#0D9488" stroke-width="1.2" stroke-dasharray="4,3"/>
            <polyline points="44,24 140,90 274,90" fill="none" stroke="#0D9488" stroke-width="2.8" stroke-linejoin="round"/>
            <circle cx="44" cy="24" r="3.6" fill="#0D9488"/>
            <circle cx="140" cy="90" r="3.6" fill="#1E3A8A"/>
            <text x="38" y="28" font-size="10" text-anchor="end" fill="#0F172A" font-family="Menlo">λ₀=0.5</text>
            <text x="38" y="93" font-size="10" text-anchor="end" fill="#0F172A" font-family="Menlo">0</text>
            <text x="92" y="31" font-size="10" text-anchor="middle" fill="#0F766E" font-weight="700">预热塑造期</text>
            <text x="92" y="44" font-size="9" text-anchor="middle" fill="#0F766E">(40% 步)</text>
            <text x="208" y="31" font-size="10" text-anchor="middle" fill="#475569" font-weight="700">纯终局 RLVR</text>
            <text x="208" y="44" font-size="9" text-anchor="middle" fill="#475569">λ(t) ≡ 0</text>
            <text x="44" y="106" font-size="9.5" text-anchor="middle" fill="#475569" font-family="Menlo">t=1</text>
            <text x="140" y="106" font-size="9.5" text-anchor="middle" fill="#1E3A8A" font-weight="700" font-family="Menlo">H (30)</text>
            <text x="270" y="106" font-size="9.5" text-anchor="middle" fill="#475569" font-family="Menlo">T (75)</text>
            <text x="16" y="54" font-size="10" text-anchor="middle" fill="#334155" font-weight="700" transform="rotate(-90 16 54)">λ(t)</text>
          </svg>
        </div>
      </div>
    </div>
  </div>

  <div class="note-footer">
    <div><strong>补充（符号显式规划任务 composition_rl.py）：</strong> 首 Token A/B 概率 p<sub>A</sub> 解析已知，配额补齐后仅对第 1 个规划 Token 乘以精确重要性权重 <strong>w<sub>z</sub> = π<sub>θ</sub>(z) / (c<sub>z</sub> / G)</strong> 无偏修正选择梯度。</div>
    <div>来源：scripts/qwen_code_rlvr.py · composition_rl.py</div>
  </div>
</div>
</body>
</html>
"""
    _render_html_to_png(html_doc, "fig1_strategy_split_anneal_mechanism.png", out_dirs, window_w=1500, window_h=1400)


def plot_fig_app1_system_data_structures(out_dirs: Sequence[Path]) -> None:
    t_2x3 = ["8", "3", ",", "3", "5", ",", "7", "6", "\\n", "4", "4", ",", "2", "8", ",", "6", "6"]
    t_3x2 = ["8", "3", ",", "4", "4", "\\n", "3", "5", ",", "2", "8", "\\n", "7", "6", ",", "6", "6"]

    def _tape(tokens: list[str], is_err: bool) -> str:
        cells = []
        for idx, tok in enumerate(tokens):
            cls = "tk-nl" if tok == "\\n" else ("tk-red" if is_err else "tk-blue")
            cells.append(f'<div class="tk {cls}"><span>{html.escape(tok)}</span><small>{idx}</small></div>')
        return "".join(cells)

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #FFFFFF;
    font-family: "PingFang SC", -apple-system, BlinkMacSystemFont, "SF Pro Display", "Hiragino Sans GB", sans-serif;
    color: #0F172A;
    padding: 20px;
  }}
  .board {{
    width: 1380px;
    background: #FFFFFF;
    padding: 24px 28px 22px;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 14px;
    margin-bottom: 18px;
  }}
  .header h1 {{ font-size: 23px; font-weight: 700; letter-spacing: -0.02em; }}
  .header p {{ font-size: 13px; color: #475569; margin-top: 4px; }}
  .hdr-badge {{
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 600;
    background: #F1F5F9;
    color: #334155;
    border: 1px solid #CBD5E1;
    padding: 6px 12px;
    border-radius: 999px;
  }}
  .grid2x2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }}
  .card {{
    background: #F8FAFC;
    border: 1.5px solid #CBD5E1;
    border-radius: 15px;
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 11px;
  }}
  .card-title {{
    display: flex;
    align-items: center;
    gap: 9px;
    font-size: 15px;
    font-weight: 800;
  }}
  .ct-a {{ color: #1E3A8A; }}
  .ct-b {{ color: #B45309; }}
  .ct-c {{ color: #4338CA; }}
  .ct-d {{ color: #0F766E; }}
  .badge-sq {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    border-radius: 7px;
    color: #FFFFFF;
    font-size: 12.5px;
    font-weight: 800;
    font-family: "JetBrains Mono", Menlo, monospace;
  }}
  .bs-a {{ background: #1E3A8A; }}
  .bs-b {{ background: #D97706; }}
  .bs-c {{ background: #4F46E5; }}
  .bs-d {{ background: #0D9488; }}
  .sub {{ font-size: 11.7px; color: #475569; line-height: 1.45; }}
  .mono {{ font-family: "JetBrains Mono", Menlo, monospace; font-size: 10.8px; background: #E2E8F0; padding: 1px 5px; border-radius: 4px; color: #0F172A; }}

  /* Card A styles */
  .idx-row {{ display: grid; grid-template-columns: 128px repeat(6, 1fr); gap: 6px; align-items: center; }}
  .row-lbl {{ font-family: "JetBrains Mono", Menlo, monospace; font-size: 10.5px; font-weight: 700; color: #475569; }}
  .idx-cell {{
    background: #FFFFFF;
    border: 1px solid #94A3B8;
    border-radius: 7px;
    padding: 6px 4px;
    text-align: center;
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 700;
    color: #1E293B;
  }}
  .idx-end {{ background: #DBEAFE; border-color: #3B82F6; color: #1E3A8A; }}
  .bin-row {{ display: grid; grid-template-columns: 128px 1fr 1.15fr 1fr; gap: 6px; align-items: center; }}
  .bin-seg {{
    border-radius: 7px;
    padding: 7px 6px;
    text-align: center;
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 10px;
    font-weight: 700;
    border: 1.2px solid;
  }}
  .seg-b {{ background: #DBEAFE; border-color: #2563EB; color: #1E3A8A; }}
  .seg-t {{ background: #CCFBF1; border-color: #0D9488; color: #115E59; }}
  .seg-a {{ background: #FEF3C7; border-color: #D97706; color: #92400E; }}
  .win-box {{
    background: #EEF2FF;
    border: 1.2px solid #818CF8;
    border-radius: 10px;
    padding: 10px 12px;
  }}
  .win-bar {{
    display: grid;
    grid-template-columns: 1fr 1fr 130px;
    gap: 8px;
    margin-top: 7px;
    align-items: center;
  }}
  .win-sub {{
    background: #FFFFFF;
    border: 1px solid #6366F1;
    border-radius: 7px;
    padding: 6px 8px;
    text-align: center;
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 10.4px;
    font-weight: 700;
    color: #312E81;
  }}
  .win-tag {{
    background: #CCFBF1;
    border: 1px solid #0D9488;
    border-radius: 7px;
    padding: 5px 8px;
    text-align: center;
    font-size: 10.4px;
    font-weight: 700;
    color: #115E59;
  }}
  .quota-strip {{
    display: flex;
    height: 36px;
    border-radius: 9px;
    overflow: hidden;
    border: 1px solid #CBD5E1;
  }}
  .qs-rep {{ width: 50%; background: #334155; color: #FFFFFF; display: flex; align-items: center; justify-content: center; font-size: 10.6px; font-weight: 700; }}
  .qs-code {{ width: 35%; background: #1E3A8A; color: #FFFFFF; display: flex; align-items: center; justify-content: center; font-size: 10.6px; font-weight: 700; }}
  .qs-bi {{ width: 15%; background: #D97706; color: #FFFFFF; display: flex; align-items: center; justify-content: center; font-size: 10.1px; font-weight: 700; }}

  /* Card B styles */
  .tape-wrap {{ display: flex; flex-direction: column; gap: 7px; }}
  .tape-line {{ display: grid; grid-template-columns: 74px 1fr; align-items: center; gap: 8px; }}
  .tape-cells {{ display: grid; grid-template-columns: repeat(17, 1fr); gap: 3px; }}
  .tk {{
    border-radius: 5px;
    padding: 4px 1px 3px;
    text-align: center;
    border: 1px solid;
    font-family: "JetBrains Mono", Menlo, monospace;
    line-height: 1.15;
  }}
  .tk span {{ display: block; font-size: 10.2px; font-weight: 800; }}
  .tk small {{ display: block; font-size: 7.8px; opacity: 0.7; margin-top: 1px; }}
  .tk-blue {{ background: #DBEAFE; border-color: #3B82F6; color: #1E3A8A; }}
  .tk-red {{ background: #FEE2E2; border-color: #EF4444; color: #991B1B; }}
  .tk-nl {{ background: #FEF3C7; border-color: #D97706; color: #92400E; }}
  .collision-alert {{
    background: #FEF2F2;
    border: 1px solid #FECACA;
    color: #991B1B;
    border-radius: 9px;
    padding: 8px 11px;
    font-size: 11.4px;
    font-weight: 600;
    line-height: 1.45;
  }}
  .fix-box {{
    background: #F0FDFA;
    border: 1.3px solid #2DD4BF;
    border-radius: 10px;
    padding: 10px 12px;
  }}
  .fix-cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 6px; }}
  .fix-pre {{
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 10.6px;
    background: #FFFFFF;
    border: 1px solid #99F6E4;
    border-radius: 7px;
    padding: 7px 9px;
    color: #134E4A;
    line-height: 1.45;
  }}
  .gain-strip {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 9px;
    padding: 8px 12px;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    text-align: center;
  }}
  .gs-val {{ font-family: "JetBrains Mono", Menlo, monospace; font-size: 14px; font-weight: 800; color: #0F766E; }}
  .gs-lbl {{ font-size: 10.2px; color: #475569; margin-top: 2px; }}

  /* Card C styles */
  .rope-row {{
    display: grid;
    grid-template-columns: 1fr 118px 1fr;
    gap: 8px;
    align-items: center;
  }}
  .rope-box {{
    border-radius: 10px;
    padding: 12px 10px;
    border: 1.3px solid;
    background: #FFFFFF;
  }}
  .rb-w {{ border-color: #3B82F6; }}
  .rb-h {{ border-color: #0D9488; }}
  .rb-title {{ font-size: 11.4px; font-weight: 700; margin-bottom: 8px; text-align: center; }}
  .rb-w .rb-title {{ color: #1E3A8A; }}
  .rb-h .rb-title {{ color: #0F766E; }}
  .pair-grid {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 4px; }}
  .pg-cell {{
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 10.5px;
    font-weight: 800;
    padding: 7px 0;
    border-radius: 6px;
    text-align: center;
  }}
  .pg-r {{ background: #DBEAFE; color: #1E3A8A; border: 1px solid #60A5FA; }}
  .pg-i {{ background: #CCFBF1; color: #0F766E; border: 1px solid #2DD4BF; }}
  .rope-op {{
    text-align: center;
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 9.8px;
    font-weight: 700;
    color: #4338CA;
    line-height: 1.45;
  }}
  .check-pill-row {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .cpill {{
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    color: #312E81;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 11px;
    font-weight: 600;
  }}

  /* Card D styles */
  .ce-grid {{ display: grid; grid-template-columns: 1fr 48px 1.25fr; gap: 8px; align-items: center; }}
  .ce-bad {{
    background: #FEF2F2;
    border: 1.3px solid #F87171;
    border-radius: 10px;
    padding: 11px 12px;
    text-align: center;
  }}
  .ce-bad h4 {{ font-size: 11.8px; color: #991B1B; margin-bottom: 5px; }}
  .ce-bad .big {{ font-family: "JetBrains Mono", Menlo, monospace; font-size: 18px; font-weight: 800; color: #DC2626; margin: 4px 0; }}
  .ce-bad p {{ font-size: 10.6px; color: #7F1D1D; line-height: 1.45; }}
  .ce-good {{
    background: #F0FDFA;
    border: 1.3px solid #2DD4BF;
    border-radius: 10px;
    padding: 11px 12px;
  }}
  .ce-good h4 {{ font-size: 11.8px; color: #0F766E; margin-bottom: 7px; text-align: center; }}
  .tile-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }}
  .tile {{
    background: #FFFFFF;
    border: 1.2px solid #0D9488;
    border-radius: 7px;
    padding: 7px 3px;
    text-align: center;
    font-family: "JetBrains Mono", Menlo, monospace;
    font-size: 9.8px;
    font-weight: 700;
    color: #115E59;
  }}
  .tile-hi {{ background: #EEF2FF; border-color: #4F46E5; color: #312E81; }}
  .opt-stack {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
  }}
  .opt-item {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 9px;
    padding: 8px 10px;
    text-align: center;
  }}
  .opt-item strong {{ display: block; font-size: 11.4px; color: #0F172A; margin-bottom: 2px; }}
  .opt-item span {{ font-size: 10.2px; color: #475569; }}
</style>
</head>
<body>
<div class="board">
  <div class="header">
    <div>
      <h1>附录图 A1　Whetstone 四大核心数据结构与内存布局蓝图</h1>
      <p>贯穿语料打包、受控中训练、符号网格去混淆、HF/vLLM 无损导出与 L40 显存/L2 缓存对齐</p>
    </div>
    <div class="hdr-badge">whetstone-tokens/1 · RoPE Bridge · L2-Tiled CE</div>
  </div>

  <div class="grid2x2">
    <!-- Card A -->
    <div class="card">
      <div class="card-title ct-a"><span class="badge-sq bs-a">A</span><span>whetstone-tokens/1 磁盘 Memmap 与三分支等量交织</span></div>
      <div class="idx-row">
        <div class="row-lbl">train.idx (uint64)</div>
        <div class="idx-cell">0</div>
        <div class="idx-cell">512</div>
        <div class="idx-cell">1,408</div>
        <div class="idx-cell">2,049</div>
        <div class="idx-cell">...</div>
        <div class="idx-cell idx-end">31.7B</div>
      </div>
      <div class="bin-row">
        <div class="row-lbl">train.bin (uint16)</div>
        <div class="bin-seg seg-b">BOS | Doc 0 | EOS</div>
        <div class="bin-seg seg-t">BOS | Doc 1 | EOS</div>
        <div class="bin-seg seg-a">BOS | Doc 2 | EOS</div>
      </div>
      <div class="win-box">
        <div style="font-size:11.3px;font-weight:700;color:#312E81;">MemmapPretrainDataset · 零填充滑窗 <span class="mono">stride = L−1 = 2048</span></div>
        <div class="win-bar">
          <div class="win-sub">X = window[:-1] (2048)</div>
          <div class="win-sub" style="border-color:#0D9488;color:#115E59;">Y = window[1:] (2048)</div>
          <div class="win-tag">all_targets_valid = True<br>免掩码归约</div>
        </div>
      </div>
      <div class="sub"><strong>受控中训练分支（精确 157,286,401 tokens / 分支，300 steps × 4×L40）：</strong></div>
      <div class="quota-strip">
        <div class="qs-rep">50% 共享自然回放 (256-doc 连续块)</div>
        <div class="qs-code">35% AST 纯代码</div>
        <div class="qs-bi">15% 双语</div>
      </div>
      <div class="sub">整数交织约束 <span class="mono">a·extra ≤ b·shared</span>：<code>iter_bias</code> (90I:10F) · <code>bal</code> (50I:50F) · <code>func_bias</code> (10I:90F)</div>
    </div>

    <!-- Card B -->
    <div class="card">
      <div class="card-title ct-b"><span class="badge-sq bs-b">B</span><span>17-Token RoPE 网格长度碰撞 vs --explicit_dims</span></div>
      <div class="sub">在 <span class="mono">tokenizer/v1_32k</span> 逐数字分词下，<code>2×3</code> 与 <code>3×2</code> 输入总长完全相同（均为 <strong>17 tokens</strong>）：</div>
      <div class="tape-wrap">
        <div class="tape-line">
          <div class="row-lbl" style="color:#1E3A8A;">已见 2×3</div>
          <div class="tape-cells">{_tape(t_2x3, False)}</div>
        </div>
        <div class="tape-line">
          <div class="row-lbl" style="color:#991B1B;">未见 3×2</div>
          <div class="tape-cells">{_tape(t_3x2, True)}</div>
        </div>
      </div>
      <div class="collision-alert">位置索引 <strong>pos 0..16 完全重合</strong>！99.5M 基座学到「长度 17 + 选 A ⇒ 输出 2 个小计」的位置捷径，导致未见 3×2 格式合法率仅 <strong>1.4%</strong>。</div>
      <div class="fix-box">
        <div style="font-size:11.4px;font-weight:700;color:#0F766E;">显式维度表头修复（--explicit_dims）</div>
        <div class="fix-cols">
          <div class="fix-pre">rows=2 cols=3<br>83,35,76<br>44,28,66</div>
          <div class="fix-pre">rows=3 cols=2<br>83,44<br>35,28<br>76,66</div>
        </div>
      </div>
      <div class="gain-strip">
        <div><div class="gs-val">1.4% → 99.8%</div><div class="gs-lbl">未见 3×2 格式合法率</div></div>
        <div><div class="gs-val">3.3% → 23.0%</div><div class="gs-lbl">已见 2×3 A_verified</div></div>
        <div><div class="gs-val">0.514 vs 0.520</div><div class="gs-lbl">645M 正反标签 p<sub>a</sub></div></div>
      </div>
    </div>

    <!-- Card C -->
    <div class="card">
      <div class="card-title ct-c"><span class="badge-sq bs-c">C</span><span>RoPE Q/K 权重无损行置换桥接 (export_whetstone_to_hf.py)</span></div>
      <div class="sub">自研 Whetstone 使用<strong>相邻实虚配对</strong>布局，HF Llama / vLLM 使用<strong>半分裂</strong>布局；导出时仅重排 <span class="mono">wq / wk</span> 权重行即可零重训直通工业推理与 RL 栈：</div>
      <div class="rope-row">
        <div class="rope-box rb-w">
          <div class="rb-title">Whetstone wq / wk (相邻配对)</div>
          <div class="pair-grid">
            <div class="pg-cell pg-r">r0</div><div class="pg-cell pg-i">i0</div>
            <div class="pg-cell pg-r">r1</div><div class="pg-cell pg-i">i1</div>
            <div class="pg-cell pg-r">r2</div><div class="pg-cell pg-i">i2</div>
          </div>
        </div>
        <div class="rope-op">
          view(H,d/2,2,D)<br>transpose(1,2)<br>
          <svg width="96" height="18" viewBox="0 0 96 18" style="margin-top:3px;"><path d="M4 9 H86 M79 4 L88 9 L79 14" stroke="#4F46E5" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </div>
        <div class="rope-box rb-h">
          <div class="rb-title">HF Llama / vLLM (半分裂布局)</div>
          <div class="pair-grid">
            <div class="pg-cell pg-r">r0</div><div class="pg-cell pg-r">r1</div><div class="pg-cell pg-r">r2</div>
            <div class="pg-cell pg-i">i0</div><div class="pg-cell pg-i">i1</div><div class="pg-cell pg-i">i2</div>
          </div>
        </div>
      </div>
      <div class="check-pill-row">
        <div class="cpill">✓ Prefill 前向误差 <strong>atol &lt; 1e-5</strong></div>
        <div class="cpill">✓ KV Cache 增量误差 <strong>atol &lt; 1e-5</strong></div>
        <div class="cpill">✓ 共享同一套 <strong>vLLM + verl 0.10.0</strong></div>
      </div>
    </div>

    <!-- Card D -->
    <div class="card">
      <div class="card-title ct-d"><span class="badge-sq bs-d">D</span><span>L2-分块交叉熵 (chunk=2048) 与 BF16 残差流对齐</span></div>
      <div class="sub">贴合 L40 单卡 <strong>96 MB L2 Cache</strong>，消除 <span class="mono">[16384, 32768]</span> 全量 logits 显存尖峰与隐式类型拷贝：</div>
      <div class="ce-grid">
        <div class="ce-bad">
          <h4>未分块 (bsz=8, seq=2048)</h4>
          <div class="big">3.22 GB</div>
          <p>BF16 logits 1.07 GB<br>+ FP32 grad 2.15 GB<br>反复击穿 96 MB L2 Cache</p>
        </div>
        <div style="text-align:center;">
          <svg width="36" height="18" viewBox="0 0 36 18"><path d="M2 9 H30 M24 4 L31 9 L24 14" stroke="#0D9488" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>
          <div style="font-size:9.8px;font-weight:700;color:#0F766E;">切 8 块</div>
        </div>
        <div class="ce-good">
          <h4>chunked_cross_entropy (2048×V)</h4>
          <div class="tile-row">
            <div class="tile tile-hi">Tile 0<br>128 MB</div>
            <div class="tile">Tile 1<br>128 MB</div>
            <div class="tile">Tile 2<br>128 MB</div>
            <div class="tile">Tile 3..7<br>逐块反传</div>
          </div>
          <p style="font-size:10.3px;color:#115E59;text-align:center;margin-top:6px;">BF16 数值误差仅 <strong>6.87e-5</strong>，单卡免除峰值显存爆炸</p>
        </div>
      </div>
      <div class="opt-stack">
        <div class="opt-item"><strong>BF16 残差对齐 + F.rms_norm</strong><span>消除 49 次转型，单卡省 2.25 GB</span></div>
        <div class="opt-item"><strong>内层 torch.compile</strong><span>保留 DDP hooks + bf16 压缩</span></div>
        <div class="opt-item"><strong>4×L40 实测吞吐</strong><span>77.7k 稳态 / 80.0k 冷启动 tok/s</span></div>
      </div>
    </div>
  </div>
</div>
</body>
</html>
"""
    _render_html_to_png(html_doc, "fig_app1_system_data_structures.png", out_dirs, window_w=1500, window_h=1200)


def plot_fig2_corpus_origin_and_causal_prior(data: dict, out_dirs: Sequence[Path]) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    b = data["v6"]["stage_b_midtrain_645m_branches"]
    audit = b["natural_code_audit"]
    branches = b["branches"]
    q15_zs = data["v5"]["phase2_qwen25_15b_code"]["base_zeroshot"]["dev"]["f_share_all"] * 100

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.95))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 2　预训练代码源 AST 普查与 Whetstone-645M 三分支等量受控退火因果证明（实验一）",
        fontsize=13.5, fontweight="bold", color=DARK_TEXT, y=1.02,
    )

    # Panel A
    ax = axes[0]
    cats = ["文档级\n(74,627 篇纯文档)", "函数级\n(212,203 个纯函数)", "Qwen2.5-1.5B\n零样本 Dev"]
    i_vals = [audit["natural_i_doc_share"] * 100, audit["natural_i_fn_share"] * 100, 100 - q15_zs]
    f_vals = [audit["natural_f_doc_share"] * 100, audit["natural_f_fn_share"] * 100, q15_zs]
    x = np.arange(len(cats))
    ax.bar(x, i_vals, width=0.56, label="命令式循环 (I)", color=NAVY, edgecolor="white")
    ax.bar(x, f_vals, width=0.56, bottom=i_vals, label="函数式/推导/递归 (F)", color=TEAL, edgecolor="white")
    for i in range(len(cats)):
        ax.text(x[i], i_vals[i] / 2, f"{i_vals[i]:.1f}%", ha="center", va="center",
                color="white", fontsize=8.9, fontweight="bold")
        ax.text(x[i], i_vals[i] + f_vals[i] / 2, f"{f_vals[i]:.1f}%", ha="center", va="center",
                color="white", fontsize=8.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, 114)
    ax.set_ylabel("范式占比 (%)", fontsize=9.5)
    ax.set_title("A. Stack V2 Edu 天然配比 vs 开源基座先验", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=8.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B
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
    ax.annotate("三分支 PPL 极差 < 0.03\n(各 157.29M tokens 等量)", xy=(3, 10.1), xytext=(2.95, 14.1),
                ha="center", fontsize=7.9, color=DARK_TEXT,
                bbox=dict(boxstyle="round,pad=0.32", fc=LIGHT_AMBER, ec=AMBER, lw=0.9),
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.1))
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=7.8)
    ax.set_ylim(0, 19.8)
    ax.set_ylabel("验证集困惑度 (val_ppl ↓)", fontsize=9.5)
    ax.set_title("B. 主干收敛与三分支通用语言建模持平", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C
    ax = axes[2]
    arm_order = ["iter_bias", "bal", "func_bias"]
    arm_labels = ["iter_bias\n(90I : 10F)", "bal\n(50I : 50F)", "func_bias\n(10I : 90F)"]
    xc = np.arange(len(arm_order))
    w = 0.34
    id_means = [branches[a]["after_symmetric_50_50_sft_3seed"]["dev_mean"]["f_share_all"] * 100 for a in arm_order]
    ood_means = [branches[a]["after_symmetric_50_50_sft_3seed"]["ood_mean"]["f_share_all"] * 100 for a in arm_order]
    ax.bar(xc - w / 2, id_means, width=w, color=NAVY, label="域内 Dev P(F)", edgecolor="white")
    ax.bar(xc + w / 2, ood_means, width=w, color=TEAL, label="未见 OOD P(F)", edgecolor="white")

    for i, a in enumerate(arm_order):
        ps_id = [v * 100 for v in branches[a]["after_symmetric_50_50_sft_3seed"]["per_seed"]["dev_f_share"]]
        ps_ood = [v * 100 for v in branches[a]["after_symmetric_50_50_sft_3seed"]["per_seed"]["ood_f_share"]]
        ax.scatter(np.full(3, xc[i] - w / 2), ps_id, color="#93C5FD", edgecolor=DARK_TEXT, s=24, zorder=5, lw=0.6)
        ax.scatter(np.full(3, xc[i] + w / 2), ps_ood, color="#99F6E4", edgecolor=DARK_TEXT, s=24, zorder=5, lw=0.6)
        ax.text(xc[i] - w / 2, max(id_means[i], max(ps_id)) + 2.8, f"{id_means[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
        ax.text(xc[i] + w / 2, max(ood_means[i], max(ps_ood)) + 2.8, f"{ood_means[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=TEAL)

    ax.annotate("", xy=(2 + w / 2, 92.6), xytext=(0 + w / 2, 55.3),
                arrowprops=dict(arrowstyle="<->", color=CRIMSON, lw=1.2, ls="--"))
    ax.text(1.0, 38.0, "纯中训练配比因果偏移\nID: +27.5 pp  |  OOD: +37.2 pp", ha="center", fontsize=7.6,
            fontweight="bold", color=CRIMSON, bbox=dict(boxstyle="round,pad=0.28", fc=LIGHT_RED, ec=CRIMSON, lw=0.85))

    ax.set_xticks(xc)
    ax.set_xticklabels(arm_labels, fontsize=8.4)
    ax.set_ylim(0, 114)
    ax.set_ylabel("对称 50/50 SFT 后 P(F) (%)", fontsize=9.5)
    ax.set_title("C. 100% 对称 SFT 后中训练先验仍显著留存", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=8.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout(w_pad=2.2)
    _save_fig(fig, "fig2_corpus_origin_and_causal_prior.png", out_dirs)
    plt.close(fig)


def plot_fig3_whitebox_disentanglement_and_grid(data: dict, out_dirs: Sequence[Path]) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    v5_p1 = data["v5"]["phase1_whitebox_99m"]
    fsq = v5_p1["frozen_sq_test"]
    br = v5_p1["bridge_factorial"]["targeted_A"]
    zv_r = v5_p1["dev_and_rect"]["exp1_2_zero_variance_breakthrough"]["C"]["methods"]
    grid_ft = data["grid"]["rl_120_frozen_test"]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 3　白盒受控实验：词表偏置剥离、弱势策略拯救门槛与去混淆网格泛化（实验二）",
        fontsize=13.5, fontweight="bold", color=DARK_TEXT, y=1.02,
    )

    # Panel A: --swap_labels disentanglement on 99.5M frozen test
    ax = axes[0]
    groups = ["偏行 R", "平衡 B", "偏列 C"]
    xg = np.arange(len(groups))
    p_tok_a_norm = [fsq["R"]["joint"]["p_a"] * 100, fsq["B"]["joint"]["p_a"] * 100, fsq["C"]["joint"]["p_a"] * 100]
    p_tok_a_swap = [fsq["R"]["swapped_joint"]["p_token_a"] * 100, fsq["B"]["swapped_joint"]["p_token_a"] * 100, fsq["C"]["swapped_joint"]["p_token_a"] * 100]
    w = 0.34
    ax.bar(xg - w / 2, p_tok_a_norm, width=w, color=NAVY, label="默认标签 (A=行) P('A')", edgecolor="white")
    ax.bar(xg + w / 2, p_tok_a_swap, width=w, color=INDIGO, label="反转标签 (A=列) P('A')", edgecolor="white")
    ax.axhline(50.0, color=CRIMSON, ls="--", lw=1.2, alpha=0.85, label="无偏基线 50%")
    for i in range(len(groups)):
        ax.text(xg[i] - w / 2, p_tok_a_norm[i] + 1.6, f"{p_tok_a_norm[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
        ax.text(xg[i] + w / 2, p_tok_a_swap[i] + 1.6, f"{p_tok_a_swap[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=INDIGO)
    ax.annotate("平衡组 B 恒选 'A' ~66%\n剥离 +16 pp 词表先验", xy=(1, 67.5), xytext=(1.0, 86.5),
                ha="center", fontsize=7.4, fontweight="bold", color=CRIMSON,
                bbox=dict(boxstyle="round,pad=0.25", fc=LIGHT_RED, ec=CRIMSON, lw=0.8),
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0))
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("选择首字符 'A' 的比例 (%)", fontsize=9.5)
    ax.set_title("A. 99.5M 正反标签解耦（冻结测试集）", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none", fontsize=7.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Capability Threshold Law (2x3 below floor vs 2x2 bridge above floor)
    ax = axes[1]
    blbls = [
        "2×3 低于门槛\n(Forced-A=3.3%)\njoint",
        "2×3 低于门槛\n(Forced-A=3.3%)\nsplit_anneal",
        "2×2 跨过门槛\n(Forced-B=4.9%)\njoint",
        "2×2 跨过门槛\n(Forced-B=4.9%)\nsplit_explore",
    ]
    bvals = [
        zv_r["joint"]["mean_2x3"]["A_verified"] * 100,
        zv_r["split_explore_anneal"]["mean_2x3"]["A_verified"] * 100,
        br["joint"]["step80"]["B_verified"] * 100,
        br["split_explore"]["step80"]["B_verified"] * 100,
    ]
    bcols = [SLATE, "#94A3B8", SLATE, TEAL]
    xb = np.arange(len(blbls))
    ax.axvspan(-0.5, 1.5, color=LIGHT_SLATE, alpha=0.35, zorder=0)
    ax.axvspan(1.5, 3.5, color=LIGHT_TEAL, alpha=0.40, zorder=0)
    bars = ax.bar(xb, bvals, width=0.55, color=bcols, edgecolor="white", zorder=3)
    for bar, v in zip(bars, bvals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.45, f"{v:.2f}%", ha="center",
                fontsize=8.1, fontweight="bold", color=DARK_TEXT)
    ax.text(0.5, 14.3, "预热有效组放大 5.8×\n(31.3 -> 181.7) 但受限于能力地板", ha="center", fontsize=6.9, color=MUTED_TEXT,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=BORDER, lw=0.7))
    ax.annotate("+9.34 pp\n显著拯救弱势策略", xy=(3, 14.2), xytext=(2.42, 17.3),
                ha="center", fontsize=7.6, fontweight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2))
    ax.set_xticks(xb)
    ax.set_xticklabels(blbls, fontsize=7.1)
    ax.set_ylim(0, 19.6)
    ax.set_ylabel("弱势方案执行通过率 (%)", fontsize=9.5)
    ax.set_title("B. 能力门槛定律：跨门槛前后配额拯救对比", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: 99.5M collision baseline vs 645M + --explicit_dims
    ax = axes[2]
    clbls = ["未见 3×2\n格式合法率", "已见 2×3\nA_verified", "未见 3×2\nA_verified", "未见 3×2\nfree_verified"]
    vals_99 = [1.4, 1.01, 0.81, 0.81]
    vals_645_j = [
        grid_ft["joint"]["unseen_3x2"]["free_format_ok"] * 100,
        grid_ft["joint"]["seen_2x3"]["A_verified"] * 100,
        grid_ft["joint"]["unseen_3x2"]["A_verified"] * 100,
        grid_ft["joint"]["unseen_3x2"]["free_verified"] * 100,
    ]
    vals_645_s = [
        grid_ft["split_explore_anneal"]["unseen_3x2"]["free_format_ok"] * 100,
        grid_ft["split_explore_anneal"]["seen_2x3"]["A_verified"] * 100,
        grid_ft["split_explore_anneal"]["unseen_3x2"]["A_verified"] * 100,
        grid_ft["split_explore_anneal"]["unseen_3x2"]["free_verified"] * 100,
    ]
    xc = np.arange(len(clbls))
    cw = 0.25
    ax.bar(xc - cw, vals_99, width=cw, color=SLATE, label="99.5M (17-token 碰撞)", edgecolor="white")
    ax.bar(xc, vals_645_j, width=cw, color=NAVY, label="645M joint (--explicit_dims)", edgecolor="white")
    ax.bar(xc + cw, vals_645_s, width=cw, color=TEAL, label="645M split_anneal (--explicit_dims)", edgecolor="white")
    for i in range(len(clbls)):
        ax.text(xc[i] - cw, vals_99[i] + 1.5, f"{vals_99[i]:.1f}", ha="center", fontsize=6.6, color=SLATE, fontweight="bold")
        ax.text(xc[i], vals_645_j[i] + 1.5, f"{vals_645_j[i]:.1f}", ha="center", fontsize=6.6, color=NAVY, fontweight="bold")
        ax.text(xc[i] + cw, vals_645_s[i] + 1.5, f"{vals_645_s[i]:.1f}", ha="center", fontsize=6.6, color=TEAL, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(clbls, fontsize=7.6)
    ax.set_ylim(0, 114)
    ax.set_ylabel("冻结测试集指标 (%)", fontsize=9.5)
    ax.set_title("C. 去混淆 2×3 -> 未见 3×2 飞跃（消除碰撞）", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper right", frameon=False, fontsize=7.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout(w_pad=2.2)
    _save_fig(fig, "fig3_whitebox_disentanglement_and_grid.png", out_dirs)
    plt.close(fig)


def plot_fig4_multiscale_code_rlvr_and_regime_map(data: dict, out_dirs: Sequence[Path]) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    q15 = data["v5"]["phase2_qwen25_15b_code"]
    rl15 = q15["rl_3seed"]
    sft15_b = q15["sft_baselines"]["light_12step_biased_3seed"]
    comps = q15["paired_comparisons"]
    fams = q15["per_family_ood_3seed"]
    rl645 = data["v6"]["stage_c_whetstone_645m_rlvr_and_verl"]["rl_3seed"]["iter_biased12"]
    rl3b = data["v6"]["stage_d_qwen25_3b_scaling"]["rl_3seed"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 4　双范式 Python 代码 RLVR 主结果、互补机制与三尺度能力相图（实验三，3 seeds）",
        fontsize=14.5, fontweight="bold", color=DARK_TEXT, y=0.985,
    )

    # Panel A: Qwen2.5-1.5B 5-arm comparison
    ax = axes[0, 0]
    m_keys = ["sft_b", "biased_grpo_joint", "biased_grpo_dapo", "balanced_grpo_joint", "biased_strategy_split_anneal"]
    m_lbls = ["biased_sft\n(85I/15F 起点)", "biased_\ngrpo_joint", "biased_\ngrpo_dapo", "balanced_\ngrpo_joint", "strategy_\nsplit_anneal"]
    id_pf = [sft15_b["dev_mean"]["f_share_all"] * 100] + [rl15[k]["dev_mean"]["f_share_all"] * 100 for k in m_keys[1:]]
    ood_p1 = [sft15_b["ood_mean"]["pass_at_1"] * 100] + [rl15[k]["ood_mean"]["pass_at_1"] * 100 for k in m_keys[1:]]
    x = np.arange(len(m_keys))
    w = 0.36
    ax.bar(x - w / 2, id_pf, width=w, color=SLATE, label="域内 P(F) (%)", edgecolor="white")
    ax.bar(x + w / 2, ood_p1, width=w, color=TEAL, label="未见 OOD Pass@1 (%)", edgecolor="white")
    ax.patches[4].set_facecolor(NAVY)
    ax.patches[9].set_facecolor(AMBER)
    for i in range(len(m_keys)):
        ax.text(x[i] - w / 2, id_pf[i] + 1.4, f"{id_pf[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=DARK_TEXT)
        ax.text(x[i] + w / 2, ood_p1[i] + 1.4, f"{ood_p1[i]:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=TEAL if i < 4 else AMBER)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.0)
    ax.set_ylim(0, 74)
    ax.set_ylabel("百分比 (%)", fontsize=9.8)
    ax.set_title("A. Qwen2.5-1.5B 五组实验对比（域内 P(F) vs OOD Pass@1）", fontsize=11.0, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Paired Bootstrap 95% CI Forest Plot (n=270)
    ax = axes[0, 1]
    comp_items = [
        ("vs balanced_grpo_joint", comps["strategy_split_anneal_minus_balanced_grpo_joint"], INDIGO),
        ("vs biased_grpo_dapo", comps["strategy_split_anneal_minus_biased_grpo_dapo"], CRIMSON),
        ("vs biased_grpo_joint", comps["strategy_split_anneal_minus_biased_grpo_joint"], TEAL),
    ]
    y_pos = np.arange(len(comp_items))
    ax.axvline(0.0, color=SLATE, ls="--", lw=1.3, zorder=1)
    for idx, (lbl, cdict, col) in enumerate(comp_items):
        d_pp = cdict["ood_pass1_delta"] * 100
        lo, hi = cdict["ood_pass1_ci95"][0] * 100, cdict["ood_pass1_ci95"][1] * 100
        ax.errorbar(d_pp, idx, xerr=[[d_pp - lo], [hi - d_pp]], fmt="o", color=col,
                    ecolor=col, elinewidth=2.6, capsize=6.0, markersize=9.2, zorder=4)
        ax.text(d_pp, idx + 0.24, f"+{d_pp:.2f} pp  [{lo:+.2f}, {hi:+.2f}]",
                ha="center", fontsize=8.8, fontweight="bold", color=col)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in comp_items], fontsize=9.2, fontweight="bold")
    ax.set_xlim(-0.8, 8.2)
    ax.set_ylim(-0.6, 2.75)
    ax.set_xlabel("未见 OOD Pass@1 增益 (pp, 2,000 次配对 Bootstrap)", fontsize=9.5)
    ax.set_title("B. Qwen2.5-1.5B 配对置信区间（n=270, 95% CI 全部 > 0）", fontsize=11.0, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    # Panel C: Per-family OOD complementarity breakdown
    ax = axes[1, 0]
    fam_keys = [
        "nested_flatten_divisible",
        "cartesian_divisible_sums",
        "matrix_transpose_zero_min",
        "tree_weighted_sum",
    ]
    fam_lbls = ["嵌套展平过滤\n(循环栈 I 占优)", "笛卡尔积整除\n(集合推导 F 占优)", "矩阵转置归零\n(zip 推导 F 占优)", "二叉树加权和\n(双范式均可)"]
    xf = np.arange(len(fam_keys))
    fw = 0.20
    method_cfg = [
        ("biased_grpo_joint", "biased_grpo_joint", SLATE),
        ("biased_grpo_dapo", "biased_grpo_dapo", CRIMSON),
        ("balanced_grpo_joint", "balanced_grpo_joint", INDIGO),
        ("biased_strategy_split_anneal", "strategy_split_anneal (本文)", AMBER),
    ]
    for j, (mk, ml, mc) in enumerate(method_cfg):
        vals = [fams[mk][fk]["pass_at_1"] * 100 for fk in fam_keys]
        ax.bar(xf + (j - 1.5) * fw, vals, width=fw, color=mc, label=ml, edgecolor="white")
    ax.set_xticks(xf)
    ax.set_xticklabels(fam_lbls, fontsize=8.3)
    ax.set_ylim(0, 82)
    ax.set_ylabel("OOD Pass@1 (%)", fontsize=9.8)
    ax.set_title("C. 未见 OOD 组合函数族双范式互补机理拆解", fontsize=11.0, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper right", frameon=False, fontsize=8.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel D: Single-axis Cross-Scale Capability Regime Map (no twinx clutter!)
    ax = axes[1, 1]
    scales = [
        "0.65B Whetstone-645M\n能力地板区 (Forced-F = 0%)",
        "1.5B Qwen2.5-1.5B\n坍缩甜蜜区 (Forced-F = 42.2%)",
        "3.0B Qwen2.5-3B\n高能力区 (Forced-F = 94.4%)",
    ]
    xs = np.arange(len(scales))
    ax.axvspan(0.54, 1.46, color=LIGHT_TEAL, alpha=0.45, zorder=0)

    vals_joint = [
        rl645["grpo_joint"]["ood_mean"]["pass_at_1"] * 100,
        rl15["biased_grpo_joint"]["ood_mean"]["pass_at_1"] * 100,
        rl3b["biased_grpo_joint"]["ood_mean"]["pass_at_1"] * 100,
    ]
    vals_dapo = [
        rl645["grpo_dapo"]["ood_mean"]["pass_at_1"] * 100,
        rl15["biased_grpo_dapo"]["ood_mean"]["pass_at_1"] * 100,
        rl3b["biased_grpo_dapo"]["ood_mean"]["pass_at_1"] * 100,
    ]
    vals_ours = [
        rl645["strategy_split_anneal"]["ood_mean"]["pass_at_1"] * 100,
        rl15["biased_strategy_split_anneal"]["ood_mean"]["pass_at_1"] * 100,
        rl3b["biased_strategy_split_anneal"]["ood_mean"]["pass_at_1"] * 100,
    ]

    sw = 0.19
    ax.bar(xs - 1.5 * sw, vals_joint, width=sw, color=SLATE, label="biased_grpo_joint", edgecolor="white", zorder=3)
    ax.bar(xs - 0.5 * sw, vals_dapo, width=sw, color=CRIMSON, label="biased_grpo_dapo", edgecolor="white", zorder=3)
    ax.bar(xs + 0.5 * sw, vals_ours, width=sw, color=AMBER, label="strategy_split_anneal (本文)", edgecolor="white", zorder=3)
    vals_bal = [0.0, rl15["balanced_grpo_joint"]["ood_mean"]["pass_at_1"] * 100,
                rl3b["balanced_grpo_joint"]["ood_mean"]["pass_at_1"] * 100]
    ax.bar([1 + 1.5 * sw, 2 + 1.5 * sw], vals_bal[1:], width=sw, color=INDIGO,
           label="balanced_grpo_joint (平衡起点)", edgecolor="white", zorder=3)
    for i in range(len(xs)):
        ax.text(xs[i] - 1.5 * sw, vals_joint[i] + 0.85, f"{vals_joint[i]:.1f}", ha="center", fontsize=6.9, color=SLATE, fontweight="bold")
        ax.text(xs[i] - 0.5 * sw, vals_dapo[i] + 0.85, f"{vals_dapo[i]:.1f}", ha="center", fontsize=6.9, color=CRIMSON, fontweight="bold")
        ax.text(xs[i] + 0.5 * sw, vals_ours[i] + 0.85, f"{vals_ours[i]:.1f}", ha="center", fontsize=6.9, color=AMBER, fontweight="bold")
        if i >= 1:
            ax.text(xs[i] + 1.5 * sw, vals_bal[i] + 0.85, f"{vals_bal[i]:.1f}", ha="center", fontsize=6.9, color=INDIGO, fontweight="bold")

    ax.text(0.0, 9.5, "保留 P(F) vs dapo\n+2.31 pp [*]", ha="center", fontsize=7.3, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=NAVY, lw=0.75))
    ax.text(1.0, 36.2, "全面胜出\n+2.36 ~ +4.77 pp [*]", ha="center", fontsize=7.3, fontweight="bold", color=TEAL,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=TEAL, lw=0.75))
    ax.text(2.0, 42.6, "12步偏置 SFT 致 Pass@8 81.1%->57.0%\n平衡起点达 37.1% | 仍保 P(F) +1.48 pp", ha="center", fontsize=6.8, fontweight="bold", color=INDIGO,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=INDIGO, lw=0.75))

    ax.set_xticks(xs)
    ax.set_xticklabels(scales, fontsize=7.9)
    ax.set_ylim(0, 50.0)
    ax.set_ylabel("未见 OOD Pass@1 (%)", fontsize=9.8)
    ax.set_title("D. 跨尺度能力相图（0.65B -> 1.5B -> 3.0B OOD Pass@1）", fontsize=11.0, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=7.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.subplots_adjust(left=0.055, right=0.985, top=0.91, bottom=0.08, wspace=0.31, hspace=0.32)
    _save_fig(fig, "fig4_multiscale_code_rlvr_and_regime_map.png", out_dirs)
    plt.close(fig)


def plot_fig_app2_pretrain_roofline_and_verl_infra(data: dict, out_dirs: Sequence[Path]) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    v5_p2 = data["v5"]["phase2_qwen25_15b_code"]
    v5_p3 = data["v5"]["phase3_645m_l40_mfu"]
    v6_c = data["v6"]["stage_c_whetstone_645m_rlvr_and_verl"]
    v6_d = data["v6"]["stage_d_qwen25_3b_scaling"]
    ddp_v2 = data["ddp_opt_v2"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.95))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "附录图 A2　全栈系统工程性能：4×L40 预训练功耗墙 Roofline、三尺度 vLLM 加速与 verl 剖析",
        fontsize=13.5, fontweight="bold", color=DARK_TEXT, y=1.02,
    )

    # Panel A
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
    ax.annotate("+52.1%-56.7%\n吃满功耗墙 ~85%", xy=(1.5, 79.0), xytext=(1.0, 95.5),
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

    # Panel B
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
        ax.text(xr[i] - rw / 2, hf_k[i] + 0.3, f"{hf_k[i]:.2f}k", ha="center", fontsize=7.4, color=SLATE, fontweight="bold")
        ax.text(xr[i] + rw / 2, vl_k[i] + 0.3, f"{vl_k[i]:.2f}k\n({spd[i]:.2f}×)", ha="center", fontsize=7.4, color=INDIGO, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=7.9)
    ax.set_ylim(0, 18.6)
    ax.set_ylabel("单卡 L40 生成吞吐 (k tok/s)", fontsize=9.5)
    ax.set_title("B. 三尺度 Rollout 引擎加速比 (512 并发)", fontsize=10.5, fontweight="bold", color=DARK_TEXT, pad=10)
    ax.legend(loc="upper right", frameon=False, fontsize=7.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C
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
    _save_fig(fig, "fig_app2_pretrain_roofline_and_verl_infra.png", out_dirs)
    plt.close(fig)


def render_all(root: Path = ROOT, out_dirs: Sequence[Path] = DEFAULT_OUT_DIRS) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    data = load_figure_data(root)
    plot_fig1_strategy_split_anneal_mechanism(out_dirs)
    plot_fig2_corpus_origin_and_causal_prior(data, out_dirs)
    plot_fig3_whitebox_disentanglement_and_grid(data, out_dirs)
    plot_fig4_multiscale_code_rlvr_and_regime_map(data, out_dirs)
    plot_fig_app1_system_data_structures(out_dirs)
    plot_fig_app2_pretrain_roofline_and_verl_infra(data, out_dirs)
    return list(FIGURE_NAMES)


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
