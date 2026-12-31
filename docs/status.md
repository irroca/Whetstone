# Whetstone 项目状态（Live Status）

**更新日期**：2026-12-31  
**当前状态**：已按**方案 A（Regime Study：双范式 RLVR 策略先验边界与定向干预研究）**完成三项**零人工 SFT 真值检验**（官方 `Qwen2.5-3B-Instruct` 15/15、真实 `MBPP(500) + HumanEval(164)` 3 seeds、180 步长程 `R1-Zero`），同步更新 `truth_tests_summary.json`、全部 8 张高清图表、研究总报告与文档。全部 4 张 L40 GPU 已归零空闲（`0 %, 0 MiB`）。

---

## 核心成果摘要（详见 [`records/v6_unified/REPORT.md`](../records/v6_unified/REPORT.md)）

- **实验一（先验起源与穿透）**：`Stack V2 Edu` `384k` 文档天然占比 `77.88% I : 22.12% F`（文档级）/ `74.03% I : 25.98% F`（函数级）；`Whetstone-645M` 三分支等量退火（`157,286,401` tok/分支，`val_ppl` 极差 `< 0.03`）经完全相同的 10 步 50/50 对称 SFT 后仍留存 **`+27.46 pp` ID / `+37.23 pp` OOD** 的 `P(F)` 偏移。
- **实验二（零人工 SFT 三大真值检验）**：
  - *官方 `Qwen2.5-3B-Instruct`（`pyfunc_compose_v5`, 15/15, 零人工 SFT）*：`strategy_split_anneal` 将 ID `P(F)` 恢复至 **`45.65% ± 4.42%`**（vs `grpo_joint +18.01 pp *`, vs `grpo_dapo +14.40 pp *`，方差降 2–3×），ID `Forced-F` **`+6.67 ~ +8.89 pp *`** 且 `Forced-I` 无损，OOD `P(F)` **`+2.73 ~ +3.66 pp *`**；OOD `Pass@1 +1.76 pp`（边缘未过 0），ID `Pass@1 -1.30 pp *`（vs `joint`），退火 `λ` 将 `split_only` 损失的 OOD `Pass@8` 拉回 **`+5.18 pp *`**；
  - *真实基准 `MBPP(500) + HumanEval(164)`（3 seeds, 诚实负结果）*：与 `grpo_dapo` 打平（`MBPP p1 -0.20 pp [-0.83, +0.41]`，`HE p1 +0.43 pp [-0.41, +1.32]`），且 `MBPP both_IF -1.73 pp *`、`HE Forced-I -2.44 pp *`，温和偏斜（`29:63`）与直线题误触发场景下 **`grpo_dapo` 已足够**；
  - *长程 `R1-Zero`（原始 `1.5B` Base, 180 步）*：ID `Pass@1` 达 `88.47%` 后 `ID P(F)=31.25%`、`OOD P(F)=42.22%`，均衡基座不发生策略坍缩。
- **实验三（`Qwen2.5-1.5B` 机理消融与勘误）**：`biased_sft` 下 `strategy_split_anneal` 显著击败 `grpo_joint`（`+2.36 pp *`）、`grpo_dapo`（`+4.77 pp *`）与无配额版 `strategy_split_no_quota_anneal`（**`+2.41 pp *`**）；仅加退火塑造 `grpo_joint_anneal` 无效（`+0.28 pp` NS）。自查修正 `biased_sft` ID `Forced-F` 为 **`55.2%`**（`0.5518`），并披露 `light_bal_sft` 按样本条数配平实为 **`FI=18.89% vs FF=94.07%`（`-75.18 pp` 倒挂）**。
- **实验四（跨尺度边界）**：`645M` 地板区（`Forced-F=0%`）仍相对 `dapo` 多保 `+2.31 pp` `P(F)`；`3.0B` Base 上仅 12 步偏置 SFT 致 OOD `Pass@8` 由 `81.11%` 跌至 `57.04%`。
- **附录 A（全栈预训练与分布式 RL Infra）**：`645M` `12.583B` tokens（`val_ppl=8.5011`），4×L40 吞吐 **`77.7k` 稳态 / `80.0k` 冷启动 tok/s**；无损 RoPE 导出直通 `vLLM`（`5.13× / 7.40× / 6.26×`）与 `4×L40 verl 0.10.0`。
