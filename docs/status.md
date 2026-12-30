# Whetstone 项目状态（Live Status）

**更新日期**：2026-12-30  
**当前状态**：已按聚焦研究主线完成仓库清理（移除全部旧数字归约/二维网格代码与记录）、补齐 **`Qwen2.5-1.5B` 三组件正交消融**与 **R1-Zero 原始基座直跑（全 3 seeds, 17 项新增实验）**、重绘 7 张高清图表并对齐研究总报告。全部 4 张 L40 GPU 已归还空闲（`0 %, 0 MiB`）。

---

## 核心成果摘要（详见 [`records/v6_unified/REPORT.md`](../records/v6_unified/REPORT.md)）

- **实验一（先验起源与对称 SFT 穿透）**：`Stack V2 Edu` `384k` 文档天然占比 `77.88% I : 22.12% F`（文档级）/ `74.03% I : 25.98% F`（函数级）；`Whetstone-645M` 三分支等 Token（`157,286,401` tokens/分支，`val_ppl = 8.6452 / 8.6498 / 8.6746`）经完全相同的 10 步 50/50 对称 SFT 后仍留存 **`+27.46 pp` ID / `+37.23 pp` OOD** 的 `P(F)` 偏移。
- **实验二（`Qwen2.5-1.5B` 主对比 + 消融 + R1-Zero）**：
  - *偏置起点主对比*：`strategy_split_anneal` OOD `Pass@1 = 29.63%`，相对 `biased_grpo_joint` / `biased_grpo_dapo` / `balanced_grpo_joint` 增益 **`+2.36 / +4.77 / +4.03 pp`（`N=270` 95% CI 全 > 0）**；
  - *三组件正交消融*：仅加塑造 `grpo_joint_anneal` 相对 `grpo_joint` 仅 `+0.28 pp`（NS）；去掉 `floor=2` 配额后 OOD `Pass@1` 显著跌落 **`-2.41 pp`（`[-4.63, -0.28]`）**；纯二元无塑造 `strategy_split_only` 已达 `ID P(F)=11.62%`、`OOD Pass@1=28.75%`；
  - *R1-Zero 原始基座直跑*：无不对称 SFT 时双范式共同成长至 `P(F)=39%–42%`、`OOD Pass@8=67%–71%`，本文算法仍显著多提升 `ID Forced-F` **`+2.59 pp`（vs `joint`）/ `+4.07 pp`（vs `dapo`）**。
- **实验三（`0.65B → 1.5B → 3.0B` 跨尺度边界）**：`645M` 地板区仍相对 `dapo` 多保 `+2.31 pp` `P(F)`；`3B` 高能力区仍相对 `dapo` 多保 `+1.48 pp` `P(F)`、`Forced-F` 相对 `joint` `+1.48 pp`，并揭示 12 步偏置 SFT 致 `3B` OOD `Pass@8` 由 `81.11%` 跌至 `57.04%`。
- **附录 A（全栈预训练与分布式 RL Infra）**：`645M` `12.583B` tokens（`val_ppl=8.5011`），4×L40 吞吐 **`77.7k` 稳态 / `80.0k` 冷启动 tok/s**（`300W` TDP 墙 `~85%`）；无损 RoPE 导出直通 `vLLM`（`5.13× / 7.40× / 6.26×`）与 `4×L40 verl 0.10.0`。
