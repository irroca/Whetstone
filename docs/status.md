# Whetstone 当前项目状态（Live Status）

**更新日期**：2026-12-27  
**研究与工程基线**：v5 主线已完成 Phase 1–3；仓库已按[实验计划](experiment-plan.md)清理旧版遗留脚本与历史草案。  
**回归验证**：
- 远端 CUDA 4×L40 环境（`/workspace/Whetstone`）：`HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/ -q` → `760 passed, 1 skipped`
- 本地 macOS（清理与同步后）：`HF_HUB_OFFLINE=1 .venv/bin/python -m pytest tests/ -q`

---

## 1. 已完成实验与工程交付

- **Phase 1（99.5M 白盒机制消融）**：
  - 完成 3 种子正反标签交换对照（`--swap_labels`，`records/v5_whitebox/phase1_summary.json`）：剥离首 token `'A'` 约 `+16 pp` 先验偏置（平衡组 B 在默认与交换标签下分别选择 token `'A'` `66.33%` 和 `66.06%`）。
  - 完成 `2×3` 五方法对照与 `4×2`/`2×4` 长度混淆诊断（`v5_rect_deconf`），定位出 `2×3` 与 `3×2` 在 `v1_32k` 分词下同为 17 tokens 触发的长度捷径，以及 99.5M 在 3 数加法上的能力门槛（`Forced-A=3.29%`）。
  - 完成 2×2 桥接因子对照（`records/v5_whitebox/bridge_factorial.json`）：当短 SFT 将弱势方案推过可用门槛后，`split_explore` 相比 `joint` 将 `Forced-B` 从 `3.58%` 提升至 `12.92%`（`+9.34 pp`）。
- **Phase 2（`Qwen2.5-1.5B` 双范式 Python RLVR + `verl`）**：
  - 构建 AST 严格双范式可验证代码环境 `envs/pyfunc_compose.py`（10 个域内族 → 6 个未见嵌套/树/矩阵域外族）。
  - 3 种子主实验（`records/v5_summary/all_metrics.json`）：`strategy_split_anneal` 相比 `biased_grpo_joint`、`biased_grpo_dapo` 和 `balanced_grpo_joint` 在 OOD `Pass@1` 上分别取得 **`+2.36 pp`**（95% CI `[+0.09, +4.72]`）、**`+4.77 pp`**（95% CI `[+2.31, +7.22]`）和 **`+4.03 pp`**（95% CI `[+1.06, +7.27]`）的显著提升，同时域内 `P(F)` 保留在 `14.44%`（对比基线 `6.99% / 6.94%`）。
  - 基础设施对比：vLLM PagedAttention 采样达 `10,005.8 tok/s`（相对 HF SDPA `1,352.6 tok/s` 提速 **`7.40×`**）；4 卡 L40 `verl 0.10.0`（FSDP + vLLM + Prefix Caching）闭环稳态 **`7.90s/step`**、Actor MFU `29.9%~30.7%`，并在 `verl` 下 5 步重现 `is_functional: 41.1% → 0.0%` 策略坍缩（`records/v5_qwen_code/verl_metrics_extracted.json`）。
- **Phase 3（645M 4×L40 系统吞吐与 MFU 调优）**：
  - 实测矩阵存于 `records/v3_pilot/l40_mfu_bench/`：单卡 L40 通过 `cudnn` + `torch.compile` + `bsz=8` 达 **`20,279 tok/s`（`48.4% MFU`，`+46.5%`）**；4 卡 DDP 稳态 **`78,677 tok/s`（`97.0%` 扩展效率，较 `pretrain_v3` 基线提速 `+54.1%`）**。

---

## 2. Whetstone-645M（`pretrain_v3`）远端断点现状

- **当前状态**：`stage = "paused"`（已优雅退出队列，4 张 L40 显存完全空闲）。
- **训练进度**：`global_step = 2100 / 60492`（每步 524,288 tokens，累计训练 **`1,101,004,800`** tokens），`consumed_batches = 33600`（`batch_size = 4, accumulation_steps = 16`），train loss `2.7972`，最近验证（step 2000）val loss `2.8377`（PPL `17.08`）。
- **语料**：`datasets/mixture_v3/` 已打包与去污染验收完成——7 来源共采集 `32.00B` tokens，去污染剔除 `6,859` 篇后切分 `27,134,993` 篇训练集（打包 `31,714,817,376` tokens）、`137,050` 篇验证集与 `137,332` 篇留出集（见 `records/composition_pilot/corpus_v3_split.json`）。
- **续训关键建议**：`results/pretrain_v3/layout.json` 与原配置使用 `compile=false, attention_backend="default", micro=4`，实测仅 `51,065 tok/s`。续训时请保持 `batch_size=4, accumulation_steps=16` 以确保 `EpochSampler` 与 `consumed_batches=33600` 位对齐，同时开启 `attention_backend=cudnn` 与 `compile=True`（单卡实测 `20,125 tok/s`，`48.0% MFU`，与 `bsz=8` 相差 <1%），可将 4 卡速度提升至 `~78k tok/s` 并衔接 Phase 4 下游实验。
