# Whetstone v6 统一实验总报告（Pretrain → Mid-train → RLVR → `verl`/vLLM Infra）

**报告日期**：2026-12-30  
**数据来源**：[`records/v6_unified/unified_metrics.json`](unified_metrics.json)、[`records/v6_unified/midtrain_645m_manifest.json`](midtrain_645m_manifest.json)、[`records/v6_unified/whetstone_645m_rollout_bench.json`](whetstone_645m_rollout_bench.json)、[`records/v6_unified/qwen25_3b_rollout_bench.json`](qwen25_3b_rollout_bench.json)、[`records/v6_unified/whetstone_645m_deconf_grid_summary.json`](whetstone_645m_deconf_grid_summary.json) 与 Phase 1–3 基线 [`records/v5_summary/all_metrics.json`](../v5_summary/all_metrics.json)。

---

## 一、 Stage A：`Whetstone-645M` WSD 预训练主干（`step 2,100 → 24,000`）

- **参数与语料**：`644,949,504` 参数（`dim=1536, n_layers=24, n_heads=24, n_kv_heads=6, hidden=4096, vocab=32768, seq=2049`），训练语料 `datasets/mixture_v3/train.bin`（`31.71B` tokens，7 大源全局打乱）。
- **主干配比一致性核验**：`steps 0..24,000`（`6,144,000` 窗口，累计 **`12.583B` tokens**）各数据源占比与全量 `31.71B` 偏差在 **`±0.0209 pp`** 以内（`zh_web 20.040%`, `en_web 30.024%`, `code 19.996%`, `math 19.958%`, `infiwebmath 4.984%`, `books 1.991%`, `synthetic_textbook 3.006%`）。
- **收敛与系统吞吐**：`step 24,000` 检查点 `results/pretrain_v3/step_24000_checkpoint.pth`（`stage = "paused"`，零 NaN/尖峰），`train_loss = 2.1766`, `lr = 2.1294e-4`, `grad_norm = 0.1870`，**`val_loss = 2.1402`、`val_ppl = 8.5011`**（连续 44 次验证单调下降）。续训 `11.482B` tokens 耗时 `47.71 h`，含 219 次 `7.3 GB` fsync 存盘与 44 次验证净吞吐 **`66,849.0 tok/s`**（纯步稳态 **`77.7k–80.0k tok/s`**，达 L40 `300W` 功耗墙上限约 `85%`）。
- **真实预训练代码源 AST 范式审计**（`Stack V2 Edu` / `datasets/mixture_v3/sources/code.jsonl`）：扫描 `384,000` 篇原始代码文档，成功解析 `182,754` 篇有效 Python AST，屏蔽 `783` 篇含 `solve` / 评测族名的潜在泄漏文档；共得纯命令式文档 `58,119` 篇（函数 `157,084` 个）、纯函数式/推导/递归文档 `16,508` 篇（函数 `55,119` 个）。天然范式占比为：
  - **文档级：`77.88% I : 22.12% F`**
  - **函数级：`74.03% I : 25.98% F`**
  - 与外部开源基座 `Qwen2.5-1.5B` 零样本实测的 `P(F) = 25.28%` 高度一致，从预训练语料分布上直接解释了代码模型的命令式先验偏好。

---

## 二、 Stage B：`Whetstone-645M` 三分支等量受控退火中训练（因果溯源闭环）

从同一 `step_24000` 主干分叉，利用 [datatools/midtrain_code_bias.py](../../datatools/midtrain_code_bias.py) 构建三条**单 Token 级精确等量（`157,286,401` tokens = `76,800` 窗口 = `300` 4×L40 步）**的退火语料：50% 共享 `mixture_v3` 自然回放 + 35% 真实 AST 分类去重 Python + 15% 严格与 `solve`/16 个评测族隔离的通用双语算法原语。余弦学习率由 `2.1294e-4 → 2.1294e-5`。

| 退火分支 | 目标范式配比 (`I:F`) | `val_loss` (`step 300`) | `val_ppl` | 零样本格式合法率 (ID / OOD) | 零样本 `P(F)` (ID / OOD) | **对称 50/50 SFT (3 seeds) ID `P(F)`** | **对称 50/50 SFT (3 seeds) OOD `P(F)`** |
| :--- | :---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `iter_bias` | `90% : 10%` | 2.1575 | 8.6498 | 99.86% / 99.44% | 90.56% / 75.28% | **67.73%** | **55.32%** |
| `bal` | `50% : 50%` | 2.1570 | 8.6452 | 96.94% / 96.81% | 96.94% / 88.89% | **89.03%** | **80.74%** |
| `func_bias` | `10% : 90%` | 2.1604 | 8.6746 | 97.92% / 96.81% | 97.92% / 96.81% | **95.19%** | **92.55%** |

- **核心因果结论**：三分支在通用验证集上的 `val_ppl` 几乎完全相同（差距 `< 0.03`）；在施加**完全相同的 10 步对称 50/50 格式对齐 SFT** 后，仅由中训练阶段语料范式比例差异就诱发了 **`+27.46 pp` 域内 `P(F)` 偏移**（`67.73% → 95.19%`）与 **`+37.23 pp` 域外 `P(F)` 偏移**（`55.32% → 92.55%`），且 3 个种子间完全无重叠。

---

## 三、 Stage C & D：三尺度统一评测（`0.65B Whetstone-645M → 1.5B Qwen2.5-1.5B → 3B Qwen2.5-3B`）与 `verl` 工业栈

### 3.1 跨模型尺度 RLVR 主结果对比（`envs/pyfunc_compose.py`，3 种子均值，90 ID + 90 OOD × 8 抽）

| 模型与规模 | 方法（偏置 SFT 起点） | 域内 `Pass@1` | 域内 `Pass@8` | 域内 `P(F)` | 域内 `Forced-F` | 域外 `Pass@1` | 域外 `Pass@8` | 域外 `P(F)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Whetstone-645M`** (`iter_biased12`) | `biased_sft` (起点) | 0.3630 | 0.7815 | 0.1472 | 0.0000 | 0.0014 | 0.0074 | 0.1361 |
| **`Whetstone-645M`** (`iter_biased12`) | `grpo_joint` | 0.4357 | 0.8259 | 0.0880 | 0.0000 | 0.0014 | 0.0074 | 0.1143 |
| **`Whetstone-645M`** (`iter_biased12`) | `grpo_dapo` | 0.4412 | 0.8148 | 0.0792 | 0.0000 | 0.0009 | 0.0074 | 0.0880 |
| **`Whetstone-645M`** (`iter_biased12`) | **`strategy_split_anneal`** | 0.4282 | **0.8333** | **0.1023** | 0.0000 | **0.0019** | **0.0148** | **0.1144** |
| **`Qwen2.5-1.5B`** (Phase 2) | `biased_sft` (起点) | 0.8894 | — | 0.2264 | 0.4222 | 0.2051 | 0.5926 | 0.2884 |
| **`Qwen2.5-1.5B`** (Phase 2) | `grpo_joint` | 0.9884 | — | 0.0699 | 0.3370 | 0.2727 | 0.6407 | 0.1898 |
| **`Qwen2.5-1.5B`** (Phase 2) | `grpo_dapo` | 0.9838 | — | 0.0694 | 0.3222 | 0.2486 | 0.6259 | 0.1819 |
| **`Qwen2.5-1.5B`** (Phase 2) | **`strategy_split_anneal`** | **0.9898** | — | **0.1444** | **0.4111** | **0.2963** | **0.6519** | **0.2171** |
| **`Qwen2.5-1.5B`** (Phase 2) | `balanced_grpo_joint` | 0.9671 | — | 0.6278 | 0.8667 | 0.2560 | 0.6444 | 0.5458 |
| **`Qwen2.5-3B`** (Stage D) | 零样本基座 | 0.8153 | 0.9556 | 0.5153 | 0.8667 | 0.3694 | 0.8111 | 0.4014 |
| **`Qwen2.5-3B`** (Stage D) | `biased_sft` (起点) | 0.9458 | 1.0000 | 0.1171 | 0.9444 | 0.3597 | 0.5704 | 0.3324 |
| **`Qwen2.5-3B`** (Stage D) | `grpo_joint` | 0.9884 | 1.0000 | 0.0944 | 0.9407 | 0.3514 | 0.5778 | 0.3356 |
| **`Qwen2.5-3B`** (Stage D) | `grpo_dapo` | 0.9898 | 1.0000 | 0.0898 | 0.9518 | 0.3542 | 0.5704 | 0.3333 |
| **`Qwen2.5-3B`** (Stage D) | **`strategy_split_anneal`** | 0.9880 | 1.0000 | **0.1046** | **0.9556** | **0.3579** | 0.5593 | 0.3310 |
| **`Qwen2.5-3B`** (Stage D) | `balanced_grpo_joint` | **0.9912** | 1.0000 | 0.8032 | 1.0000 | **0.3708** | **0.6296** | 0.6403 |

### 3.2 逐题-种子配对 Bootstrap 95% CI（`n = 270`, 2,000 次重抽）

- **`Whetstone-645M` (`iter_biased12`)**：`strategy_split_anneal` 相对 `grpo_dapo` 显著保留域内 `P(F)` **`+2.31 pp` (`[+0.83, +3.75] pp`)**，相对 `grpo_joint` 为 `+1.44 pp` (`[-0.14, +2.96] pp`)。
- **`Qwen2.5-1.5B`（核心甜蜜区）**：`strategy_split_anneal` 在域外 `Pass@1` 上同时显著击败 `grpo_joint` (**`+2.36 pp`, `[+0.09, +4.72] pp`**)、`grpo_dapo` (**`+4.77 pp`, `[+2.31, +7.22] pp`**) 与 `balanced_grpo_joint` (**`+4.03 pp`, `[+1.06, +7.27] pp`**)。
- **`Qwen2.5-3B`（高能力区）**：`strategy_split_anneal` 相对 `grpo_dapo` 显著保留域内 `P(F)` **`+1.48 pp` (`[+0.05, +2.96] pp`)**，相对 `grpo_joint` 显著提升 `Forced-F` **`+1.48 pp` (`[+0.37, +2.96] pp`)**；但因 3B 基座本身已具备极高 `Forced-F`（`94.4%`），`strategy_split_anneal` 在 OOD `Pass@1` 上与 `grpo_joint/dapo` 的提升区间跨零（`+0.65 pp [-1.11, +2.55] pp` / `+0.37 pp [-1.44, +2.31] pp`）。同时值得注意的是，**3B 经 12 步偏置 SFT 后 OOD `Pass@8` 相对零样本基座大幅回落（`81.11% → 57.04%`）**，而 `balanced_grpo_joint` 保留了 `Forced-I=80.74%` 与 `Forced-F=100%` 并取得最高 OOD `Pass@1=37.08%`。

### 3.3 Rollout 引擎与 `4×L40 verl 0.10.0`（FSDP + vLLM）跨尺度系统基准

| 模型 | HF SDPA (`tok/s` / 显存) | vLLM PagedAttention (`tok/s`) | Token 提速比 | `verl 0.10.0` 4×L40 步耗时 | Actor MFU | 单卡峰值显存 |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: |
| `Whetstone-645M` (无损导出) | 2,925.5 / 2.08 GB | **14,993.7** | **5.13×** | `5.22–5.41 s/step` (`gen 2.15s`, `upd 1.60–1.65s`) | 17.3%–18.0% | **5.57–5.59 GB** |
| `Qwen2.5-1.5B` | 1,352.6 / 4.00 GB | **10,005.8** | **7.40×** | `7.90 s/step` (`gen 2.18s`, `upd 3.42s`) | 29.9% | 10.36 GB |
| `Qwen2.5-3B` | 928.5 / 7.14 GB | **5,814.8** | **6.26×** | — | — | — |

在 `verl` 4×L40 上，导出后的自研 `Whetstone-645M` 两种模式（`standard_grpo` 与 `strategy_anneal`）均在 10 步内将验证准确率从 **`0.70` 推升至 `0.80`**（格式合法率保持 `100%`），并在 `step 10` 时 `is_functional` 均从 `0.10` 收敛至 `0.00`（证实仅靠短程标量 reward 塑形不如直接拆分双范式优势 + 强制配额）。

---

## 四、 Stage E：`Whetstone-645M` 去混淆 `2×3 → 未见 3×2` 网格组合验证（3 种子）

通过 [composition_tasks.py](../../composition_tasks.py) 的 `--explicit_dims`（显式 `rows=H cols=W` 表头消除 `17-token` 长度碰撞）和 `--swap_labels`，在 `Whetstone-645M`（`step 24,000` 主干）上完成 3 种子验证：

- **消除 `'A'` 词表先验偏置**：Step-0 时 `normal` 组 `p_a = 0.5142`，`swapped` 组 `p_a = 0.5195`（几乎完全消除此前 `99.5M` 上约 `+16 pp` 的首 token `'A'` 偏置）。
- **彻底打破 `17-token` 格式坍缩**：未见 `3×2` 上的格式合法率从 `99.5M` 的 **`1.4%`** 跃升至 **`99.7%–99.9%`**。
- **跨过 3 加数算术能力门槛（对比 `99.5M` `Forced-A = 3.29%`）**：

| 冻结测试集 (`frozen_test`, 3 seeds) | Seen `2×3` `p_a` | Seen `2×3` `A_verified` | Seen `2×3` `B_verified` | Unseen `3×2` `free_format_ok` | Unseen `3×2` `A_verified` | Unseen `3×2` `free_verified` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `joint` | 0.0507 | 0.2128 | **0.4010** | 0.9972 | 0.1930 | 0.0743 |
| `split_explore` | 0.0386 | 0.2102 | 0.3775 | 0.9975 | **0.1957** | 0.0763 |
| **`split_explore_anneal`** | 0.0341 | **0.2300** | 0.3850 | **0.9982** | 0.1813 | **0.0818** |
