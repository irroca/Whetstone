# Whetstone

> *A whetstone doesn't add metal — it removes what isn't an edge.*

**预训练/中训练语料中的代码范式偏置是否会穿透 SFT 微调，并在可验证强化学习（RLVR）中诱发弱势范式坍缩与未见组合泛化受限？**

Whetstone 是一个**聚焦双范式 Python 代码合成 RLVR 的从零预训练与后训练研究平台**：用自研 **`Whetstone-645M`**（`12.583B` tokens，4×L40 Roofline 优化）验证中训练语料配比的因果穿透效应，在 **`Qwen2.5-1.5B`** 上完成偏置起点主对比、**三组件正交消融**与 **R1-Zero 原始基座直跑**，并扩展至 **`Qwen2.5-3B`** 与 **`verl 0.10.0`（FSDP + vLLM）** 工业训练栈。

---

## 核心研究报告与图示

> 完整研究专著（含 `strategy_split_anneal` 数学推导与 $G=8$ 演算、三组递进实验、对比组与指标词典，以及附录中的全栈预训练与分布式 RL 系统工程）见 **[records/v6_unified/REPORT.md](records/v6_unified/REPORT.md)**。核心汇总数据归档于 [`records/v6_unified/qwen15b_extended.json`](records/v6_unified/qwen15b_extended.json)、[`records/v6_unified/unified_metrics.json`](records/v6_unified/unified_metrics.json) 与 [`records/v5_summary/all_metrics.json`](records/v5_summary/all_metrics.json)。

![strategy_split_anneal 核心算法机理与稀缺范式配额 (floor = 2) 全解](records/v6_unified/figures/fig1_strategy_split_anneal_mechanism.png)

### 三大核心科学结论

1. **实验一｜先验起源与对称 SFT 穿透（`Stack V2 Edu` 审计 + `Whetstone-645M` 受控退火）**：
   * 审计 `384,000` 篇真实代码（解析 `182,754` 篇有效 Python AST，屏蔽 `783` 篇潜在泄漏文档），纯命令式（`I`）与纯函数式/推导/递归（`F`）天然占比为 **`77.88% : 22.12%`（文档级）/ `74.03% : 25.98%`（函数级）**，与 `Qwen2.5-1.5B` 零样本 `P(F) = 25.28%` 高度一致。
   * 从自研 `Whetstone-645M`（`step 24,000, val_ppl = 8.5011`）分叉三条精确等量退火分支（`157,286,401` tokens/分支，`val_ppl = 8.6452 / 8.6498 / 8.6746`），经**完全相同的 10 步 50/50 对称 SFT（3 seeds）**后仍留存 **`+27.46 pp` ID / `+37.23 pp` OOD** 的 `P(F)` 偏移。

2. **实验二｜`Qwen2.5-1.5B` 主对比、三组件正交消融与 R1-Zero 直跑（3 seeds, `N=270` Bootstrap）**：

![Qwen2.5-1.5B 三组件正交消融与 R1-Zero 原始基座直跑对照](records/v6_unified/figures/fig4_qwen15b_ablation_and_r1zero.png)

| 实验组（`Qwen2.5-1.5B`, `rl_steps=60`） | 起点 | ID `Pass@1` | ID `P(F)` | ID `Forced-F` | **OOD `Pass@1`** | OOD `Pass@8` | OOD `Forced-F` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `biased_grpo_dapo`（`ent_coef=0.005`） | `biased_sft` | 0.9838 | 0.0694 | 0.3222 | 0.2486 | 0.6259 | 0.0630 |
| `biased_grpo_joint`（标准 GRPO） | `biased_sft` | 0.9884 | 0.0699 | 0.3370 | 0.2727 | 0.6407 | 0.0630 |
| `grpo_joint_anneal`（仅加退火塑造） | `biased_sft` | **0.9926** | 0.0917 | 0.3444 | 0.2755 | **0.6667** | 0.0963 |
| `strategy_split_no_quota_anneal`（`floor=0`） | `biased_sft` | 0.9861 | 0.1361 | 0.4000 | 0.2722 | 0.6519 | **0.1778** |
| `strategy_split_only`（纯二元 `λ≡0`） | `biased_sft` | 0.9884 | 0.1162 | **0.4148** | 0.2875 | **0.6667** | 0.1185 |
| **`strategy_split_anneal`（完整三组件）** | `biased_sft` | 0.9898 | **0.1444** | 0.4111 | **0.2963** | 0.6519 | 0.1704 |
| `balanced_grpo_joint`（50/50 反事实） | `balanced_sft` | 0.9671 | 0.6278 | 0.8667 | 0.2560 | 0.6444 | 0.2556 |
| R1-Zero `grpo_joint` | 原始基座（无 SFT） | 0.8120 | 0.4074 | 0.5778 | 0.2847 | 0.6741 | 0.3704 |
| R1-Zero `strategy_split_anneal` | 原始基座（无 SFT） | 0.8088 | **0.4236** | **0.6037** | 0.2773 | **0.7000** | 0.3407 |

* **主对比全显著**：`strategy_split_anneal` OOD `Pass@1` 相对 `biased_grpo_joint` **`+2.36 pp` (`[+0.09, +4.72]`)**、相对 `biased_grpo_dapo` **`+4.77 pp` (`[+2.31, +7.22]`)**、相对人工平衡 `balanced_grpo_joint` **`+4.03 pp` (`[+1.06, +7.27]`)**。
* **正交消融证明**：仅加退火塑造 `grpo_joint_anneal` 相对 `grpo_joint` 仅 `+0.28 pp`（不显著）；去掉 `floor = 2` 配额后 OOD `Pass@1` 显著跌落 **`-2.41 pp`（`[-4.63, -0.28]`）**；纯二元无塑造版 `strategy_split_only` 已将 `ID P(F)` 由 `6.99%` 拉至 `11.62%`（`+4.63 pp`）、OOD `Pass@1` 拉至 `28.75%`。
* **R1-Zero 触发条件揭示**：无不对称 SFT 时，双范式在对称冷启动期共同成长至 `P(F) = 39%–42%`、`OOD Pass@8 = 67%–71%`；即便在无坍缩区，本文算法仍显著多提升 `ID Forced-F` **`+2.59 pp`（vs `joint`）/ `+4.07 pp`（vs `dapo`）**。

3. **实验三｜跨尺度能力相图与强模型边界（`0.65B → 1.5B → 3.0B`）**：
   * `Whetstone-645M`（`0.65B` 地板区，`Forced-F = 0%`）：仍相对 `dapo` 显著多保 `+2.31 pp` `P(F)`；
   * `Qwen2.5-3B`（`3.0B` 高能力区，`Forced-F = 94.4%`）：偏置起点下仍显著多保 `P(F)`（vs `dapo` `+1.48 pp`）与 `Forced-F`（vs `joint` `+1.48 pp`）；同时揭示 **12 步偏置 SFT 便将 `3B` 零样本 OOD `Pass@8` 由 `81.11%` 跌至 `57.04%`**（而平衡起点 `balanced_grpo_joint` 达 `37.08%`）。

---

## 全栈预训练与分布式 RL 系统工程（附录 A 摘要）

* **`Whetstone-645M` 4×L40 Roofline 调优**：BF16 残差对齐（省 `2.25 GB`）、`F.rms_norm`、`chunk=2048` L2-分块 CE、内层 `torch.compile` 与 `bf16_compress_hook` 将吞吐由 `51.1k` 提速 **`+52.1%–56.7%`** 至 **`77.7k` 稳态 / `80.0k` 冷启动 tok/s**（达 `300W` TDP 墙上限 **`~85%`**）。
* **无损 RoPE 导出与 `verl 0.10.0` / `vLLM` 闭环**：`scripts/export_whetstone_to_hf.py` 将 `(2i,2i+1)` 重排为 HF 半分裂布局 `(i,i+d/2)`（`atol < 1e-5`），三尺度 `vLLM PagedAttention` 加速 **`5.13× / 7.40× / 6.26×`**，`4×L40 verl 0.10.0` 跑通自定义 AST/沙箱奖励闭环（`645M`: `5.22–5.41 s/step, 5.57 GB`；`1.5B`: `7.90 s/step, 10.36 GB`）。

---

## 仓库结构与复现

```text
├── config.py / model.py            # 自研 Transformer（RoPE、RMSNorm、SwiGLU、GQA、权重共享）
├── dataset.py / losses.py          # Memmap/JSONL/SFT/DPO 数据集；L2-分块 CE 与 GRPO 损失
├── trainer.py / distributed_train.py / lm_training.py / train_utils.py
├── pretrain.py / sft.py / distill.py / dpo.py / grpo.py / rollout.py / launch_645m.py
├── datatools/                      # 语料管线、AST 审计（midtrain_code_bias.py）与去重去污染
├── envs/                           # 双范式 AST 代码沙箱（pyfunc_compose.py）
├── configs/                        # 模型与语料配方（whetstone_645m.json, mixture_v3.json）
├── scripts/                        # qwen_code_rlvr.py、消融/R1-Zero 编排、HF 导出、verl 适配、作图
├── records/                        # 轻量化原始指标、研究总报告与 7 张高清图表（v6_unified/, v5_summary/）
├── docs/                           # 研究设计（experiment-plan.md）与项目状态（status.md）
└── tests/                          # 离线 CPU 单元测试套件
```

```bash
# 1. 安装环境与运行离线单元测试
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
HF_HUB_OFFLINE=1 python -m pytest tests/ -q

# 2. 重新生成全部 7 张高清图表
uv run --with matplotlib,pillow python3 scripts/generate_v6_figures.py \
  --out_dirs records/v6_unified/figures

# 3. 复现实验（需 GPU 与对应权重/数据集）
python scripts/run_qwen15b_ablation_and_r1zero.py --gpus 0 1 2 3
python scripts/summarize_qwen15b_extended.py
python scripts/run_v6_code_suite.py --stage both --gpus 0 1 2 3
```
