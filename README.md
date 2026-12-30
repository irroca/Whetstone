# Whetstone

> *A whetstone doesn't add metal — it removes what isn't an edge.*

**预训练范式偏置（Pretraining Paradigm Bias）是否会让可验证强化学习（RLVR）过早坍缩到单一推理策略，并限制未见组合泛化？**

Whetstone 是一个**从零实现的中英双语 Transformer 训练、受控因果机理研究与多尺度 RLVR 实验平台**，并完整打通至 **`Qwen2.5-1.5B / 3B` + `verl 0.10.0`（FSDP + vLLM）** 工业训练栈与 **Whetstone-645M（4×L40 DDP）** 系统 Roofline 调优。

---

## 核心研究报告与图示

> 完整研究专著（含数学推导、`floor = 2` 配额与 `free_mask` 基线隔离全解、三组因果递进实验、对比组与指标词典、以及附录中的全栈系统工程报告）见 **[records/v6_unified/REPORT.md](records/v6_unified/REPORT.md)**。全部原始指标归档于 [`records/v6_unified/unified_metrics.json`](records/v6_unified/unified_metrics.json) 与 [`records/v5_summary/all_metrics.json`](records/v5_summary/all_metrics.json)。

![strategy_split_anneal 核心算法机理与稀缺范式配额 (floor = 2) 全解](records/v6_unified/figures/fig1_strategy_split_anneal_mechanism.png)

### 三大核心科学结论

1. **先验起源与因果穿透（`Stack V2 Edu` 审计 + `Whetstone-645M` 三分支等量受控退火）**：
   * 扫描 `384,000` 篇真实代码文档（解析 `182,754` 篇有效 Python AST，屏蔽 `783` 篇潜在泄漏文档），纯命令式循环（`I`）与纯函数式/推导/递归（`F`）天然占比为 **`77.88% : 22.12%`（文档级）** 与 **`74.03% : 25.98%`（函数级）**，与 `Qwen2.5-1.5B` 零样本 `P(F) = 25.28%` 高度一致。
   * 在通用验证集 `val_ppl` 持平（`8.6452 / 8.6498 / 8.6746`，极差 `< 0.03`）的三条 `157,286,401`-token 受控退火分支（`90I:10F` / `50I:50F` / `10I:90F`）上，施加**完全相同的 10 步 50/50 对称 SFT（3 seeds）**后，纯中训练配比仍诱发 **`+27.46 pp` ID / `+37.23 pp` OOD** 的 `P(F)` 偏移。

2. **白盒去混淆与能力门槛定律（`Whetstone-99.5M` & `645M` 二维表归约）**：
   * 通过 `--swap_labels`（`A=列, B=行` 对默认 `A=行, B=列`）在 `99.5M` 冻结测试集上剥离出约 **`+16 pp`** 的首字符 `'A'` 词表偏置（平衡组 `B` 在正反标签下选 `'A'` 分别为 `66.33%` 与 `65.91%`）；该偏置在 `645M` 上自然消失（`p_a = 0.5142` vs `0.5195`）。
   * 定位 `2×3` 与未见转置 `3×2` 同长 **`17 tokens`** 导致的 RoPE 位置碰撞；加前置表头 `--explicit_dims`（`rows=H cols=W`）后，`645M` 冻结测试集上未见 `3×2` 格式合法率从 **`1.4%` 跃升至 `99.82%`**，3 加数 `A_verified` 达 **`23.00%`（`2×3`）/ `18.13%–19.57%`（`3×2`）**。
   * `2×2` 桥接因子实验证实：当弱势范式跨越最低自举门槛后，`split_explore` 相比 `joint` 将弱势 `B_verified` 从 `3.58%` 显著拯救至 **`12.92%`（`+9.34 pp`）**。

3. **双范式代码合成 RLVR 与跨尺度能力相图（`0.65B → 1.5B → 3.0B`）**：

![双范式 Python 代码 RLVR 主结果、互补机制与三尺度能力相图](records/v6_unified/figures/fig4_multiscale_code_rlvr_and_regime_map.png)

| 模型规模 | 实验组 / 方法（3 种子均值） | 域内 `Pass@1` | 域内 `P(F)` | 域内 `Forced-F` | 域外 `Pass@1` | 域外 `Pass@8` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Whetstone-645M` (`0.65B`) | `biased_grpo_dapo` (`iter_biased12`) | 0.4412 | 0.0792 | 0.0000 | 0.0009 | 0.0074 |
| `Whetstone-645M` (`0.65B`) | **`strategy_split_anneal`** | 0.4282 | **0.1023** | 0.0000 | **0.0019** | **0.0148** |
| `Qwen2.5-1.5B` (`1.5B`) | `biased_grpo_joint` | 0.9884 | 0.0699 | 0.3370 | 0.2727 | 0.6407 |
| `Qwen2.5-1.5B` (`1.5B`) | `biased_grpo_dapo` (`ent_coef=0.005`) | 0.9838 | 0.0694 | 0.3222 | 0.2486 | 0.6259 |
| `Qwen2.5-1.5B` (`1.5B`) | `balanced_grpo_joint`（50/50 起点） | 0.9671 | 0.6278 | 0.8667 | 0.2560 | 0.6444 |
| `Qwen2.5-1.5B` (`1.5B`) | **`strategy_split_anneal`** | **0.9898** | **0.1444** | **0.4111** | **0.2963** | **0.6519** |
| `Qwen2.5-3B` (`3.0B`) | `zeroshot_base` | 0.8153 | 0.5153 | 0.8667 | 0.3694 | **0.8111** |
| `Qwen2.5-3B` (`3.0B`) | `biased_sft`（12 步） | 0.9458 | 0.1171 | 0.9444 | 0.3597 | 0.5704 |
| `Qwen2.5-3B` (`3.0B`) | **`strategy_split_anneal`** | 0.9880 | **0.1046** | **0.9556** | **0.3579** | 0.5593 |
| `Qwen2.5-3B` (`3.0B`) | `balanced_grpo_joint`（50/50 起点） | **0.9912** | 0.8032 | 1.0000 | **0.3708** | 0.6296 |

* 在 `Qwen2.5-1.5B` 坍缩敏感区，`strategy_split_anneal` 配对 Bootstrap 95% 置信区间（`N=270`）全面严格大于 `0`：OOD `Pass@1` 相对 `biased_grpo_joint` **`+2.36 pp` (`[+0.09, +4.72] pp`)**，相对 `biased_grpo_dapo` **`+4.77 pp` (`[+2.31, +7.22] pp`)**，相对 `balanced_grpo_joint` **`+4.03 pp` (`[+1.06, +7.27] pp`)**。
* 在 `Qwen2.5-3B` 高能力区，`strategy_split_anneal` 仍显著多保留 `P(F)`（vs `dapo` `+1.48 pp`）与 `Forced-F`（vs `joint` `+1.48 pp`）；同时揭示 12 步偏置 SFT 会导致 OOD `Pass@8` 由 `81.11%` 跌至 `57.04%`。

---

## 全栈预训练与分布式 RL 系统工程（附录 A 摘要）

* **`Whetstone-645M` 4×L40 预训练主干与 Roofline 调优**：完成 `12.583B` tokens（`val_loss = 2.1402`, `val_ppl = 8.5011`）。通过 BF16 残差对齐（省显存 `2.25 GB`）、`F.rms_norm`、`chunk=2048` L2-分块 CE、内层 `torch.compile`、`cudnn` SDPA、`bf16_compress_hook` 与 `num_workers=2`，4×L40 吞吐由 `51.1k` 提升至 **`77.7k` 稳态 / `80.0k` 冷启动 tok/s（`+52.1%–56.7%`）**，吃满 `300W` TDP 功耗墙降频后物理上限约 **`85%`**。
* **无损 RoPE 导出与 `verl 0.10.0` / `vLLM` 闭环**：`scripts/export_whetstone_to_hf.py` 将 `(2i,2i+1)` 重排为 HF 半分裂布局 `(i,i+d/2)`（`atol < 1e-5`），三尺度 `vLLM PagedAttention` 分别加速 **`5.13× / 7.40× / 6.26×`**，并在 4×L40 `verl 0.10.0`（FSDP + vLLM）上跑通自定义 AST/沙箱奖励闭环（`645M`: `5.22–5.41 s/step, 5.57 GB`；`1.5B`: `7.90 s/step, 10.36 GB`）。

---

## 仓库结构

```text
├── config.py / model.py            # 自研 Transformer（RoPE、RMSNorm、SwiGLU、GQA、权重共享）
├── dataset.py / losses.py          # Memmap/JSONL/SFT/DPO 数据集；L2-分块 CE 与 GRPO 损失
├── trainer.py / distributed_train.py / lm_training.py / train_utils.py
├── pretrain.py / sft.py / distill.py / dpo.py / grpo.py / rollout.py
├── launch_645m.py / bench_train.py / evaluate.py / runlog.py
├── composition_tasks.py / composition_rl.py / composition_contrasts.py / composition_report.py
├── datatools/                      # 语料管线、AST 审计（midtrain_code_bias.py）与去重去污染
├── envs/                           # 可验证沙箱（pyfunc_compose.py 双范式 AST 代码环境）
├── configs/                        # 模型与语料配方（whetstone_645m.json, mixture_v3.json）
├── scripts/                        # 实验编排、无损 HF 导出、verl 适配与作图脚本
├── records/                        # 轻量化原始指标、报告与高清图表（v6_unified/, v5_summary/）
├── docs/                           # 研究路线与项目状态（status.md）
└── tests/                          # 离线 CPU 单元测试套件
```

---

## 环境与复现

```bash
# 1. 安装环境与运行离线单元测试
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
HF_HUB_OFFLINE=1 python -m pytest tests/ -q

# 2. 重新生成全部 6 张报告高清图表（需本地 Chrome 与 uv）
uv run --with matplotlib,pillow python3 scripts/generate_v6_figures.py \
  --out_dirs records/v6_unified/figures

# 3. 核心实验入口（需 GPU 与对应权重/缓存）
python scripts/qwen_code_rlvr.py          # 双范式 Python RLVR（SFT / GRPO / DAPO / strategy_split_anneal）
python scripts/run_v6_grid_645m.py        # 645M 去混淆 2x3 -> 未见 3x2 网格实验
bash scripts/run_verl_645m.sh             # 4xL40 verl 0.10.0 (FSDP + vLLM) 闭环
```
