# Whetstone

> *A whetstone doesn't add metal — it removes what isn't an edge.*

**预训练能力偏差（Pretraining Capability Bias）是否会让可验证强化学习（RLVR）过早坍缩到单一推理策略，并限制未见组合泛化？**

Whetstone 是一个**从零实现的中英双语 Transformer 训练、白盒机理消融与 RLVR（GRPO）实验平台**，并打通至 **`Qwen2.5-1.5B` + `verl`（FSDP + vLLM）** 工业级训练栈与 **Whetstone-645M（4×L40 DDP）** 系统 MFU 调优。

---

## 核心研究结论（Phase 1 – Phase 3 已验证）

> 完整实验计划与后续 645M 闭环路线见 [docs/experiment-plan.md](docs/experiment-plan.md)，实时状态见 [docs/status.md](docs/status.md)，全部指标可通过 `records/v5_summary/all_metrics.json` 与 [records/v5_summary/REPORT.md](records/v5_summary/REPORT.md) 溯源。

### 1. Phase 1：99.5M 自研白盒基座受控干预与反例机制
* **双向受控技能干预与标签解耦（`v5_sq` / `v5_sq_swapped`）**：在同一 `99.5M` 基座上通过等 token 持续预训练注入行/列计算能力偏差，并用 `--swap_labels`（`A=列, B=行` 对默认 `A=行, B=列`）在 3 个种子上剥离出约 **`+16 pp`** 的首 token `'A'` 词表先验偏置（平衡组 B 在正反标签下选择 `'A'` 的比例分别为 `66.33%` 与 `66.06%`）。扣除词表偏置后，CPT 注入造成双向对称的 `±16~18 pp` 策略偏移。
* **零方差吸收态与长度捷径定位（`v5_rect` / `v5_rect_deconf` / `bridge_factorial`）**：
  * 定位 `3×2` 未见转置失败的底层机理：在 `tokenizer/v1_32k` 逐数字分词下，`2×3` 与 `3×2` 提示词总长同为 **17 tokens**，模型在 RoPE 位置上记住了长度捷径；同时 99.5M 在 3 数加法上存在能力门槛（`Forced-A=3.29%`）。
  * 通过 **2×2 桥接因子对照** 验证：当 25 步短 SFT 将稀缺方案推过可用门槛后，**策略分离基线 + 探索配额（`split_explore`）** 相比联合更新（`joint`）将弱势 B 方案执行率从 `3.58%` 显著拯救至 **`12.92%`（`+9.34 pp`）**。

### 2. Phase 2：`Qwen2.5-1.5B` 双范式代码合成 RLVR 与 `verl` 工业栈外推
基于 AST 严格双范式代码环境 `envs/pyfunc_compose.py`（区分命令式循环 `I` 与推导式/组合器/递归 `F`，10 个域内族 → 6 个未见嵌套/树/矩阵 OOD 族），在 3 个随机种子（90 ID + 90 OOD × 8 抽）上验证本文提出的 **`strategy_split_anneal`**（选择-执行条件信用分配 + 稀缺范式探索配额 + 线性退火部分单测塑造）：

| 阶段 / 方法（3 种子均值） | 域内 `Pass@1` | 域内 `P(F)` | 域内 `Forced-F` | 域外 `Pass@1` | 域外 `Pass@8` | 域外 `P(F)` |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` 零样本基座 | 0.4486 | 0.2528 | 0.0000 | 0.1542 | 0.6444 | 0.2833 |
| 轻量偏置 SFT（85% I / 15% F） | 0.8894 | 0.2264 | 0.4222 | 0.2051 | 0.5926 | 0.2884 |
| 轻量平衡 SFT（50% I / 50% F） | 0.8769 | 0.6866 | 0.8444 | 0.2032 | 0.6185 | 0.6389 |
| 偏置 SFT → `grpo_joint` | 0.9884 | 0.0699 | 0.3370 | 0.2727 | 0.6407 | 0.1898 |
| 偏置 SFT → `grpo_dapo`（熵正则） | 0.9838 | 0.0694 | 0.3222 | 0.2486 | 0.6259 | 0.1819 |
| 平衡 SFT → `grpo_joint` | 0.9671 | 0.6278 | 0.8667 | 0.2560 | 0.6444 | 0.5458 |
| **偏置 SFT → `strategy_split_anneal`** | **0.9898** | **0.1444** | **0.4111** | **0.2963** | **0.6519** | **0.2171** |

* **配对 Bootstrap（270 题-种子对，2,000 次重抽 95% CI）**：`strategy_split_anneal` 在全部 3 个种子上单调击败所有基线——OOD `Pass@1` 相对 `biased_grpo_joint` **`+2.36 pp` (`[+0.09, +4.72] pp`)**，相对 `biased_grpo_dapo` **`+4.77 pp` (`[+2.31, +7.22] pp`)**，相对 `balanced_grpo_joint` **`+4.03 pp` (`[+1.06, +7.27] pp`)**。
* **Rollout 加速与 `verl` 闭环**：L40 上 vLLM PagedAttention 相比 PyTorch HF SDPA 实现 **`7.40×`** token 吞吐提升（`10,005.8` vs `1,352.6 tok/s`）；并在 **4×L40 `verl 0.10.0`（FSDP + vLLM + Prefix Caching）** 上接入自定义 AST/单测奖励（`7.90s/step`，Actor MFU `29.9%~30.7%`，单卡峰值显存 `10.36 GB`），5 步内重现 `is_functional: 41.1% → 0.0%` 的策略坍缩。

### 3. Phase 3：Whetstone-645M 4×L40 系统吞吐与 MFU 调优
围绕 644,949,504 参数双语模型（`configs/whetstone_645m.json`，`seq=2049, bf16`，31.71B `mixture_v3` 语料）：
* **单卡算子与编译优化**（`records/v3_pilot/l40_mfu_bench/single_gpu_matrix.json`）：通过显式展开 RoPE 实数运算避开 TorchInductor 复数回退并切换 `cudnn` SDPA，单卡 L40 吞吐从 `13,842 tok/s`（`33.0% MFU`, `28.2 GB`, `bsz=4`, `compile=False`）提升至 `20,125 tok/s`（`48.0% MFU`, `20.8 GB`, `bsz=4`, `compile=True`）及 **`20,279 tok/s`（`48.4% MFU`, `+46.5%`, `bsz=8`, `compile=True`）**。
* **四卡 DDP 扩展效率**：`cudnn + compile=True + bsz=8` 实测稳态总吞吐 **`78,677 tok/s`**（单卡线性扩展效率 **`97.0%`**），较 `pretrain_v3` 第 2,100 步暂停前基线（`51,065 tok/s`）**提速 `+54.1%`**。

---

## 仓库结构

```text
├── config.py / model.py            # 自研 Transformer（RoPE 实数展开、RMSNorm、SwiGLU、GQA、权重共享）
├── dataset.py / losses.py          # Memmap/JSONL/SFT/DPO 数据集；CE/KD/DPO/GRPO 损失函数
├── trainer.py / distributed_train.py / lm_training.py / train_utils.py
│                                   # 单机/四卡 DDP 共享训练主循环、精确样本续训、AMP/compile 封装
├── pretrain.py / sft.py / distill.py / dpo.py / grpo.py / rollout.py
│                                   # 五阶段训练主入口与分桶无填充在线 Rollout
├── launch_645m.py / bench_train.py / evaluate.py / runlog.py
│                                   # 645M 队列调度、MFU/SDPA 基准、验证评估与结构化运行日志
├── composition_tasks.py / composition_rl.py / composition_contrasts.py / composition_report.py
│                                   # 白盒双路径表格任务、条件基线+配额+退火 RLVR 与配对置信区间
├── plan_tasks.py / plan_decomposition.py / eval_plans.py / compare_plans.py / eval_skills.py / transfer_math.py
├── datatools/                      # 语料管线：流式拉取、MinHash/精确去重、13-gram+LCS 去污染、memmap 打包
├── envs/                           # 可验证任务沙箱（arithmetic / pyfunc / pyfunc_compose 双范式 AST 代码环境）
├── configs/                        # 模型与语料配方（whetstone_645m.json, mixture_v3.json, mixture_v1/v2, ablation_v1）
├── scripts/                        # Phase 1/2/3/verl 编排与汇总脚本（含 run_phase1_v5.py, qwen_code_rlvr.py, verl 适配）
├── records/                        # 可复算轻量级实验原始记录与汇总报告（v5_summary/, v5_whitebox/, v5_qwen_code/, v3_pilot/, composition_pilot/, v4_transfer/）
├── docs/                           # 当前实验计划（experiment-plan.md）与项目状态（status.md）
└── tests/                          # 离线 CPU 单元测试套件
```

---

## 环境与复现

### 1. 环境安装与离线单测
需要 **Python 3.12+**：

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
HF_HUB_OFFLINE=1 python -m pytest tests/ -q
```

> `HF_HUB_OFFLINE=1` 可跳过 `transformers` 加载已提交本地词表 `tokenizer/v1_32k/` 时的联网检查。在 Apple Silicon 上未显式传 `--device` 时会自动选择 MPS（推荐配合 `--dtype bfloat16`）。

### 2. 离线查看与复算（无需 GPU / 权重）
仓库 `records/` 已提交关键实验的汇总与先导原始采样记录：
* Phase 1–3 全量指标与 Markdown 报告可直接读取 [`records/v5_summary/all_metrics.json`](records/v5_summary/all_metrics.json) 与 [`records/v5_summary/REPORT.md`](records/v5_summary/REPORT.md)（当存在完整 `results/v5_*` 训练输出目录时，可用 `python scripts/summarize_phase1_v5.py` 与 `python scripts/summarize_all_v5.py` 重新汇总生成）。
* 99.5M 先导记录可在离线本地直接运行重算：

```bash
python records/composition_pilot/summarize.py         # 复算 99.5M CPT 受控干预先导
python records/v3_pilot/rl/summarize.py               # 复算 99.5M 3-digit 加减法 3 种子坍缩轨迹
```

### 3. 核心实验运行入口（需 GPU 与对应权重/缓存）
```bash
# Phase 1: 99.5M 白盒标签交换 / 退火 RLVR 消融
HF_HUB_OFFLINE=1 python scripts/run_phase1_v5.py

# Phase 2: Qwen2.5-1.5B 代码合成 SFT / GRPO / DAPO / strategy_split_anneal（3 seeds）
python scripts/qwen_code_rlvr.py

# Phase 2 (verl 4×L40 工业栈): FSDP + vLLM + Prefix Caching + AST/沙箱自定义奖励
bash scripts/run_verl_pyfunc.sh

# Phase 3: 645M 单卡/多卡 MFU 与编译/Attention 后端基准
python bench_train.py --dim 1536 --n_layers 24 --n_heads 24 --n_kv_heads 6 \
  --vocab_size 32768 --max_seq_len 2048 --batch_sizes 4 8 --compile --attention_backends default cudnn

# Phase 4 (645M 队列状态检查)
python launch_645m.py status
```

---

## 下一步路线（Phase 4：Whetstone-645M 端到端闭环）

* **加速恢复 645M 预训练**：从 `results/pretrain_v3/latest_checkpoint.pth`（step `2,100`，1.101B tokens，val PPL `17.08`）恢复；维持 `micro_batch_size=4, accumulation_steps=16` 以确保 `EpochSampler` 样本精确对齐，同时启用 `cudnn + torch.compile`（实测 `48.0% MFU`，4 卡 `~78k tok/s`）。
* **自研可控基座的双范式代码闭环**：利用 `mixture_v3`（含 `20%` Python 代码）训练出的 645M 基座，开展真实代码风格受控 CPT 干预 → `strategy_split_anneal` vs `GRPO/DAPO` 后训练对比 → OOD 嵌套/树/矩阵函数族评测，彻底贯通“**自研预训练 → 中训练偏置 → 可验证后训练 → L40/vLLM Infra**”全栈验证。详见 [docs/experiment-plan.md](docs/experiment-plan.md)。
