# Whetstone

> *A whetstone doesn't add metal — it removes what isn't an edge.*

**RLVR 中的弱势策略抑制何时真正发生、何时不会？**

Whetstone 是一个**双范式 Python 代码合成 RLVR 的策略先验边界研究（Regime Study）与全栈训练平台**：我们**不宣称** `strategy_split_anneal` 在所有通用代码基准上无条件超越 GRPO/DAPO，而是通过**语料因果溯源 + 三项零人工 SFT 真值检验（含公开负结果）+ 受控组件消融**，系统刻画了策略先验偏置诱发弱势范式压制的触发阈值与适用边界。

---

## 核心研究报告与适用边界相图

> 完整研究报告（含 `strategy_split_anneal` 机理、$G=8$ 数值演算、零人工 SFT 三大真值检验、`1.5B` 组件消融、`light_bal_sft` 勘误与附录 A 全栈系统工程）见 **[records/v6_unified/REPORT.md](records/v6_unified/REPORT.md)**。汇总指标归档于 [`truth_tests_summary.json`](records/v6_unified/truth_tests_summary.json)、[`qwen15b_extended.json`](records/v6_unified/qwen15b_extended.json)、[`unified_metrics.json`](records/v6_unified/unified_metrics.json) 与 [`all_metrics.json`](records/v5_summary/all_metrics.json)。

![零人工 SFT 三大真值检验：官方 Qwen2.5-3B-Instruct、真实 MBPP/HumanEval 与长程 R1-Zero](records/v6_unified/figures/fig6_truth_tests_inst_and_mbpp.png)

### 四类 RLVR 策略先验区间（Regime Map）

| 实验场景与起点 | 人工 SFT？ | 零样本 `I : F` | 标准 `GRPO / DAPO` 表现 | `strategy_split_anneal` 结论 |
| :--- | :---: | :---: | :--- | :--- |
| **均衡原始基座 `R1-Zero`**（`1.5B`, 60/180 步） | ✗ | `38.6% : 25.3%`（有效 `58:42`） | **不坍缩**：180 步后 ID `P(F)=31.3%`、OOD `42.2%` | 无需救偏；60 步下仍升 ID `Forced-F +2.59 ~ +4.07 pp *` |
| **真实基准 `MBPP(500) + HumanEval(164)`**（`3B-Instruct`, 3s） | ✗ | `29.4% : 62.7%`（直线题混入 `F`） | **不坍缩**：`grpo_dapo` 达 `MBPP p1=53.46%`、`both_IF=16.53%` | **诚实负结果**：与 `dapo` 打平（`p1 -0.20 pp` NS），`both_IF -1.73 pp *`、`HE FI -2.44 pp *` |
| **官方 `Qwen2.5-3B-Instruct`**（`pyfunc_compose_v5`, 3s） | **✗** | **`74.7% : 24.7%`**（双解可做） | **高方差/压制**：`P(F)=27.6%±9.8% / 31.3%±13.2%`，`FF=64–66%` | **显著有效**：`P(F) +14.4~+18.0 pp *`（方差降 2–3×）、`FF +6.7~+8.9 pp *`、`OOD P(F) +2.7~+3.7 pp *`（`OOD p1 +1.76 pp` 边缘） |
| **受控不对称 SFT**（`1.5B`, 3s, 消融） | ✓ (`85:15`) | `77.0% : 22.6%`（能力不对称） | **严重坍缩**：ID `P(F)` 跌至 `6.9%–7.0%` | **显著全面胜出**：OOD `p1=29.63%`（vs `joint +2.36 pp *` / `dapo +4.77 pp *` / `no_quota +2.41 pp *`） |

### 其余核心实证

1. **先验因果溯源（`Stack V2 Edu` + `Whetstone-645M`）**：`384,000` 篇真实代码天然分布 **`77.88% I : 22.12% F`（文档级）/ `74.03% : 25.98%`（函数级）**；自研 `645M` 三分支等 Token 退火（`157,286,401` tokens/分支，`val_ppl` 极差 `< 0.03`）经完全相同的 10 步 50/50 对称 SFT 后仍留存 **`+27.46 pp` ID / `+37.23 pp` OOD** 的 `P(F)` 偏移。
2. **三组件正交消融与勘误（`Qwen2.5-1.5B`）**：仅加退火塑造（`grpo_joint_anneal`）无效（OOD `p1 +0.28 pp` NS）；去掉 `floor = 2` 配额后 OOD `Pass@1` 显著跌落 **`-2.41 pp [-4.63, -0.28]`**；同时勘误 `light_bal_sft` 按样本条数 50/50 配平实为 **`FI=18.89% vs FF=94.07%`（`-75.18 pp` 能力倒挂）**，并修正旧版 `biased_sft` `Forced-F` 笔误为 `55.2%`（`0.5518`）。
3. **跨尺度边界（`0.65B → 1.5B → 3.0B`）**：`645M` 地板区（`Forced-F=0%`）仍相对 `dapo` 多保 `+2.31 pp` `P(F)`；`3.0B` Base 上仅 12 步偏置 SFT 就将零样本 OOD `Pass@8` 由 **`81.11%` 骤降锁死至 `57.04%`**。

---

## 全栈预训练与分布式 RL 系统工程（附录 A 摘要）

* **`Whetstone-645M` 4×L40 Roofline 调优**：BF16 残差对齐（省 `2.25 GB`）、`F.rms_norm`、`chunk=2048` L2-分块 CE、内层 `torch.compile` 与 `bf16_compress_hook` 将吞吐由 `51.1k` 提速 **`+52.1%–56.7%`** 至 **`77.7k` 稳态 / `80.0k` 冷启动 tok/s**（达 `300W` TDP 墙上限 **`~85%`**）。
* **无损 RoPE 导出与 `verl 0.10.0` / `vLLM` 闭环**：`scripts/export_whetstone_to_hf.py` 无损重排 `wq/wk`（`atol < 1e-5`），三尺度 `vLLM PagedAttention` 加速 **`5.13× / 7.40× / 6.26×`**，`4×L40 verl 0.10.0` 跑通自定义 AST/沙箱奖励闭环（`645M`: `5.22–5.41 s/step, 5.57 GB`；`1.5B`: `7.90 s/step, 10.36 GB`）。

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
├── scripts/                        # qwen_code_rlvr.py、real_mbpp_rlvr.py、eval_mbpp_vllm.py、HF 导出、verl 适配、作图
├── records/                        # 轻量化原始指标、研究总报告与 8 张高清图表（v6_unified/, v5_summary/）
├── docs/                           # 研究设计（experiment-plan.md）与项目状态（status.md）
└── tests/                          # 离线 CPU 单元测试套件
```

```bash
# 1. 安装环境与运行离线单元测试
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
HF_HUB_OFFLINE=1 python -m pytest tests/ -q

# 2. 重新生成全部 8 张高清图表
uv run --with matplotlib,pillow python3 scripts/generate_v6_figures.py \
  --out_dirs records/v6_unified/figures

# 3. 复现核心实验（需 GPU 与对应权重/数据集）
python scripts/qwen_code_rlvr.py rl --policy_path <qwen2.5-3b-instruct> --data_dir datasets/pyfunc_compose_v5 ...
python scripts/real_mbpp_rlvr.py --policy_path <qwen2.5-3b-instruct> --method strategy_split_anneal --save_final_model <tmp>
python scripts/eval_mbpp_vllm.py --model_path <tmp> --save_path <final_eval.json> --eval_mbpp_n 500 --draws 8
python scripts/run_qwen15b_ablation_and_r1zero.py --gpus 0 1 2 3
```
