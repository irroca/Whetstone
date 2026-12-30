# Whetstone 研究设计总览

**核心问题**：真实预训练/中训练语料中的代码范式偏差（命令式循环 `I` vs 函数式/推导/递归 `F`）是否会穿透 SFT 微调，并在可验证强化学习（RLVR）中诱发弱势范式坍缩与未见 OOD 组合泛化受限？策略感知分层信用分配（`strategy_split_anneal`）能否在**真实偏置起点**与**R1-Zero 原始基座**上保住弱势范式并提升未见组合泛化？

## 实验主线（全部统一于双范式 Python 代码合成环境 `envs/pyfunc_compose.py`）

1. **实验一：先验起源与因果穿透（`Stack V2 Edu` AST 审计 + `Whetstone-645M` 三分支等量受控退火）**
   - 代码：`datatools/midtrain_code_bias.py`、`scripts/run_stage_b_645m.sh`、`launch_645m.py`
   - 验证：`384k` 文档天然 `77.9% I : 22.1% F`；三条 `157.29M`-token 退火分支（`val_ppl` 极差 `< 0.03`）经完全相同的 10 步 50/50 对称 SFT 后仍留存 `+27.5 pp` ID / `+37.2 pp` OOD `P(F)` 偏移。
2. **实验二：`Qwen2.5-1.5B` 主对比、核心组件消融与 R1-Zero 天然偏置直跑**
   - 代码：`scripts/qwen_code_rlvr.py`、`scripts/run_qwen15b_ablation_and_r1zero.py`、`scripts/summarize_qwen15b_extended.py`
   - 2a（主对比）：`biased_sft` 下对比 `grpo_joint` / `grpo_dapo` / `strategy_split_anneal` 及人工平衡反事实 `balanced_grpo_joint` + 6 个未见 OOD 函数族互补拆解；
   - 2b（组件消融）：`grpo_joint` vs `grpo_joint_anneal` vs `strategy_split_only` vs `strategy_split_no_quota_anneal` vs `strategy_split_anneal`；
   - 2c（R1-Zero 原始基座直跑）：跳过全部 SFT，直接从天然 `74.7% I : 25.3% F` 偏置的 `Qwen2.5-1.5B` 原始基座运行 `grpo_joint` / `grpo_dapo` / `strategy_split_anneal`。
3. **实验三：跨尺度外推与强模型边界（`Qwen2.5-3B` + `Whetstone-645M` 地板对照）**
   - 代码：`scripts/run_v6_code_suite.py`
   - 刻画 `0.65B`（能力地板区）→ `1.5B`（坍缩敏感甜蜜区）→ `3.0B`（高能力区：偏置 SFT 致 OOD `Pass@8` 由 `81.1%` 跌至 `57.0%`）的演化规律。
4. **附录 A：全栈预训练与分布式 RL 系统工程**
   - `Whetstone-645M` 4×L40 Roofline 调优（`51.1k → 77.7k–80.0k tok/s`，`300W` TDP 墙 `~85%`）、无损 RoPE 导出桥接（`scripts/export_whetstone_to_hf.py`）、三尺度 `vLLM` 加速（`5.13×–7.40×`）及 `4×L40 verl 0.10.0` FSDP+vLLM 闭环。
