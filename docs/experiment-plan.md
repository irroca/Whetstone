# Whetstone 研究设计总览

**核心问题**：RLVR 中的弱势策略抑制何时真正发生、何时不会？在自带策略偏置的真实基座上，策略感知分层信用分配（`strategy_split_anneal`）的精确有效区间与失效边界在哪里？

## 四阶段实证主线（Regime Study）

1. **实验一：先验起源与因果穿透（`Stack V2 Edu` AST 审计 + `Whetstone-645M` 三分支等量受控退火）**
   - 代码：`datatools/midtrain_code_bias.py`、`scripts/run_stage_b_645m.sh`、`launch_645m.py`
   - 目的：证明真实开源代码存在天然 `3:1` 命令式偏好，且中训练配比可穿透短对称 SFT 支配下游策略分布。
2. **实验二（零人工 SFT 核心主证）：三大真值检验**
   - 代码：`scripts/qwen_code_rlvr.py`（支持 `--eval_every`）、`scripts/real_mbpp_rlvr.py`、`scripts/eval_mbpp_vllm.py`
   - 检验 1：官方 `Qwen2.5-3B-Instruct` 在 `pyfunc_compose_v5`（天然 `74.7:24.7`）上的 3 seeds × 5 方法消融；
   - 检验 2：官方 `Qwen2.5-3B-Instruct` 在真实公开基准 `MBPP train (374) → MBPP test (500) + HumanEval (164)`（反向 `29.4:62.7`）上的 3 seeds 对比（证伪通用无条件胜出）；
   - 检验 3：原始 `Qwen2.5-1.5B` Base 跳过全部 SFT 直跑 180 步 `R1-Zero` `grpo_joint`。
3. **实验三（受控机理消融）：`Qwen2.5-1.5B` 偏置起点与三组件正交消融**
   - 代码：`scripts/run_qwen15b_ablation_and_r1zero.py`、`scripts/summarize_qwen15b_extended.py`
   - 目的：精确隔离 AST 分层基线、`floor=2` 探索配额与退火 `pass_fraction` 的因果贡献，并勘误 `light_bal_sft` 按样本条数配平导致的能力倒挂。
4. **实验四：跨尺度能力相图与强模型边界（`0.65B → 1.5B → 3.0B`）**
   - 代码：`scripts/run_v6_code_suite.py`
   - 目的：区分能力地板区（`645M`）、坍缩敏感甜蜜区（`1.5B`）与高能力偏置 SFT 多样性锁死区（`3.0B`）。
5. **附录 A：全栈预训练与分布式 RL 系统工程**
   - `Whetstone-645M` 4×L40 Roofline 调优（`51.1k → 77.7k–80.0k tok/s`）、无损 RoPE 导出、`vLLM` 加速（`5.13×–7.40×`）与 `4×L40 verl 0.10.0` FSDP+vLLM 闭环。
