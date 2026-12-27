# Whetstone 实验计划与研究主线（Current Plan）

**研究核心问题**：预训练能力偏差（Pretraining Capability Bias）是否会让可验证强化学习（RLVR）过早坍缩到单一推理策略，并损害未见组合泛化（Compositional Generalization）；如何在不牺牲域内性能的前提下打破弱势策略的零方差死锁？

本项目围绕上述主线按**四个递进阶段**组织，贯通 **白盒机制解耦（99.5M） → 真实开源基座与工业 RL 栈验证（`Qwen2.5-1.5B` + `verl`） → 自研大模型吞吐与 MFU 调优（645M） → 自研 645M 端到端预训练 + 后训练闭环（Phase 4）**：

```mermaid
flowchart LR
    P1["Phase 1 (已完成): 99.5M 白盒 CPT 干预 + 标签/长度解耦 + 退火信用分配"] --> P2["Phase 2 (已完成): Qwen2.5-1.5B + verl 双范式 Python RLVR 三种子验证"]
    P3["Phase 3 (已完成): 645M 4×L40 编译/cuDNN/DDP 系统 MFU 调优"] --> P4["Phase 4 (下一步): 645M 加速续训 + 去混淆双范式后训练闭环"]
    P2 --> P4
```

---

## 一、 阶段完成矩阵与关键根因定位

| 阶段 | 模型与规模 | 基础设施与核心代码 | 状态 | 核心结论 / 产出 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Whetstone 99.5M（`dim=768, L=12`） | `composition_tasks.py`, `composition_rl.py`, `scripts/run_phase1_v5.py` | **已完成** | 剥离 `+16 pp` 首 token `'A'` 词表偏置；定位 `2×3`/`3×2` 17-token 长度碰撞与 3 数加法能力阈值；验证 2×2 桥接下 `split_explore` 将弱势 B 执行率提升 `+9.34 pp`（`3.58% → 12.92%`） |
| **Phase 2** | `Qwen2.5-1.5B`（3 seeds） | `envs/pyfunc_compose.py`, `scripts/qwen_code_rlvr.py`, `scripts/verl_pyfunc_adapter.py`, `scripts/run_verl_pyfunc.sh` | **已完成** | `strategy_split_anneal` 保留域内函数式策略 `14.44%`（vs `6.99%/6.94%`），并在 6 个未见 OOD 嵌套/树/矩阵族上 3 种子单调胜出（OOD `Pass@1 +2.36 pp ~ +4.77 pp`，270 题对 95% Bootstrap CI 全严格大于零）；vLLM Rollout 提速 `7.40×`；4 卡 `verl 0.10.0` FSDP+vLLM 跑通闭环（`7.90s/step`，Actor MFU `29.9%~30.7%`） |
| **Phase 3** | Whetstone 645M（`644.95M`, `dim=1536, L=24`） | `configs/whetstone_645m.json`, `bench_train.py`, `launch_645m.py` | **已完成** | 通过 `cudnn` SDPA + RoPE 实数展开适配 `torch.compile`，单卡 L40 从 `13,842 tok/s`（`33.0% MFU`）升至 `20,279 tok/s`（**`48.4% MFU`**，`+46.5%`）；4 卡 DDP 稳态 **`78,677 tok/s`**（`97.0%` 扩展效率，较停机前 `51,065 tok/s` 提速 **`+54.1%`**） |
| **Phase 4** | Whetstone 645M 端到端闭环 | `launch_645m.py`, `pretrain.py`, `datatools/composition_cpt.py`, `envs/pyfunc_compose.py` | **规划待执行** | 基于优化配置从 `step 2100` 恢复 645M 预训练（在相同 4 卡硬件下保留 `batch=4, accum=16` 实现样本无错位续训，`~20.1k tok/s/GPU`），并在自研 645M 上开展 CPT 风格干预与双范式 RLVR |

---

## 二、 核心方法：策略感知分层信用分配（`strategy_split_anneal`）

标准 `GRPO` 与简单加熵正则的 `DAPO` 在双解法可验证任务中面对两个结构性缺陷：
1. **选择坍缩快于弱势执行提升**：模型先学会用首 token/顶层结构押注当前更容易拿满奖励的策略（例如命令式循环 `I` 或偏置列求和 `B`），稀缺范式采样归零；
2. **复合二值奖励零方差死锁**：当稀缺范式单次全对率极低时（如偏列基座强制走按行策略仅 ~1–3%），配额抽到的少数几条 rollout 往往全对不上终端答案，组内优势 $r_i - \bar{r} \equiv 0$，执行层梯度恒为零。

本方案将策略生成拆解为**策略判定/路由段（AST `I/F` 或 `A/B` 计划标签）**与**执行段**：
- **选择端**：始终只对齐严格终端可验证奖励 $r_{\text{term}} \in \{0, 1\}$，不给策略路由喂任何人为过程偏置；
- **执行端**：同策略条件基线归一化（Conditional Strategy Baseline）+ 稀缺范式每组保底探索配额（Exploration Floor）；并在前半程通过**线性退火的部分可验证塑造**打破零方差：
  $$r_{\text{exec}}(t) = r_{\text{term}} + \lambda(t) \cdot \mathbb{I}[\text{format\_ok}] \cdot \text{partial\_verified\_rate}, \qquad \lambda(t) = \lambda_0 \max\left(0, 1 - \frac{t}{T_{\text{anneal}}}\right)$$
  后半程 $\lambda(t) \equiv 0$，保证模型最终收敛在**纯终端全对奖励**分布上。

---

## 三、 Phase 1–3 已验证设计原则与避坑结论

所有阶段结论及逐项原始统计已汇总至 `records/v5_summary/all_metrics.json` 与 `records/v5_summary/REPORT.md`：
1. **白盒表示混淆（Phase 1）**：
   - `v1_32k` 逐数字分词下，`2×3` 与 `3×2` 网格提示词同为 **17 tokens**，`99.5M` 会把“网格总长 17 + 选 A → 输出 2 个小计”记成位置长度捷径；同时 99.5M 在 3 加数两位数加法上未达能力门槛（Step-0 `Forced-A=3.29%`）。因此**后续表格组合评测必须做长度去混淆，且重型算术/代码组合外推需要更大的基座能力**。
2. **代码生成双范式外推（Phase 2）**：
   - 在 `Qwen2.5-1.5B` 上，偏置 SFT（85% I / 15% F）后 `grpo_joint` 与 `grpo_dapo` 均让域内 `P(F)` 坍缩至 `6.99% / 6.94%`，在需要组合式/推导式求解的 OOD 家族（`cartesian_divisible_sums`、`matrix_transpose_zero_min`）上失血；而完全 50/50 平衡组又在适合显式循环的状态展平族（`nested_flatten_divisible`）上跌至 `35.8%`。只有 `strategy_split_anneal` 同时兼顾两条范式并在全部 3 个种子单调胜出。
   - 工业栈量化对比：vLLM PagedAttention（`10,005.8 tok/s`）相对 PyTorch HF SDPA（`1,352.6 tok/s`）提供 **`7.40×`** token 采样吞吐提升；`verl 0.10.0` 4 卡 FSDP+vLLM 可直接在自定义 AST+沙箱奖励下观测相同坍缩动态（5 步 `is_functional: 41.1% → 0.0%`）。

---

## 四、 Phase 4：Whetstone-645M 后续实验方案（Pre-train → Post-train → Infra 闭环）

为真正打通“**自研可控预训练数据配方 → 真实能力尺度基座 → 受控 CPT 风格干预 → 双范式 RLVR → Infra MFU/vLLM 优化**”，Phase 4 基于已暂停在第 2,100 步的 `Whetstone-645M` 执行，并严格规避早期 `v4` 设定的已知陷阱：

### 4.1 预训练恢复与算力/收敛策略（`pretrain_v3` step `2100` 起）
- **关键工程发现（样本对齐与加速兼容）**：
  - `results/pretrain_v3/state.json` 已累计训练 2,100 / 60,492 步（`consumed_batches=33,600`，累计目标 token `1.101B`，step-2000 验证 `loss=2.8377, PPL=17.0763`）。
  - `trainer.py` 的 `EpochSampler` 按 `skip * batch_size` 跳过样本，因此续训必须维持 `micro_batch_size=4, accumulation_steps=16`（4 卡全局 524,288 tokens/step）。
  - 根据 Phase 3 单卡矩阵（`records/v3_pilot/l40_mfu_bench/single_gpu_matrix.json`）：**`cudnn + compile=True + batch=4`** 实测可达 **`20,125 tok/s`（`48.0% MFU`，显存仅 `20.8 GB`）**，与 `batch=8`（`20,279 tok/s`）仅差 `0.76%`。因此在维持 `batch=4` 精确样本续训的同时打开 `compile=True` 与 `attention_backend=cudnn`，4 卡稳态吞吐即可从 `51,065 tok/s` 提至约 **`78k tok/s`**，将剩余 30.6B token（至完整 31.7B）耗时从 ~6.94 天压缩至 **~4.54 天**。
- **可选 Chinchilla 折中预算**：若机时预算紧张，可改用明确余弦退火收口总步数（如 `~26,000` 步 ≈ `13.6B` tokens，Chinchilla ~21 tokens/param），约 **1.9 天**完成平滑退火收敛，切忌在峰值学习率平台期直接强停。

### 4.2 自研 645M 下游验证路线（替代旧版 `confirm_composition.py`）
1. **主赛道 —— 自研可控基座的双范式 Python 代码生成闭环（`envs/pyfunc_compose.py`）**：
   - `configs/mixture_v3.json` 中已天然配比 `20%` Python 代码（`6.4B` tokens）+ `25%` 数学与教程。相比开源黑盒预训练的 `Qwen2.5`，Whetstone-645M 拥有 **100% 可审计、可消融的预训练/中训练语料来源**；
   - 在 645M 基座上分别做：① **真实代码风格 CPT 干预**（等 token 注入 Iterative 循环风格 vs Functional 推导式/组合器风格语料），测量单步/零样本代码范式偏置形成；② 接 `grpo_joint`、`grpo_dapo` 与 `strategy_split_anneal` 对比（验证从 **Pre-train/CPT 语料偏差 → RLVR 策略坍缩 → OOD 嵌套/树/矩阵函数族外推** 整条因果链是否在同一个自研 645M 模型上闭环成立）。
2. **辅赛道 —— 去混淆算术组合检验**：
   - 若复核表格/多步算术组合，必须使用**显式维度标注（消除 `2×3` 与 `3×2` 同为 17-token 的长度碰撞）**、混合行高 SFT 与 `--swap_labels` 对照，检验 645M 是否跨越了 99.5M 卡死的 3 加数两位数算术阈值。
