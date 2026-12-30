# Whetstone v6 项目终版研究与系统总报告
**预训练范式偏差如何诱发 RLVR 策略坍缩：从自研白盒机理、645M 受控预训练到多尺度代码生成与 `verl` 系统闭环**

> [!IMPORTANT]
> 本报告完整呈现 Whetstone 项目的**科学问题定义、数学机理、核心数据结构可视化、四阶段递进实验逻辑、全栈系统优化与核心实验结论**。全部原始指标与配对 Bootstrap 统计检验均已脱敏归档于 [`unified_metrics.json`](unified_metrics.json)、[`midtrain_645m_manifest.json`](midtrain_645m_manifest.json)、[`whetstone_645m_rollout_bench.json`](whetstone_645m_rollout_bench.json)、[`qwen25_3b_rollout_bench.json`](qwen25_3b_rollout_bench.json)、[`whetstone_645m_deconf_grid_summary.json`](whetstone_645m_deconf_grid_summary.json) 及 Phase 1–3 基线 [`../v5_summary/all_metrics.json`](../v5_summary/all_metrics.json)。所有插图均由 [`scripts/generate_v6_figures.py`](../../scripts/generate_v6_figures.py) 从原始 JSON 自动复现。

---

## 一、 我们研究了一个什么样的问题？

### 1.1 研究背景与痛点
在 DeepSeek-R1 之后，基于规则/沙箱验证器的强化学习（**RLVR**，典型算法为 **GRPO** 与加熵变体 **DAPO**）已成为提升大模型数学与代码推理能力的标准后训练范式。然而学术界与工业界普遍观察到一个核心矛盾：

- **表面现象（策略/熵坍缩）**：随着 RLVR 训练推进，模型在训练域内的单次采样准确率（`Pass@1`）快速逼近饱和，但解题路径的多样性迅速丧失，导致需要灵活组合多种解题策略的**域外未见任务（OOD Compositional Generalization）**提升受限，甚至出现多抽样上限（`Pass@k`）倒退。
- **现有研究的盲区**：现有后训练工作大多把开源预训练基座（如 Qwen / Llama）当作**不可控的黑盒起点**，只在 RL 阶段调整温度、KL 惩罚或 Token 级熵正则（如 DAPO）。这留下了三个悬而未决的核心问题：
  1. **因果溯源问题**：RLVR 向单一策略坍缩的根源，究竟来自**预训练/中训练语料中天然存在的解题范式分布不对称**，还是仅仅源于指令微调（SFT）或词表表面偏置？
  2. **优化机理问题**：为什么在多步代码/符号生成中，像 DAPO 那样直接加入 **Token 级熵正则（Entropy Bonus）** 依然挡不住弱势解题范式消亡？
  3. **干预与边界问题**：能否在不引入永久奖励黑客（Reward Hacking）的前提下，通过**策略感知的分层信用分配**保住弱势解题范式并真正提升未见 OOD 组合泛化？这种方法在什么模型能力区间（`0.1B → 0.65B → 1.5B → 3B`）最有效，边界在哪里？

### 1.2 标准 GRPO 诱发“策略坍缩”的底层数学机理
设一道可验证任务 $x$ 同时允许两种等价的解题范式 $z \in \{I, F\}$（例如在 Python 算法合成中，$I$ 代表显式 `for/while` 命令式循环与显式栈，$F$ 代表推导式、`map/filter/zip` 函数式组合器或递归；在符号网格求和中，$A$ 代表按行归约，$B$ 代表按列归约）。

标准 GRPO 对同一题目采样一组 $G$ 条轨迹 $\{y_1, \dots, y_G\}$，仅根据最终结果是否通过全部测试给出二元奖励 $r_g \in \{0, 1\}$，并用**全组混合均值** $\mu = \frac{1}{G}\sum_{g=1}^G r_g$ 计算优势函数：

$$
\hat{A}_g^{\text{GRPO}} = \frac{r_g - \mu}{\sigma + \epsilon}
$$

随后将该标量优势**无差别地施加在整条生成序列的所有 Token（既包括决定走哪条范式的早期结构决策，也包括范式内部的具体代码实现细节）**。当预训练/中训练语料使主导范式 $I$ 的初始采样率与熟练度高于弱势范式 $F$（即 $\pi_0(I) \gg \pi_0(F)$ 且条件准确率 $\bar{r}_I > \bar{r}_F$）时，标准 GRPO 会触发**双重正反馈死锁**：

1. **跨范式基线压制（Cross-Paradigm Baseline Suppression）**：全组基线 $\mu \approx \pi(I)\bar{r}_I + \pi(F)\bar{r}_F$ 被高胜率的多数派 $I$ 拉高。哪怕某次弱势范式 $F$ 的执行已经优于 $F$ 自身的平均水平，只要全组中多数派 $I$ 拿到了满分，失败或部分接近正确的 $F$ 样本就会承受强负优势，同时**既惩罚“选择 $F$”的概率，又破坏 $F$ 内部已学到的执行梯度**。
2. **零方差吸收态（Zero-Variance Absorbing State）**：一旦 $\pi_\theta(F)$ 跌破 $1/G$（例如 $G=8$ 时 $\pi_\theta(F) < 12.5\%$），绝大多数采样组中 $F$ 的样本数为 $0$；即便偶尔采出 1 条 $F$ 且失败，当其余 7 条 $I$ 全对或全错时，$F$ 内部完全没有正负对比样本（范式内方差为 $0$）。此时**Token 级熵正则（DAPO）同样失效**——均匀抬高词表熵只会给长达数十 Token 的程序注入局部语法噪声，无法消除跨范式基线对弱势范式的系统性负梯度。

### 1.3 本文提出的核心算法：`strategy_split_anneal`
针对上述两个死锁根源，我们在 [`composition_rl.py`](../../composition_rl.py) 与 [`scripts/qwen_code_rlvr.py`](../../scripts/qwen_code_rlvr.py) 中设计了**策略感知分层信用分配（`strategy_split_anneal`）**，由三个正交组件构成：

1. **策略间 / 策略内条件信用分解（Between / Within-Strategy Credit Split）**：
   利用确定性解析器（符号任务首 Token 或 Python 代码的 **AST 抽象语法树分类器**）自动识别每条轨迹所属范式 $z_g \in \{I, F\}$，将优势拆分为**策略间回报差**与**同范式内部执行差**：

$$
\hat{A}_g = w_{\text{between}} \cdot \underbrace{\frac{\bar{r}_{z_g}^{\text{free}} - \bar{r}^{\text{free}}}{\sigma_{\text{term}} + \epsilon}}_{\text{仅由自由采样终局奖励评估范式优劣}} + \underbrace{\frac{r_g^{\text{exec}} - \bar{r}_{z_g}^{\text{exec}}}{\sigma_{\text{exec}} + \epsilon}}_{\text{仅在同范式同类样本间竞争执行质量}}
$$

   这样弱势范式 $F$ 中“写得更好”的轨迹只需击败其他 $F$ 轨迹即可获得正向执行梯度，彻底切断多数派 $I$ 对 $F$ 执行能力的跨范式压制。
2. **稀缺范式探索配额（Rare-Strategy Quota, `floor = 2`）**：
   当组内某一范式自由采样数不足 $G_{\min}=2$ 时，仅替换尾部多余多数派槽位为受控稀缺范式采样，且**配额补充样本不参与策略间选择基线的无偏均值估计**（仅提供范式内执行练习梯度，避免强行扭曲自由选择分布）。
3. **线性退火的可验证子步塑造（Linearly Annealed Verifiable Sub-Step Shaping）**：
   针对弱势范式早期全组终局奖励全为 $0$ 的零方差冷启动死锁，仅在训练前 $H$ 步（如前 $40\%$ 步数）对**同范式内部执行奖励**注入严格可验证的中间进度信号 $s_g \in [0, 1]$（表格任务中为各行/列小计正确率，代码任务中为沙箱单测通过比例 `pass_fraction`）：

$$
r_g^{\text{exec}}(t) = r_g^{\text{term}} + \lambda(t)\, s_g, \qquad \lambda(t) = \begin{cases} \lambda_0 \left(1 - \frac{t-1}{H}\right), & 1 \le t \le H \\ 0, & t > H \end{cases}
$$

   **后半程训练（$t > H$）中 $\lambda(t) \equiv 0$，目标函数严格退化回 100% 纯终局二元验证 RLVR**，从根本上杜绝针对部分测试点的奖励黑客行为。

```mermaid
sequenceDiagram
    participant P as "Policy (pi_theta)"
    participant E as "AST / Sandbox Verifier"
    participant Q as "Quota Replenisher (floor=2)"
    participant C as "Split-Credit Calculator"
    P->>E: "Free rollout G=8 trajectories per prompt"
    E-->>Q: "Return (paradigm z_g in I/F, r_term, pass_fraction)"
    alt "count(I) < 2 or count(F) < 2"
        Q->>P: "Steered resample rare paradigm into tail slots"
        P-->>E: "Grade steered completions (steered_flag=True)"
    end
    E->>C: "Pass free_mask, term_r, exec_r = term_r + lambda(t)*pass_frac"
    C->>C: "Between credit from free_mask only; Within credit per paradigm"
    C-->>P: "Single on-policy sequence-mean GRPO update"
```

---

## 二、 核心数据结构设计与内存布局可视化

整个研究与系统工程的可靠性建立在四组严格对齐的核心数据结构之上（见图 1 与下方类图）：

![图 1 Whetstone 四大核心数据结构与内存布局蓝图](figures/fig1_core_data_structures.png)

```mermaid
classDiagram
    class TokenCorpusV1 {
        +uint16[] bin_tokens "BOS=1 + doc_ids + EOS=2"
        +uint64[] idx_offsets "N+1 document boundaries"
        +dict meta_json "tokenizer_fingerprint, sources"
        +int stride "max_seq_len - 1 = 2048"
        +bool all_targets_valid "true (skip mask reduce)"
    }
    class MidtrainInterleaveSpec {
        +int effective_targets "157,286,400 (76,800 windows)"
        +float replay_share "0.50 (256-doc contiguous blocks)"
        +float ast_code_share "0.35 (Stack V2 Edu pure I/F)"
        +float bilingual_share "0.15 (disjoint CS primitives)"
        +tuple arm_ratio "(9,1) / (5,5) / (1,9)"
    }
    class DualFamilyTask {
        +str family "10 ID + 6 held-out OOD"
        +str split_group "id | ood"
        +list cases "8 sandbox IO test cases"
        +str ref_i "AST-verified pure imperative"
        +str ref_f "AST-verified pure functional"
    }
    class RolloutCreditGroup {
        +int[G] choices "I or F from AST / plan token"
        +bool[G] free_mask "false for quota-steered slots"
        +float[G] term_r "binary all_passed in {0, 1}"
        +float[G] exec_r "term_r + lambda(t) * pass_frac"
        +float[G] adv "between(free) + within(paradigm)"
    }
    class HFRoPEExportBridge {
        +Tensor wq_wk_interleaved "(2i, 2i+1) layout"
        +Tensor wq_wk_halfsplit "(i, i+d/2) Llama/vLLM layout"
        +int ce_chunk_size "2048 tokens (128MB L2 tile)"
        +float max_logit_diff "atol < 1e-5 (prefill + KV)"
    }
    TokenCorpusV1 --> MidtrainInterleaveSpec : "block_strided_replay"
    DualFamilyTask --> RolloutCreditGroup : "grade_completion"
    TokenCorpusV1 --> HFRoPEExportBridge : "export_whetstone_to_hf"
    HFRoPEExportBridge --> RolloutCreditGroup : "vLLM / verl rollout"
```

1. **`whetstone-tokens/1` 磁盘 Memmap 与等量交织流（图 1A）**：将文档按 `BOS=1 + ids + EOS=2` 紧致存储为 `uint16`（`.bin`），配合 `uint64[N+1]` 文档边界表（`.idx`）与词表指纹（`.meta.json`）。`MemmapPretrainDataset` 以 `stride = L - 1 = 2048` 切出共享 1 个边界 Token 的无填充滑窗，直接置位 `all_targets_valid = True` 跳过全 1 mask 归约与多余 `all_reduce`。Stage B 的三条退火分支通过整数约束 `a * extra <= b * shared` 将 `50%` 共享自然回放（`256-doc` 连续块读取消除 4KB 网络随机缺页）与 `35%` 真实 AST 纯代码、`15%` 去重双语原语精确交织至 **`157,286,401` tokens**。
2. **`RolloutGroup[B=8, G=8]` 配额掩码与分层信用张量（图 1B）**：维护自由采样与配额补充的 `free_mask`（`steered_flag`）双掩码，确保策略间基线仅统计自由采样终局奖励，而稀缺配额槽位 `F*` 仅参与同范式内部执行竞争，并通过退火系数 $\lambda(t)$ 在前 $40\%$ 步注入可验证 `pass_fraction`。
3. **RoPE `Q/K` 行置换桥接与 L2-分块交叉熵（图 1C）**：`export_whetstone_to_hf.py` 对 `wq/wk` 执行 `view(n_heads, d/2, 2, -1).transpose(1, 2)` 无损重排，将自研相邻配对布局映射为 HF/vLLM 半分裂布局（前向与 KV Cache 误差 `< 1e-5`）；同时 `chunked_cross_entropy(chunk_size=2048)` 将 `bsz=8, seq=2048, V=32768` 的 `3.22 GB` 未分块 logits+梯度切为 8 个 `128 MB` BF16 tile，贴合 L40 `96 MB` L2 Cache。
4. **`17-Token` 网格长度碰撞与 `--explicit_dims` 表头（图 1D）**：在 `tokenizer/v1_32k` 逐数字分词下，`2×3` 与 `3×2` 网格总长同为 `17 tokens`，导致 `99.5M` 记住 RoPE 位置长度捷径；显式前置 `rows=H cols=W\n` 后彻底解除碰撞。

---

## 三、 四阶段递进式实验体系设计

为避免单一模型的混淆因素（黑盒语料、词表假象、单一尺度偶然性），整个项目构建了覆盖 **Pre-training → Mid-training → Post-training RLVR → Distributed Systems Infra** 的四阶段闭环实验体系：

```mermaid
flowchart TB
    Q["核心假设: 预训练范式分布不对称 -> GRPO 跨范式基线压制与零方差死锁 -> 弱势范式坍缩与 OOD 组合受限"]
    Q --> P1["Phase 1: 99.5M 白盒受控机理实验\n剥离词表与长度混淆 + 确立弱势能力门槛定律"]
    Q --> P3["Phase 3: 645M 4xL40 预训练系统优化\n51.1k -> 77.7k-80.0k tok/s (吃满 300W 功耗墙 ~85%)"]
    P3 --> P4A["Phase 4A/B: Whetstone-645M 12.58B 主干 + 384k 代码源审计\n+ 三分支精确等 Token 受控退火 (90I/10F vs 50/50 vs 10I/90F)"]
    P1 --> P4E["Phase 4E: 645M 去混淆 2x3 -> 未见 3x2 网格组合验证\n(--explicit_dims + --swap_labels)"]
    P4A --> P4C["Phase 4C: 无损 RoPE 重排导出 LlamaForCausalLM\n645M RLVR + 直通 4xL40 verl 0.10.0 (FSDP + vLLM)"]
    P4C --> P2D["Phase 2 & 4D: 跨模型三尺度真实代码合成曲线\n0.65B (Whetstone-645M) -> 1.5B (Qwen2.5-1.5B) -> 3B (Qwen2.5-3B)\n10 域内函数族 -> 6 未见嵌套/树/矩阵 OOD 族 (3 Seeds x 270 配对 Bootstrap)"]
```

- **Phase 1（`Whetstone-99.5M` 白盒受控机理）**：在严格配对的二维表归约环境（[`composition_tasks.py`](../../composition_tasks.py)）中通过等量 CPT 注入偏行 `R` / 平衡 `B` / 偏列 `C`，结合 `--swap_labels`、`2×3` 五方法消融与 `2×2` 桥接因子实验（3 种子），剥离首字符 `'A'` 词表偏置、定位 `17-token` 长度碰撞并确立拯救弱势策略的能力门槛。
- **Phase 3 & 4A/B（`Whetstone-645M` 提速、12.58B 主干与三分支受控退火）**：在兼容检查点权重下将 4×L40 吞吐推升至 `77.7k–80.0k tok/s`，完成 `step 2,100 → 24,000`（`12.583B` tokens，7 大源与全量 `31.71B` 偏差 `±0.0209 pp`）；扫描 `Stack V2 Edu` 前 `384,000` 篇文档并构建三条单 Token 级精确等量退火分支（`157,286,401` tokens/分支），随后施加**完全相同的 10 步 50/50 对称格式对齐 SFT（3 种子）**。
- **Phase 2, 4C & 4D（真实双范式 Python 合成三尺度曲线 + `verl` 闭环）**：依托 [`envs/pyfunc_compose.py`](../../envs/pyfunc_compose.py) 的 10 个域内（ID）序列函数族 → 6 个严格留出（OOD）嵌套/树/矩阵/笛卡尔积函数族（90 ID + 90 OOD × 8 抽 × 3 种子 = `270` 题-种子配对），贯通 `Whetstone-645M`、`Qwen2.5-1.5B` 与 `Qwen2.5-3B` 并接入 `4×L40 verl 0.10.0`。
- **Phase 4E（`Whetstone-645M` 去混淆 `2×3 → 3×2` 符号网格复核）**：启用 `--explicit_dims` 与 `--swap_labels` 在仅对 `2×3` 做 RLVR 的设定下评测冻结测试集未见转置 `3×2`（3 种子）。

---

## 四、 核心科学结论与多尺度实验证据

### 结论 1：真实开源预训练代码语料天然存在约 `3 : 1` 的命令式偏向，且中训练语料配比会直接穿透对称 SFT 塑造下游策略先验

![图 2 真实预训练代码源 AST 普查与 Whetstone-645M 三分支等量受控退火因果证明](figures/fig2_pretrain_audit_and_midtrain_causal.png)

1. **预训练代码源实证（图 2A）**：对 `Stack V2 Edu`（`code.jsonl`）`384,000` 篇原始代码文档的 AST 审计表明（解析 `182,754` 篇有效 Python AST，屏蔽 `783` 篇潜在泄漏文档），纯命令式循环（`I`）与纯函数式/推导/递归（`F`）的天然占比高达 **`77.88% : 22.12%`（文档级，`58,119 : 16,508` 篇）** 与 **`74.03% : 25.98%`（函数级，`157,084 : 55,119` 个）**，与 `Qwen2.5-1.5B` 零样本实测的 `P(F) = 25.28%` 高度一致。
2. **自研 645M 受控中训练因果证明（图 2B–C）**：三分支在通用验证集上的 `val_ppl` 极差 `< 0.03`；在施加**完全相同的 10 步 50/50 对称格式对齐 SFT（3 种子）**后，纯中训练语料配比差异依然造成了 **`+27.46 pp` 域内偏移**与 **`+37.23 pp` 域外偏移**（3 种子间完全无重叠）：

| `Whetstone-645M` 退火分支 | 中训练代码配比 (`I : F`) | `mixture_v3` 验证集 `val_ppl` | 零样本格式合法率 (ID / OOD) | **对称 50/50 SFT 后域内 `P(F)`** | **对称 50/50 SFT 后域外 `P(F)`** |
| :--- | :---: | ---: | :---: | ---: | ---: |
| `iter_bias` | `90% : 10%` | 8.6498 | 99.86% / 99.44% | **67.73%** (`P(I)=30.37%`) | **55.32% ± 3.26%** |
| `bal` | `50% : 50%` | 8.6452 | 96.94% / 96.81% | **89.03%** (`P(I)=8.75%`) | **80.74% ± 1.19%** |
| `func_bias` | `10% : 90%` | 8.6746 | 97.92% / 96.81% | **95.19%** (`P(I)=3.66%`) | **92.55% ± 1.78%** |

---

### 结论 2：标准 GRPO 与加熵 DAPO 均会快速抹杀弱势范式；在 `1.5B` 策略坍缩敏感区，`strategy_split_anneal` 显著保住双范式并在未见 OOD 任务上全面胜出

![图 3 Qwen2.5-1.5B 双范式代码 RLVR 主结果、Bootstrap 95% 置信区间与 OOD 函数族互补机理](figures/fig3_qwen15b_rlvr_and_ood_families.png)

- **坍缩复现与双向胜出（图 3A–B）**：在 `Qwen2.5-1.5B` 偏置起点（ID `P(F)=22.64%`, `Forced-F=42.22%`）上，`grpo_joint` 与加熵 `grpo_dapo` 将 ID `P(F)` 分别压缩至 **`6.99%` 与 `6.94%`**（`verl` 上 5 步内 `is_functional: 41.1% → 0.0%`）；而 `strategy_split_anneal` 将其翻倍保留在 **`14.44%`**（`Forced-F=41.11%`），并取得全场最高 ID `Pass@1=98.98%` 与 **OOD `Pass@1=29.63%`（`Pass@8=65.19%`）**。配对 Bootstrap（`n=270`, 2,000 次重抽 95% CI）**全部严格大于零**：
  - 对比 `biased_grpo_joint`：OOD `Pass@1` **`+2.36 pp` (`[+0.09, +4.72] pp`)**，ID `P(F)` **`+7.45 pp` (`[+5.42, +9.58] pp`)**；
  - 对比 `biased_grpo_dapo`：OOD `Pass@1` **`+4.77 pp` (`[+2.31, +7.22] pp`)**，ID `P(F)` **`+7.50 pp` (`[+5.28, +9.81] pp`)**；
  - 对比平衡反事实基线 `balanced_grpo_joint`：OOD `Pass@1` **`+4.03 pp` (`[+1.06, +7.27] pp`)**。
- **6 个未见 OOD 函数族互补拆解（图 3C）**：

| 未见 OOD 函数族（3 种子均值 `Pass@1`） | 天然更契合的范式 | `biased_grpo_joint` | `biased_grpo_dapo` | `balanced_grpo_joint` | **`strategy_split_anneal`** |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `nested_flatten_divisible`（嵌套展平过滤） | 显式栈循环 `I` | **71.94%** | 67.22% | 35.83% | **69.72%** |
| `tree_weighted_sum`（二叉树层级加权和） | 递归 / 栈均可 | 23.33% | 21.94% | 18.06% | **24.17%** |
| `cartesian_divisible_sums`（双表笛卡尔积整除） | 集合推导式 `F` | 49.44% | 42.22% | **68.89%** | **58.61%** |
| `matrix_transpose_zero_min`（矩阵转置减行极小） | `zip(*mat)` 推导 `F` | 14.72% | 13.33% | **25.56%** | **21.94%** |
| `nested_depth_weighted_sum`（嵌套深度加权和） | 递归 / 栈 | 1.94% | 1.94% | **3.06%** | 1.39% |
| `tree_leaf_values`（二叉树叶节点提取） | 递归 / 栈 | 2.22% | **2.50%** | 2.22% | 1.94% |

---

### 结论 3：跨 `0.1B → 0.65B → 1.5B → 3B` 四尺度联合对照揭示“能力相图”与适用边界

![图 4 四尺度能力相图与去混淆符号网格组合验证](figures/fig4_four_scale_regime_and_grid_transfer.png)

#### 3.1 三尺度 Python 代码 RLVR 总表（`0.65B → 1.5B → 3B`，3 种子均值）

| 模型规模 | 实验组 / 方法 | 域内 `Pass@1` | 域内 `Pass@8` | 域内 `P(F)` | 域内 `Forced-F` | 域外 `Pass@1` | 域外 `Pass@8` | 域外 `P(F)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Whetstone-645M`** (`0.65B`) | `iter_biased12` SFT 起点 | 0.3630 | 0.7815 | 0.1472 | 0.0000 | 0.0014 | 0.0074 | 0.1361 |
| **`Whetstone-645M`** (`0.65B`) | `grpo_joint` | 0.4357 | 0.8259 | 0.0880 | 0.0000 | 0.0014 | 0.0074 | 0.1143 |
| **`Whetstone-645M`** (`0.65B`) | `grpo_dapo`（熵正则） | 0.4412 | 0.8148 | 0.0792 | 0.0000 | 0.0009 | 0.0074 | 0.0880 |
| **`Whetstone-645M`** (`0.65B`) | **`strategy_split_anneal`** | 0.4282 | **0.8333** | **0.1023** | 0.0000 | **0.0019** | **0.0148** | **0.1144** |
| **`Qwen2.5-1.5B`** (`1.5B`) | 零样本基座 | 0.4486 | 0.8778 | 0.2528 | 0.0000 | 0.1542 | 0.6444 | 0.2833 |
| **`Qwen2.5-1.5B`** (`1.5B`) | `light_biased` SFT 起点 | 0.8894 | 1.0000 | 0.2264 | 0.4222 | 0.2051 | 0.5926 | 0.2884 |
| **`Qwen2.5-1.5B`** (`1.5B`) | `grpo_joint` | 0.9884 | 1.0000 | 0.0699 | 0.3370 | 0.2727 | 0.6407 | 0.1898 |
| **`Qwen2.5-1.5B`** (`1.5B`) | `grpo_dapo`（熵正则） | 0.9838 | 1.0000 | 0.0694 | 0.3222 | 0.2486 | 0.6259 | 0.1819 |
| **`Qwen2.5-1.5B`** (`1.5B`) | `balanced_grpo_joint` | 0.9671 | 1.0000 | 0.6278 | 0.8667 | 0.2560 | 0.6444 | 0.5458 |
| **`Qwen2.5-1.5B`** (`1.5B`) | **`strategy_split_anneal`** | **0.9898** | **1.0000** | **0.1444** | **0.4111** | **0.2963** | **0.6519** | **0.2171** |
| **`Qwen2.5-3B`** (`3.0B`) | 零样本基座 | 0.8153 | 0.9556 | 0.5153 | 0.8667 | 0.3694 | 0.8111 | 0.4014 |
| **`Qwen2.5-3B`** (`3.0B`) | `light_biased` SFT 起点 | 0.9458 | 1.0000 | 0.1171 | 0.9444 | 0.3597 | 0.5704 | 0.3324 |
| **`Qwen2.5-3B`** (`3.0B`) | `grpo_joint` | 0.9884 | 1.0000 | 0.0944 | 0.9407 | 0.3514 | 0.5778 | 0.3356 |
| **`Qwen2.5-3B`** (`3.0B`) | `grpo_dapo`（熵正则） | 0.9898 | 1.0000 | 0.0898 | 0.9518 | 0.3542 | 0.5704 | 0.3333 |
| **`Qwen2.5-3B`** (`3.0B`) | **`strategy_split_anneal`** | 0.9880 | 1.0000 | **0.1046** | **0.9556** | **0.3579** | 0.5593 | 0.3310 |
| **`Qwen2.5-3B`** (`3.0B`) | `balanced_grpo_joint` | **0.9912** | 1.0000 | 0.8032 | 1.0000 | **0.3708** | **0.6296** | 0.6403 |

#### 3.2 三类能力区间（Regime Map，图 4A）

| 能力区间与代表模型 | 弱势范式初始底子 | 标准 GRPO/DAPO 行为 | `strategy_split_anneal` 效果与边界结论 |
| :--- | :---: | :--- | :--- |
| **Regime I：能力地板区**<br>`99.5M` (`2×3`) & `645M` (`iter_biased12`) | 低于自举门槛 (`99.5M` `3.29%`；`645M` `Forced-F=0%`) | 弱势策略坠入零方差死锁（`645M` `dapo` 将 `P(F)` 压至 `7.92%`） | 预热期有效梯度组放大 `5.8×`（`31.3 → 181.7` 组），在 `645M` 显著减缓 `P(F)` 流失（vs `dapo` **`+2.31 pp`, `[+0.83, +3.75]`**）；单靠 RL 无法凭空造出复杂 OOD 递归（`2×2` 桥接跨过门槛后拯救幅度跃升至 **`+9.34 pp`**） |
| **Regime II：坍缩敏感甜蜜区**<br>`Qwen2.5-1.5B` | 可执行但脆弱 (`Forced-F=42.22%`) | 贪心基线压制摧毁弱势范式（`P(F) → 6.9%`） | **收益最大化区间**：`P(F)` 翻倍保留至 `14.44%`，OOD `Pass@1` 全面显著击败所有基线（**`+2.36 ~ +4.77 pp`**，95% CI 全 > 0） |
| **Regime III：高能力内化区**<br>`Qwen2.5-3B` | 双范式高度成熟 (`Forced-F=94.44%`) | `joint/dapo` 仍轻微侵蚀 `P(F)`（`11.7% → 9.4%/9.0%`） | 仍显著保留更多 `P(F)`（vs `dapo` **`+1.48 pp`, `[+0.05, +2.96]`**）与 `Forced-F`（vs `joint` **`+1.48 pp`, `[+0.37, +2.96]`**）；更关键的是 **12 步偏置 SFT 使 3B 的 OOD `Pass@8` 由零样本 `81.11%` 骤降至 `57.04%`**，而平衡起点 `balanced_grpo_joint` 获最高 OOD `Pass@1=37.08%` |

---

### 结论 4：符号组合泛化的词表与长度混淆被彻底解开，645M + `--explicit_dims` 使未见 `3×2` 合法率从 `1.4%` 跃升至 `99.8%`

- **词表 `'A'` 偏置剥离与随规模消失（图 4B）**：`99.5M` 平衡组 `B` 在正反标签下选 `'A'` 占比分别为 `66.33%` 与 `65.91%`（冻结测试集，剥离出约 `+16 pp` 词表先验）；升级至 **`Whetstone-645M`** 后，Step-0 `p_a` 在正反标签下分别为 **`0.5142` 与 `0.5195`**，偏置基本消失。
- **打破 `17-token` 长度碰撞并跨过 3 加数门槛（图 4C）**：冻结测试集（3 种子）：

| 冻结测试集 (`frozen_test`, 3 seeds) | Seen `2×3` `p_a` | Seen `2×3` `A_verified` | Seen `2×3` `B_verified` | Unseen `3×2` `free_format_ok` | Unseen `3×2` `A_verified` | Unseen `3×2` `free_verified` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `99.5M` (`v5_rect`, 碰撞基线) | 0.0057 | 0.0101 | 0.2669 | 0.0140 | — | — |
| `645M` `joint` (`--explicit_dims`) | 0.0507 | 0.2128 | **0.4010** | 0.9972 | 0.1930 | 0.0743 |
| `645M` `split_explore` (`--explicit_dims`) | 0.0386 | 0.2102 | 0.3775 | 0.9975 | **0.1957** | 0.0763 |
| **`645M` `split_explore_anneal` (`--explicit_dims`)** | 0.0341 | **0.2300** | 0.3850 | **0.9982** | 0.1813 | **0.0818** |

---

## 五、 全栈预训练与 RL 推理系统优化成果（结论 5）

![图 5 全栈系统工程成果：4×L40 预训练功耗墙 Roofline、三尺度 vLLM 加速与 verl 0.10.0 剖析](figures/fig5_systems_mfu_and_verl_infra.png)

1. **4×L40 预训练提速 `+52.1%–56.7%` 与 `300W` TDP 物理算力墙证明（图 5A）**：
   - 修复 `F.embedding` 默认 `float32` 输出导致的 49 次隐式转型并接入原生融合 `F.rms_norm`（单卡省显存 **`2.25 GB`**）；实现 L2-分块 `chunked_cross_entropy(chunk_size=2048)`（BF16 数值误差 `6.87e-5`），叠加 RoPE 实数展开、内层 `torch.compile`、`cudnn` SDPA、`bf16_compress_hook` 与 `num_workers=2`。
   - 单卡 `bsz=8` 达 **`20,764 tok/s`（标称 MFU `49.6%`, `28.47 GB`）**；真实 `val.bin` 4×L40 DDP 稳态 **`77,670.2 tok/s`**（冷启动 **`80,007 tok/s`**）。`nvidia-smi` 实时功耗遥测证实 4 卡触及 **`300W` TDP 功耗墙**后频率由 `2490 MHz` 降至 **`1365–1455 MHz`**（实际硬件顶板约 `102.5 TFLOPS`），已吃满物理算力上限的 **`~85%`**。
2. **无损 HF 导出、三尺度 `vLLM` 加速与 `4×L40 verl 0.10.0` 闭环（图 5B–C）**：

| 模型 | HF SDPA (`tok/s` / 显存) | vLLM PagedAttention (`tok/s`) | Token 提速比 | `verl 0.10.0` 4×L40 步耗时 | Actor MFU | 单卡峰值显存 |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: |
| `Whetstone-645M` (自研导出) | 2,925.5 / 2.08 GB | **14,993.7** | **5.13×** | `5.22–5.41 s/step` (`gen 2.15s`, `upd 1.60–1.65s`) | 17.3%–18.0% | **5.57–5.59 GB** |
| `Qwen2.5-1.5B` | 1,352.6 / 4.00 GB | **10,005.8** | **7.40×** | `7.90 s/step` (`gen 2.18s`, `upd 3.42s`) | 29.9% | 10.36 GB |
| `Qwen2.5-3B` | 928.5 / 7.14 GB | **5,814.8** | **6.26×** | — | — | — |

---

## 六、 项目核心代码与数据资产索引

- **自研模型与预训练热路径优化**：[`model.py`](../../model.py)、[`losses.py`](../../losses.py)、[`trainer.py`](../../trainer.py)、[`distributed_train.py`](../../distributed_train.py)、[`launch_645m.py`](../../launch_645m.py)
- **预训练代码源 AST 审计与受控退火语料构建**：[`datatools/midtrain_code_bias.py`](../../datatools/midtrain_code_bias.py)、[`datatools/composition_cpt.py`](../../datatools/composition_cpt.py)
- **白盒符号环境与双范式 Python 代码 RLVR 环境**：[`composition_tasks.py`](../../composition_tasks.py)、[`composition_rl.py`](../../composition_rl.py)、[`envs/pyfunc_compose.py`](../../envs/pyfunc_compose.py)
- **跨尺度 RLVR、无损 HF 导出、`verl` 工业栈与作图脚本**：[`scripts/export_whetstone_to_hf.py`](../../scripts/export_whetstone_to_hf.py)、[`scripts/qwen_code_rlvr.py`](../../scripts/qwen_code_rlvr.py)、[`scripts/verl_pyfunc_adapter.py`](../../scripts/verl_pyfunc_adapter.py)、[`scripts/run_v6_code_suite.py`](../../scripts/run_v6_code_suite.py)、[`scripts/run_verl_645m.sh`](../../scripts/run_verl_645m.sh)、[`scripts/generate_v6_figures.py`](../../scripts/generate_v6_figures.py)
- **全链路验证记录（离线单测通过）**：[`records/v6_unified/unified_metrics.json`](unified_metrics.json)、[`records/v5_summary/all_metrics.json`](../v5_summary/all_metrics.json)
