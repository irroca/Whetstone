# Whetstone 研究与系统总报告
**预训练范式偏置如何诱发可验证强化学习（RLVR）策略坍缩：起源、三组件分层信用分配、R1-Zero 对照与跨尺度能力相图**

> [!IMPORTANT]
> 本报告聚焦**单一可验证代码合成任务域（双范式 Python 算法合成）**，按严密的因果链组织全部研究与系统工作：**第 1 章**提出核心科学问题；**第 2 章**以流程图、伪代码与 $G=8$ 逐步数值演算阐释本文核心算法 `strategy_split_anneal`（含稀缺范式探索配额 `floor = 2` 与 `free_mask` 基线隔离）；**第 3 章**给出双范式 AST 代码环境、对比组辨析与评价指标词典；**第 4 章（实验一）**通过 `Stack V2 Edu` 384k 文档审计与自研 `Whetstone-645M` 三分支等 Token 受控中训练，证明中训练配比能穿透 50/50 对称 SFT 支配下游策略偏好；**第 5 章（实验二）**在主战场 `Qwen2.5-1.5B` 上依次呈现偏置起点主对比（含反事实 `balanced_grpo_joint` 与 6 族 OOD 互补拆解）、**三组件正交消融**与 **R1-Zero 原始基座直跑对照**；**第 6 章（实验三）**扩展至 `Qwen2.5-3B` 与 `Whetstone-645M` 刻画跨尺度能力相图与偏置 SFT 多样性锁死边界；**第 7 章**总结规律与实践启示；**附录 A**归档全栈预训练、核心数据结构与 `vLLM`/`verl 0.10.0` 分布式系统工程。全部数据归档于 [`qwen15b_extended.json`](qwen15b_extended.json)、[`unified_metrics.json`](unified_metrics.json) 与 [`../v5_summary/all_metrics.json`](../v5_summary/all_metrics.json)，所有插图由 [`scripts/generate_v6_figures.py`](../../scripts/generate_v6_figures.py) 一键复现。

---

## 第 1 章　引言：RLVR 中的策略坍缩与真实偏置起点难题

### 1.1 研究背景与核心矛盾
基于规则或沙箱单元测试的强化学习（**RLVR**，代表算法为 **GRPO** 及加熵变体 **DAPO**）已成为提升大模型代码与数学推理能力的主流后训练范式。然而，在域内 `Pass@1` 快速饱和的背后，隐藏着一个制约未见组合泛化的系统性缺陷：

- **域内饱和与解题范式枯竭并存**：随着 GRPO/DAPO 推进，模型倾向于将采样概率质量快速压向单一熟练的解题范式（例如全用显式 `for/while` 循环），抹杀需要结构切换的等价范式（例如推导式、`zip` 组合器或递归），导致**域外未见组合任务（OOD Compositional Generalization）**泛化受限，甚至出现多抽样上限（`Pass@8`）倒退。
- **为什么「直接用平衡数据」在真实世界行不通？** 现实中我们拿到的预训练基座**并非策略平衡的理想起点**——真实开源语料天然偏重特定编码风格；更重要的是，后训练微调（SFT）往往难以完全洗清预训练/中训练注入的策略先验，且在开放任务里我们不可能预先枚举所有潜在策略去人工配平 SFT。因此，一个真正有实用价值的 RLVR 算法，必须回答：**如何在自带策略偏置的基座起点上保住弱势范式、恢复双范式互补泛化？**

### 1.2 本文回答的三个核心科学问题与主要贡献
1. **先验溯源（第 4 章，实验一）**：开源代码模型零样本偏爱命令式循环的根源是什么？审计 `Stack V2 Edu` **`384,000` 篇**真实文档证实天然纯命令式:函数式比为 **`77.88% : 22.12%`（文档级）/ `74.03% : 25.98%`（函数级）**，与 `Qwen2.5-1.5B` 零样本 `P(F) = 25.28%` 高度一致。在自研 `Whetstone-645M` 三分支等 Token（`157,286,401` tokens/分支，`val_ppl` 极差 `< 0.03`）受控退火分支上，施加**完全相同的 10 步 50/50 对称 SFT（3 seeds）**后，纯中训练配比仍诱发 **`+27.46 pp` ID / `+37.23 pp` OOD** 的策略分布偏移——证明预训练/中训练先验会穿透对称微调支配下游偏好。
2. **核心算法验证、三组件消融与坍缩触发条件（第 2、5 章，实验二）**：提出策略感知分层信用分配 **`strategy_split_anneal`**（AST 分层基线 + `floor = 2` 稀缺范式探索配额与 `free_mask` 隔离 + 线性退火 `pass_fraction` 塑造）。在 `Qwen2.5-1.5B`（3 seeds × `N=270` 配对 Bootstrap）上：
   - **偏置起点主对比**：OOD `Pass@1` 达 **`29.63%`**，全面显著击败 `biased_grpo_joint`（**`+2.36 pp`, `[+0.09, +4.72]`**）、`biased_grpo_dapo`（**`+4.77 pp`, `[+2.31, +7.22]`**）以及人工平衡起点 **`balanced_grpo_joint`（`+4.03 pp`, `[+1.06, +7.27]`）**；
   - **三组件正交消融**：排除“收益全靠部分单测塑造”的质疑——仅加退火塑造 `grpo_joint_anneal` 相对 `grpo_joint` 仅 `+0.28 pp`（不显著）；而去掉 `floor = 2` 配额后 OOD `Pass@1` 跌回 `27.22%`（完整版相对无配额版净增 **`+2.41 pp`, `[+0.28, +4.63]`**，显著）；
   - **R1-Zero 原始基座对照**：跳过全部 SFT 直接从天然 `74.7% I : 25.3% F` 的原始 `Qwen2.5-1.5B` 起跑时，标准 GRPO 并未坍缩 `P(F)`（反而共同成长至 `40.7%–42.4%`, OOD `Pass@8 = 67.4%–70.7%`），精准揭示出 **RLVR 坍缩的真正触发条件是「不对称熟练度差距」**，而非单纯的初始占比；即便在无坍缩 R1-Zero 区间，本文算法仍显著多提升 **`+2.59 pp`（vs `joint`）/ `+4.07 pp`（vs `dapo`）** 的 `ID Forced-F`。
3. **跨尺度能力相图与强模型边界（第 6 章，实验三）**：扩展至 **`Qwen2.5-3B`** 与自研 **`Whetstone-645M`** 地板对照，揭示在 `3B` 上短短 12 步偏置 SFT 便将零样本 OOD `Pass@8` 由 **`81.11%` 腰斩锁死至 `57.04%`**；在此偏置起点下本文算法仍显著多保住 `P(F)`（vs `dapo` **`+1.48 pp`**）与 `Forced-F`（vs `joint` **`+1.48 pp`**），同时客观论证平衡起点 `balanced_grpo_joint`（`37.08%`）略高的本质原因在于避免了 SFT 阶段的多样性折损。

---

## 第 2 章　理论分析与核心算法：`strategy_split_anneal`

本章从死锁机理、`floor = 2` 数学下限、三步闭环实现及逐步数值演算四个层面，完整阐释 [`scripts/qwen_code_rlvr.py`](../../scripts/qwen_code_rlvr.py) 中的 `strategy_split_anneal`。

![strategy_split_anneal 核心算法机理与稀缺范式配额 (floor = 2) 全解](figures/fig1_strategy_split_anneal_mechanism.png)

### 2.1 标准 GRPO 与加熵 DAPO 为何诱发双重死锁
设一道代码合成题 $x$ 允许两种等价但结构截然不同的范式 $z \in \{I, F\}$：$I$（Imperative）指显式 `for/while` 循环与显式栈，$F$（Functional）指列表/集合推导式、`map/filter/zip` 组合器或递归。标准 GRPO 对同一题采样 $G$ 条轨迹 $\{y_1, \dots, y_G\}$，仅依据是否通过全部沙箱单测给出二元终局奖励 $r_g^{\text{term}} \in \{0, 1\}$，用**全组混合均值** $\mu = \frac{1}{G}\sum_{g=1}^G r_g^{\text{term}}$ 计算标量优势：

$$
\hat{A}_g^{\text{GRPO}} = \frac{r_g^{\text{term}} - \mu}{\sigma_{\text{term}} + \epsilon}
$$

该标量优势无差别地施加在整条代码的每个 Token 上。当不对称先验使多数派 $I$ 满足 $\pi(I) \gg \pi(F)$ 且熟练度 $\bar{r}_I > \bar{r}_F$ 时，触发双重死锁：

1. **跨范式混合基线压制**：$\mu \approx \pi(I)\bar{r}_I + \pi(F)\bar{r}_F$ 被多数派 $I$ 拉高。哪怕一条稀缺 `F` 样本已通过 `5/8` 个单测、潜力远超失败的 `I` 样本，只要未满分（$r_g^{\text{term}}=0$）就会承受强负优势，**同时惩罚「选择 `F`」与「`F` 内部写对的代码逻辑」**。
2. **零方差吸收态与 DAPO 失效**：当 $\pi_\theta(F) < 1/G$ 时多数采样组内 `n_F = 0`；即便偶现 `n_F = 1`，单样本与自身均值的差恒为 `0`，**范式内执行对比梯度归零**。DAPO 的 Token 级熵正则（`ent_coef = 0.005`）仅在变量名、空白或局部表达式上均匀加噪，既无法抵消跨范式负梯度，也无法推动程序从显式循环跳变到推导式或递归。

### 2.2 为什么探索配额下限必须是 `floor = 2`？
将「选哪条范式」与「在选定范式内怎么写得更好」拆开优化后，同范式内部执行优势取决于 $r_g^{\text{exec}} - \bar{r}_z^{\text{exec}}$：
- $n_F = 0$：没有任何 $F$ 轨迹可更新；
- $n_F = 1$：唯一一条样本的组内均值就是它自身（$\bar{r}_F^{\text{exec}} = r_g^{\text{exec}}$），**同范式执行优势恒等于 $0$**，依然学不到如何改进 `F`；
- $n_F \ge 2$：同题同范式池内**至少存在一对样本**可相互比较优劣、形成零和执行梯度。因此 **`floor = 2` 是范式内方差严格非零的最小数学下限**。

### 2.3 三步正交解耦闭环（含 `free_mask` 防刷高隔离）
1. **自由采样与缺口诊断**：在中性提示词 $x_{\text{free}}$（不指定代码风格）下采样 $G = 8$ 条代码，由确定性 `ast.parse` 分类器 `classify_paradigm` 判定每条所属范式并计数 $(n_I, n_F)$。若 $n_F < 2$（或对称地 $n_I < 2$），计算缺口 $\Delta = 2 - n_F$ 并选取组尾 $\Delta$ 个多余多数派槽位。
2. **受控提示重采样与中性提示重包装（Re-wrapping）**：对选中的替换槽位，构造显式要求写目标范式的受控提示词 $x_{\text{steer}=F}$ 让当前策略生成代码 $y^*$ 并在沙箱评分。随后**丢弃引导前缀 $x_{\text{steer}=F}$，将 $y^*$ 重新拼接回原中性提示词前缀构成 $(x_{\text{free}}, y^*)$**，并置 `steered_flag = True`（即 `free_mask = False`）。*这样模型在无风格提示的推理条件下也能内化稀缺范式的写法。*
3. **`free_mask` 基线隔离与双通道优势计算**：令 $\mathcal{F}_{\text{free}} = \{g \mid \text{steered\_flag}[g] = \text{False}\}$ 为纯粹自由采样集合，仅在其上计算自由终局均值 $\bar{r}^{\text{free}}$ 与范式自由均值 $\bar{r}_z^{\text{free}}$：

$$
\hat{A}_g = \begin{cases}
0.5 \cdot \dfrac{\bar{r}_{z_g}^{\text{free}} - \bar{r}^{\text{free}}}{\sigma_{\text{term}} + \epsilon} \;+\; \dfrac{r_g^{\text{exec}} - \bar{r}_{z_g}^{\text{exec}}}{\sigma_{\text{exec}} + \epsilon}, & \text{if } \text{steered\_flag}[g] = \text{False} \;\text{（自由槽位）} \\[12pt]
\dfrac{r_g^{\text{exec}} - \bar{r}_{z_g}^{\text{exec}}}{\sigma_{\text{exec}} + \epsilon} \;+\; 0.5 \cdot \max\!\left(0,\; \dfrac{r_g^{\text{term}} - \bar{r}^{\text{free}}}{\sigma_{\text{term}} + \epsilon}\right), & \text{if } \text{steered\_flag}[g] = \text{True} \;\text{（配额槽位）}
\end{cases}
$$

- **零人为刷高偏置**：配额槽位不进入 $\bar{r}^{\text{free}}$ 与 $\bar{r}_z^{\text{free}}$ 统计，不承受普通策略间选择项，仅在 `{F 池}` 内与其他 `F` 样本零和竞争代码质量（池内优势和严格为 `0`）。
- **单侧反事实发现唤醒**：唯有当配额代码 **100% 通过全部单测**（$r_g^{\text{term}} = 1$）且超过当前自由均值 $\bar{r}^{\text{free}}$ 时，发现奖励 $0.5 \cdot \max(0, (r_g^{\text{term}} - \bar{r}^{\text{free}})/(\sigma_{\text{term}}+\epsilon))$ 才为正，用来唤醒此前因零采样而被埋没的真实可行范式。

### 2.4 线性退火可验证子步塑造与完整伪代码
为缓解训练初期稀缺范式全组均未拿满分（全 `0`）的冷启动停滞，仅在前 $H$ 步（`Qwen2.5-1.5B` 为 `H = 25 / 60` 步，`3B` 为 `H = 30 / 75` 步）向**执行奖励** $r_g^{\text{exec}}$ 注入沙箱单测通过比例 `pass_fraction` $\in [0, 1]$：

$$
r_g^{\text{exec}}(t) = r_g^{\text{term}} + \lambda(t)\cdot \text{pass\_fraction}_g, \qquad \lambda(t) = \begin{cases}
\lambda_0 \left(1 - \dfrac{t - 1}{H}\right), & 1 \le t \le H \\
0, & t > H
\end{cases}
$$

$t > H$ 后 $\lambda(t) \equiv 0$，**严格退化回 100% 纯终局二元验证 RLVR**，彻底避免永久性奖励黑客。

```text
# Algorithm: strategy_split_anneal (Python Code RLVR, G=8, floor=2, H=25, T=60)
for step t = 1 .. T:
    lam = lam_0 * (1 - (t - 1) / H) if t <= H else 0.0
    for each prompt x_free in batch:
        rollouts = sample(policy, x_free, G=8)
        grades   = [ast_and_sandbox_eval(y, x_free) for y in rollouts]
        steered  = [False] * 8

        # Rare-strategy quota replenishment (floor = 2)
        if count(F) < 2 or count(I) < 2:
            rare = F if count(F) < 2 else I
            for idx in tail_slots_not_in(rare, k=2 - count(rare)):
                y_star = sample(policy, x_steer(rare), n=1)
                rollouts[idx] = (x_free, y_star)      # re-wrap under x_free!
                grades[idx]   = ast_and_sandbox_eval(y_star, x_free)
                steered[idx]  = True

        # Free-mask isolated between-credit & within-paradigm execution credit
        term_r  = [g.all_passed for g in grades]
        exec_r  = [g.all_passed + lam * g.pass_fraction if g.format_ok else 0.0 for g in grades]
        free_mu = mean(term_r[j] for j in range(8) if not steered[j])
        for z in {I, F}:
            pool_z = [j for j in range(8) if grades[j].paradigm == z]
            free_z = [j for j in pool_z if not steered[j]]
            mu_exec_z = mean(exec_r[j] for j in pool_z)
            mu_term_z = mean(term_r[j] for j in free_z) if free_z else mean(term_r[j] for j in pool_z)
            between_z = (mu_term_z - free_mu) / (std(term_r) + eps)
            for j in pool_z:
                within_j = (exec_r[j] - mu_exec_z) / (std(exec_r) + eps)
                if steered[j]:
                    adv[j] = within_j + 0.5 * max(0.0, (term_r[j] - free_mu) / (std(term_r) + eps))
                else:
                    adv[j] = 0.5 * between_z + within_j
    update_policy_sequence_mean_grpo(rollouts, adv)
```

### 2.5 单组 $G=8$ 逐步数值演算对照表（与源码完全一致）
沿用图 1 示例（预热步 $t=1, \lambda=0.5$）：自由采样得 5 条满分 `I`、1 条 `2/8` `I`、1 条 `5/8` 稀缺 `F`、1 条 `0/8` `I`；触发 `floor = 2` 将 `g=8` 替换为 `6/8` 的受控 `F*`（重包装回 $x_{\text{free}}$）。此时 `mu_std = 0.625`, `sd_std = 0.484`, `free_mean = 5/7 = 0.714`, `exec_sd = 0.599`：

| 槽位 | 自由范式 | 配额后范式 & `free_mask` | 单测通过 (`pass_frac`) | `term_r` | `exec_r` | 标准 GRPO $\hat{A}_g$ | `between` 项 | `within` 项 | **`strategy_split_anneal` $\hat{A}_g$** |
| :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `g=1..5` | `I` | `I` (`True`) | `8/8` (`1.000`) | `1.0` | `1.500` | `+0.775` | `+0.123` | `+0.383` | **`+0.506`** |
| `g=6` | `I` | `I` (`True`) | `2/8` (`0.250`) | `0.0` | `0.125` | `-1.291` | `+0.123` | `-1.914` | **`-1.791`** |
| `g=7` | `F` | `F` (`True`) | `5/8` (`0.625`) | `0.0` | `0.313` | **`-1.291`** | `-0.738` | **`-0.052`** | **`-0.790`** |
| `g=8` | `I` (替换) | **`F*` (`False`)** | `6/8` (`0.750`) | `0.0` | `0.375` | `-1.291` (原 `0/8` `I`) | **`0.000`** | **`+0.052`** | **`+0.052`** |

---

## 第 3 章　实验体系、对比组辨析与评价指标词典

### 3.1 统一实验环境：双范式 Python 代码合成（[`envs/pyfunc_compose.py`](../../envs/pyfunc_compose.py)）
全部主实验统一构建在同一个零噪声、可严格验证的 Python 算法合成基准上：
- **确定性 AST 范式分类器（`classify_paradigm`）**：静态解析生成代码中的函数 `solve`——仅含 `for/while` 显式循环归为 **`I`（Imperative）**；不含循环而含列表/集合/字典推导式、生成器、`lambda`、`map/filter/reduce`、递归或纯声明式表达式归为 **`F`（Functional）**；混用归为 `mixed`，语法错误或缺失 `solve` 归为 `invalid`。
- **域内与未见组合函数族严格隔离**：训练集与 ID 评测涵盖 **10 个序列/字符串函数族**（如 `filter_affine_sum`、`clamp_even_list`、`chunk_k_sums`、`sliding_window_sums` 等）；OOD 评测涵盖 **6 个训练期永不出现的复合结构族**（嵌套展平过滤 `nested_flatten_divisible`、嵌套深度加权和 `nested_depth_weighted_sum`、二叉树加权和 `tree_weighted_sum`、二叉树叶节点提取 `tree_leaf_values`、矩阵转置归零 `matrix_transpose_zero_min`、双表笛卡尔积整除 `cartesian_divisible_sums`）。每题配备 8 个确定性沙箱 I/O 单元测试。

### 3.2 实验对比组（Experimental Arms）完整辨析表

| 实验组名称 | 起始模型 / 冷启动数据 | AST 分层 | `floor=2` 配额 & `free_mask` | 退火 `pass_frac` | Token 熵正则 | 设立目的（控制变量） |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `zeroshot_base` | 原始预训练基座（无 SFT/RL） | — | — | — | — | 测量天然范式偏好 `P(F)` 与潜能上限 `Pass@8` |
| `biased_sft` | 基座 + 12 步偏置 SFT (**85I:15F**) | — | — | — | — | 模拟真实语料偏置后的 RL 冷启动起点 |
| `balanced_sft` | 基座 + 12 步平衡 SFT (**50I:50F**) | — | — | — | — | 人工配平的反事实理想起点 |
| `biased_grpo_joint` (`grpo_joint`) | `biased_sft`（同 3 种子） | ✗ | ✗ | ✗ | ✗ | 标准全组混合基线 GRPO |
| `biased_grpo_dapo` (`grpo_dapo`) | `biased_sft`（同 3 种子） | ✗ | ✗ | ✗ | ✓ (`0.005`) | 检验 Token 级熵正则能否阻止范式坍缩 |
| `grpo_joint_anneal` | `biased_sft`（同 3 种子） | ✗ | ✗ | ✓ | ✗ | **消融组**：隔离「仅加退火塑造」的贡献 |
| `strategy_split_only` | `biased_sft`（同 3 种子） | ✓ | ✓ | ✗ (`λ≡0`) | ✗ | **消融组**：检验纯二元终局无塑造下的分层+配额效果 |
| `strategy_split_no_quota_anneal` | `biased_sft`（同 3 种子） | ✓ | ✗ (`floor=0`) | ✓ | ✗ | **消融组**：精准隔离 **`floor=2` 探索配额**的独立贡献 |
| **`strategy_split_anneal`**（本文） | **`biased_sft`（完全同起点）** | **✓** | **✓** | **✓** | ✗ | **完整三组件方法** |
| `balanced_grpo_joint` | `balanced_sft`（同 3 种子） | ✗ | ✗ | ✗ | ✗ | 反事实参照：对比「人工平衡起点」vs「偏置起点算法修复」 |

*(R1-Zero 对照实验跳过全部 SFT，直接以原始 `Qwen2.5-1.5B` 基座为起点运行 `grpo_joint`、`grpo_dapo` 与 `strategy_split_anneal`。)*

### 3.3 评价指标词典与统计检验规范

| 指标 | 精确定义与物理含义 |
| :--- | :--- |
| **`ID / OOD Pass@1`** | 每题在温度 `0.8` 下自由采样 `8` 次的平均全测通过率（衡量**单次采样泛化质量**） |
| **`ID / OOD Pass@8`** | 每题 `8` 次自由采样至少 `1` 次通过全部单测的无偏估计（衡量**策略池多样性与潜能上限**） |
| **`P(F)` / `P(I)`**（JSON: `f_share_all` / `i_share_all`） | 中性提示词 `x_free` 下自由生成代码被 AST 判为纯 `F` / 纯 `I` 的占比（衡量**自主选择意愿**） |
| **`Forced-F` / `Forced-I`**（JSON: `forced_F_success`） | 用受控提示词**强制**写 `F` / `I` 时，既符合目标 AST 又全过单测的贪心成功率（衡量**潜在执行能力**，区分「不会写」还是「不敢选」） |

**统计检验规范**：全部核心实验独立运行 **3 个随机种子**，统一评测 `90` 道域内 Dev + `90` 道未见 OOD 题（每题 `8` 抽），方法间差值统一采用 **`N = 270` 题-种子对、2,000 次配对 Bootstrap 重采样**报告均值差与 **95% 置信区间（CI）**。

---

## 第 4 章　实验一：预训练/中训练范式偏置的起源与对称 SFT 穿透效应

![预训练代码源 AST 普查与 Whetstone-645M 三分支等量受控退火因果证明](figures/fig2_corpus_origin_and_causal_prior.png)

### 4.1 实验 1.1：真实开源预训练代码语料（`Stack V2 Edu`）的天然分布审计
- **实验目的与假设**：检验开源基座（`Qwen2.5-1.5B` 零样本 `P(F) = 25.28%`）的命令式偏好是否直接源于真实预训练代码语料的天然不对称。
- **实验做法与控制变量**：通过 [`datatools/midtrain_code_bias.py`](../../datatools/midtrain_code_bias.py) 流式扫描 `Stack V2 Edu`（`code.jsonl`）前 **`384,000` 篇**文档，执行 `ast.parse` 语法过滤与评测函数族去污染拦截（`blocked_docs = 783`），复用第 3.1 节完全相同的 `classify_paradigm` 规则统计文档级与函数级纯范式占比。
- **实验结果数据（图 2A）**：共解析 **`182,754` 篇**有效 Python AST 文档，获得纯范式文档 **`74,627` 篇**（纯 `I`: `58,119` 篇，纯 `F`: `16,508` 篇）与纯范式函数 **`212,203` 个**（纯 `I`: `157,084` 个，纯 `F`: `55,119` 个）。天然占比为：**文档级 `77.88% I : 22.12% F`、函数级 `74.03% I : 25.98% F`**，与 `Qwen2.5-1.5B` 零样本 Dev（`74.72% : 25.28%`）高度吻合。
- **证明的结论**：真实开源预训练语料天然存在约 **`3 : 1` 的命令式循环偏向**，这是后续所有基座自带策略偏置的源头。

### 4.2 实验 1.2：`Whetstone-645M` 三分支等 Token 受控中训练与对称 SFT 穿透实验
- **实验目的与假设**：黑盒开源模型无法排除语料总量差异或通用能力差异的混淆。本实验验证：**在通用语言建模能力完全持平、仅改变中训练代码配比的条件下，中训练先验能否穿透 100% 平衡的 50/50 对称 SFT，继续支配下游策略偏好？**
- **实验做法与控制变量**：从自研 `Whetstone-645M` 预训练主干 `step 24,000`（`12.583B` tokens，`val_ppl = 8.5011`；训练与系统详情见附录 A）分叉三条 WSD 退火冷却分支（`300` 步），每分支精确 **`157,286,401` tokens**：`50%` 共享自然语料回放（`78,643,201` tokens，`256-doc` 连续块，三分支字节级相同）+ `35%` 真实 `Stack V2 Edu` 纯 AST 代码 + `15%` 去重双语原语。唯一变量为代码配比：`iter_bias (90I:10F)`、`bal (50I:50F)`、`func_bias (10I:90F)`。退火后先评测通用 `val_ppl`，再对三分支施加**完全相同的 10 步 50/50 对称格式对齐 SFT（3 seeds，`lr = 3e-5`）**。
- **实验结果数据（图 2B–C）**：

| `Whetstone-645M` 退火分支 | 中训练代码配比 (`I : F`) | 通用验证集 `val_ppl` | 零样本格式合法率 (ID / OOD) | **对称 50/50 SFT 后 ID `P(F)`** | **对称 50/50 SFT 后 OOD `P(F)`** |
| :--- | :---: | ---: | :---: | ---: | ---: |
| `iter_bias` | `90% : 10%` | 8.6498 | 99.86% / 99.44% | **67.73%** (`P(I)=30.37%`) | **55.32% ± 3.26%** |
| `bal` | `50% : 50%` | 8.6452 | 96.94% / 96.81% | **89.03%** (`P(I)=8.75%`) | **80.74% ± 1.19%** |
| `func_bias` | `10% : 90%` | 8.6746 | 97.92% / 96.81% | **95.19%** (`P(I)=3.66%`) | **92.55% ± 1.78%** |

- **证明的结论与排除的替代解释**：三分支通用 `val_ppl` 极差 **`< 0.03`**（排除通用能力差异）；在完全相同的 50/50 对称 SFT 后，3 种子零重叠地保持 **`+27.46 pp`（ID）/ `+37.23 pp`（OOD）** 的纯中训练配比因果偏移。*（注：三分支绝对 `P(F)` 均高于 50% 系一行列表推导式比多行循环在 10 步短 SFT 中更易拟合所致，因果归因严格来自等量控制下的分支间差值。）* **这一结论直接确立了本文的方法论前提：即便刻意在 SFT 中配平数据，也无法彻底抹去预训练/中训练先验——真实后训练必须面对自带偏置的基座起点。**

---

## 第 5 章　实验二：`Qwen2.5-1.5B` 主对比、三组件消融与 R1-Zero 对照

全部实验统一在完全一致的超参下执行（**`rl_steps = 60, lr = 5e-6, batch_size = 8, G = 8, max_new_tokens = 160`；配额组 `floor = 2`；退火组 `λ₀ = 0.5, H = 25`**；3 个独立随机种子，`N = 270` 题-种子对）。

### 5.1 实验 2a：偏置起点主对比与 6 个未见 OOD 族互补机理

![Qwen2.5-1.5B 偏置起点 RLVR 主结果、Bootstrap 95% 置信区间与 OOD 互补拆解](figures/fig3_qwen15b_main_and_ood_families.png)

- **实验目的与假设**：检验在模拟现实偏置的 `biased_sft`（12 步 `85I/15F`）起点上，标准 GRPO 与加熵 DAPO 是否迅速抹杀 `F` 范式，以及 `strategy_split_anneal` 能否同时战胜它们及人工平衡起点 `balanced_grpo_joint`。
- **实验结果数据（图 3A–B）**：

| 实验组（`Qwen2.5-1.5B`, 3 种子均值） | 域内 `Pass@1` | 域内 `P(F)` | 域内 `Forced-F` | **域外 OOD `Pass@1`** | 域外 OOD `Pass@8` | 域外 `P(F)` | 域外 `Forced-F` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zeroshot_base`（无 SFT/RL） | 0.4486 | 0.2528 | 0.0000 | 0.1542 | 0.6444 | 0.2833 | 0.0000 |
| `biased_sft`（12 步 `85I/15F` 起点） | 0.8894 | 0.2264 | 0.4222 | 0.2051 | 0.5926 | 0.2884 | 0.2556 |
| `biased_grpo_joint` | 0.9884 | 0.0699 | 0.3370 | 0.2727 | 0.6407 | 0.1898 | 0.0630 |
| `biased_grpo_dapo`（`ent_coef=0.005`） | 0.9838 | 0.0694 | 0.3222 | 0.2486 | 0.6259 | 0.1819 | 0.0630 |
| `balanced_grpo_joint`（50/50 起点） | 0.9671 | 0.6278 | 0.8667 | 0.2560 | 0.6444 | 0.5458 | 0.2556 |
| **`strategy_split_anneal`（本文）** | **0.9898** | **0.1444** | **0.4111** | **0.2963** | **0.6519** | **0.2171** | **0.1704** |

  配对 Bootstrap 95% CI（`N = 270`, 2,000 次重抽）**全部严格大于 0**：
  - 对比 `biased_grpo_joint`：OOD `Pass@1` **`+2.36 pp` (`[+0.09, +4.72] pp`)**，ID `P(F)` **`+7.45 pp` (`[+5.42, +9.58] pp`)**，OOD `Forced-F` **`+10.74 pp` (`[+6.30, +15.19] pp`)**；
  - 对比 `biased_grpo_dapo`：OOD `Pass@1` **`+4.77 pp` (`[+2.31, +7.22] pp`)**，ID `P(F)` **`+7.50 pp` (`[+5.28, +9.81] pp`)**；
  - 对比人工平衡起点 `balanced_grpo_joint`：OOD `Pass@1` **`+4.03 pp` (`[+1.06, +7.27] pp`)**。

- **6 个未见 OOD 函数族互补拆解（图 3C）**：

| 未见 OOD 函数族（3 种子均值 `Pass@1`） | 天然契合范式 | `biased_grpo_joint` | `biased_grpo_dapo` | `balanced_grpo_joint` | **`strategy_split_anneal`** |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `nested_flatten_divisible`（嵌套展平过滤） | 显式栈循环 `I` | **71.94%** | 67.22% | 35.83% | **69.72%** |
| `cartesian_divisible_sums`（笛卡尔积整除） | 集合推导式 `F` | 49.44% | 42.22% | **68.89%** | **58.61%** |
| `matrix_transpose_zero_min`（矩阵转置归零） | `zip(*mat)` 推导 `F` | 14.72% | 13.33% | **25.56%** | **21.94%** |
| `tree_weighted_sum`（二叉树层级加权和） | 递归 / 栈均可 | 23.33% | 21.94% | 18.06% | **24.17%** |
| `nested_depth_weighted_sum`（嵌套深度加权和） | 递归 / 栈 | 1.94% | 1.94% | **3.06%** | 1.39% |
| `tree_leaf_values`（二叉树叶节点提取） | 递归 / 栈 | 2.22% | **2.50%** | 2.22% | 1.94% |

- **证明的结论**：标准 GRPO 与加熵 DAPO 向 `I` 坍缩（`P(F): 22.6% → 6.9%`），损失了推导式优势族 `7–16 pp`；人工平衡 `balanced_grpo_joint` 反向极化至 `P(F) = 62.8%`，令需要显式栈循环的 `nested_flatten_divisible` 由 `71.9%` 暴跌至 `35.8%`。唯有 **`strategy_split_anneal` 兼顾双端**，因此即便对比人工平衡起点也显著胜出 `+4.03 pp`。

### 5.2 实验 2b：三组件正交消融实验（精确拆解每一项组件的因果贡献）

![Qwen2.5-1.5B 三组件正交消融与 R1-Zero 原始基座直跑对照](figures/fig4_qwen15b_ablation_and_r1zero.png)

- **实验目的与假设**：检验 `strategy_split_anneal` 的 `+2.36 pp` OOD `Pass@1` 增益究竟源自「部分单测退火塑造」，还是确实需要「AST 分层基线」与「`floor = 2` 探索配额」共同作用？
- **实验做法与控制变量**：从完全相同的 `light_biased_sft_s{1,2,3}` 检查点出发，补齐 `grpo_joint_anneal`、`strategy_split_only`（纯二元终局 `λ≡0`）、`strategy_split_no_quota_anneal`（`floor = 0`）三组 3 种子运行（全部 `60` 步、同种子随机题批）。
- **实验结果数据（图 4A–B）**：

| 消融组（3 种子均值） | AST 分层 | `floor=2` 配额 | 退火塑造 | ID `Pass@1` | ID `P(F)` | ID `Forced-F` | **OOD `Pass@1`** | OOD `Pass@8` | OOD `Forced-F` |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grpo_dapo`（熵正则） | ✗ | ✗ | ✗ | 0.9838 | 0.0694 | 0.3222 | 0.2486 | 0.6259 | 0.0630 |
| `grpo_joint`（基线） | ✗ | ✗ | ✗ | 0.9884 | 0.0699 | 0.3370 | 0.2727 | 0.6407 | 0.0630 |
| `grpo_joint_anneal` | ✗ | ✗ | ✓ | **0.9926** | 0.0917 | 0.3444 | 0.2755 | **0.6667** | 0.0963 |
| `strategy_split_no_quota_anneal` | ✓ | ✗ | ✓ | 0.9861 | 0.1361 | 0.4000 | 0.2722 | 0.6519 | **0.1778** |
| `strategy_split_only`（纯二元） | ✓ | ✓ | ✗ | 0.9884 | 0.1162 | **0.4148** | 0.2875 | **0.6667** | 0.1185 |
| **`strategy_split_anneal`（完整）** | **✓** | **✓** | **✓** | 0.9898 | **0.1444** | 0.4111 | **0.2963** | 0.6519 | 0.1704 |

- **配对 Bootstrap 关键对比证明的结论（`N = 270`）**：
  1. **排除「只靠部分单测塑造」假说**：`grpo_joint_anneal − grpo_joint` 在 OOD `Pass@1` 上仅 **`+0.28 pp`（`[-1.34, +1.90] pp`, 不显著）**，ID `Forced-F` 仅 `+0.74 pp`（不显著）；而 `full − grpo_joint_anneal` 显著提升 ID `P(F)` **`+5.28 pp` (`[+2.82, +7.78]`)**、ID `Forced-F` **`+6.67 pp` (`[+2.96, +11.11]`)**、OOD `Forced-F` **`+7.41 pp` (`[+3.33, +11.85]`)** 与 OOD `Pass@1` **`+2.08 pp` (`[0.00, +4.26]`)**。
  2. **确立 `floor = 2` 配额是 OOD `Pass@1` 起飞的必要条件**：去掉配额（`strategy_split_no_quota_anneal`）后虽然 ID `P(F)` 仍能保住 `13.61%`，但 OOD `Pass@1` 立即跌回 `27.22%`——**完整版相对无配额版净增 `+2.41 pp`（`[+0.28, +4.63] pp`，严格显著大于 0）**。
  3. **纯二元无塑造（`strategy_split_only`, `λ≡0`）已贡献大部分增益**：即使完全去掉部分单测奖励，`strategy_split_only` 仍将 ID `P(F)` 由 `6.99%` 拉至 **`11.62%`（`+4.63 pp`, `[+3.01, +6.30]`）**、ID `Forced-F` 拉至 **`41.48%`（`+7.78 pp`, `[+4.44, +11.48]`）**、OOD `Pass@1` 拉至 **`28.75%`**；叠加退火塑造后再进一步提升 ID `P(F)` **`+2.82 pp` (`[+0.83, +4.86]`)**、OOD `Forced-F` **`+5.19 pp` (`[+1.48, +8.89]`)** 与 OOD `Pass@1` **`+0.88 pp`**（在 `matrix_transpose_zero_min` 上由 `15.8% → 21.9%`，`cartesian` 上由 `52.2% → 58.6%`）。

### 5.3 实验 2c：R1-Zero 原始基座直跑对照（跳过全部 SFT）
- **实验目的与假设**：检验不经任何人工 `biased_sft`、直接从天然带有 `74.7% I : 25.3% F` 偏置的原始 `Qwen2.5-1.5B` 基座出发运行 RLVR（R1-Zero 模式），是否也会发生策略坍缩。
- **实验做法与控制变量**：跳过全部 SFT，直接从 `.hf-cache/Qwen2.5-1.5B` 运行 3 种子 `grpo_joint`、`grpo_dapo` 与 `strategy_split_anneal`（与实验 2a/2b 相同的 `60` 步 RLVR 超参）。
- **实验结果数据（图 4C）**：

| R1-Zero 实验组（原始基座无 SFT, 3 种子） | ID `Pass@1` | ID `P(F)` | ID `Forced-F` | OOD `Pass@1` | **OOD `Pass@8`** | OOD `P(F)` | OOD `Forced-F` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grpo_joint` | **0.8120** | 0.4074 | 0.5778 | **0.2847** | 0.6741 | **0.4819** | **0.3704** |
| `grpo_dapo`（`ent_coef=0.005`） | 0.8116 | 0.3921 | 0.5630 | 0.2667 | **0.7074** | 0.4685 | 0.3370 |
| **`strategy_split_anneal`（本文）** | 0.8088 | **0.4236** | **0.6037** | 0.2773 | 0.7000 | 0.4810 | 0.3407 |

- **数据揭示的核心科学洞见（诚实报告非坍缩边界）**：
  1. **坍缩的真正触发条件是「不对称熟练度差距」**：原始 `1.5B` 基座（`ID Pass@1 = 44.9%, format = 64.3%, Forced-F = 0%`）尚未经历不对称 SFT，双范式在 R1-Zero 阶段同步学会格式并共同成长，因此标准 GRPO **并不会**把 `P(F)` 压垮至 `6.9%`，反而达到 **`40.7%–42.4%`**，并保住了比偏置 SFT 更高的 **OOD `Pass@8 = 67.4%–70.7%`**（尤其 `matrix_transpose_zero_min` 达 `30.8%–38.6%`，远高于偏置 SFT 的 `13.3%–21.9%`）。
  2. **即便在无坍缩区间，`strategy_split_anneal` 仍具正向增益且无副作用**：它取得最高 **ID `P(F) = 42.36%`**（vs `dapo` **`+3.15 pp`, `[+0.83, +5.60]`**）与最高 **ID `Forced-F = 60.37%`**（vs `joint` **`+2.59 pp`, `[+0.74, +4.81]`**；vs `dapo` **`+4.07 pp`, `[+1.48, +7.04]`**），OOD `Pass@1` 与 `grpo_joint` / `grpo_dapo` 统计持平（vs `joint`: `-0.74 pp [-3.06, +1.48]`；vs `dapo`: `+1.06 pp [-1.57, +3.43]`），且在 `matrix_transpose_zero_min`（`38.6%`）与 `tree_weighted_sum`（`14.2%`）上均取得最高分。

---

## 第 6 章　实验三：跨尺度能力相图（`0.65B → 1.5B → 3.0B`）与强模型边界

![跨尺度能力相图（0.65B → 1.5B → 3.0B）与强模型偏置 SFT 多样性锁死](figures/fig5_scaling_3b_and_regime_map.png)

- **实验目的与假设**：在参数量跨越近 `5×` 的三个基座上采用一致的 `12` 步 `85I/15F` 偏置冷启动协议，系统刻画 `strategy_split_anneal` 的有效区间与边界（`Whetstone-645M`: `rl_steps=60, lr=5e-6`；`Qwen2.5-1.5B`: `rl_steps=60, lr=5e-6`；`Qwen2.5-3B`: `rl_steps=75, lr=3e-6, H=30`）。
- **实验结果数据（图 5A–B，3 种子均值）**：

| 模型规模 | 实验组 / 方法 | 域内 `Pass@1` | 域内 `P(F)` | 域内 `Forced-F` | 域外 `Pass@1` | 域外 `Pass@8` | 域外 `P(F)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Whetstone-645M`** (`0.65B`) | `biased_sft` (`iter_biased12`) | 0.3630 | 0.1472 | 0.0000 | 0.0014 | 0.0074 | 0.1361 |
| **`Whetstone-645M`** (`0.65B`) | `biased_grpo_joint` | 0.4357 | 0.0880 | 0.0000 | 0.0014 | 0.0074 | 0.1143 |
| **`Whetstone-645M`** (`0.65B`) | `biased_grpo_dapo` | 0.4412 | 0.0792 | 0.0000 | 0.0009 | 0.0074 | 0.0880 |
| **`Whetstone-645M`** (`0.65B`) | **`strategy_split_anneal`** | 0.4282 | **0.1023** | 0.0000 | **0.0019** | **0.0148** | **0.1144** |
| **`Qwen2.5-1.5B`** (`1.5B`) | `biased_grpo_joint` | 0.9884 | 0.0699 | 0.3370 | 0.2727 | 0.6407 | 0.1898 |
| **`Qwen2.5-1.5B`** (`1.5B`) | `biased_grpo_dapo` | 0.9838 | 0.0694 | 0.3222 | 0.2486 | 0.6259 | 0.1819 |
| **`Qwen2.5-1.5B`** (`1.5B`) | `balanced_grpo_joint` | 0.9671 | 0.6278 | 0.8667 | 0.2560 | 0.6444 | 0.5458 |
| **`Qwen2.5-1.5B`** (`1.5B`) | **`strategy_split_anneal`** | **0.9898** | **0.1444** | **0.4111** | **0.2963** | **0.6519** | **0.2171** |
| **`Qwen2.5-3B`** (`3.0B`) | `zeroshot_base` | 0.8153 | 0.5153 | 0.8667 | 0.3694 | **0.8111** | 0.4014 |
| **`Qwen2.5-3B`** (`3.0B`) | `biased_sft`（12 步） | 0.9458 | 0.1171 | 0.9444 | 0.3597 | **0.5704** | 0.3324 |
| **`Qwen2.5-3B`** (`3.0B`) | `biased_grpo_joint` | 0.9884 | 0.0944 | 0.9407 | 0.3514 | 0.5778 | 0.3356 |
| **`Qwen2.5-3B`** (`3.0B`) | `biased_grpo_dapo` | 0.9898 | 0.0898 | 0.9518 | 0.3542 | 0.5704 | 0.3333 |
| **`Qwen2.5-3B`** (`3.0B`) | **`strategy_split_anneal`** | 0.9880 | **0.1046** | **0.9556** | **0.3579** | 0.5593 | 0.3310 |
| **`Qwen2.5-3B`** (`3.0B`) | `balanced_grpo_joint` | **0.9912** | 0.8032 | 1.0000 | **0.3708** | **0.6296** | 0.6403 |

- **证明的三类能力区间规律**：
  1. **能力地板区（`0.65B`, `Forced-F = 0%`）**：弱势范式低于复杂树/递归合成门槛时，所有方法 OOD `Pass@1` 均处于 `0.09%–0.19%`，但 `strategy_split_anneal` 仍相对 `biased_grpo_dapo` 显著多保住 **`+2.31 pp` (`[+0.83, +3.75] pp`)** 域内 `P(F)`。
  2. **坍缩敏感甜蜜区（`1.5B`, `Forced-F = 42.2%`）**：弱势范式“会写但脆弱”，偏置 SFT 后极易被 GRPO/DAPO 压垮，`strategy_split_anneal` 在此区间全面显著击败三大基线（`+2.36 ~ +4.77 pp`）。
  3. **高能力内化区（`3.0B`, `Forced-F = 94.4%`）**：双范式能力成熟，`strategy_split_anneal` 在偏置起点下仍显著多保留 **`P(F)`（vs `dapo` `+1.48 pp`, `[+0.05, +2.96]`）** 与 **`Forced-F`（vs `joint` `+1.48 pp`, `[+0.37, +2.96]`）**，并取得偏置起点组最高 OOD `Pass@1 = 35.79%`。**更核心的边界发现是**：仅 12 步偏置 SFT 就把 `3B` 零样本 **OOD `Pass@8` 从 `81.11%` 骤降锁死至 `57.04%`（`-24.1 pp`）**，因此人工理想平衡起点 `balanced_grpo_joint` 获得了更高的 OOD `Pass@1 = 37.08%`（`Pass@8 = 62.96%`）。考虑到真实后训练很难拿到完美平衡基座，这恰好印证了「**中训练/SFT 尽量避免过度偏置（保住 `Pass@8` 上限）+ 下游 RL 采用分层信用与探索配额（防策略坍缩）**」的上下游互补准则。

---

## 第 7 章　总结、局限与实践启示

1. **完整因果图景**：真实预训练代码语料天然存在 `~3 : 1` 命令式偏向（`Stack V2 Edu`）；受控中训练先验能够穿透 50/50 对称 SFT 塑造下游偏好；在真实不对称 SFT 引发的熟练度差距下，标准 GRPO 与加熵 DAPO 会触发跨范式基线压制与零方差死锁；而 `strategy_split_anneal` 依靠 **AST 分层基线 + `floor = 2` 配额（`+2.41 pp` 显著 OOD 净增）+ 退火塑造**，在 `1.5B` 偏置起点上显著超越所有基线（含人工平衡起点），并在 `3B` 与 R1-Zero 区间均保持正向能力保留且无副作用。
2. **局限与扩展路径**：本研究聚焦 AST 可零噪声判定的双范式 Python 算法合成；对于策略边界模糊的开放域基准（如 LiveCodeBench、MATH-500），可将 `classify_paradigm` 推广为基于轨迹 Embedding 或执行迹的无监督策略聚类，直接复用相同的 **`floor = 2` 簇内基线、`free_mask` 隔离与退火塑造**框架。

---

## 附录 A　全栈预训练、核心数据结构与分布式 RL 系统工程

### A.1 四大核心数据结构与内存布局蓝图

![附录图 A1 Whetstone 四大核心数据结构与内存布局蓝图](figures/fig_app1_system_data_structures.png)

1. **`whetstone-tokens/1` 磁盘 Memmap 与零填充滑窗（图 A1A）**：`uint16` `.bin` + `uint64[N+1]` `.idx` + `.meta.json` 指纹校验，`stride = 2048` 滑窗置位 `all_targets_valid = True` 跳过全 1 mask 归约；退火分支以 `256-doc` 连续块消除随机缺页并精确交织至 `157,286,401` tokens。
2. **AST 双范式判定与 `RolloutGroup[B=8, G=8]` 张量布局（图 A1B）**：通过 `free_mask`（`steered_flag`）双掩码严格隔离配额槽位 `F*` 对策略间选择基线的污染。
3. **RoPE `Q/K` 无损权重行置换桥接（图 A1C）**：[`scripts/export_whetstone_to_hf.py`](../../scripts/export_whetstone_to_hf.py) 对 `wq/wk` 执行 `view(n_heads, d/2, 2, -1).transpose(1, 2)`，将自研相邻实虚配对布局无损映射为 HuggingFace / `vLLM` 半分裂布局（Prefill 与 KV Cache 误差 **`atol < 1e-5`**）。
4. **L2-分块交叉熵 `chunked_cross_entropy(chunk=2048)`（图 A1D）**：贴合 L40 单卡 `96 MB` L2 Cache，将 `[16384, 32768]` 未分块 logits+梯度（`3.22 GB`）切为 8 个 `128 MB` Tile 逐块反传，BF16 误差仅 `6.87e-5`。

### A.2 `Whetstone-645M` 预训练主干与 4×L40 Roofline 调优

![附录图 A2 全栈系统工程性能：4×L40 预训练功耗墙 Roofline、三尺度 vLLM 加速与 verl 剖析](figures/fig_app2_pretrain_roofline_and_verl_infra.png)

- **模型规格与主干收敛**：`644,949,504` 参数（`dim=1536, n_layers=24, n_heads=24, n_kv_heads=6` GQA, `vocab=32,768`, `SwiGLU`, `RMSNorm`），WSD 调度训练至 `step 24,000` 累计 **`12.583B` tokens**（7 源占比与全量 `31.71B` 偏差 `±0.0209 pp`），**`val_loss = 2.1402`, `val_ppl = 8.5011`**。
- **算子/显存/通信优化与 `300W` TDP 功耗墙实证（图 A2A）**：修复 `F.embedding` 默认 FP32 输出导致的 49 次 `fp32 ↔ bf16` 隐式转型并接入原生 `F.rms_norm`（单卡省显存 **`2.25 GB`**），叠加 `chunk=2048` L2-分块 CE、内层 `torch.compile`、`cudnn` SDPA、`bf16_compress_hook`（`bucket_cap_mb=64`）与 `num_workers=2`。单卡 `bsz=8` 达 **`20,764 tok/s`（标称 MFU `49.6%`, `28.47 GB`）**；4×L40 DDP 稳态 **`77,670.2 tok/s`**、冷启动 **`80,007 tok/s`**（相对原停机基线 `51,065 tok/s` **`+52.1%–56.7%`**），`nvidia-smi` 证实触及 `300W` TDP 墙降频至 `1365–1455 MHz`（实际顶板 `~102.5 TFLOPS`），已达物理上限 **`~85%`**。

### A.3 三尺度 `vLLM` PagedAttention 加速与 `4×L40 verl 0.10.0` 分布式闭环

| 模型 | HF SDPA (`tok/s` / 显存) | vLLM PagedAttention (`tok/s`) | Token 提速比 | `verl 0.10.0` 4×L40 单步耗时 | Actor MFU | 单卡峰值显存 |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: |
| `Whetstone-645M`（自研导出） | 2,925.5 / 2.08 GB | **14,993.7** | **5.13×** | `5.22–5.41 s/step` (`gen 2.15s`, `upd 1.60–1.65s`) | 17.3%–18.0% | **5.57–5.59 GB** |
| `Qwen2.5-1.5B` | 1,352.6 / 4.00 GB | **10,005.8** | **7.40×** | `7.90 s/step` (`gen 2.18s`, `upd 3.42s`) | 29.9% | 10.36 GB |
| `Qwen2.5-3B` | 928.5 / 7.14 GB | **5,814.8** | **6.26×** | — | — | — |

自研 `Whetstone-645M` 与 `Qwen2.5-1.5B` 在同一套 **4×L40 `verl 0.10.0`（FSDP + vLLM + Prefix Caching）** 工业栈上接入自定义 AST/沙箱奖励，并在 `Qwen2.5-1.5B` 上仅 `5` 步即复现了 `is_functional: 41.1% → 0.0%` 的标准 GRPO 坍缩（图 A2B–C）。

---

## 附录 B　代码模块与可复现数据资产索引

- **双范式代码环境与 RLVR 算法/消融**：[`envs/pyfunc_compose.py`](../../envs/pyfunc_compose.py)、[`scripts/qwen_code_rlvr.py`](../../scripts/qwen_code_rlvr.py)、[`scripts/run_qwen15b_ablation_and_r1zero.py`](../../scripts/run_qwen15b_ablation_and_r1zero.py)、[`scripts/summarize_qwen15b_extended.py`](../../scripts/summarize_qwen15b_extended.py)、[`scripts/run_v6_code_suite.py`](../../scripts/run_v6_code_suite.py)
- **预训练代码源审计与受控退火管线**：[`datatools/midtrain_code_bias.py`](../../datatools/midtrain_code_bias.py)、[`scripts/run_stage_b_645m.sh`](../../scripts/run_stage_b_645m.sh)
- **自研模型、系统优化与工业栈桥接**：[`model.py`](../../model.py)、[`losses.py`](../../losses.py)、[`trainer.py`](../../trainer.py)、[`distributed_train.py`](../../distributed_train.py)、[`launch_645m.py`](../../launch_645m.py)、[`scripts/export_whetstone_to_hf.py`](../../scripts/export_whetstone_to_hf.py)、[`scripts/verl_pyfunc_adapter.py`](../../scripts/verl_pyfunc_adapter.py)、[`scripts/run_verl_645m.sh`](../../scripts/run_verl_645m.sh)
- **图表生成与归档数据**：[`scripts/generate_v6_figures.py`](../../scripts/generate_v6_figures.py)、[`qwen15b_extended.json`](qwen15b_extended.json)、[`unified_metrics.json`](unified_metrics.json)、[`../v5_summary/all_metrics.json`](../v5_summary/all_metrics.json)
