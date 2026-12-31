# Whetstone 研究与系统总报告
**双范式 RLVR 中的策略先验偏置、坍缩触发边界与定向干预研究：从语料因果起源、零人工 SFT 真值检验到全栈系统工程**

> [!IMPORTANT]
> 本报告将 Whetstone 严谨地定位为一项**「策略偏置触发边界研究（Regime Study）与定向干预算法」**——我们**不宣称**提出了一个在所有通用代码基准上无条件击败 GRPO/DAPO 的通用 SOTA，而是用完全可证伪的三组**零人工 SFT 真值检验**（含公开负结果）与一组受控机理消融，精确刻画了**RLVR 何时会抑制弱势策略、何时不会，以及定向算法 `strategy_split_anneal` 在哪里真正有效、在哪里无需启用**：
> - **第 1 章**：核心问题、全局适用边界相图（Regime Map）与主要发现；
> - **第 2 章**：核心算法 `strategy_split_anneal`（AST 分层基线、`floor = 2` 探索配额、`free_mask` 隔离、退火 `pass_fraction` 塑造与 $G=8$ 数值演算）；
> - **第 3 章**：双范式 Python 环境、真实基准管线、对比组辨析与统计规范；
> - **第 4 章（实验一）**：`Stack V2 Edu` 384k 文档审计与 `Whetstone-645M` 三分支等 Token 受控中训练（证明语料偏置穿透对称 SFT）；
> - **第 5 章（实验二，零人工 SFT 核心主证）**：官方 **`Qwen2.5-3B-Instruct`**（`pyfunc_compose_v5`, 15/15）、真实公开基准 **`MBPP (500) + HumanEval (164)`**（3 seeds，**诚实负结果：与 `grpo_dapo` 打平且两项略逊**）以及 **180 步长程 `R1-Zero`** 原始基座轨迹；
> - **第 6 章（实验三，受控机理消融）**：`Qwen2.5-1.5B` 偏置起点主对比（含 `light_bal_sft` 样本配平实为能力倒挂的自查勘误）、三组件正交消融与 60 步 `R1-Zero`；
> - **第 7 章（实验四）**：跨尺度能力相图（`0.65B → 1.5B → 3.0B`）与强模型偏置 SFT 多样性锁死；
> - **第 8 章**：工程选型准则、方法论自查与局限性；**附录 A/B**：全栈预训练、数据结构、`vLLM`/`verl 0.10.0` 系统工程与资产索引。
>
> 全部指标直接来源于 [`truth_tests_summary.json`](truth_tests_summary.json)、[`qwen15b_extended.json`](qwen15b_extended.json)、[`unified_metrics.json`](unified_metrics.json) 与 [`../v5_summary/all_metrics.json`](../v5_summary/all_metrics.json)，所有插图由 [`scripts/generate_v6_figures.py`](../../scripts/generate_v6_figures.py) 一键复现。

---

## 第 1 章　引言：RLVR 中的弱势策略抑制真的是普遍问题吗？

### 1.1 研究动机与科学诚实立场
基于规则或沙箱单元测试的可验证强化学习（**RLVR**，代表算法为 **GRPO** 及加熵变体 **DAPO**）已成为大模型代码与推理后训练的主流范式。一个直观却常被笼统宣传的假说是：“GRPO 会把采样概率压向单一多数派范式，摧毁解题多样性并伤害未见组合泛化（OOD）。”

在项目迭代中，我们主动反问自己：**这一现象是不是只在人工制造的 `biased SFT` 之后才出现？如果不做人工偏置 SFT、直接从原始 Base 或官方 Instruct 模型跑 RLVR，问题还存在吗？** 为此，我们系统执行了三项零人工 SFT 真值检验，得到了比“全面碾压”更有价值的科学结论——**弱势策略抑制并非无条件发生，而是受制于清晰的「先验不对称度 × 双范式可解性 × 熟练度差距」阈值。**

### 1.2 核心结论速览：四类 RLVR 策略先验相图（Regime Map）

| 实验场景与起点 | 人工 SFT？ | 零样本 `I : F` 先验 | 标准 `GRPO / DAPO` 表现 | `strategy_split_anneal` 相对结论 |
| :--- | :---: | :---: | :--- | :--- |
| **均衡原始基座 `R1-Zero`**（`1.5B`, 60 & 180 步） | ✗ | `38.6% : 25.3%`（有效 `58:42`） | **不坍缩**：180 步后 ID `P(F)=31.3%`、OOD `P(F)=42.2%` | 无需救偏；60 步下仍多升 ID `Forced-F` **`+2.59 ~ +4.07 pp *`** |
| **真实基准 `MBPP → HumanEval`**（官方 `3B-Instruct`, 3 seeds） | ✗ | `29.4% : 62.7%`（直线题混入 `F`） | **不坍缩**：`grpo_dapo` 达最高 `MBPP p1=53.46%`、`both_IF=16.53%` | **诚实负结果**：与 `dapo` 打平（`p1 -0.20 pp` NS），`both_IF -1.73 pp *`、`HE FI -2.44 pp *` |
| **官方 `Qwen2.5-3B-Instruct`**（`pyfunc_compose_v5`, 3 seeds） | **✗** | **`74.7% : 24.7%`**（双解可做） | **高方差/压制**：ID `P(F)=27.6%±9.8% / 31.3%±13.2%`，`FF=64–66%` | **显著有效**：ID `P(F)` **`+14.4~+18.0 pp *`**（方差降 2–3×）、`FF +6.7~+8.9 pp *`、OOD `P(F) +2.7~+3.7 pp *`（`OOD p1 +1.76 pp` 边缘） |
| **受控不对称 SFT**（`1.5B`, 3 seeds, 消融） | ✓ (`85:15`) | `77.0% : 22.6%`（能力不对称） | **严重坍缩**：ID `P(F)` 跌至 `6.9%–7.0%` | **显著全面胜出**：OOD `p1=29.63%`（vs `joint +2.36 pp *` / vs `dapo +4.77 pp *` / vs `no_quota +2.41 pp *`） |

### 1.3 本文的四项具体贡献
1. **先验因果溯源（第 4 章）**：审计 `Stack V2 Edu` **`384,000` 篇**文档证实天然纯命令式:函数式比为 **`77.88% : 22.12%`（文档级）/ `74.03% : 25.98%`（函数级）**；在自研 `Whetstone-645M` 三分支等 Token 受控退火分支（`157.29M` tokens/分支，`val_ppl` 极差 `< 0.03`）上，即使经完全相同的 10 步 50/50 对称 SFT，仍留存 **`+27.46 pp` ID / `+37.23 pp` OOD** 的 `P(F)` 偏移。
2. **零人工 SFT 真实模型验证与公开证伪边界（第 5 章）**：在**零人工 SFT 的官方 `Qwen2.5-3B-Instruct`** 上证明 `strategy_split_anneal` 可显著恢复弱势范式、提高受迫能力并降低 2–3 倍 seed 方差；同时公开报告 `MBPP/HumanEval`（3 seeds, `N=1500/492`）上未胜过 `grpo_dapo` 以及 180 步 `R1-Zero` 不发生坍缩的边界结果与根因。
3. **三组件正交消融与样本配平误区审计（第 6 章）**：在 `Qwen2.5-1.5B` 上证明仅加退火塑造（`grpo_joint_anneal`）无效（`+0.28 pp` NS），**`floor = 2` 探索配额**贡献了 `+2.41 pp *` 的独立 OOD 净增；同时自查揭露 `light_bal_sft`（按样本条数 50/50）实为 **`FI=18.9% vs FF=94.1%`（`-75.2 pp`）的能力倒挂**，纠正了早期对“平衡起点”的解读。
4. **跨尺度能力相图与全栈系统闭环（第 7 章与附录 A）**：刻画 `0.65B` 地板区 → `1.5B` 坍缩敏感区 → `3.0B` 偏置 SFT 多样性锁死区（12 步偏置 SFT 使 `OOD Pass@8` 从 `81.1% → 57.0%`）；并交付 4×L40 `77.7k–80.0k tok/s` 预训练主干、无损 RoPE 导出与 `vLLM`/`verl 0.10.0` 分布式 RL 栈。

---

## 第 2 章　核心算法：`strategy_split_anneal`

本章完整阐释 [`scripts/qwen_code_rlvr.py`](../../scripts/qwen_code_rlvr.py)（及对称泛化到真实基准的 [`scripts/real_mbpp_rlvr.py`](../../scripts/real_mbpp_rlvr.py)）中的三组件算法 `strategy_split_anneal`。

![strategy_split_anneal 核心算法机理与稀缺范式配额 (floor = 2) 全解](figures/fig1_strategy_split_anneal_mechanism.png)

### 2.1 标准 GRPO 与加熵 DAPO 为何在强偏置双范式任务下失效？
设题目 $x$ 存在两种等价但结构截然不同的实现范式 $z \in \{I, F\}$：$I$（Imperative）使用显式 `for/while` 循环；$F$（Functional/Declarative）使用推导式、`map/filter/zip`、递归或纯声明式表达式。标准 GRPO 对同题采样的 $G$ 条轨迹 $\{y_1, \dots, y_G\}$ 依据二元终局奖励 $r_g^{\text{term}} \in \{0, 1\}$ 计算混合基线优势：

$$
\hat{A}_g^{\text{GRPO}} = \frac{r_g^{\text{term}} - \mu}{\sigma_{\text{term}} + \epsilon}, \qquad \mu = \frac{1}{G}\sum_{g=1}^G r_g^{\text{term}}
$$

当先验显著偏斜 $\pi(I) \gg \pi(F)$ 且熟练度不对称 $\bar{r}_I > \bar{r}_F$ 时，会出现双重压制：
1. **跨范式混合基线压制**：$\mu$ 被多数派 $I$ 拉高。未满分的稀缺 `F` 样本即使已通过 `5/8` 单测，也会获得强负优势，同时惩罚「选择 `F`」与「`F` 内部写对的逻辑」。
2. **零方差吸收态**：当 $\pi_\theta(F) < 1/G$ 时常出现 `n_F = 0`；即便偶现 `n_F = 1`，单样本与自身均值之差恒为 `0`，**范式内执行改进梯度归零**。DAPO 的 Token 级熵正则（`ent_coef = 0.005`）主要在局部词汇/格式上增熵，在温和偏斜（如 MBPP `29:63`）下足以维持探索，但在强偏斜或高熟练度差下仍易出现高方差或弱势范式压制。

### 2.2 为什么探索配额下限是 `floor = 2`？
将「选范式」与「范式内代码质量」解耦后，范式内优势取决于 $r_g^{\text{exec}} - \bar{r}_z^{\text{exec}}$：
- $n_F = 0$：无可更新的 $F$ 轨迹；
- $n_F = 1$：唯一轨迹与自身均值相减恒为 `0`，无执行对比信号；
- $n_F \ge 2$：组内同范式池**至少有一对轨迹**可零和比较优劣，故 **`floor = 2` 是范式内方差严格非零的最小下限**。

### 2.3 三步正交解耦闭环与 `free_mask` 隔离
1. **自由采样与缺口诊断**：在中性提示词 $x_{\text{free}}$ 下采样 $G = 8$ 条代码，由确定性 `ast.parse` 分类器判定 $(n_I, n_F)$。若某范式计数不足 `2`，选取组尾多余多数派槽位补足缺口（[`real_mbpp_rlvr.py`](../../scripts/real_mbpp_rlvr.py) 中进一步保证对 `I`、`F` 同时对称保护 `protected = f_idxs[:2] | i_idxs[:2]`）。
2. **受控重采样与中性提示重包装（Re-wrapping）**：对替换槽位用目标风格提示词 $x_{\text{steer}}$ 生成 $y^*$ 并执行沙箱评分，随后**丢弃风格前缀 $x_{\text{steer}}$，将 $y^*$ 重新拼接回中性前缀 $(x_{\text{free}}, y^*)$**，并置 `steered_flag = True`（`free_mask = False`）。
3. **`free_mask` 基线隔离与双通道优势**：仅在纯自由采样集合 $\mathcal{F}_{\text{free}} = \{g \mid \text{steered\_flag}[g] = \text{False}\}$ 上统计自由终局均值 $\bar{r}^{\text{free}}$ 与范式自由均值 $\bar{r}_z^{\text{free}}$：

$$
\hat{A}_g = \begin{cases}
0.5 \cdot \dfrac{\bar{r}_{z_g}^{\text{free}} - \bar{r}^{\text{free}}}{\sigma_{\text{term}} + \epsilon} \;+\; \dfrac{r_g^{\text{exec}} - \bar{r}_{z_g}^{\text{exec}}}{\sigma_{\text{exec}} + \epsilon}, & \text{if } \text{steered\_flag}[g] = \text{False} \;\text{（自由槽位）} \\[12pt]
\dfrac{r_g^{\text{exec}} - \bar{r}_{z_g}^{\text{exec}}}{\sigma_{\text{exec}} + \epsilon} \;+\; 0.5 \cdot \max\!\left(0,\; \dfrac{r_g^{\text{term}} - \bar{r}^{\text{free}}}{\sigma_{\text{term}} + \epsilon}\right), & \text{if } \text{steered\_flag}[g] = \text{True} \;\text{（配额槽位）}
\end{cases}
$$

### 2.4 线性退火可验证子步塑造与伪代码
仅在前 $H$ 步（`1.5B`: `H=25/60`；`3B`: `H=30/75`；`3B-Instruct`: `H=32/80`；`MBPP`: `H=24/60`）向**执行奖励** $r_g^{\text{exec}}$ 注入沙箱单测通过比例 `pass_fraction` $\in [0, 1]$：

$$
r_g^{\text{exec}}(t) = r_g^{\text{term}} + \lambda(t)\cdot \text{pass\_fraction}_g, \qquad \lambda(t) = \begin{cases}
\lambda_0 \left(1 - \dfrac{t - 1}{H}\right), & 1 \le t \le H \\
0, & t > H
\end{cases}
$$

$t > H$ 后严格退回 100% 纯二元终局验证 RLVR。

```text
# Algorithm: strategy_split_anneal (G=8, floor=2, lam_0=0.5)
for step t = 1 .. T:
    lam = lam_0 * (1 - (t - 1) / H) if t <= H else 0.0
    for each prompt x_free in batch:
        rollouts = sample(policy, x_free, G=8)
        grades   = [ast_and_sandbox_eval(y, x_free) for y in rollouts]
        steered  = [False] * 8

        # Symmetric rare-strategy quota replenishment (floor = 2)
        if count(F) < 2 or count(I) < 2:
            for rare in [F, I] with count(rare) < 2:
                for idx in tail_slots_not_protected(k=2 - count(rare)):
                    y_star = sample(policy, x_steer(rare), n=1)
                    rollouts[idx] = (x_free, y_star)   # re-wrap under x_free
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
                adv[j] = (within_j + 0.5 * max(0.0, (term_r[j] - free_mu) / (std(term_r) + eps))
                          if steered[j] else 0.5 * between_z + within_j)
    update_policy_sequence_mean_grpo(rollouts, adv)
```

### 2.5 单组 $G=8$ 逐步数值演算对照表（$t=1, \lambda=0.5$）
自由采样得 5 条满分 `I`、1 条 `2/8` `I`、1 条 `5/8` 稀缺 `F`、1 条 `0/8` `I`；触发 `floor = 2` 将 `g=8` 替换为 `6/8` 的受控 `F*`（重包装回 $x_{\text{free}}$）。此时 `mu_std = 0.625`, `sd_std = 0.484`, `free_mean = 5/7 = 0.714`, `exec_sd = 0.599`：

| 槽位 | 自由范式 | 配额后范式 & `free_mask` | 单测通过 (`pass_frac`) | `term_r` | `exec_r` | 标准 GRPO $\hat{A}_g$ | `between` 项 | `within` 项 | **`strategy_split_anneal` $\hat{A}_g$** |
| :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `g=1..5` | `I` | `I` (`True`) | `8/8` (`1.000`) | `1.0` | `1.500` | `+0.775` | `+0.123` | `+0.383` | **`+0.506`** |
| `g=6` | `I` | `I` (`True`) | `2/8` (`0.250`) | `0.0` | `0.125` | `-1.291` | `+0.123` | `-1.914` | **`-1.791`** |
| `g=7` | `F` | `F` (`True`) | `5/8` (`0.625`) | `0.0` | `0.313` | **`-1.291`** | `-0.738` | **`-0.052`** | **`-0.790`** |
| `g=8` | `I` (替换) | **`F*` (`False`)** | `6/8` (`0.750`) | `0.0` | `0.375` | `-1.291` (原 `0/8` `I`) | **`0.000`** | **`+0.052`** | **`+0.052`** |

---

## 第 3 章　实验体系、对比组辨析与统计规范

### 3.1 两套互补的代码验证基准
1. **受控双范式算法合成 `pyfunc_compose_v5`（[`envs/pyfunc_compose.py`](../../envs/pyfunc_compose.py)）**：每道题**保证存在纯 `I` 与纯 `F` 两种等价正解**，由确定性 `ast.parse` 分类器零噪声判定 `I` / `F` / `mixed` / `invalid`，每题配备 8 个沙箱 I/O 单元测试。域内包含 **10 个序列/字符串函数族**，域外 OOD 严格隔离为 **6 个未见复合结构族**（`nested_flatten_divisible`、`nested_depth_weighted_sum`、`tree_weighted_sum`、`tree_leaf_values`、`matrix_transpose_zero_min`、`cartesian_divisible_sums`）。
2. **真实公开代码基准 `MBPP → HumanEval`（[`scripts/real_mbpp_rlvr.py`](../../scripts/real_mbpp_rlvr.py)、[`scripts/eval_mbpp_vllm.py`](../../scripts/eval_mbpp_vllm.py)）**：直接使用 `google-research-datasets/mbpp`（`full`）训练集 **`374` 题**做在线 RLVR，在留出 **`MBPP test (500)`** 与完全 OOD **`HumanEval (164)`** 上通过 `vLLM`（`max_new_tokens=384, temperature=0.8, draws=8`）评测。AST 分类器将含循环且无推导/递归的函数标为 `I`，不含循环的标为 `F`（**注意：直线型函数如 `return a+b` 会被归入 `F`，这是第 5.2 节根因分析的关键**）。

### 3.2 实验对比组（Experimental Arms）辨析表

| 实验组 | 起始模型 / 冷启动 | AST 分层 | `floor=2` & `free_mask` | 退火 `pass_frac` | Token 熵正则 | 控制变量目的 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `zeroshot` | 官方 Base / Instruct（无 SFT/RL） | — | — | — | — | 测天然 `I:F` 偏好与 `Pass@8` 上限 |
| `grpo_joint` | 同起点 | ✗ | ✗ | ✗ | ✗ | 标准全组混合基线 GRPO |
| `grpo_dapo` | 同起点 | ✗ | ✗ | ✗ | ✓ (`0.005`) | 检验 Token 级熵正则基线 |
| `grpo_joint_anneal` | 同起点 | ✗ | ✗ | ✓ | ✗ | **消融**：隔离仅加部分单测塑造 |
| `strategy_split_only` | 同起点 | ✓ | ✓ | ✗ (`λ≡0`) | ✗ | **消融**：纯二元无塑造的分层+配额 |
| `strategy_split_no_quota_anneal` | 同起点 | ✓ | ✗ (`floor=0`) | ✓ | ✗ | **消融**：隔离 `floor=2` 探索配额 |
| **`strategy_split_anneal`**（本文） | 同起点 | **✓** | **✓** | **✓** | ✗ | **完整三组件方法** |
| `balanced_grpo_joint` | `50/50` 样本 SFT（反事实） | ✗ | ✗ | ✗ | ✗ | 对比人工平衡起点（第 6.1 节附倒挂勘误） |

### 3.3 核心指标与统计检验规范
- **`Pass@1` / `Pass@8`**：温度 `0.8` 下每题 `8` 抽的平均全测通过率与无偏至少一次通过估计。
- **`P(F)` / `P(I)`**：中性提示词下自由生成代码被 AST 判为纯 `F` / 纯 `I` 的占比（反映自主选择意愿）。
- **`Forced-F` / `Forced-I`**：受控提示词**强制**写目标范式时，既符合目标 AST 又全过单测的贪心成功率（反映潜在执行能力）。
- **`both_IF`（真实基准）**：同一题 `8` 次采样中**同时**存在通过全部测试的纯 `I` 与纯 `F` 解的比例。
- **统计检验**：所有核心结论均基于 **3 个独立随机种子**的配对题-种子差值 Bootstrap 95% 置信区间（`pyfunc`: `N=270`；`MBPP`: `N=1500`；`HumanEval`: `N=492`；`*` 表示 95% CI 不包含 `0`）。

---

## 第 4 章　实验一：预训练/中训练范式偏置的起源与对称 SFT 穿透效应

![预训练代码源 AST 普查与 Whetstone-645M 三分支等量受控退火因果证明](figures/fig2_corpus_origin_and_causal_prior.png)

### 4.1 `Stack V2 Edu` 384k 真实语料天然分布审计
通过 [`datatools/midtrain_code_bias.py`](../../datatools/midtrain_code_bias.py) 流式扫描 `Stack V2 Edu` 前 **`384,000` 篇**文档并执行评测族去污染拦截（`blocked_docs = 783`），解析 **`182,754` 篇**有效 Python AST 文档，获得纯范式文档 **`74,627` 篇**（`I`: `58,119`, `F`: `16,508`）与纯范式函数 **`212,203` 个**（`I`: `157,084`, `F`: `55,119`）。天然占比为：**文档级 `77.88% I : 22.12% F`、函数级 `74.03% I : 25.98% F`**，与 `Qwen2.5-1.5B` 零样本 Dev（`P(F)=25.28%`）及官方 **`Qwen2.5-3B-Instruct` 零样本 Dev（`I=74.72% : F=24.72%`）**高度吻合。

### 4.2 `Whetstone-645M` 三分支等 Token 受控中训练与对称 SFT 穿透
从自研 `Whetstone-645M` 预训练主干 `step 24,000`（`12.583B` tokens, `val_ppl = 8.5011`；系统详情见附录 A）分叉三条精确 **`157,286,401` tokens** 的退火分支：`50%` 共享自然语料回放 + `35%` 真实纯 AST 代码 + `15%` 去重双语原语，仅改变代码 `I:F` 配比。退火后对三分支施加**完全相同的 10 步 50/50 对称 SFT（3 seeds）**：

| `Whetstone-645M` 退火分支 | 中训练代码配比 (`I:F`) | 通用 `val_ppl` | 零样本格式率 (ID/OOD) | **对称 50/50 SFT 后 ID `P(F)`** | **对称 50/50 SFT 后 OOD `P(F)`** |
| :--- | :---: | ---: | :---: | ---: | ---: |
| `iter_bias` | `90% : 10%` | 8.6498 | 99.86% / 99.44% | **67.73%** | **55.32% ± 3.26%** |
| `bal` | `50% : 50%` | 8.6452 | 96.94% / 96.81% | **89.03%** | **80.74% ± 1.19%** |
| `func_bias` | `10% : 90%` | 8.6746 | 97.92% / 96.81% | **95.19%** | **92.55% ± 1.78%** |

**结论**：三分支通用 `val_ppl` 极差 `< 0.03`（排除通用能力差异），但仍产生 **`+27.46 pp` ID / `+37.23 pp` OOD** 的纯中训练配比因果偏移——证实预训练/中训练注入的策略先验会穿透短对称 SFT，真实后训练无法假定一个无偏基座。

---

## 第 5 章　实验二（核心主证）：零人工 SFT 三大真值检验

本章所有实验**完全跳过任何人工构造的 SFT**，直接检验 `strategy_split_anneal` 在官方指令模型、真实公开基准与长程 `R1-Zero` 原始基座上的真实表现与边界。

![零人工 SFT 三大真值检验：官方 Qwen2.5-3B-Instruct、真实 MBPP/HumanEval 与长程 R1-Zero](figures/fig6_truth_tests_inst_and_mbpp.png)

### 5.1 真值检验一：官方 `Qwen2.5-3B-Instruct`（`pyfunc_compose_v5`, 15/15）
超参：`rl_steps = 80, lr = 3e-6, batch_size = 8, G = 8, floor = 2, λ₀ = 0.5, H = 32, max_new_tokens = 180`（3 seeds × 5 方法，5,000 次配对 Bootstrap）。零样本基线天然偏斜为 **`74.72% I : 24.72% F`**（ID `p1=82.50%, p8=93.33%`, `both_IF=40/90`；OOD `p1=50.28%, p8=77.78%, I=25.00%, F=34.72%, mixed=40.28%`）。

| 方法（3 seeds，无人工 SFT） | ID `Pass@1` | ID `P(F)` ± SD | ID `FI` | ID `FF` | OOD `Pass@1` ± SD | OOD `Pass@8` | OOD `P(F)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grpo_joint` | **98.57%** | 27.64% ± 9.81% | **86.30%** | 66.30% | 50.60% ± 0.45% | **81.85%** | 27.87% |
| `grpo_dapo`（`ent=0.005`） | 97.87% | 31.25% ± 13.20% | 85.56% | 64.07% | 50.60% ± 1.04% | 80.37% | 28.80% |
| `grpo_joint_anneal` | 98.10% | 31.53% ± 12.01% | 85.93% | 64.44% | 51.30% ± 1.56% | 81.11% | 30.19% |
| `strategy_split_only`（`λ≡0`） | 97.31% | 41.16% ± 3.89% | 85.19% | **74.07%** | 50.93% ± 1.26% | 75.56% | 30.79% |
| **`strategy_split_anneal`** | 97.27% | **45.65% ± 4.42%** | 85.93% | 72.96% | **52.36% ± 1.23%** | 80.74% | **31.53%** |

- **显著机制收益（`N=270` 95% CI，图 3B）**：
  - **vs `grpo_joint`**：ID `P(F)` **`+18.01 pp [+15.42, +20.69] *`**（seed SD 从 `9.81%` 压至 `4.42%`），ID `Forced-F` **`+6.67 pp [+3.33, +10.37] *`**（`Forced-I -0.37 pp` 无损），OOD `P(F)` **`+3.66 pp [+1.85, +5.56] *`**。
  - **vs `grpo_dapo`**：ID `P(F)` **`+14.40 pp [+11.62, +17.32] *`**（方差降为 **1/3**），ID `Forced-F` **`+8.89 pp [+5.18, +12.59] *`**，OOD `P(F)` **`+2.73 pp [+0.83, +4.68] *`**，且 ID `Pass@1` 无显著下降（`-0.60 pp [-1.62, +0.37]`）。
  - **干净组件消融**：`grpo_joint_anneal` 相对 `grpo_joint` 仍保持高方差（`±12.0%`）且反而降低 `OOD Forced-F`（`-2.59 pp *`）；单用 `strategy_split_only` 会显著压低 `OOD Pass@8`（vs `joint` **`-6.30 pp [-11.85, -0.74] *`**），而加上退火塑形 `λ` 后显著拉回 **`+5.18 pp [+0.37, +10.00] *`** 并再抬高 ID `P(F)` **`+4.49 pp *`**。
- **诚实权衡与 OOD 分族拆解**：
  - `OOD Pass@1` 为 **`+1.76 pp`**（vs `joint`: `[-0.28, +3.84]`；vs `dapo`: `[-0.18, +3.70]`），**属正向边缘信号，不宣称显著过 0**；ID `Pass@1` 相对 `grpo_joint` 略降 **`-1.30 pp [-2.45, -0.28] *`**（`97.27%` vs `98.57%`）。
  - 分族 `Pass@1`（3 种子均值）：`tree_leaf_values` **翻倍**（`joint 11.4% / dapo 15.0% → ssa 24.2%, split_only 26.9%`），`matrix_transpose_zero_min` 提升（`66.4% / 67.5% → 73.3%`），`cartesian_divisible_sums` 饱和（`100%`），`nested_flatten_divisible` 稳定（`97.2%` vs `98.3%`）；代价是 `tree_weighted_sum`（`16.1% → 12.2%`）与 `nested_depth_weighted_sum`（`11.4% → 7.2%`，其中 `split_only` 曾跌至 `3.1%`，被退火 `λ` 救回）。

### 5.2 真值检验二（诚实负结果）：真实公开基准 `MBPP (500) + HumanEval (164)`
在官方 `Qwen2.5-3B-Instruct` 上直接训练 `mbpp/train (374)`（`rl_steps=60, lr=3e-6, H=24`），经 `vLLM`（`max_new_tokens=384, draws=8`）评测留出 **`MBPP test (500)`** 与 **`HumanEval (164)`**。零样本天然呈现 **反向 `I:F` 偏斜**（MBPP: `I=29.4% vs F=62.7%`, `FI_all=49.6% vs FF_all=49.8%`；HumanEval: `I=36.4% vs F=50.8%`, `FI_all=67.7% vs FF_all=57.3%`）：

| 方法（官方 `3B-Instruct`） | MBPP `p1` | MBPP `p8` | MBPP `I` | MBPP `both_IF` | MBPP `FI`/`FF` | HE `p1` | HE `p8` | HE `I` | HE `both_IF` | HE `FI`/`FF` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zeroshot` | 52.65% | 72.00% | 29.40% | 15.00% | 42.8% / 45.8% | 65.78% | 86.59% | 36.36% | 11.58% | 56.1% / 50.6% |
| `grpo_joint` (3 seeds) | 52.98% | 72.27% | 30.77% | 14.40% | 42.3% / 46.0% | 66.34% | **86.99%** | 36.71% | 10.37% | 54.7% / 47.8% |
| **`grpo_dapo`** (3 seeds) | **53.46%** | **73.20%** | **31.15%** | **16.53%** | **42.9%** / **46.7%** | 66.62% | 86.59% | 36.79% | **11.38%** | **55.9%** / **47.8%** |
| `strategy_split_anneal` (3 seeds) | 53.26% | 72.13% | 30.85% | 14.80% | 42.7% / 46.3% | **67.05%** | 86.59% | **36.99%** | **11.38%** | 53.5% / 47.6% |
| *`strategy_split_only` (1 seed)* | *53.28%* | *71.60%* | *29.95%* | *13.00%* | *43.6% / 45.8%* | *67.61%* | *87.81%* | *36.20%* | *9.76%* | *54.9% / 46.3%* |

3-seed 配对 Bootstrap（`MBPP N=1500`，`HumanEval N=492`）：
- **`strategy_split_anneal − grpo_joint`**：全部指标置信区间跨 0（`MBPP p1 +0.27 pp [-0.36, +0.88]`，`HE p1 +0.71 pp [-0.20, +1.65]`，`MBPP I +0.08 pp`）。
- **`strategy_split_anneal − grpo_dapo`**：`MBPP p1 -0.20 pp [-0.83, +0.41]`（NS），`HE p1 +0.43 pp [-0.41, +1.32]`（NS）；**两项显著劣于 `grpo_dapo`：`MBPP both_IF -1.73 pp [-3.13, -0.33] *`、`HumanEval Forced-I -2.44 pp [-4.27, -0.61] *`**。

> **根因剖析（为何真实 MBPP 上未能胜过 `grpo_dapo`）**：
> 1. **单种子波动证伪**：Seed 1 时 `ssa` 曾看似领先 `grpo_joint` `+1.40 pp *`，跑满 3 seeds 后完全收敛为统计打平，证明小幅度真实基准**必须跑满多种子**。
> 2. **前提失配（直线题误触发配额）**：MBPP 大量题目为单行直线/内置函数表达式，无循环 AST 被归为 `F`，但并不存在自然的 `for/while` 替代解法；强行执行 `floor = 2` 的 `I` 配额反而注入了无效重写噪声。
> 3. **偏斜度温和 + 训练信号小**：`I:F ≈ 29:63`（约 1:2）尚未进入极端塌缩区，且仅 `374` 题、`60` 步下所有 RL 方法相对零样本只动了 `+0.3 ~ +0.8 pp`——此时 **`grpo_dapo` 的熵正则已足以维持双范式探索与覆盖**。

### 5.3 真值检验三：长程 `R1-Zero`（原始 `Qwen2.5-1.5B` Base，无 SFT，180 步 `grpo_joint`）
为排除“60 步太短没来得及坍缩”的质疑，将原始 `Qwen2.5-1.5B` Base 的无 SFT `grpo_joint` 拉长 **3 倍至 180 步**（训练集正确率在 steps 160–180 达 `95.3%–100%`）：

| 训练步数 | ID `Pass@1` | ID `P(F)` | ID `FI` / `FF` | OOD `Pass@1` | OOD `Pass@8` | OOD `P(F)` |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| step 0（`base_zeroshot`） | 44.86% | 25.28% | 5.6% / 0.0% | 15.42% | 64.44% | 28.33% |
| step 60 | 86.39% | 33.89% | 60.0% / 52.2% | 34.17% | 65.56% | 45.28% |
| step 120 | 87.50% | 31.39% | 60.0% / 46.7% | 32.78% | 65.56% | 40.00% |
| step 180 | **88.47%** | **31.25%** | 60.0% / 47.8% | 32.64% | **78.89%** | **42.22%** |

**结论**：从天然均衡基座（有效 `58:42`）出发时，**即使训练 180 步至域内饱和，标准 `grpo_joint` 也不会触发弱势范式坍缩**（对比人工偏置 SFT→GRPO 的 `6.99%`）。

---

## 第 6 章　实验三（受控机理消融）：`Qwen2.5-1.5B` 偏置起点、组件拆解与 `light_bal_sft` 勘误

本章保留 `Qwen2.5-1.5B`（`rl_steps = 60, lr = 5e-6, batch_size = 8, G = 8, floor = 2, λ₀ = 0.5, H = 25, 3 seeds`）作为**受控机理实验室**：由于官方 `3B-Instruct` 零人工 SFT 上已经复现了强偏斜收益，本章节重点在于**拆解三个组件各自的因果贡献**并**诚实纠正早期 `balanced_sft` 的混淆**。

### 6.1 偏置起点主对比与 `light_bal_sft` 能力倒挂勘误

![Qwen2.5-1.5B 受控偏置起点主对比与 OOD 互补机理（含 balanced_sft 倒挂说明，3 seeds）](figures/fig3_qwen15b_main_and_ood_families.png)

| 实验组（`Qwen2.5-1.5B`, 3 种子均值） | ID `Pass@1` | ID `P(F)` | ID `FI` / `FF` | **OOD `Pass@1`** | OOD `Pass@8` | OOD `P(F)` | OOD `Forced-F` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zeroshot_base`（无 SFT/RL） | 0.4486 | 0.2528 | 0.0556 / 0.0000 | 0.1542 | 0.6444 | 0.2833 | 0.0000 |
| `biased_sft`（12 步 `85I/15F`） | 0.8894 | 0.2264 | 0.7556 / **0.5518** | 0.2051 | 0.5926 | 0.2884 | 0.2556 |
| `light_bal_sft`（12 步 `50I/50F` 条数） | 0.8769 | **0.6866** | **0.1889 / 0.9407** | 0.2032 | 0.6185 | 0.6389 | 0.1926 |
| `biased_grpo_joint` | 0.9884 | 0.0699 | — / 0.3370 | 0.2727 | 0.6407 | 0.1898 | 0.0630 |
| `biased_grpo_dapo`（`ent=0.005`） | 0.9838 | 0.0694 | — / 0.3222 | 0.2486 | 0.6259 | 0.1819 | 0.0630 |
| `balanced_grpo_joint`（接 `light_bal_sft`） | 0.9671 | 0.6278 | 0.4556 / 0.8667 | 0.2560 | 0.6444 | 0.5458 | 0.2556 |
| **`strategy_split_anneal`（接 `biased_sft`）** | **0.9898** | **0.1444** | **0.9407 / 0.4111** | **0.2963** | **0.6519** | **0.2171** | **0.1704** |

> [!WARNING]
> **自我审计勘误（科学诚信说明）**：
> 1. 早期报告曾误将 `1.5B` `biased_sft` 的 ID `Forced-F` 写成 `0.4222`（实为 `3B zeroshot` 的 OOD `Forced-F`）；查对 [`all_metrics.json`](../v5_summary/all_metrics.json) 后修正为真实 3 种子均值 **`0.5518`（`55.2%`）**。
> 2. 更关键的是，**`1.5B` 的 `light_bal_sft`（按样本条数 50/50 配平）实际上并非能力平衡起点**：由于一行列表推导式比多行循环在 12 步短 SFT 中拟合快得多，`light_bal_sft` 的实际能力为 **`Forced-I = 18.89%` vs `Forced-F = 94.07%`（`-75.18 pp` 倒挂向 `F`！）**。这正是 `balanced_grpo_joint` 在循环栈优势族 `nested_flatten_divisible` 上暴跌至 `35.83%`（vs `biased_grpo_joint` `71.94%`, `strategy_split_anneal` `69.72%`）、从而在总体 OOD `Pass@1` 上输给本文算法 **`-4.03 pp`** 的真实原因——**也反证了“想靠简单按条数配平 SFT 来拿到真正能力均衡基座，在实践中极易失衡”。**

偏置起点配对 Bootstrap（`N=270`）：`strategy_split_anneal` OOD `Pass@1` 显著高于 `biased_grpo_joint`（**`+2.36 pp [+0.09, +4.72] *`**）与 `biased_grpo_dapo`（**`+4.77 pp [+2.31, +7.22] *`**）；在 `cartesian_divisible_sums`（`58.61%` vs `49.44%/42.22%`）与 `matrix_transpose_zero_min`（`21.94%` vs `14.72%/13.33%`）上挽回大量损失的同时，保住了 `nested_flatten_divisible`（`69.72%` vs `71.94%`）。

### 6.2 三组件正交消融与 60 步 `R1-Zero` 3-Seed 对照

![Qwen2.5-1.5B 三组件正交消融与 R1-Zero 60 步原始基座对照](figures/fig4_qwen15b_ablation_and_r1zero.png)

| 消融组（`biased_sft`, 3 seeds） | 分层 | `floor=2` | 退火 `λ` | ID `Pass@1` | ID `P(F)` | ID `FF` | **OOD `Pass@1`** | OOD `Pass@8` | OOD `FF` |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grpo_dapo` | ✗ | ✗ | ✗ | 0.9838 | 0.0694 | 0.3222 | 0.2486 | 0.6259 | 0.0630 |
| `grpo_joint` | ✗ | ✗ | ✗ | 0.9884 | 0.0699 | 0.3370 | 0.2727 | 0.6407 | 0.0630 |
| `grpo_joint_anneal` | ✗ | ✗ | ✓ | **0.9926** | 0.0917 | 0.3444 | 0.2755 | **0.6667** | 0.0963 |
| `strategy_split_no_quota_anneal` | ✓ | ✗ | ✓ | 0.9861 | 0.1361 | 0.4000 | 0.2722 | 0.6519 | **0.1778** |
| `strategy_split_only`（纯二元） | ✓ | ✓ | ✗ | 0.9884 | 0.1162 | **0.4148** | 0.2875 | **0.6667** | 0.1185 |
| **`strategy_split_anneal`（完整）** | **✓** | **✓** | **✓** | 0.9898 | **0.1444** | 0.4111 | **0.2963** | 0.6519 | 0.1704 |

- **逐组件因果拆解（图 5B，`N=270`）**：
  1. **仅加退火塑造无效**：`grpo_joint_anneal − grpo_joint` OOD `p1 = +0.28 pp [-1.34, +1.90]`（NS）；`full − grpo_joint_anneal` 显著提升 ID `P(F) +5.28 pp *`、ID `FF +6.67 pp *`、OOD `FF +7.41 pp *`、OOD `p1 +2.08 pp [0.00, +4.26]`。
  2. **`floor = 2` 配额是 OOD 净增核心**：`full − strategy_split_no_quota_anneal` 净增 **`+2.41 pp [+0.28, +4.63] *`**。
  3. **纯二元无塑造已贡献主体机制增益**：`strategy_split_only − grpo_joint` 将 ID `P(F)` 拉高 `+4.63 pp *`、ID `FF` 拉高 `+7.78 pp *`（OOD `p1 +1.48 pp`）；退火塑造在其上再增 ID `P(F) +2.82 pp *`、OOD `FF +5.19 pp *`。
- **60 步 3-Seed `R1-Zero` 对照（图 5C）**：`grpo_joint`（ID `p1=81.20%, P(F)=40.74%, FF=57.78% | OOD p1=28.47%, p8=67.41%`）、`grpo_dapo`（`81.16%, 39.21%, 56.30% | 26.67%, 70.74%`）、`strategy_split_anneal`（`80.88%, 42.36%, 60.37% | 27.73%, 70.00%`）。无坍缩区间内 OOD `p1` 统计持平，但仍显著多提升 ID `Forced-F` **`+2.59 pp *`（vs `joint`）/ `+4.07 pp *`（vs `dapo`）**。

---

## 第 7 章　实验四：跨尺度能力相图（`0.65B → 1.5B → 3.0B`）与偏置 SFT 锁死

![跨尺度能力相图（0.65B → 1.5B → 3.0B）与强模型偏置 SFT 多样性锁死](figures/fig5_scaling_3b_and_regime_map.png)

| 模型规模（同 12 步偏置协议, 3 seeds） | 方法 | ID `Pass@1` | ID `P(F)` | ID `Forced-F` | OOD `Pass@1` | OOD `Pass@8` | OOD `P(F)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Whetstone-645M`** (`0.65B`) | `biased_sft` | 0.3630 | 0.1472 | 0.0000 | 0.0014 | 0.0074 | 0.1361 |
| **`Whetstone-645M`** (`0.65B`) | `biased_grpo_joint` / `dapo` | 0.4357 / 0.4412 | 0.0880 / 0.0792 | 0.0000 | 0.0014 / 0.0009 | 0.0074 | 0.1143 / 0.0880 |
| **`Whetstone-645M`** (`0.65B`) | **`strategy_split_anneal`** | 0.4282 | **0.1023** | 0.0000 | **0.0019** | **0.0148** | **0.1144** |
| **`Qwen2.5-1.5B`** (`1.5B`) | `biased_grpo_joint` / `dapo` | 0.9884 / 0.9838 | 0.0699 / 0.0694 | 0.3370 / 0.3222 | 0.2727 / 0.2486 | 0.6407 / 0.6259 | 0.1898 / 0.1819 |
| **`Qwen2.5-1.5B`** (`1.5B`) | **`strategy_split_anneal`** | **0.9898** | **0.1444** | **0.4111** | **0.2963** | **0.6519** | **0.2171** |
| **`Qwen2.5-3B` Base** (`3.0B`) | `zeroshot_base` | 0.8153 | 0.5153 | 0.8667 | 0.3694 | **0.8111** | 0.4014 |
| **`Qwen2.5-3B` Base** (`3.0B`) | `biased_sft`（12 步） | 0.9458 | 0.1171 | 0.9444 | 0.3597 | **0.5704** | 0.3324 |
| **`Qwen2.5-3B` Base** (`3.0B`) | `biased_grpo_joint` / `dapo` | 0.9884 / 0.9898 | 0.0944 / 0.0898 | 0.9407 / 0.9518 | 0.3514 / 0.3542 | 0.5778 / 0.5704 | 0.3356 / 0.3333 |
| **`Qwen2.5-3B` Base** (`3.0B`) | **`strategy_split_anneal`** | 0.9880 | **0.1046** | **0.9556** | **0.3579** | 0.5593 | 0.3310 |
| **`Qwen2.5-3B` Base** (`3.0B`) | `balanced_grpo_joint` | **0.9912** | 0.8032 | 1.0000 | **0.3708** | **0.6296** | 0.6403 |

- **能力地板区（`0.65B`, `Forced-F = 0%`）**：复杂树/递归超出容量门槛，但仍相对 `dapo` 显著多保 **`+2.31 pp` ID `P(F)`**。
- **坍缩敏感甜蜜区（`1.5B`, `Forced-F = 55.2%`）**：偏置 SFT 造成典型不对称熟练度差距，`strategy_split_anneal` 全面显著胜出。
- **高能力内化区（`3.0B`, `Forced-F = 94.4%`）**：偏置起点下仍显著多保 `P(F)`（vs `dapo` `+1.48 pp *`）与 `Forced-F`（vs `joint` `+1.48 pp *`）；更关键的发现是**仅 12 步偏置 SFT 就把零样本 OOD `Pass@8` 由 `81.11%` 骤降锁死至 `57.04%`（`-24.1 pp`）**，说明上游 SFT 的多样性折损很难仅靠下游短程 RL 完全逆转。

---

## 第 8 章　总结：工程实践准则与后续演进方向

1. **何时应该使用 `strategy_split_anneal`？（基于实验证据的诚实建议）**
   - **温和偏斜或单解法占优的通用基准（如 `MBPP`、`HumanEval`）**：**优先使用更简单的 `GRPO + DAPO 熵正则`**——无需额外 AST 分类与配额重采样开销，且表现更稳。
   - **策略均衡的原始基座 `R1-Zero`**：标准 GRPO 不会坍缩弱势策略；仅当业务显式要求提升受迫范式遵循率时考虑分层基线。
   - **强偏斜的双解法/多解法任务（如官方 `Qwen2.5-3B-Instruct` 在 `pyfunc_compose` 呈现 `75:25` 先验，或经过不对称 SFT 的模型）**：**启用 `strategy_split_anneal`（AST 分层 + `floor = 2` + `free_mask` + 退火 `pass_fraction`）**，可稳定恢复弱势策略（`+14 ~ +18 pp *`）、拉升受迫能力（`+6.7 ~ +8.9 pp *`）、把 seed 方差压至 1/2–1/3，且通过退火避免纯分组基线对 `OOD Pass@8` 的损害。
2. **局限性与明确下一步**：当前启发式 `floor = 2` 配额会在直线函数（如 MBPP 简单题）上误触发；后续可引入**“可解双范式门控（Dual-Solvability Gating）”**——仅在初始采样或轻量探针确认至少存在两种合法等价解法的题目上开启分组基线与配额，并将 AST 分类推广至基于执行迹/Embedding 的无监督策略聚类，以验证其在 LiveCodeBench / APPS 等高难度算法基准上的增益。

---

## 附录 A　全栈预训练、核心数据结构与分布式 RL 系统工程

### A.1 四大核心数据结构与内存布局蓝图

![附录图 A1 Whetstone 四大核心数据结构与内存布局蓝图](figures/fig_app1_system_data_structures.png)

1. **`whetstone-tokens/1` 磁盘 Memmap 与零填充滑窗（图 A1A）**：`uint16` `.bin` + `uint64[N+1]` `.idx` + `.meta.json` 指纹校验，`stride = 2048` 滑窗置位 `all_targets_valid = True` 跳过全 1 mask 归约；退火分支以 `256-doc` 连续块消除随机缺页并精确交织至 `157,286,401` tokens。
2. **AST 双范式判定与 `RolloutGroup[B=8, G=8]` 张量布局（图 A1B）**：通过 `free_mask`（`steered_flag`）双掩码严格隔离配额槽位 `F*` 对策略间选择基线的污染。
3. **RoPE `Q/K` 无损权重行置换桥接（图 A1C）**：[`scripts/export_whetstone_to_hf.py`](../../scripts/export_whetstone_to_hf.py) 对 `wq/wk` 执行 `view(n_heads, d/2, 2, -1).transpose(1, 2)`，将相邻实虚配对布局无损映射为 HF / `vLLM` 半分裂布局（Prefill 与 KV Cache 误差 **`atol < 1e-5`**）。
4. **L2-分块交叉熵 `chunked_cross_entropy(chunk=2048)`（图 A1D）**：贴合 L40 单卡 `96 MB` L2 Cache，将 `[16384, 32768]` logits+梯度（`3.22 GB`）切为 8 个 `128 MB` Tile 逐块反传，BF16 误差仅 `6.87e-5`。

### A.2 `Whetstone-645M` 预训练主干与 4×L40 Roofline 调优

![附录图 A2 全栈系统工程性能：4×L40 预训练功耗墙 Roofline、三尺度 vLLM 加速与 verl 剖析](figures/fig_app2_pretrain_roofline_and_verl_infra.png)

- **主干规格与收敛**：`644,949,504` 参数（`dim=1536, n_layers=24, n_heads=24, n_kv_heads=6` GQA, `vocab=32,768`, `SwiGLU`, `RMSNorm`），WSD 训练至 `step 24,000` 累计 **`12.583B` tokens**（7 源占比与全量 `31.71B` 偏差 `±0.0209 pp`），**`val_loss = 2.1402`, `val_ppl = 8.5011`**。
- **4×L40 功耗墙调优（图 A2A）**：修复 `F.embedding` 默认 FP32 输出引发的 49 次 `fp32 ↔ bf16` 隐式转型并接入原生 `F.rms_norm`（单卡省 `2.25 GB`），叠加 `chunk=2048` L2-分块 CE、内层 `torch.compile`、`cudnn` SDPA、`bf16_compress_hook`（`bucket_cap_mb=64`）与 `num_workers=2`。4×L40 DDP 稳态 **`77,670.2 tok/s`**、冷启动 **`80,007 tok/s`**（相对原停机基线 `51,065 tok/s` **`+52.1%–56.7%`**），达 `300W` TDP 功耗墙上限 **`~85%`**。

### A.3 三尺度 `vLLM` PagedAttention 加速与 `4×L40 verl 0.10.0` 闭环

| 模型 | HF SDPA (`tok/s` / 显存) | vLLM PagedAttention (`tok/s`) | 提速比 | `verl 0.10.0` 4×L40 单步耗时 | Actor MFU | 峰值显存 |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: |
| `Whetstone-645M`（自研导出） | 2,925.5 / 2.08 GB | **14,993.7** | **5.13×** | `5.22–5.41 s/step` (`gen 2.15s`, `upd 1.60–1.65s`) | 17.3%–18.0% | **5.57–5.59 GB** |
| `Qwen2.5-1.5B` | 1,352.6 / 4.00 GB | **10,005.8** | **7.40×** | `7.90 s/step` (`gen 2.18s`, `upd 3.42s`) | 29.9% | 10.36 GB |
| `Qwen2.5-3B` | 928.5 / 7.14 GB | **5,814.8** | **6.26×** | — | — | — |

---

## 附录 B　代码模块与可复现数据资产索引

- **双范式环境与真实基准 RLVR**：[`envs/pyfunc_compose.py`](../../envs/pyfunc_compose.py)、[`scripts/qwen_code_rlvr.py`](../../scripts/qwen_code_rlvr.py)、[`scripts/real_mbpp_rlvr.py`](../../scripts/real_mbpp_rlvr.py)、[`scripts/eval_mbpp_vllm.py`](../../scripts/eval_mbpp_vllm.py)、[`scripts/run_qwen15b_ablation_and_r1zero.py`](../../scripts/run_qwen15b_ablation_and_r1zero.py)、[`scripts/run_v6_code_suite.py`](../../scripts/run_v6_code_suite.py)
- **预训练代码源审计与受控退火**：[`datatools/midtrain_code_bias.py`](../../datatools/midtrain_code_bias.py)、[`scripts/run_stage_b_645m.sh`](../../scripts/run_stage_b_645m.sh)
- **自研模型、系统优化与工业栈桥接**：[`model.py`](../../model.py)、[`losses.py`](../../losses.py)、[`trainer.py`](../../trainer.py)、[`distributed_train.py`](../../distributed_train.py)、[`launch_645m.py`](../../launch_645m.py)、[`scripts/export_whetstone_to_hf.py`](../../scripts/export_whetstone_to_hf.py)、[`scripts/verl_pyfunc_adapter.py`](../../scripts/verl_pyfunc_adapter.py)、[`scripts/run_verl_645m.sh`](../../scripts/run_verl_645m.sh)
- **图表生成与归档 JSON**：[`scripts/generate_v6_figures.py`](../../scripts/generate_v6_figures.py)、[`truth_tests_summary.json`](truth_tests_summary.json)、[`qwen15b_extended.json`](qwen15b_extended.json)、[`unified_metrics.json`](unified_metrics.json)、[`../v5_summary/all_metrics.json`](../v5_summary/all_metrics.json)
