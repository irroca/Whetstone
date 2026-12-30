# Whetstone 研究与系统总报告
**预训练范式偏置如何诱发可验证强化学习（RLVR）策略坍缩：起源、死锁机理、分层信用分配与跨尺度能力相图**

> [!IMPORTANT]
> 本报告将 Whetstone 项目的全部研究工作整合为一条连贯的科学叙事：**第 1 章**定义核心科学问题；**第 2 章**通过数学推导、具体 $G=8$ 数值演算与伪代码完整阐释本文核心算法 `strategy_split_anneal`（特别是稀缺范式探索配额 `floor = 2` 与 `free_mask` 基线隔离）；**第 3 章**给出双实验环境、对比组命名辨析与评价指标词典；**第 4–6 章**按「实验目的与假设 → 实验做法与控制变量 → 定量结果 → 数据证明的结论」逐项展开三大因果递进实验；**第 7 章**总结规律、适用边界与全链路实践启示；**附录 A**集中呈现全栈预训练、核心数据结构与分布式 RL 系统工程成果；**附录 B**提供代码与可复现资产索引。全部原始指标归档于 [`unified_metrics.json`](unified_metrics.json) 与 [`../v5_summary/all_metrics.json`](../v5_summary/all_metrics.json)，所有插图均由 [`scripts/generate_v6_figures.py`](../../scripts/generate_v6_figures.py) 一键复现。

---

## 第 1 章　引言：RLVR 中的策略坍缩与组合泛化瓶颈

### 1.1 问题背景
基于规则或沙箱验证器的强化学习（**RLVR**，代表算法为 **GRPO** 及其加熵变体 **DAPO**）已成为提升大语言模型数学与代码推理能力的主流后训练范式。然而，随着训练推进，一个反复出现的现象限制了它的泛化天花板：

- **域内饱和与策略单一化并存**：模型在训练分布内（ID）的单次采样准确率（`Pass@1`）迅速逼近 `100%`，但解题范式的多样性同步枯竭。当面对需要灵活选用不同编程/推理结构的**域外未见组合任务（OOD Compositional Generalization）**时，模型不仅泛化受限，甚至出现多抽样上限（`Pass@8`）显著回落。
- **黑盒研究视角留下的三个核心盲区**：现有后训练工作普遍把开源基座（如 Qwen / Llama）视为不可控的黑盒起点，只在 RL 阶段调温度、KL 惩罚或 Token 级熵正则。这使以下三个关键问题悬而未决：
  1. **先验溯源（Origin）**：导致 RLVR 坍缩的初始范式偏置，是否源于真实开源预训练代码语料中的天然分布不对称？中训练语料配比能否穿透对称的 SFT 微调，直接支配下游策略偏好？
  2. **死锁机理与能力门槛（Mechanism & Threshold）**：为什么在多步生成中，标准 GRPO 会迅速抹杀弱势范式，甚至连 DAPO 式的 Token 级熵正则也无济于事？算法层面“拯救”弱势范式需要满足什么基座能力前提？
  3. **分层干预与尺度相图（Intervention & Scaling Regime）**：能否在不引入永久奖励黑客（Reward Hacking）的前提下，通过策略感知的分层信用分配保留双范式并实质提升 OOD 泛化？在不同能力规模（`0.65B → 1.5B → 3.0B`）下，它的收益和边界分别在哪里？

### 1.2 核心贡献总览
围绕上述三个问题，本项目在统一的研究框架下完成了从真实预训练语料审计、自研可控白盒基座到多尺度开源代码模型与工业分布式训练栈的完整实证闭环：

1. **揭示先验来源与因果穿透性（第 4 章，实验一）**：对 `Stack V2 Edu` 原始代码库 `384,000` 篇文档的 AST 审计表明，真实 Python 语料天然存在约 **`3 : 1`** 的命令式偏好（文档级 `77.88% I : 22.12% F`，函数级 `74.03% I : 25.98% F`）。在自研 `Whetstone-645M` 三分支严格等 Token 受控中训练（通用 `val_ppl` 极差 `< 0.03`）上，施加完全相同的 10 步 50/50 对称 SFT 后，纯中训练配比仍诱发 **`+27.46 pp` ID / `+37.23 pp` OOD** 的策略分布偏移。
2. **提出 `strategy_split_anneal` 并阐明能力门槛定律（第 2、5 章，实验二）**：通过正反标签交换（`--swap_labels`）剥离出小模型 `+16 pp` 词表偏置、定位 `2×3` 与 `3×2` 网格同为 `17 tokens` 的 RoPE 长度碰撞（加 `--explicit_dims` 后未见 `3×2` 合法率由 `1.4%` 跃升至 `99.82%`），并用 `2×2` 桥接因子实验确立了分层配额拯救弱势策略的能力门槛定律（跨过门槛后 `B_verified` 由 `3.58%` 提升至 `12.92%`，`+9.34 pp`）。
3. **验证跨尺度 OOD 互补收益并绘制能力相图（第 6 章，实验三）**：在 AST 严格双范式 Python 合成环境（10 ID → 6 未见 OOD 嵌套/树/矩阵/笛卡尔积函数族）上，于 `Qwen2.5-1.5B` 坍缩敏感区用 `270` 题-种子对 Bootstrap 证明 `strategy_split_anneal` 相对 `biased_grpo_joint`、`biased_grpo_dapo` 与人工平衡起点 `balanced_grpo_joint` 的 OOD `Pass@1` 增益分别达 **`+2.36 / +4.77 / +4.03 pp`（95% CI 全部严格大于 0）**；并扩展至 `0.65B`（能力地板区）与 `3.0B`（高能力内化区），揭示 `3.0B` 上 12 步偏置 SFT 会导致 OOD `Pass@8` 由 `81.11%` 跌至 `57.04%`。
4. **打通全栈预训练与分布式 RL 工程底座（附录 A）**：完成 `Whetstone-645M` `12.583B`-token 预训练主干、4×L40 `300W` TDP 功耗墙 Roofline 调优（`51.1k → 77.7k–80.0k tok/s`）、RoPE `Q/K` 无损导出桥接 HF/vLLM（提速 `5.13×–7.40×`）及 `4×L40 verl 0.10.0` FSDP+vLLM 闭环验证。

---

## 第 2 章　理论分析与核心算法：`strategy_split_anneal`

本章从数学机理与具体执行流程两个层面，完整说明本文核心算法 `strategy_split_anneal`（实现于 [`scripts/qwen_code_rlvr.py`](../../scripts/qwen_code_rlvr.py) 与 [`composition_rl.py`](../../composition_rl.py)）的工作方式。

![strategy_split_anneal 核心算法机理与稀缺范式配额 (floor = 2) 全解](figures/fig1_strategy_split_anneal_mechanism.png)

### 2.1 标准 GRPO 与加熵 DAPO 为何诱发双重死锁
设一道可验证任务 $x$ 同时允许两种等价但结构截然不同的解题范式 $z \in \{I, F\}$：在 Python 算法合成中，$I$（Imperative）指显式 `for/while` 循环与显式栈，$F$（Functional）指列表/集合推导式、`map/filter/zip` 组合器或递归；在符号网格求和中，$A$ 指按行归约，$B$ 指按列归约。

标准 GRPO 对同一题目 $x$ 独立采样 $G$ 条轨迹 $\{y_1, \dots, y_G\}$，仅依据全部测试是否通过给出二元终局奖励 $r_g^{\text{term}} \in \{0, 1\}$，并用**全组混合均值** $\mu = \frac{1}{G}\sum_{g=1}^G r_g^{\text{term}}$ 计算标量优势：

$$
\hat{A}_g^{\text{GRPO}} = \frac{r_g^{\text{term}} - \mu}{\sigma_{\text{term}} + \epsilon}
$$

随后该标量优势被**无差别地乘在整条序列的每一个 Token 上**。当预训练或微调先验使多数派 $I$ 满足 $\pi_0(I) \gg \pi_0(F)$ 且条件胜率 $\bar{r}_I > \bar{r}_F$ 时，触发双重正反馈死锁：

1. **跨范式基线压制（Cross-Paradigm Baseline Suppression）**：全组基线 $\mu \approx \pi(I)\bar{r}_I + \pi(F)\bar{r}_F$ 被高胜率多数派 $I$ 拉高。哪怕一条弱势范式 $F$ 轨迹已经通过了 $5/8$ 个单元测试、潜力远优于失败的循环轨迹，只要它未拿满分（$r_g^{\text{term}} = 0$），就会承受极强的负优势 $\hat{A}_g < 0$，**同时惩罚「选择范式 $F$」和「$F$ 内部已写对的代码片段」**。
2. **零方差吸收态（Zero-Variance Absorbing State）与 DAPO 失效**：一旦 $\pi_\theta(F)$ 跌破 $1/G$（如 $G=8$ 时低于 `12.5%`），绝大多数采样组内 $F$ 样本数为 $0$；即便偶尔采出 $1$ 条 $F$，其单样本与自身均值的差恒为 $0$，**范式内对比梯度彻底归零**。DAPO 加入的 Token 级熵正则（`- ent_coef * seq_ent`, `ent_coef = 0.005`）对每个词表位置均匀加熵，仅在变量名、空白或局部表达式上引入语法噪声，无法消除跨范式负梯度，也无法推动整段代码结构从 `for` 循环跳变到推导式或递归。

### 2.2 为什么探索配额下限必须是 `floor = 2`？
`strategy_split_anneal` 的核心思想是**将「选哪条范式」与「在选定范式内怎么写得更好」拆开优化**。但在同范式内部计算去中心化的执行优势 $(r_g^{\text{exec}} - \bar{r}_z^{\text{exec}})$ 时，存在一个刚性的数学前提：

- 若组内稀缺范式样本数 $n_F = 0$：没有任何 $F$ 轨迹可供更新；
- 若组内稀缺范式样本数 $n_F = 1$：唯一一条样本 $g$ 的同范式均值就等于它自己（$\bar{r}_F^{\text{exec}} = r_g^{\text{exec}}$），**同范式执行优势 $r_g^{\text{exec}} - \bar{r}_F^{\text{exec}} \equiv 0$**，模型依然得不到任何「怎样把 $F$ 写更好」的对比梯度！
- 只有当 $n_F \ge 2$ 时，同题同范式池内才存在**至少一对样本**可以相互比较优劣、形成零和执行梯度。因此，**`floor = 2` 是范式内方差严格非零的最小样本数下限**。

### 2.3 稀缺范式探索配额（`floor = 2`）与分层信用分配的具体实现
本项目在自由代码合成与符号显式规划两类任务上实现了完全一致的算法原理，分别针对范式何时可知进行无偏工程适配：

#### （A）自由代码合成场景（`scripts/qwen_code_rlvr.py`）——三步闭环
在自由代码生成中，模型输出的范式 $z \in \{I, F\}$ 只有在生成完毕并经 `ast.parse` 解析（`classify_paradigm`）后才可知。每个训练步对每道题执行以下三步：

1. **自由采样与缺口诊断**：在中性提示词 $x_{\text{free}}$（不规定编程风格）下独立采样 $G = 8$ 条代码，逐条经 AST 判定范式并计数 $(n_I, n_F)$。若 $n_F < 2$（稀缺缺口 $\Delta = 2 - n_F$；对称地若 $n_I < 2$ 则针对 $I$），选取组尾 $\Delta$ 个多余多数派槽位准备替换。
2. **受控提示重采样与中性提示重包装（Re-wrapping）**：对被选中的替换槽位，构造显式要求使用目标范式的受控提示词 $x_{\text{steer}=F}$，调用当前策略生成一条新代码 $y^*$ 并在沙箱中评测。随后**丢弃 $x_{\text{steer}=F}$ 前缀，将 $y^*$ 重新拼接回原中性提示词前缀构成训练样本 $(x_{\text{free}}, y^*)$**，同时打上标记 `steered_flag = True`（等价于 `free_mask = False`）。*重包装的原因在于：评测阶段系统只提供中性提示词 $x_{\text{free}}$，只有以 $x_{\text{free}}$ 为条件计算对数概率，策略才能在无提示的情况下内化稀缺范式的写法。*
3. **`free_mask` 基线隔离与双通道优势计算**：这是避免「强塞配额样本会虚假刷高弱势范式选择概率」的关键设计。令 $\mathcal{F}_{\text{free}} = \{g \mid \text{steered\_flag}[g] = \text{False}\}$ 表示**纯粹由模型自由采样得到的槽位集合**，定义自由终局均值 $\bar{r}^{\text{free}}$ 与范式自由终局均值 $\bar{r}_z^{\text{free}}$，以及同范式池内执行均值 $\bar{r}_z^{\text{exec}}$：

$$
\hat{A}_g = \begin{cases}
0.5 \cdot \dfrac{\bar{r}_{z_g}^{\text{free}} - \bar{r}^{\text{free}}}{\sigma_{\text{term}} + \epsilon} \;+\; \dfrac{r_g^{\text{exec}} - \bar{r}_{z_g}^{\text{exec}}}{\sigma_{\text{exec}} + \epsilon}, & \text{if } \text{steered\_flag}[g] = \text{False} \;\text{（自由槽位）} \\[12pt]
\dfrac{r_g^{\text{exec}} - \bar{r}_{z_g}^{\text{exec}}}{\sigma_{\text{exec}} + \epsilon} \;+\; 0.5 \cdot \max\!\left(0,\; \dfrac{r_g^{\text{term}} - \bar{r}^{\text{free}}}{\sigma_{\text{term}} + \epsilon}\right), & \text{if } \text{steered\_flag}[g] = \text{True} \;\text{（配额槽位）}
\end{cases}
$$

上述公式具有两条关键性质：
- **零人为刷高偏置**：配额槽位不进入 $\bar{r}^{\text{free}}$ 与 $\bar{r}_z^{\text{free}}$ 的统计，也**不承受普通策略间选择项**。在 $\{F\text{ 池}\}$ 内，它仅与自由采出的其他 $F$ 样本零和竞争代码执行质量（好的得正分、差的得负分，池内之和严格为 $0$）。
- **单侧反事实发现唤醒**：唯有当配额槽位**100% 通过全部沙箱测试**（$r_g^{\text{term}} = 1$）且高于当前自由均值 $\bar{r}^{\text{free}}$ 时，单侧发现奖励 $b_g^{\text{discover}} = 0.5 \cdot \max(0, (r_g^{\text{term}} - \bar{r}^{\text{free}})/(\sigma_{\text{term}}+\epsilon))$ 才会大于 $0$，用来唤醒此前因采样概率过低而被彻底错过的可行解题范式。

#### （B）显式单 Token 规划场景（`composition_rl.py`）——精确解析重要性加权
在二维表格归约白盒任务中，模型的第 1 个输出 Token 就是规划动作 `'A'` 或 `'B'`，其精确概率 $p_A = \pi_\theta(A \mid x)$ 可由 restricted softmax 直接读出。因此当 `allocate()` 将稀缺动作补齐到至少 `floor = 2` 个槽位后（实际计数组为 $(c_A, c_B)$），`block_loss` **仅对第 1 个规划 Token** 使用真实策略期望 $\bar{V}_\pi = p_A \bar{r}_A + (1 - p_A) \bar{r}_B$ 并乘以解析重要性权重进行无偏修正：

$$
\hat{A}_z^{\text{plan}} = \frac{\pi_\theta(z)}{c_z / G} \cdot \frac{\bar{r}_z - \bar{V}_\pi}{\sigma_{\text{term}} + \epsilon}, \qquad \hat{A}_g^{\text{exec}} = \frac{r_g^{\text{exec}} - \bar{r}_{z_g}^{\text{exec}}}{\sigma_{\text{exec}} + \epsilon}
$$

而从第 2 个 Token 开始的执行序列则保留完整未折减的同方案内优势 $\hat{A}_g^{\text{exec}}$，使稀缺方案获得充分的练习预算。

### 2.4 线性退火的可验证子步塑造与完整伪代码
在训练早期，弱势范式即便有了 `floor = 2` 个样本，也可能出现两者终局奖励同为 $0$（全未通过全部单测）的冷启动停滞。为此，仅在训练前 $H$ 步（默认前 $40\%$ 步数，如 `Qwen2.5` 训练中 `H = 30 / 75`），向**执行奖励** $r_g^{\text{exec}}$ 注入严格可验证的中间通过比例 $s_g \in [0, 1]$（代码任务为 `pass_fraction`，表格任务为分步小计正确率）：

$$
r_g^{\text{exec}}(t) = r_g^{\text{term}} + \lambda(t)\, s_g, \qquad \lambda(t) = \begin{cases}
\lambda_0 \left(1 - \dfrac{t - 1}{H}\right), & 1 \le t \le H \\
0, & t > H
\end{cases}
$$

后 $60\%$ 步中 $\lambda(t) \equiv 0$，**目标函数严格退化回 100% 纯终局二元验证 RLVR**，从设计上杜绝模型长期钻部分测试点的空子。

```text
# Algorithm: strategy_split_anneal (Free-Form Code RLVR, G=8, floor=2)
for step t = 1 .. T:
    lam = lam_0 * (1 - (t - 1) / H) if t <= H else 0.0
    for each prompt x_free in batch:
        # 1) Free rollout under neutral prompt & AST classification
        rollouts = sample(policy, x_free, G=8)
        grades   = [ast_and_sandbox_eval(y, x_free) for y in rollouts]
        steered  = [False] * 8

        # 2) Rare-strategy quota replenishment (floor = 2)
        if count(F) < 2 or count(I) < 2:
            rare = F if count(F) < 2 else I
            slots = tail_slots_not_in(rare, k=2 - count(rare))
            for idx in slots:
                y_star = sample(policy, x_steer(rare), n=1)
                rollouts[idx] = (x_free, y_star)      # re-wrap under x_free!
                grades[idx]   = ast_and_sandbox_eval(y_star, x_free)
                steered[idx]  = True

        # 3) Free-mask isolated between-credit & within-paradigm execution credit
        term_r   = [g.all_passed for g in grades]
        exec_r   = [g.all_passed + lam * g.pass_fraction if g.format_ok else 0.0 for g in grades]
        free_mu  = mean(term_r[j] for j in range(8) if not steered[j])
        for each paradigm z in {I, F}:
            pool_z = [j for j in range(8) if grades[j].paradigm == z]
            free_z = [j for j in pool_z if not steered[j]]
            mu_exec_z = mean(exec_r[j] for j in pool_z)
            mu_term_z = mean(term_r[j] for j in free_z) if free_z else mean(term_r[j] for j in pool_z)
            between_z = (mu_term_z - free_mu) / (std(term_r) + eps)
            for j in pool_z:
                within_j = (exec_r[j] - mu_exec_z) / (std(exec_r) + eps)
                if steered[j]:
                    bonus_j = 0.5 * max(0.0, (term_r[j] - free_mu) / (std(term_r) + eps))
                    adv[j]  = within_j + bonus_j
                else:
                    adv[j]  = 0.5 * between_z + within_j
    update_policy_sequence_mean_grpo(rollouts, adv)
```

### 2.5 单组 $G=8$ 逐步数值演算对照表（与 `scripts/qwen_code_rlvr.py` 严格一致）
沿用图 1 的示例（预热步 $t=1, \lambda=0.5$）：自由采样得到 5 条满分 `I`、1 条 `2/8` 失败 `I`、1 条 `5/8` 稀缺 `F`、1 条 `0/8` 多余失败 `I`；`strategy_split_anneal` 触发 `floor = 2` 将 `g=8` 替换为 `6/8` 的受控 `F*`（重包装回 $x_{\text{free}}$）。此时 `mu_std = 0.625`, `sd_std = 0.484`, `free_mean = 5/7 = 0.714`, `exec_sd = 0.599`：

| 槽位 | 自由范式 | 配额后范式 & `free_mask` | 单测通过 (`pass_frac`) | `term_r` | `exec_r` | 标准 GRPO $\hat{A}_g$ | **`between` 项** | **`within` 项** | **`strategy_split_anneal` $\hat{A}_g$** |
| :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `g=1..5` | `I` | `I` (`True`) | `8/8` (`1.000`) | `1.0` | `1.500` | `+0.775` | `+0.123` | `+0.383` | **`+0.506`** |
| `g=6` | `I` | `I` (`True`) | `2/8` (`0.250`) | `0.0` | `0.125` | `-1.291` | `+0.123` | `-1.914` | **`-1.791`** |
| `g=7` | `F` | `F` (`True`) | `5/8` (`0.625`) | `0.0` | `0.313` | **`-1.291`** | `-0.738` | **`-0.052`** | **`-0.790`** |
| `g=8` | `I` (替换) | **`F*` (`False`)** | `6/8` (`0.750`) | `0.0` | `0.375` | `-1.291` (原 `0/8` `I`) | **`0.000`** | **`+0.052`** | **`+0.052`** |

可以看到：在标准 GRPO 下，已经写对 `5/8` 的稀有 `F` 样本（`g=7`）被直接打上 **`-1.291`** 的重罚；而在 `strategy_split_anneal` 下，`{F 池}` 内部（`g=7` 与 `g=8*`）**纯粹比较代码执行优劣**（`+0.052` 对 `-0.052`），且 `g=8*` 因 `free_mask = False` 且未全过单测（`bonus = 0`），绝不会虚假刷高粗制滥造 `F` 的选择概率。

---

## 第 3 章　实验体系、对比组与评价指标词典

### 3.1 双实验环境与防泄漏设计
1. **双范式 Python 代码合成环境（[`envs/pyfunc_compose.py`](../../envs/pyfunc_compose.py)）**：
   - **AST 严格分类器（`classify_paradigm`）**：使用 Python 标准库 `ast.parse` 静态扫描函数 `solve` 的语法树——仅含 `for/while` 显式循环归为 **`I`（Imperative）**；不含循环而含推导式/生成器/`lambda`/`map`/`filter`/`reduce`/递归或纯声明式表达式归为 **`F`（Functional）**；两者混用归为 `mixed`，语法错误或缺失 `solve` 归为 `invalid`。
   - **域内与留出组合族隔离**：包含 **10 个域内（ID）序列/字符串函数族**（如 `filter_affine_sum`、`clamp_even_list`、`chunk_k_sums`、`sliding_window_sums` 等，用于 SFT/RL 训练与 ID 评测）与 **6 个严格留出、训练期永不出现的域外（OOD）复合函数族**（嵌套展平过滤 `nested_flatten_divisible`、嵌套深度加权和 `nested_depth_weighted_sum`、二叉树加权和 `tree_weighted_sum`、二叉树叶节点提取 `tree_leaf_values`、矩阵转置归零 `matrix_transpose_zero_min`、双表笛卡尔积整除 `cartesian_divisible_sums`）。每题配备 8 个确定性沙箱 I/O 单元测试。
2. **白盒二维表分步归约环境（[`composition_tasks.py`](../../composition_tasks.py)）**：
   - 输入 `H×W` 两位整数表，允许按行先加后汇总（默认标签 **`A`**）或按列先加后汇总（默认标签 **`B`**），每步小计与终值均可确定性验证。支持 `--swap_labels` 反转 `A/B` 语义以剥离首字符 `'A'` 词表偏置，支持 `--explicit_dims` 前置 `rows=H cols=W\n` 维度表头以消除不同长宽网格的 RoPE 位置长度碰撞。

### 3.2 实验对比组（Experimental Arms）完整辨析表
为彻底消除命名歧义，下表列出代码 RLVR 与白盒符号实验中每一组的**精确起点、更新算法、关键超参及设立目的**：

| 实验组名称（报告与 JSON 键名） | 起始模型 / 冷启动数据 | RL 更新规则与核心差异 | 关键超参 / 开关 | 设立目的（控制变量） |
| :--- | :--- | :--- | :--- | :--- |
| `zeroshot_base` | 原始预训练基座（未经任务 SFT） | 无 RL（直接评测） | — | 测量基座原始天然范式偏好 `P(F)` 与潜能上限 `Pass@8` |
| `biased_sft` (`light_12step_biased`) | 基座 + 12 步偏置冷启动 SFT | 无 RL（**85% `I` : 15% `F`**） | `lr=3.5e-5`, 3 seeds | 模拟真实语料中命令式占优的偏置 RL 起点 |
| `balanced_sft` (`light_12step_bal`) | 基座 + 12 步平衡冷启动 SFT | 无 RL（**50% `I` : 50% `F`**） | `lr=3.5e-5`, 3 seeds | 人工数据平衡后的反事实冷启动起点 |
| `biased_grpo_joint`（简称 `grpo_joint`） | `biased_sft`（同 3 种子） | **标准 GRPO**：全组混合均值基线，二元终局奖励 | `G=8, ent_coef=0.0, λ=0` | 标准 RLVR 基线：暴露跨范式基线压制与坍缩 |
| `biased_grpo_dapo`（简称 `grpo_dapo`） | `biased_sft`（同 3 种子） | **标准 GRPO + Token 级熵正则**（DAPO 思路） | `G=8, ent_coef=0.005, λ=0` | 检验常规词表级加熵能否阻止结构级范式坍缩 |
| `balanced_grpo_joint` | `balanced_sft`（同 3 种子） | **标准 GRPO**：全组混合均值基线，但从 50/50 平衡起点出发 | `G=8, ent_coef=0.0, λ=0` | 强反事实参照：比较「仅靠人工平衡数据」vs「算法分层解耦」 |
| **`strategy_split_anneal`**（本文方法） | **`biased_sft`（完全同起点）** | **AST 分层基线 + `floor=2` 配额（`free_mask` 隔离）+ 前 40% 步退火塑造** | `G=8, floor=2, H=30, λ₀=0.5` | 检验本文核心算法能否从偏置起点保住双范式并提升 OOD |

在白盒二维表消融实验（第 5 章）中，各变体的组件开关矩阵如下：
- `joint`：标准混合基线，无配额、无退火塑造；
- `split_explore`：策略分离基线 + `floor=2` 配额（解析概率重要性加权），无退火塑造；
- `joint_anneal`：标准混合基线 + 前半程小计正确率退火塑造（`subtotal_anneal`），无配额；
- `split_explore_format_anneal`：策略分离 + `floor=2` 配额 + 仅格式合法率退火塑造（`format_anneal`）；
- `split_explore_anneal`：策略分离 + `floor=2` 配额 + 小计正确率退火塑造（`subtotal_anneal`），**完整版算法**。

### 3.3 评价指标词典与统计检验规范

| 指标名称 | 适用环境 | 精确定义与物理含义 |
| :--- | :--- | :--- |
| **`ID / OOD Pass@1`** | 代码合成 | 每题在温度 `0.8` 下自由采样 `8` 次的平均全测通过率（衡量**单次采样可用性与泛化质量**） |
| **`ID / OOD Pass@8`** | 代码合成 | 每题 `8` 次自由采样中至少 `1` 次通过全部单测的概率（无偏组合公式估算；衡量**模型策略池的多样性与潜能上限**） |
| **`P(F)` / `P(I)`**（JSON: `f_share_all` / `i_share_all`） | 代码合成 | 中性提示词 `x_free` 下自由生成代码被 AST 判为纯 `F` / 纯 `I` 的占比（衡量**自主选择意愿**） |
| **`Forced-F` / `Forced-I`**（JSON: `forced_F_success`） | 代码合成 | 用受控提示词**强制**要求写 `F` / `I` 时，既符合该范式 AST 又通过全部单测的贪心成功率（衡量**潜在执行能力**；与 `P(F)` 配合区分「不会写」还是「不敢选」） |
| **`p_a` / `P(token 'A')` / `P(Row)`** | 符号网格 | `p_a` 为首 Token 选 `'A'` 的概率；默认标签下 `'A'=行`，反转标签（`--swap_labels`）下 `'A'=列`，故比较 `P(Row)` 可剥离词表偏置 |
| **`free_verified` / `A_verified` / `B_verified`** | 符号网格 | 分别为自由选择、强制按 `A`、强制按 `B` 执行时「中间小计与终值全部验证正确」的比率 |
| **`free_format_ok`** | 符号网格 | 自由采样输出符合合法维度小计格式规范的比例（用于诊断 `2×3 → 3×2` 维度混淆） |

**统计检验规范**：全部多尺度代码 RLVR 主实验均独立运行 **3 个随机种子**（`90 ID` + `90 OOD` 题，每题 `8` 抽），方法间差值统一采用 **`N = 270` 题-种子对、2,000 次配对 Bootstrap 重采样**报告均值差与 **95% 置信区间（CI）**；置信区间下界严格 `> 0`（或上界 `< 0`）视为统计显著。

---

## 第 4 章　实验一：预训练/中训练范式偏置的天然起源与因果证明

![预训练代码源 AST 普查与 Whetstone-645M 三分支等量受控退火因果证明](figures/fig2_corpus_origin_and_causal_prior.png)

### 4.1 实验 1.1：真实开源预训练代码语料的天然范式分布普查
- **实验目的与待检验假设**：检验开源大模型（如 `Qwen2.5-1.5B`）零样本阶段表现出的命令式偏好（`P(F) = 25.28%`）是否直接源自真实预训练代码语料的天然分布不对称。
- **实验做法与控制变量**：在 [`datatools/midtrain_code_bias.py`](../../datatools/midtrain_code_bias.py) 中流式扫描真实开源代码数据集 `Stack V2 Edu`（`code.jsonl`）前 **`384,000` 篇文档**，执行 Python `ast.parse` 过滤合法源码，并对全部评测函数族运行去污染拦截（`blocked_docs = 783`）。在剩余合法 AST 上按第 3.1 节完全相同的 `classify_paradigm` 规则统计文档级与函数级纯范式占比。
- **实验结果数据（图 2A）**：共解析 **`182,754` 篇**有效 Python AST 文档，其中纯范式文档 **`74,627` 篇**（纯 `I`: `58,119` 篇，纯 `F`: `16,508` 篇），纯范式函数 **`212,203` 个**（纯 `I`: `157,084` 个，纯 `F`: `55,119` 个）。天然占比分别为：
  - **文档级**：**`77.88% I : 22.12% F`**（约 `3.5 : 1`）；
  - **函数级**：**`74.03% I : 25.98% F`**（约 `2.85 : 1`）；
  - **对照 `Qwen2.5-1.5B` 零样本 Dev**：`74.72% : 25.28%`（两者几乎完全重合）。
- **数据证明的结论**：开源预训练代码语料天然存在约 **`3 : 1` 的命令式循环偏向**，这为后续 RLVR 阶段的策略坍缩提供了真实、普遍的初始偏置土壤。

### 4.2 实验 1.2：`Whetstone-645M` 三分支精确等 Token 受控中训练与对称 SFT 穿透实验
- **实验目的与待检验假设**：开源基座黑盒无法排除“数据总量差异、模型通用能力差异或仅 SFT 决定偏好”等混淆解释。本实验检验：**在通用语言建模能力完全持平、仅改变中训练代码范式配比的条件下，中训练注入的范式先验是否会穿透完全相同的 50/50 对称 SFT，直接决定下游策略分布？**
- **实验做法与控制变量**：从自研 `Whetstone-645M` 预训练主干 `step 24,000`（`12.583B` tokens，`val_ppl = 8.5011`；训练与系统详情见附录 A）分叉出三条退火分支（WSD 冷却 `300` 步），每条分支精确包含 **`157,286,401` tokens**（误差 `0` token）：
  - `50%` 共享自然语料回放（`78,643,201` tokens，`256-doc` 连续块采样，三分支字节级完全一致）；
  - `35%` 真实 `Stack V2 Edu` 纯 AST 代码（`55,050,240` tokens，仅改变 `I : F` 比例）；
  - `15%` 去重双语 CS 原语语料（`23,592,960` tokens，同步改变 `I : F` 比例）。
  三分支唯一变量为代码配比：`iter_bias`（`90I : 10F`）、`bal`（`50I : 50F`）、`func_bias`（`10I : 90F`）。退火结束后先评测通用验证集 `val_ppl`，再对三条分支施加**100% 相同的 10 步 50/50 对称格式对齐 SFT（3 个独立随机种子，`lr = 3e-5`）**，在 ID 与未见 OOD 集上评测 `P(F)`。
- **实验结果数据（图 2B–C）**：

| `Whetstone-645M` 退火分支 | 中训练代码配比 (`I : F`) | `mixture_v3` 验证集 `val_ppl` | 零样本格式合法率 (ID / OOD) | **对称 50/50 SFT 后 ID `P(F)`** | **对称 50/50 SFT 后 OOD `P(F)`** |
| :--- | :---: | ---: | :---: | ---: | ---: |
| `iter_bias` | `90% : 10%` | 8.6498 | 99.86% / 99.44% | **67.73%** (`P(I)=30.37%`) | **55.32% ± 3.26%** |
| `bal` | `50% : 50%` | 8.6452 | 96.94% / 96.81% | **89.03%** (`P(I)=8.75%`) | **80.74% ± 1.19%** |
| `func_bias` | `10% : 90%` | 8.6746 | 97.92% / 96.81% | **95.19%** (`P(I)=3.66%`) | **92.55% ± 1.78%** |

- **数据证明的结论与排除的替代解释**：
  1. 三分支通用验证集 `val_ppl` 极差 **`< 0.03`**（`8.6452–8.6746`），排除了“某分支整体语言建模能力更差”的替代解释；
  2. 施加完全相同的 50/50 对称 SFT 后，3 个独立种子间零重叠地保持单调排序：纯中训练配比诱发了 **`+27.46 pp`（ID）**与 **`+37.23 pp`（OOD）**的巨大策略分布偏移。这**以受控因果证据确立了“预训练/中训练语料配比 → 穿透对称 SFT → 塑造下游 RLVR 先验”的完整传导链**。

---

## 第 5 章　实验二：白盒受控实验——剥离表征混淆与确立能力门槛定律

在进入复杂代码实验之前，我们利用完全可控、可逐小计验证的二维数值表环境，剥离了容易误导 RL 机理研究的表面混淆因素，并确立了 `strategy_split_anneal` 生效的能力门槛前提。

![白盒受控实验：词表偏置剥离、弱势策略拯救门槛与去混淆网格泛化](figures/fig3_whitebox_disentanglement_and_grid.png)

### 5.1 实验 2.1：双向技能持续预训练与 `--swap_labels` 词表偏置剥离
- **实验目的与待检验假设**：在符号规划任务中，模型频繁选择选项 `'A'` 可能同时混杂两种原因：（1）真正的底层计算技能偏差（CPT 注入了更多按行计算）；（2）词表表面偏置（模型天然偏爱首字符 `'A'`）。本实验旨在精确量化两者各自占比。
- **实验做法与控制变量**：基于 `Whetstone-99.5M` 基座，通过严格等量（`1,048,576` tokens）持续预训练构造三组模型：偏行 `R`、平衡 `B`、偏列 `C`。随后分别在默认标签（`'A'=行, 'B'=列`）与反转标签（`--swap_labels`, `'A'=列, 'B'=行`）下进行相同 80 步 `joint` RL（3 个种子），在冻结测试集（`frozen_sq_test`）上记录表面选 `'A'` 率 `P(token 'A')` 与真实选行率 `P(Row)`。
- **实验结果数据（图 3A）**：

| 技能注入组（冻结测试集, 3 seeds） | 默认标签 `P(token 'A')` = `P(Row)` | 反转标签 `P(token 'A')` | 反转标签 `P(Row)` = `1 - P('A')` |
| :--- | ---: | ---: | ---: |
| 偏行 `R` | **66.44%** | 34.05% | **65.95%** |
| 平衡 `B` | **66.33%** | **65.91%** | 34.09% |
| 偏列 `C` | **34.95%** | **72.76%** | **27.24%** |

- **数据证明的结论**：平衡组 `B` 在语义完全对调后，**依然执着地选择字符 `'A'`（`66.33%` vs `65.91%`）**，精确剥离出 **`+16 pp`** 的首字符词表先验偏置；与此同时，扣除该词表偏置后，偏行 `R` 与偏列 `C` 相对平衡组呈现出双向对称的底层技能偏移（约 `±16~18 pp`），证实了 CPT 能力偏向会真实地通过 RL 放大为策略选择偏向。

### 5.2 实验 2.2：`2×3` 零方差死锁消融 vs `2×2` 桥接因子实验（能力门槛定律）
- **实验目的与待检验假设**：当弱势范式的初始执行成功率极其低下时，单纯依靠分层信用分配和退火子步塑造能否“无中生有”地拯救它？拯救弱势策略是否要求基座先跨过一个非零的自举能力门槛？
- **实验做法与控制变量**：对比两套配对受控实验（均 3 种子）：
  1. *低于门槛组（`99.5M` `2×3` 三数加法）*：基座 Step-0 的弱势方案 `A_verified` 仅 **`3.29%`**（偏列 `C` 组）。在此起点上运行五方法因子消融（`joint`、`split_explore`、`joint_anneal`、`split_explore_format_anneal`、`split_explore_anneal`）；
  2. *跨过门槛组（`99.5M` `2×2` 两数加法桥接因子对照）*：用 25 步极短定向 SFT（`targeted_A`）将弱势方案 `B` 推过可用门槛至 Step-0 **`4.88%`**（对照等步数无关随机组 `matched_random`），再对比 `joint` 与 `split_explore` 80 步 RL。
- **实验结果数据（图 3B）**：
  - 在**低于门槛的 `2×3`** 上，虽然 `split_explore_anneal` 将预热期出现有效执行梯度信号的小组数从 `split_explore` 的 `31.3` 组大幅放大 **`5.8×` 至 `181.7` 组**（`joint` 仅 `20.7` 组），但终局 `A_verified` 仅由 `0.81%` 微升至 `1.01%`（`split_explore` `1.46%`），受制于 99.5M 的 3 数加法能力地板；
  - 在**跨过门槛的 `2×2` 桥接组（`targeted_A`）**上，`joint` 的弱势 `B_verified` 退化至 **`3.58%`**，而 **`split_explore` 将其大幅拯救至 `12.92%`（`+9.34 pp`）**；等步数无关对照 `matched_random` 上 `split_explore` 无此拯救效应（`18.42%` vs `joint 20.83%`）。
- **数据证明的结论**：分层信用分配与稀缺配额能大幅放大稀缺范式的有效学习信号（`5.8×`），但其转化为终局准确率增益遵循**能力门槛定律**：只有当弱势范式跨越最低自举能力门槛后，算法才能实现显著拯救。

### 5.3 实验 2.3：`Whetstone-645M + --explicit_dims` 解除 `17-token` 长度碰撞与未见 `3×2` 转置泛化
- **实验目的与待检验假设**：在早期 `99.5M` 非对称转置实验（仅对 `2×3` 做 RLVR，评测未见 `3×2`）中，`3×2` 格式合法率骤降至 **`1.4%`**。我们定位到在 `tokenizer/v1_32k` 逐数字分词下，`2×3` 与 `3×2` 输入总长**同为 `17 tokens`**（见附录图 A1B），导致小模型在 RoPE 位置上记住了「长 17 + 选 A ⇒ 输出 2 个小计」的伪捷径。本实验检验：**扩大规模至 `Whetstone-645M` 并前置显式维度表头 `--explicit_dims`（`rows=H cols=W\n`），能否同步消除词表偏置、打破长度碰撞并跨过 3 数加法门槛？**
- **实验做法与控制变量**：从 `Whetstone-645M` 主干（`step 24,000`）出发，在包含 `2×2, 2×3, 3×3, 4×2`（绝不含 `3×2`）且带 `--explicit_dims` 表头的数据集上完成 SFT，先用 `--swap_labels` 复测 Step-0 `p_a`；再仅在 **`2×3`** 上运行 120 步 RLVR（`joint`、`split_explore`、`split_explore_anneal` × 3 种子），在冻结测试集（`frozen_test`）上成对评测已见 `2×3` 与未见转置 `3×2`。
- **实验结果数据（图 3C）**：
  - **词表偏置随规模消失**：`645M` Step-0 在默认与反转标签下的 `p_a` 分别为 **`0.5142` 与 `0.5195`**，不再存在 `99.5M` 上 `+16 pp` 的首字符 `'A'` 偏置。
  - **冻结测试集去混淆转置结果（3 种子均值）**：

| 冻结测试集 (`frozen_test`, 3 seeds) | Seen `2×3` `p_a` | Seen `2×3` `A_verified` | Seen `2×3` `B_verified` | **Unseen `3×2` `free_format_ok`** | **Unseen `3×2` `A_verified`** | **Unseen `3×2` `free_verified`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `99.5M`（`17-token` 碰撞基线） | 0.0057 | 0.0101 | 0.2669 | **0.0140** | 0.0081 | 0.0081 |
| `645M` `joint`（`--explicit_dims`） | 0.0507 | 0.2128 | **0.4010** | 0.9972 | 0.1930 | 0.0743 |
| `645M` `split_explore`（`--explicit_dims`） | 0.0386 | 0.2102 | 0.3775 | 0.9975 | **0.1957** | 0.0763 |
| **`645M` `split_explore_anneal`**（`--explicit_dims`） | 0.0341 | **0.2300** | 0.3850 | **0.9982** | 0.1813 | **0.0818** |

- **数据证明的结论**：消除 `17-token` RoPE 长度碰撞与跨过模型容量门槛后，未见 `3×2` 转置格式合法率从 **`1.4%` 跃升至 `99.82%`**，3 加数 `A_verified` 跃升至 **`23.00%`（`2×3`）/ `18.13%–19.57%`（`3×2`）**；`split_explore_anneal` 取得了最高 `seen_2x3 A_verified (23.00%)` 与最高 `unseen_3x2 free_verified (8.18%)`。

---

## 第 6 章　实验三：双范式代码合成 RLVR 与跨尺度能力相图

![双范式 Python 代码 RLVR 主结果、互补机制与三尺度能力相图](figures/fig4_multiscale_code_rlvr_and_regime_map.png)

### 6.1 实验 3.1：`Qwen2.5-1.5B` 双范式代码 RLVR 主对比与配对 Bootstrap 检验
- **实验目的与待检验假设**：在真实开源预训练模型与多步 Python 代码合成任务上验证：（1）标准 GRPO 与加熵 DAPO 是否依然抹杀弱势函数式范式 `F`？（2）`strategy_split_anneal` 从偏置冷启动出发，能否同时击败标准 GRPO、加熵 DAPO 以及人工平衡起点 `balanced_grpo_joint`？
- **实验做法与控制变量**：以 `Qwen2.5-1.5B` 零样本基座为起点，先分别训练 12 步 `biased_sft`（85% `I` / 15% `F`, `lr = 3.5e-5`）与 `balanced_sft`（50% `I` / 50% `F`）各 3 个随机种子。随后在 10 个域内函数族上执行 **75 步在线 RLVR**（`batch_size = 8`, `G = 8`, `lr = 5e-6`, `max_new_tokens = 160`；`strategy_split_anneal` 设 `floor = 2`, 退火窗口 `H = 30`, $\lambda_0 = 0.5$），最终在 90 道域内 Dev 与 90 道严格留出的 OOD 题目上每题自由采样 `8` 次并测 `Forced-F / Forced-I`。
- **实验结果数据（图 4A–B）**：
  - `biased_grpo_joint` 与 `biased_grpo_dapo` 将域内 `P(F)` 从起点 `22.64%` 分别压垮至 **`6.99%` 与 `6.94%`**，未见 OOD `Forced-F` 同步跌至 `6.30%`（加熵并未保住 `F`）；
  - **`strategy_split_anneal`** 将域内 `P(F)` 翻倍保留在 **`14.44%`**、域内 `Forced-F` 保在 **`41.11%`**、OOD `Forced-F` 提升至 **`17.04%`**，并取得全场最高域内 `Pass@1 = 98.98%` 与未见 **OOD `Pass@1 = 29.63%`（`Pass@8 = 65.19%`）**。
  - **配对 Bootstrap 95% 置信区间（`N = 270` 题-种子对，2,000 次重采样）全部严格大于 0**：
    - 相对 `biased_grpo_joint`：OOD `Pass@1` **`+2.36 pp` (`[+0.09, +4.72] pp`)**，ID `P(F)` **`+7.45 pp` (`[+5.42, +9.58] pp`)**，ID `Forced-F` **`+7.41 pp` (`[+4.44, +10.74] pp`)**；
    - 相对 `biased_grpo_dapo`：OOD `Pass@1` **`+4.77 pp` (`[+2.31, +7.22] pp`)**，ID `P(F)` **`+7.50 pp` (`[+5.28, +9.81] pp`)**；
    - 相对人工平衡起点 `balanced_grpo_joint`：OOD `Pass@1` **`+4.03 pp` (`[+1.06, +7.27] pp`)**。
- **数据证明的结论**：在策略坍缩敏感区，`strategy_split_anneal` 不仅显著优于标准 GRPO 与加熵 DAPO，甚至无需事先人工平衡冷启动数据即可超越 `balanced_grpo_joint`。

### 6.2 实验 3.2：6 个未见 OOD 组合函数族的双范式互补机理拆解
- **实验目的与待检验假设**：定量揭示为什么“保留双范式”能战胜任意一种单极策略——包括偏置起点坍缩到 `I` 的 `biased_grpo_joint/dapo`，以及人工平衡起点过度漂向 `F` 的 `balanced_grpo_joint`。
- **实验做法与控制变量**：将实验 3.1 的 `270` 个题-种子对评测结果按 6 个严格留出的 OOD 函数族逐族拆分统计（3 种子均值 `Pass@1`）。
- **实验结果数据（图 4C）**：

| 未见 OOD 函数族（3 种子均值 `Pass@1`） | 天然契合范式 | `biased_grpo_joint` | `biased_grpo_dapo` | `balanced_grpo_joint` | **`strategy_split_anneal`** |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `nested_flatten_divisible`（嵌套展平过滤） | 显式栈循环 `I` | **71.94%** | 67.22% | 35.83% | **69.72%** |
| `cartesian_divisible_sums`（双表笛卡尔积整除） | 集合推导式 `F` | 49.44% | 42.22% | **68.89%** | **58.61%** |
| `matrix_transpose_zero_min`（矩阵转置减行极小） | `zip(*mat)` 推导 `F` | 14.72% | 13.33% | **25.56%** | **21.94%** |
| `tree_weighted_sum`（二叉树层级加权和） | 递归 / 栈均可 | 23.33% | 21.94% | 18.06% | **24.17%** |
| `nested_depth_weighted_sum`（嵌套深度加权和） | 递归 / 栈 | 1.94% | 1.94% | **3.06%** | 1.39% |
| `tree_leaf_values`（二叉树叶节点提取） | 递归 / 栈 | 2.22% | **2.50%** | 2.22% | 1.94% |

- **数据证明的结论**：
  - `biased_grpo_joint/dapo` 向 `I` 单极坍缩，虽守住了 `nested_flatten_divisible`（`67.2%–71.9%`），但在推导式天然占优的 `cartesian_divisible_sums` 与 `matrix_transpose_zero_min` 上损失 **`7–16 pp`**；
  - 相反，`balanced_grpo_joint` 因 50/50 起点反向极化至 `P(F) = 62.78%`，虽在 `F` 优势族表现出色，却使需要显式栈循环的 `nested_flatten_divisible` 从 **`71.94%` 暴跌至 `35.83%`**；
  - **`strategy_split_anneal` 是唯一同时守住循环族（`69.72%`）并大幅拉升推导式族（`58.61% / 21.94%`）与树递归族（`24.17%`）的方法**，直接解释了其总体 OOD `Pass@1` 全面胜出的内在机理。

### 6.3 实验 3.3：跨 `0.65B → 1.5B → 3.0B` 三尺度扩展与能力相图
- **实验目的与待检验假设**：检验上述规律在模型参数量横跨近 `5×`（自研 `Whetstone-645M` → `Qwen2.5-1.5B` → `Qwen2.5-3B`）时如何演化，精确界定 `strategy_split_anneal` 的有效区间与边界。
- **实验做法与控制变量**：采用完全对齐的 `12` 步 `85I/15F` 偏置冷启动协议（`645M` 使用 `iter_bias` 退火分支导出为 HF 模型接入同一脚本 `scripts/qwen_code_rlvr.py`），在三尺度上均以 3 个随机种子完成全部对比组评测。
- **实验结果数据（图 4D）**：

| 模型规模 | 实验组 / 方法 | 域内 `Pass@1` | 域内 `Pass@8` | 域内 `P(F)` | 域内 `Forced-F` | 域外 `Pass@1` | 域外 `Pass@8` | 域外 `P(F)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Whetstone-645M`** (`0.65B`) | `biased_sft` (`iter_biased12`) | 0.3630 | 0.7815 | 0.1472 | 0.0000 | 0.0014 | 0.0074 | 0.1361 |
| **`Whetstone-645M`** (`0.65B`) | `biased_grpo_joint` | 0.4357 | 0.8259 | 0.0880 | 0.0000 | 0.0014 | 0.0074 | 0.1143 |
| **`Whetstone-645M`** (`0.65B`) | `biased_grpo_dapo` | 0.4412 | 0.8148 | 0.0792 | 0.0000 | 0.0009 | 0.0074 | 0.0880 |
| **`Whetstone-645M`** (`0.65B`) | **`strategy_split_anneal`** | 0.4282 | **0.8333** | **0.1023** | 0.0000 | **0.0019** | **0.0148** | **0.1144** |
| **`Qwen2.5-1.5B`** (`1.5B`) | `zeroshot_base` | 0.4486 | 0.8778 | 0.2528 | 0.0000 | 0.1542 | 0.6444 | 0.2833 |
| **`Qwen2.5-1.5B`** (`1.5B`) | `biased_sft` | 0.8894 | 1.0000 | 0.2264 | 0.4222 | 0.2051 | 0.5926 | 0.2884 |
| **`Qwen2.5-1.5B`** (`1.5B`) | `biased_grpo_joint` | 0.9884 | 1.0000 | 0.0699 | 0.3370 | 0.2727 | 0.6407 | 0.1898 |
| **`Qwen2.5-1.5B`** (`1.5B`) | `biased_grpo_dapo` | 0.9838 | 1.0000 | 0.0694 | 0.3222 | 0.2486 | 0.6259 | 0.1819 |
| **`Qwen2.5-1.5B`** (`1.5B`) | `balanced_grpo_joint` | 0.9671 | 1.0000 | 0.6278 | 0.8667 | 0.2560 | 0.6444 | 0.5458 |
| **`Qwen2.5-1.5B`** (`1.5B`) | **`strategy_split_anneal`** | **0.9898** | **1.0000** | **0.1444** | **0.4111** | **0.2963** | **0.6519** | **0.2171** |
| **`Qwen2.5-3B`** (`3.0B`) | `zeroshot_base` | 0.8153 | 0.9556 | 0.5153 | 0.8667 | 0.3694 | **0.8111** | 0.4014 |
| **`Qwen2.5-3B`** (`3.0B`) | `biased_sft` | 0.9458 | 1.0000 | 0.1171 | 0.9444 | 0.3597 | **0.5704** | 0.3324 |
| **`Qwen2.5-3B`** (`3.0B`) | `biased_grpo_joint` | 0.9884 | 1.0000 | 0.0944 | 0.9407 | 0.3514 | 0.5778 | 0.3356 |
| **`Qwen2.5-3B`** (`3.0B`) | `biased_grpo_dapo` | 0.9898 | 1.0000 | 0.0898 | 0.9518 | 0.3542 | 0.5704 | 0.3333 |
| **`Qwen2.5-3B`** (`3.0B`) | **`strategy_split_anneal`** | 0.9880 | 1.0000 | **0.1046** | **0.9556** | **0.3579** | 0.5593 | 0.3310 |
| **`Qwen2.5-3B`** (`3.0B`) | `balanced_grpo_joint` | **0.9912** | 1.0000 | 0.8032 | 1.0000 | **0.3708** | **0.6296** | 0.6403 |

- **数据证明的三类能力区间规律**：
  1. **能力地板区（`0.65B Whetstone-645M`, `Forced-F = 0%`）**：即便在弱势范式尚未跨过复杂递归门槛的极限场景下，`strategy_split_anneal` 仍相对 `biased_grpo_dapo` 显著多保留 **`+2.31 pp` (`[+0.83, +3.75] pp`)** 域内 `P(F)`，但受限于基座代码容量地板，所有方法的 OOD `Pass@1` 均处于 `0.09%–0.19%`；
  2. **坍缩敏感甜蜜区（`1.5B Qwen2.5-1.5B`, `Forced-F = 42.2%`）**：弱势范式“会写但很脆弱”，最容易被混合基线压制彻底抹杀。此区间内 `strategy_split_anneal` 收益最大化，OOD `Pass@1` 全面显著击败所有基线；
  3. **高能力内化区（`3.0B Qwen2.5-3B`, `Forced-F = 94.4%`）**：双范式能力高度成熟，`strategy_split_anneal` 依然显著多保留 `P(F)`（vs `dapo` **`+1.48 pp`, `[+0.05, +2.96] pp`**）并提升 `Forced-F`（vs `joint` **`+1.48 pp`, `[+0.37, +2.96] pp`**）。**更具警示意义的反直觉发现是**：短短 12 步偏置 SFT 便将 `3B` 零样本的 OOD `Pass@8` 从 **`81.11%` 骤降锁死至 `57.04%`**；此时人工平衡冷启动 `balanced_grpo_joint` 获得最高 OOD `Pass@1 = 37.08%`（`Pass@8 = 62.96%`），证明在强基座阶段**源头数据范式平衡**与 **RL 分层信用分配**是上下游互补的两道防线。

---

## 第 7 章　结论、适用边界与训练实践启示

1. **核心科学结论**：RLVR 向单一推理范式坍缩并非单纯的超参问题，而是**「预训练/中训练天然语料偏置（`~3:1`）→ 穿透对称微调 → GRPO 跨范式混合基线压制 → 零方差吸收态」**的系统性因果链。本文提出的 `strategy_split_anneal` 通过 `floor = 2` 配额保障范式内方差、用 `free_mask` 隔离选择基线防虚假刷高、并以线性退火可验证子步塑造打破冷启动死锁，在坍缩敏感区（`1.5B`）实现了显著的 OOD 组合泛化提升。
2. **诚实的适用边界与可扩展方向**：
   - **显式策略识别器的推广**：本实验利用 AST 语法树（代码）和首 Token（表格）实现零噪声策略分类；对于策略边界模糊的开放域推理基准（如 LiveCodeBench、MATH-500），可将 `classify_paradigm` 自然替换为基于轨迹 Embedding 或执行迹的无监督策略聚类，再直接复用 `floor = 2` 簇内基线与 `free_mask` 隔离框架。
   - **上下游协同原则**：对于 `Forced-F` 极低的小模型，须先通过少量高质量 SFT 或中训练使其跨过自举门槛；对于高能力基座（如 `3B+`），需警惕哪怕极短的偏置 SFT 对 OOD `Pass@8` 潜能上限的永久折损，将「中训练/SFT 范式去偏」与「RL 阶段分层信用分配」结合使用。

---

## 附录 A　全栈预训练、核心数据结构与分布式 RL 系统工程

本附录集中归档支撑上述科学实验的全栈工程实现与性能剖析数据。

### A.1 四大核心数据结构与内存布局蓝图

![附录图 A1 Whetstone 四大核心数据结构与内存布局蓝图](figures/fig_app1_system_data_structures.png)

```mermaid
classDiagram
    class TokenCorpusV1 {
        +uint16[] bin_tokens "BOS=1 + doc_ids + EOS=2"
        +uint64[] idx_offsets "N+1 document boundaries"
        +int stride "max_seq_len - 1 = 2048"
        +bool all_targets_valid "true (skip mask reduce)"
    }
    class MidtrainInterleaveSpec {
        +int effective_targets "157,286,401 tokens/branch"
        +float replay_share "0.50 (256-doc contiguous blocks)"
        +float ast_code_share "0.35 (Stack V2 Edu pure I/F)"
        +float bilingual_share "0.15 (disjoint CS primitives)"
    }
    class HFRoPEExportBridge {
        +Tensor wq_wk_interleaved "(2i, 2i+1) layout"
        +Tensor wq_wk_halfsplit "(i, i+d/2) Llama/vLLM layout"
        +int ce_chunk_size "2048 tokens (128MB L2 tile)"
        +float max_logit_diff "atol < 1e-5 (prefill + KV)"
    }
    TokenCorpusV1 --> MidtrainInterleaveSpec : "block_strided_replay"
    TokenCorpusV1 --> HFRoPEExportBridge : "export_whetstone_to_hf"
```

1. **`whetstone-tokens/1` 磁盘 Memmap 与零填充滑窗（图 A1A）**：将文档按 `BOS=1 + ids + EOS=2` 紧致打包为 `uint16`（`.bin`），配合 `uint64[N+1]` 边界表（`.idx`）与词表指纹（`.meta.json`）。`MemmapPretrainDataset` 以 `stride = 2048` 切出共享 1 个边界 Token 的无填充滑窗，直接标记 `all_targets_valid = True` 跳过全 1 mask 归约与多余 `all_reduce`。受控退火分支以 `256-doc` 连续块采样消除网络盘随机缺页，并通过 `a·extra ≤ b·shared` 整数约束将三源精确交织至 **`157,286,401` tokens**。
2. **`17-Token` RoPE 网格碰撞与 `--explicit_dims` 表头（图 A1B）**：直观展示 `2×3` 与 `3×2` 在逐数字分词下 `pos 0..16` 完全重合导致的伪捷径，以及前置 `rows=H cols=W\n` 后的无歧义布局。
3. **RoPE `Q/K` 无损权重行置换桥接（图 A1C）**：`export_whetstone_to_hf.py` 对 `wq/wk` 执行 `view(n_heads, d/2, 2, -1).transpose(1, 2)`，将自研相邻实虚配对布局无损重排为 HuggingFace `LlamaForCausalLM` / `vLLM` 半分裂布局，Prefill 与 KV Cache 逐 Token 误差 **`atol < 1e-5`**。
4. **L2-分块交叉熵 `chunked_cross_entropy(chunk=2048)`（图 A1D）**：贴合 L40 单卡 **`96 MB` L2 Cache**，将 `[16384, 32768]` 未分块 logits+梯度（`3.22 GB`）切分为 8 个 `128 MB` Tile 逐块反传，BF16 数值误差仅 **`6.87e-5`**。

### A.2 `Whetstone-645M` 双语预训练主干与 4×L40 Roofline 调优

![附录图 A2 全栈系统工程性能：4×L40 预训练功耗墙 Roofline、三尺度 vLLM 加速与 verl 剖析](figures/fig_app2_pretrain_roofline_and_verl_infra.png)

- **模型规格与主干预训练**：`644,949,504` 参数（`dim=1536, n_layers=24, n_heads=24, n_kv_heads=6` GQA, `vocab=32,768`, `SwiGLU`, `RMSNorm`, 权重共享）。使用 WSD 调度完成 `step 2,100 → 24,000` 累计 **`12.583B` tokens**（`mixture_v3` 7 大源采样比例与全量 `31.71B` 语料偏差仅 **`±0.0209 pp`**），最终验证集 **`val_loss = 2.1402`, `val_ppl = 8.5011`**。
- **算子/显存/通信联合优化与 `300W` TDP 功耗墙实证（图 A2A）**：
  - 修复 `F.embedding` 默认 `float32` 输出导致的 49 次 `fp32 ↔ bf16` 隐式转型并接入原生融合 `F.rms_norm`（单卡直省 **`2.25 GB`** 显存）；
  - 叠加 `chunk=2048` L2-分块 CE、内层 `torch.compile`（保留 DDP C++ hooks 避免切碎计算图）、`cudnn` SDPA、`bf16_compress_hook`（`bucket_cap_mb=64`）与 `num_workers=2`；
  - 单卡 `bsz=8` 达 **`20,764 tok/s`**（标称 MFU `49.6%`, `28.47 GB`，较早期基线提速 `+50.0%`）；四卡 DDP 真实数据稳态 **`77,670.2 tok/s`**、冷启动 **`80,007 tok/s`**（相对原停机基线 `51,065 tok/s` **提速 `+52.1%–56.7%`**）。`nvidia-smi` 实时遥测证实 4 张 L40 触及 **`300W` TDP 功耗墙**后频率由 `2490 MHz` 降至 `1365–1455 MHz`（降频后实际硬件算力顶板约 `102.5 TFLOPS`），已达物理上限的 **`~85%`**。

### A.3 三尺度 `vLLM` PagedAttention 加速与 `4×L40 verl 0.10.0` 分布式闭环

| 模型 | HF SDPA (`tok/s` / 显存) | vLLM PagedAttention (`tok/s`) | Token 提速比 | `verl 0.10.0` 4×L40 单步耗时 | Actor MFU | 单卡峰值显存 |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: |
| `Whetstone-645M`（自研导出） | 2,925.5 / 2.08 GB | **14,993.7** | **5.13×** | `5.22–5.41 s/step` (`gen 2.15s`, `upd 1.60–1.65s`) | 17.3%–18.0% | **5.57–5.59 GB** |
| `Qwen2.5-1.5B` | 1,352.6 / 4.00 GB | **10,005.8** | **7.40×** | `7.90 s/step` (`gen 2.18s`, `upd 3.42s`) | 29.9% | 10.36 GB |
| `Qwen2.5-3B` | 928.5 / 7.14 GB | **5,814.8** | **6.26×** | — | — | — |

依托无损 RoPE 导出桥接，自研 `Whetstone-645M` 与开源 `Qwen2.5-1.5B` 在同一套 **4×L40 `verl 0.10.0`（FSDP + vLLM + Prefix Caching）** 工业栈上直接接入自定义 AST/沙箱奖励，并在 `Qwen2.5-1.5B` 上仅 `5` 步即复现了 `is_functional: 41.1% → 0.0%` 的标准 GRPO 策略坍缩（图 A2B–C）。

---

## 附录 B　代码模块、复现与数据资产索引

- **核心算法与任务环境**：[`scripts/qwen_code_rlvr.py`](../../scripts/qwen_code_rlvr.py)、[`composition_rl.py`](../../composition_rl.py)、[`envs/pyfunc_compose.py`](../../envs/pyfunc_compose.py)、[`composition_tasks.py`](../../composition_tasks.py)
- **语料审计与受控退火管线**：[`datatools/midtrain_code_bias.py`](../../datatools/midtrain_code_bias.py)、[`datatools/composition_cpt.py`](../../datatools/composition_cpt.py)
- **自研模型、系统优化与工业栈桥接**：[`model.py`](../../model.py)、[`losses.py`](../../losses.py)、[`trainer.py`](../../trainer.py)、[`distributed_train.py`](../../distributed_train.py)、[`launch_645m.py`](../../launch_645m.py)、[`scripts/export_whetstone_to_hf.py`](../../scripts/export_whetstone_to_hf.py)、[`scripts/verl_pyfunc_adapter.py`](../../scripts/verl_pyfunc_adapter.py)、[`scripts/run_verl_645m.sh`](../../scripts/run_verl_645m.sh)
- **编排脚本、图表生成与原始数据**：[`scripts/run_v6_code_suite.py`](../../scripts/run_v6_code_suite.py)、[`scripts/run_v6_grid_645m.py`](../../scripts/run_v6_grid_645m.py)、[`scripts/generate_v6_figures.py`](../../scripts/generate_v6_figures.py)、[`unified_metrics.json`](unified_metrics.json)、[`whetstone_645m_deconf_grid_summary.json`](whetstone_645m_deconf_grid_summary.json)、[`../v5_summary/all_metrics.json`](../v5_summary/all_metrics.json)
