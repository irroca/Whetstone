# Whetstone 统一实验计划（99.5M → 645M → Qwen2.5 × `verl`）

**研究核心问题**：预训练/中训练语料中的解题范式偏差（Pretraining / Mid-training Capability Bias）如何在可验证强化学习（RLVR）中诱发策略坍缩并限制未见组合泛化；策略感知分层信用分配（`strategy_split_anneal`）能否跨越 **0.1B → 0.65B → 1.5B → 3B** 尺度与工业级 `verl` 栈稳定打破死锁并实现正向外推？

```mermaid
flowchart LR
    P1["Phase 1 (已完成): 99.5M 白盒机理\n标签交换 / 长度碰撞 / 2x2 桥接"] --> P2["Phase 2 (已完成): Qwen2.5-1.5B + verl\n双范式 Python RLVR 3 seeds 显著胜出"]
    P3["Phase 3 (已完成): 645M 预训练提速 v2\n51.1k → 77.7k–80.0k tok/s (达 300W 墙 ~85%)"] --> P4["Phase 4 (下一步): 统一闭环执行\nWSD 12.58B → 3 分支 1.05B 可控中训练\n→ HF 导出 → verl (645M + Qwen-3B)"]
    P2 --> P4
```

---

## 一、 阶段完成矩阵

| 阶段 | 模型与规模 | 核心代码 / 记录 | 状态 | 核心结论 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Whetstone 99.5M | `composition_tasks.py`, `composition_rl.py`, `records/v5_whitebox/` | **已完成** | 剥离 `+16 pp` 首 token `'A'` 词表偏置；定位 `2×3`/`3×2` 同为 `17 tokens` 长度碰撞（已加 `--explicit_dims` 修复）与 3 数加法阈值；2×2 桥接下 `split_explore` 将 `Forced-B` 提升 `+9.34 pp`（`3.58% → 12.92%`） |
| **Phase 2** | `Qwen2.5-1.5B`（3 seeds） | `envs/pyfunc_compose.py`, `scripts/qwen_code_rlvr.py`, `scripts/verl_pyfunc_adapter.py`, `records/v5_qwen_code/` | **已完成** | `strategy_split_anneal` 域内 `P(F)=14.44%`（vs `6.99%/6.94%`），6 个未见 OOD 族 `Pass@1` 相对 `grpo_joint`/`grpo_dapo`/`balanced_joint` 提升 **`+2.36 / +4.77 / +4.03 pp`**（95% Bootstrap CI 全 > 0）；vLLM 提速 `7.40×`；4×L40 `verl 0.10.0` `7.90s/step` |
| **Phase 3 (v2)** | Whetstone 645M（`644.95M`） | `model.py`, `losses.py`, `trainer.py`, `distributed_train.py`, `launch_645m.py`, `records/v3_pilot/l40_mfu_bench/` | **已完成** | `F.rms_norm` + BF16 残差 + `chunk=2048` L2-分块 CE + 内层 `torch.compile` + `bf16_compress_hook` + `num_workers=2`：单卡 `bench_train.py` **`20,764 tok/s`（`49.6%` 标称 MFU，`28.47 GB`）**；真实 `val.bin` 4×L40 DDP 冷启动 **`~80.0k tok/s`**、steps 2–12 稳态 **`77,670.2 tok/s`**（相对 `51,065 tok/s` 提速 **`+52.1%–56.7%`**）；已实测 `step_2100 → 2102` `bsz 4→8` 无损精确续训；`nvidia-smi` 证实 `300W` TDP 墙降频下已达物理算力顶板 **`~85%`** |
| **Phase 4** | **645M WSD + 中训练 + `Qwen2.5-3B` + `verl` 一体化** | `datatools/midtrain_code_bias.py`, `scripts/export_whetstone_to_hf.py`, `scripts/run_v6_code_suite.py`, `scripts/run_v6_grid_645m.py`, `records/v6_unified/` | **已完成** | `step 24,000` (`12.583B`, `val_ppl=8.5011`)；`384k` 代码源审计 `77.9% I : 22.1% F`；三分支等量退火诱发 `+27.5 pp` ID / `+37.2 pp` OOD `P(F)` 偏移；`645M` 无损接入 `verl 0.10.0` (`5.22–5.41 s/step`, `5.57 GB`)；完成 `0.65B→1.5B→3B` 三尺度曲线与去混淆 `2×3→3×2` 网格（合法率 `1.4%→99.8%`） |

---

## 二、 预训练提速 v2 与无损导出桥接要点

1. **核心加速改动（全部 `state_dict` 兼容 `step_2100_checkpoint.pth`）**：
   - `model.py`：显式对齐 embedding 输出至 autocast dtype 消除 49 次 `fp32 <-> bf16` 拷贝，并接入原生 `F.rms_norm`（单卡显存省 `2.25 GB`）；提供 `forward_hidden`、`compute_loss`、`enable_compiled_loss`。
   - `losses.py`：新增 `chunked_cross_entropy`（默认 `chunk_size=2048` 贴合 L40 `96 MB` L2 Cache，数值对齐误差 `6.87e-5`）。
   - `trainer.py` / `distributed_train.py` / `lm_training.py` / `dataset.py`：内层模块编译避免 Dynamo `DDPOptimizer` 切碎计算图；CUDA BF16 启用 `bf16_compress_hook` 与 `bucket_cap_mb=64`；`MemmapPretrainDataset` 标记 `all_targets_valid=True` 跳过全 1 mask 归约与多余 `all_reduce`。
   - `distributed_train.py` / `launch_645m.py`：支持忽略 `compile`/`attention_backend` 差异及样本对齐的 `(batch_size, accumulation_steps)` 升级（如 `bsz=4, accum=16 → bsz=8, accum=8`）。
2. **统一 `Whetstone → HuggingFace` 桥接**：
   - `scripts/export_whetstone_to_hf.py` 将 Whetstone 相邻 RoPE 布局 `(2i, 2i+1)` 重排为 `LlamaForCausalLM` 半分裂布局 `(i, i + head_dim//2)`（`tests/test_export_hf.py` 校验多 token 前向与 KV Cache 误差 `<1e-5`），让自研 **645M 与 `Qwen2.5-1.5B / 3B` 共享同一套 `verl` + vLLM 工业栈**。

---

## 三、 Phase 4：统一闭环算力排期（4×L40，按保守实测 `77,000 tok/s`）

| 阶段 | 内容 | 数据 / 步数 | 预计壁钟耗时 |
| :--- | :--- | :--- | ---: |
| **Stage A（主干预训练）** | `python launch_645m.py run --micro 8`：`step_2100 → step_24,000` | `21,900` 步 / `11.48B` 新增（累计 `12.58B`） | **41.4 h（1.73 天）** |
| **Stage B（可控中训练分支）** | 从 `step_24,000` 分叉跑 3 条退火冷却分支（`3e-4 → 3e-5`）：`Bal` (50I/50F)、`IterBias` (90I/10F)、`FuncBias` (10I/90F) | 每分支 `2,000` 步 / `1.05B` token（总 `13.63B` = `21.1 tok/param`） | **11.3 h（3 × 3.8 h）** |
| **Stage C（645M RLVR）** | 无损导出 3 分支至 HF → 统一跑 `grpo_joint` / `grpo_dapo` / `strategy_split_anneal`（3 seeds，接入 `verl` 栈） | 3 分支 × 3 方法 × 3 seeds | **10–14 h** |
| **Stage D（Qwen-3B 外推）** | `Qwen2.5-3B-Base` 在同一 `envs/pyfunc_compose.py` 题集跑 3 方法（2–3 seeds） | 补齐 `0.65B → 1.5B → 3B` 三尺度曲线 | **6–8 h** |
| **Stage E（去混淆符号）** | `Whetstone-645M` 跑 `composition_tasks.py --explicit_dims --swap_labels`（消除 `2×3/3×2` 17-token 碰撞）+ 冻结测试集收口 | 一次性 `test/ood` 评测 | **2–3 h** |
| **核心总计** | **打通自研预训练 × 可控中训练 × `Qwen2.5` 尺度外推 × `verl` Infra** | — | **~71–78 h（约 3.0–3.2 天）** |
| *可选 Stage A+* | *继续从 `step_24,000` 跑完 `step_60,492`（`31.71B` token），补齐过训练曲线* | *`36,492` 步 / `19.13B` 新增* | *+69.0 h（+2.88 天）* |
