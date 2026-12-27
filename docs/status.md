# Whetstone 当前项目状态（Live Status）

**更新日期**：2026-12-27  
**当前进展**：Phase 1–3 与 **预训练提速 v2 + 无损 HF 导出 + `step_2100 → 2102` 样本对齐续训校验** 已全部完成，现已具备一键启动 Phase 4（**645M WSD + 可控中训练 + `Qwen2.5-3B` + `verl` 一体化闭环**）条件。完整计划见 [docs/experiment-plan.md](experiment-plan.md)。

**回归验证**：
- 远端 4×L40 CUDA：`.venv/bin/python -m pytest tests/ -q -rs` → **`764 passed, 1 skipped in 70.45s`**（跳过项 `test_train_utils.py:177` 仅适用于 Apple Silicon）。
- 本地 macOS：提交前执行全量回归验证。

---

## 1. 预训练提速 v2 实测结果（`records/v3_pilot/l40_mfu_bench/`）

- **单卡 `bench_train.py`（`single_gpu_opt_v2.json`）**：
  - `cudnn, bsz=4, compile=True`：**`20,657 tok/s`**（`19.73 GB`, `89.3 TFLOPS`, **`49.3%` 标称 MFU**）。
  - `cudnn, bsz=8, compile=True`：**`20,764 tok/s`**（`28.47 GB`, `89.7 TFLOPS`, **`49.6%` 标称 MFU**，显存较优化前 `30.72 GB` 降低 `2.25 GB`）。
- **四卡 L40 DDP 端到端（`ddp_4gpu_opt_v2.json`，真实 `datasets/mixture_v3/val.bin`，`num_workers=2`）**：
  - 冷启动 steps 2–4：`79,655–80,007 tok/s`（相对 `pretrain_v3` 基线 `51,065.1 tok/s` 提速 **`+56.7%`**）。
  - steps 2–12 稳态均值：**`77,670.2 tok/s`**（`19,417.6 tok/s/GPU`, **`46.36%` 标称 MFU**，相对基线 **`+52.1%`**）。
- **300W TDP 物理算力墙测定**：`nvidia-smi` 实时采样证实，4 卡持续稠密 BF16 满载触及 `300W` 功耗墙后，SM 频率由 `2490 MHz` Boost（`181.05 TFLOPS`）降至 **`1365–1455 MHz`**（物理顶板 `~102.5 TFLOPS`），当前已利用物理算力上限的 **`~85%`**。`bsz=12` 进一步降频至 `1245–1275 MHz`（`72.6k tok/s`），确认 **`bsz=8, accum=8`** 为最优甜点。
- **非破坏性续训校验（`step_2100 → 2102`）**：原 `results/pretrain_v3/step_2100_checkpoint.pth`（`bsz=4, accum=16, consumed=33,600`）已实测以 `bsz=8, accum=8, cudnn, compile=True, num_workers=2` 无损续训（游标自动换算至 `16,800 → 16,808 → 16,816`）：step 2101 `loss=2.9045` / 8-batch `val=2.9740 (ppl=19.57)`，step 2102 `loss=2.7311`（**`77,192 tok/s`**）。远端 `results/pretrain_v3/` SHA-256 未改动，4 张 L40 已归还空闲（`0 MiB, 0%`）。

---

## 2. 已完成 Phase 1–2 要点

- **Phase 1（99.5M 白盒）**：完成正反标签交换（剥离 `+16 pp` `'A'` 先验）、`2×3/3×2` 17-token 长度碰撞诊断（已补充 `--explicit_dims` 修复并在单测验证）及 2×2 桥接因子对照（`Forced-B: 3.58% → 12.92%`）。
- **Phase 2（`Qwen2.5-1.5B` + `verl`）**：3 种子主实验 `strategy_split_anneal` 相比 `grpo_joint` / `grpo_dapo` / `balanced_joint` 在未见 OOD 族上提升 **`+2.36 / +4.77 / +4.03 pp`**（95% Bootstrap CI 全严格大于零）；vLLM 提速 `7.40×`；4 卡 `verl 0.10.0` 闭环 `7.90s/step`。

---

## 3. 下一步启动命令（Phase 4）

- 启动 Stage A（`step_2100 →` 目标步数，`bsz=8, accum=8, cudnn, compile=True, num_workers=2`）：
  `python launch_645m.py run --micro 8`
- 完成后无损导出 HF `LlamaForCausalLM` 直通 `verl` / vLLM：
  `python scripts/export_whetstone_to_hf.py --checkpoint results/pretrain_v3/pretrain_final.pth --tokenizer tokenizer/v1_32k --out_dir results/hf_whetstone_645m --dtype bfloat16`
