# records：核心实验原始记录索引

本目录仅保留与**当前研究主线（语料先验因果 → 零人工 SFT 三大真值检验 → `Qwen2.5-1.5B` 组件消融 → 跨尺度能力相图 → 全栈系统工程）**直接相关的可复现文本与数值记录。

| 目录 | 核心内容与复算方式 |
|---|---|
| `v6_unified/` | **总报告与核心汇总**：`REPORT.md`、`truth_tests_summary.json`（官方 `3B-Instruct` 15/15、真实 `MBPP(500)/HumanEval(164)` 3s、180 步 `R1-Zero`）、`qwen15b_extended.json`（1.5B 消融与 60 步 R1-Zero）、`unified_metrics.json`、`midtrain_645m_manifest.json`、645M/3B 采样基准及 **8 张高清图表** |
| `v5_summary/` | `all_metrics.json`：`Qwen2.5-1.5B` 三种子代码 RLVR + Bootstrap CI、`verl`/vLLM 系统基准与 `645M` L40 MFU 数据 |
| `v5_qwen_code/` | `Qwen2.5-1.5B` 零样本/冷启动评估（`base_zeroshot.json`, `light_*_eval.json`）、HF vs vLLM 采样基准与 `4×L40 verl 0.10.0` 日志与抽取指标 |
| `v3_pilot/` | `l40/`（645M 20 步 4 卡预检）、`l40_mfu_bench/`（`single_gpu_opt_v2.json`, `ddp_4gpu_opt_v2.json` Roofline 调优矩阵）及早期先导记录 |

提交新的远程记录前，统一使用脱敏检查脚本替换绝对路径、内网 IP 与主机名：

```bash
python3 scripts/redact_records.py <record_dir>
```
