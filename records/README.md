# records：核心实验原始记录索引

本目录仅保留与**当前研究主线（预训练能力偏差、RLVR 策略坍缩与分层信用分配、Qwen2.5 + `verl` 代码外推、645M L40 MFU 优化）**直接相关的可复现文本与数值记录，不包含大模型权重、分词后 `.bin` 数据集或早期无关尝试的原始日志。

| 目录 | 对应阶段 | 核心内容与复算方式 |
|---|---|---|
| `v6_unified/` | **总览（Phase 1–4 统一闭环）** | `unified_metrics.json`、`REPORT.md`、`midtrain_645m_manifest.json`、645M/3B 采样基准与 `645M` 去混淆网格汇总。有完整 `results/` 时可用 `python scripts/summarize_unified_v6.py` 重算 |
| `v5_summary/` | **总览（Phase 1–3）** | `all_metrics.json` 与 `REPORT.md`：汇总全部 99.5M 白盒消融、Qwen2.5-1.5B 三种子代码 RLVR + Bootstrap CI、`verl`/vLLM 系统基准与 645M L40 MFU 数据。有完整 `results/` 时可用 `python scripts/summarize_all_v5.py` 重新生成 |
| `v5_whitebox/` | **Phase 1（99.5M 白盒）** | `phase1_summary.json`（Exp 1.1 正反标签交换、Exp 1.2 `2×3` 五方法及 `v5_rect_deconf` 长度碰撞诊断）、`bridge_factorial.json`（2×2 桥接因子对照）。有完整 `results/` 时可用 `python scripts/summarize_phase1_v5.py` 重建 |
| `v5_qwen_code/` | **Phase 2（`Qwen2.5-1.5B` + `verl`）** | 零样本/冷启动评估（`base_zeroshot.json`, `light_*_eval.json`）、HF vs vLLM 采样基准（`bench_hf.json`, `bench_vllm.json`）以及 4 卡 `verl 0.10.0` FSDP+vLLM 训练抽取指标与脱敏运行日志（`verl_metrics_extracted.json`, `verl_run.log`） |
| `composition_pilot/` | **白盒基础先导（99.5M 表格 CPT）** | 严格等量受控 CPT 干预（R / B / C / XR / XC / J / N）、单步技能探针与 3×2 先导诊断；全量重算：`python records/composition_pilot/summarize.py` |
| `v4_transfer/` | **真实语言先导（GSM8K）** | 独立英文应用题隔离迁移小样本检查；重算：`python records/v4_transfer/summarize.py` |
| `v3_pilot/` | **早期现象复核 & 645M 系统基准** | `rl/`（99.5M 三位数加减法 3 种子坍缩轨迹）、`skills/`（裸基座单步技能探针）、`l40/`（645M 20 步 4 卡预检）与 `l40_mfu_bench/`（Phase 3 v1 与 **v2** `F.rms_norm` + `chunk=2048` CE + `bf16_compress_hook` + 4 卡 DDP 实测矩阵：`single_gpu_opt_v2.json`, `ddp_4gpu_opt_v2.json`） |

## 工具命令

对使用原生 `runlog.RunRecorder` 产出的训练记录可使用分析脚本查看与绘图：

```bash
python analyze_runs.py list records/v3_pilot/l40 records/v3_pilot/l40_mfu_bench
python analyze_grpo.py records/v3_pilot/rl/grpo_metrics.jsonl --window 50
```

提交新的远程记录前，统一使用脱敏检查脚本替换绝对路径、内网 IP 与主机名：

```bash
python3 scripts/redact_records.py <record_dir>
```
