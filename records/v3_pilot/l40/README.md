# 四张 L40 上的 645M 预训练试跑

2026-12-21，单机四卡，PyTorch 2.10.0+cu128，bf16，默认 SDPA，未启用编译。模型参数和训练参数见 [645M 配置](../../../configs/whetstone_645m.json)，试跑覆盖项见 [启动器](../../../launch_645m.py) 的 `command`。步数上限为 20，warmup 比例 10%，最后做一次四批验证并保存模型与优化器。正式训练另行随机初始化。

[spec.json](spec.json) 与正式语料使用同样的七个源、版本和配比，预算缩小到 6400 万 token。这是从各源开头抽取的工程检查，可能与正式训练集重合。[verified.json](verified.json) 保留评测输入、语料配方和打包文件的校验值。训练集有 63,420,759 个 token，试跑只消费其中一部分。

| 实测项 | 结果 |
|---|---:|
| 每步预测目标数 | 4 卡 × 4 行 × 16 次累积 × 2048 = 524,288 |
| 累计预测目标数 | 10,485,760 |
| 第 1 / 20 步训练损失 | 10.5671 / 7.5479 |
| 第 20 步梯度范数 | 0.4400 |
| 验证损失（32,768 个目标） | 7.6727 |
| 训练段（至最后一条 train 日志） | 176.129 秒，59,534.6 token/s |
| 记录器全程（含验证和写盘） | 210.66 秒，49,776.5 token/s |

[metrics.jsonl](metrics.jsonl) 每一步一行，末行单列验证。[summary.json](summary.json) 汇总记录器全程。该试跑证明四卡训练、验证与落盘都能执行。20 步的学习率曲线比正式训练短得多，损失无法用于预测正式模型表现。

## 重现

从仓库根目录运行。先按[主 README](../../../README.md)准备七个评测集。使用单独的数据和输出目录，避免与正式任务一起调度。

```bash
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
env -u HF_HUB_OFFLINE CUDA_VISIBLE_DEVICES="" python -m datatools.build_corpus_v3 build \
  --spec records/v3_pilot/l40/spec.json --out_dir datasets/preflight_v3 --source_workers 3
PYTHONPATH=. python records/v3_pilot/l40/run_preflight.py
```

重新构建的耗时、文件时间戳和含有这些字段的 manifest 哈希会变化。逐项核对训练集、验证集和留出集的 `.bin` 与 `.idx`。初次试验的配方位于 `results/preflight_v3/spec.json`，这里保存了相同字节。试验不提供最终权重。
