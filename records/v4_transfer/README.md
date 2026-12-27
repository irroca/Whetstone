# 英文应用题迁移先导

2026 年 12 月 22 日，按题目哈希顺序取 GSM8K 开发集前 32 题，比较同一 99.5M 模型在预训练结束与混合算术 SFT 结束时的输出。两者均未做英文应用题适配。使用同一聊天模板、相同英文指令、CPU 两线程 fp32 贪心解码，每题最多 128 个新 token。只对开发题做了模型推理。

| 检查点 | 正确且有 EOS | 无效格式 | 未生成 EOS | 两者重叠 | 平均生成 token |
|---|---:|---:|---:|---:|---:|
| 预训练结束 | 0/32 | 32/32 | 32/32 | 32/32 | 128.00 |
| 混合算术 SFT | 0/32 | 29/32 | 4/32 | 4/32 | 46.09 |

同一份 [SFT 权重](../v3_pilot/dev_greedy.jsonl.summary.json)在三位数加减法开发集自由贪心答对 232/256 题。这里有 28 题正常结束，只有 3 题给出合规数值，且都答错。语言、问题形式、技能、输出要求同时发生变化，裸基座也未接受聊天训练。样本少、解码预算短，无法据此判断算术能力是否迁移或估计正式基准成绩。

## 数据与计分

[构建器](../../transfer_math.py)核对 OpenAI 原版 GSM8K train 文件摘要。按 Unicode casefold 和压缩空白后的题干 SHA-256 升序，取前 512 题作为 dev，其余 6,961 题为所有实验臂共享的适配池。出现重复题即报错。[清单](manifest.json)保留拆分和词表指纹。只在训练目标中使用参考推导，去掉计算器标注。开发题只保留原题和评分所需的数值。此前对完整训练集做过题型筛查，开发集仅供探索。

提示只有固定系统指令和原问题。SVAMP 与 ASDiv 拼接 `Body` 和 `Question`，GSM-Symbolic 仅用变体题干。不给算式、原题答案、中间结果、拆分、参考解或示例。必须只有一个位于末尾的 `<answer>数值</answer>`，可带正负号、规范千位分隔和小数。按十进制精确比对，且须生成 EOS。未生成 EOS 与无法解析可重叠；同时给出忽略 EOS 的答案匹配率。长度含首个 EOS，排除之后的填充。

本项目协议不同于常见的 few-shot、提取末个数字等设置。GSM8K train 派生的 dev、SVAMP、ASDiv、GSM-Symbolic 均不能假定预训练已经去污染。现有预训练配方对 GSM8K test 做过 n-gram 筛查，仍可能有改写或近重复。适配阶段检查归一化后的训练题与评测题是否重合，不能排除模板重叠。

## 复算与复现

在仓库根目录执行。第一条复算仅依赖公开的[脱敏计数](pilot.json)和项目依赖。逐题结果、题干和权重均未公开。重新评分需要私有输出，重新生成还需要对应权重与架构文件。查看检查点和报告 SHA-256，区分权重变化和运行环境造成的差异。

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python records/v4_transfer/summarize.py
python -m pytest tests/test_transfer_math.py -q

P=results/transfer_pilot
mkdir -p "$P"
curl -fsSL https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl -o "$P/train.jsonl"
python transfer_math.py prepare --train "$P/train.jsonl" --out_dir "$P/data"
cmp "$P/data/manifest.json" records/v4_transfer/manifest.json
for arm in base arith_sft; do
  ckpt=results/pretrain_v2/pretrain_final.pth
  if [ "$arm" = arith_sft ]; then ckpt=results/plan_v3_100m/seed1/mixed/sft/sft_final.pth; fi
  python transfer_math.py eval --dataset gsm8k_dev --eval_path "$P/data/dev.jsonl" \
    --checkpoint "$ckpt" --device cpu --dtype float32 --protocol direct --limit 32 \
    --max_new_tokens 128 --out "$P/${arm}_dev_32.json"
done
python records/v4_transfer/summarize.py --raw "$P/base_dev_32.json" "$P/arith_sft_dev_32.json" > "$P/recomputed.json"
diff -u records/v4_transfer/pilot.json "$P/recomputed.json"
```

## 直接迁移与等量再适配

正式研究先冻结对照与处理检查点，在每个训练种子内成对执行。以下示例需设置 `CONTROL`、`TREATMENT`、`P` 和 `SEED`，并使用独立输出目录。先测直接迁移，再对双方使用同一份 SFT、相同训练种子、顺序、更新预算和超参。最长示范为 523 token，取 544 防止截断。使用同一设备、同一解码预算，各自只与同种协议下的另一臂比较。示例中的再适配尚未跑过。

```bash
set -eu
for arm in control treatment; do
  ckpt="$CONTROL"
  if [ "$arm" = treatment ]; then ckpt="$TREATMENT"; fi
  out="$P/paired/seed$SEED/$arm"
  python transfer_math.py eval --dataset gsm8k_dev --eval_path "$P/data/dev.jsonl" \
    --checkpoint "$ckpt" --device cuda --dtype bfloat16 --protocol direct --out "$out/direct.json"
  python sft.py --pretrained_path "$ckpt" --tokenizer_path tokenizer/v1_32k \
    --data_path "$P/data/sft.jsonl" --max_seq_len 544 --epochs 1 --seed "$SEED" \
    --batch_size 4 --accumulation_steps 8 --learning_rate 2e-5 --save_step 0 \
    --device cuda --dtype bfloat16 --save_dir "$out/sft"
  python transfer_math.py eval --dataset gsm8k_dev --eval_path "$P/data/dev.jsonl" \
    --checkpoint "$out/sft/sft_final.pth" --device cuda --dtype bfloat16 \
    --protocol adapted --adaptation_dir "$P/data" --out "$out/adapted.json"
done
for protocol in direct adapted; do
  python paired.py "$P/paired/seed$SEED/control/$protocol.json" "$P/paired/seed$SEED/treatment/$protocol.json"
done
```

`--protocol` 是实验者声明。工具对适配文件进行摘要核对和重叠检查，无法从裸权重推断训练史。另存 SFT 运行日志并核对两臂的输入权重、数据摘要、更新步数与监督 token 数。若模型只有在适配后才改善，应报告为给定训练预算下的适配收益。按题配对的检验无法覆盖训练种子间变异。

## 正式只读评测入口

冻结方案后，使用相同 `eval` 命令替换 `--dataset` 和 `--eval_path`，移除 `--limit`，每个结果用新路径。只接受指定原版文件摘要，拒绝训练文件或预先过滤的子集。下表是输入格式检查，未生成测试答案。

| 参数 | 官方原始文件 | 数值可评分数 / 全部 |
|---|---|---:|
| `gsm8k` | [OpenAI test.jsonl](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl) | 1,319 / 1,319 |
| `svamp` | [SVAMP.json](https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json) | 1,000 / 1,000 |
| `asdiv` | [ASDiv.xml](https://raw.githubusercontent.com/chaochun/nlu-asdiv-dataset/master/dataset/ASDiv.xml) | 2,084 / 2,305 |
| `gsm_symbolic` | [Apple main、p1、p2 各自的 test.jsonl](https://huggingface.co/datasets/apple/GSM-Symbolic/tree/93b5b3758d9d9841ffe81d6cd2ae2b030685b078) | 5,000、5,000、2,500，均可评分 |

ASDiv 中时间、多值等 221 个不支持的参考答案仍生成输出。全体分母的 `accuracy` 是该评分器下的保守值，另报 `scorable_accuracy` 和覆盖数，不能将子集分数写成全量成绩。GSM-Symbolic 在逐项结果保留模板与实例 ID，推断时应按模板聚类。它与 GSM8K test 有共同来源，各变体也共享模板，不能视为独立重复实验。
