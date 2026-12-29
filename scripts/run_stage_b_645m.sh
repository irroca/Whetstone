#!/usr/bin/env bash
set -euo pipefail
cd /workspace/Whetstone

export CUDA_VISIBLE_DEVICES=0,1,2,3
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4

mkdir -p results/midtrain_645m records/v6_unified logs

for ARM in bal iter_bias func_bias; do
  SAVE_DIR="results/midtrain_645m/${ARM}"
  HF_DIR="results/hf_whetstone_645m_${ARM}"
  ZS_JSON="records/v6_unified/whetstone_645m_${ARM}_zeroshot.json"

  if [ ! -f "${SAVE_DIR}/pretrain_final.pth" ]; then
    echo "============================================================"
    echo "[Stage B] Running 4xL40 WSD Cooldown Mid-Training: ${ARM}"
    echo "============================================================"
    /workspace/Whetstone/.venv/bin/torchrun --standalone --nproc_per_node=4 pretrain.py \
      --resume_from results/midtrain_645m/trunk_24000_weights.pth \
      --tokenizer_path tokenizer/v1_32k \
      --data_path "datasets/midtrain_645m_v1/${ARM}.bin" \
      --val_data_path datasets/mixture_v3/val.bin \
      --val_batches 32 \
      --val_every 150 \
      --max_seq_len 2049 \
      --dtype bfloat16 \
      --epochs 1 \
      --batch_size 8 \
      --accumulation_steps 8 \
      --learning_rate 0.00021294 \
      --warmup_ratio 0.03 \
      --compile True \
      --attention_backend cudnn \
      --num_workers 2 \
      --log_step 25 \
      --save_step 1000 \
      --seed 2026 \
      --save_dir "${SAVE_DIR}"
  else
    echo "[Stage B] Cached ${SAVE_DIR}/pretrain_final.pth"
  fi

  if [ ! -f "${HF_DIR}/config.json" ]; then
    echo "[Stage B] Exporting ${ARM} to HuggingFace LlamaForCausalLM -> ${HF_DIR}"
    /workspace/Whetstone/.venv/bin/python scripts/export_whetstone_to_hf.py \
      --checkpoint "${SAVE_DIR}/pretrain_final.pth" \
      --tokenizer tokenizer/v1_32k \
      --out_dir "${HF_DIR}" \
      --dtype bfloat16
  fi

  if [ ! -f "${ZS_JSON}" ]; then
    echo "[Stage B] Zero-shot evaluating ${HF_DIR} on pyfunc_compose_v5 -> ${ZS_JSON}"
    CUDA_VISIBLE_DEVICES=0 /opt/conda/envs/mc-search-r1/bin/python scripts/qwen_code_rlvr.py eval \
      --policy_path "${HF_DIR}" \
      --data_dir datasets/pyfunc_compose_v5 \
      --out_json "${ZS_JSON}"
  fi
done

echo "[Stage B] ALL THREE 645M MID-TRAINING BRANCHES COMPLETED AND EXPORTED!"
