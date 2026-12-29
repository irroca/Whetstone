#!/usr/bin/env bash
set -euo pipefail
cd /workspace/Whetstone

export CUDA_VISIBLE_DEVICES=0,1,2,3
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export VLLM_USE_V1=1
export RAY_DEDUP_LOGS=0

MODEL_PATH="${1:-/workspace/Whetstone/results/v6_645m_code/sft_iter_biased12_s1}"
mkdir -p records/v6_unified logs

for MODE in standard_grpo strategy_anneal; do
  if [ "$MODE" = "standard_grpo" ]; then
    REWARD_FN="compute_score"
  else
    REWARD_FN="compute_score_strategy_anneal"
  fi
  export VERL_ANNEAL_CALLS=1280

  OUT_DIR="/workspace/Whetstone/results/v6_645m_code/verl_${MODE}_s1"
  LOG_FILE="/workspace/Whetstone/logs/verl_645m_${MODE}.log"
  rm -rf "$OUT_DIR"
  mkdir -p "$OUT_DIR"

  echo "============================================================"
  echo "[verl 4xL40] Whetstone-645M (${MODE} -> ${REWARD_FN})"
  echo "============================================================"

  /opt/conda/envs/mc-search-r1/bin/python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files=/workspace/Whetstone/datasets/pyfunc_compose_v5_verl/train.parquet \
    data.val_files=/workspace/Whetstone/datasets/pyfunc_compose_v5_verl/val.parquet \
    data.train_batch_size=32 \
    data.max_prompt_length=384 \
    data.max_response_length=192 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.actor.strategy=fsdp \
    actor_rollout_ref.actor.optim.lr=5e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=0.9 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    reward.custom_reward_function.path=/workspace/Whetstone/scripts/verl_pyfunc_adapter.py \
    reward.custom_reward_function.name="$REWARD_FN" \
    custom_reward_function.path=/workspace/Whetstone/scripts/verl_pyfunc_adapter.py \
    custom_reward_function.name="$REWARD_FN" \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name=whetstone_v6 \
    trainer.experiment_name="whetstone_645m_${MODE}" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=10 \
    trainer.val_before_train=True \
    trainer.default_local_dir="$OUT_DIR" > "$LOG_FILE" 2>&1

  echo "[verl 4xL40] Finished ${MODE}; log saved to ${LOG_FILE}"
done
