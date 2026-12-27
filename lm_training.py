"""Shared CLI driver for causal LM pretraining and supervised fine-tuning."""

from __future__ import annotations

import math
import os
from contextlib import nullcontext

from transformers import AutoTokenizer

from datatools.tokenize_corpus import tokenizer_fingerprint
from distributed_train import process_group, select_checkpoint_rng, wrap_model
from evaluate import evaluate_lm
from model import Whetstone
from runlog import RunRecorder
from train_utils import (
    build_autocast_scaler,
    build_optimizer,
    build_val_loader,
    describe_model,
    init_wandb_if_needed,
    load_train_state,
    load_weights,
    resolve_model_config,
    save_final_weights,
    set_seed,
    should_evaluate,
)
from trainer import TrainState, lm_step, total_updates, train


def run_lm(stage, args, dataset_cls):
    """--resume_from overrides the SFT initializer. Bare weights start a fresh schedule."""
    weights = args.resume_from or getattr(args, "pretrained_path", None)
    for path in (weights, args.data_path, args.val_data_path):
        if path and not os.path.isfile(path):
            raise FileNotFoundError(path)
    for field in ("batch_size", "epochs", "accumulation_steps"):
        if getattr(args, field) < 1:
            raise ValueError(f"--{field} must be positive")
    if args.max_steps < 0:
        raise ValueError("--max_steps must be nonnegative")
    if not 0 <= args.warmup_ratio <= 1:
        raise ValueError("--warmup_ratio must lie in [0, 1]")
    args.stage = stage
    with process_group(args):
        _run(stage, args, dataset_cls, weights)


def _run(stage, args, dataset_cls, weights):
    primary = args.rank == 0
    if primary:
        os.makedirs(args.save_dir, exist_ok=True)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    args.tokenizer_fingerprint = tokenizer_fingerprint(tokenizer)
    args.lm_config = resolve_model_config(args, tokenizer.vocab_size, checkpoint_path=weights)
    ds = dataset_cls(args.data_path, tokenizer, max_length=args.max_seq_len)
    val_loader = build_val_loader(dataset_cls, args, tokenizer) if primary else None
    args.total_steps = total_updates(ds, args)
    args.global_batch_size = args.batch_size * args.accumulation_steps * args.world_size
    args.dropped_per_epoch = len(ds) % args.world_size

    model = Whetstone(args.lm_config).to(args.device)
    optimizer = build_optimizer(model, args)
    ctx, scaler = build_autocast_scaler(args.device, args.dtype)
    state = TrainState()
    checkpoint = load_weights(weights, model, "cpu", strict=True) if weights else None
    training_model = wrap_model(model, args)
    if args.world_size > 1:
        set_seed(args.seed + args.rank)
    if args.resume_from and "model_state_dict" in checkpoint:
        select_checkpoint_rng(checkpoint, args)
        state = TrainState(*load_train_state(checkpoint, optimizer, scaler))
    del checkpoint

    def evaluate():
        stats = evaluate_lm(model, val_loader, args.device, ctx, args.val_batches or None)
        if not math.isfinite(stats["loss"]):
            raise FloatingPointError(f"Non-finite validation loss over {stats['tokens']} targets")
        return stats

    wandb = None
    if primary:
        print(describe_model(model, args.lm_config, stage))
        print(f"world_size={args.world_size} global_batch={args.global_batch_size} "
              f"updates={args.total_steps} dropped_per_epoch={args.dropped_per_epoch}")
        wandb = init_wandb_if_needed(args, run_name=f"{stage}-bs{args.global_batch_size}")

    recording = RunRecorder.start(
        stage, args, config=args.lm_config, model=model,
        data_paths=[args.data_path, args.val_data_path, weights],
    ) if primary else nullcontext()
    with recording as recorder:
        if primary:
            print(f"run: {recorder.run_dir}")
        step = lm_step(
            training_model, args, ctx,
            compile=getattr(args, "compile", False),
            all_targets_valid=getattr(ds, "all_targets_valid", False),
        )
        initial_step = state.global_step
        state = train(
            training_model, optimizer, scaler, ds, args, step,
            state=state, evaluate=evaluate if val_loader is not None else None,
            recorder=recorder, wandb=wandb, token_weighted=True,
        )
        if not primary:
            return
        stop_at_step = getattr(args, "stop_at_step", 0) or 0
        if stop_at_step and state.global_step >= stop_at_step and state.global_step < args.total_steps:
            recorder.finish(status="paused", steps=state.global_step)
            print(f"Paused cleanly at step {state.global_step}!")
            return
        if val_loader is not None and (state.global_step == initial_step or not should_evaluate(state.global_step, args)):
            stats = evaluate()
            print(f"final val: loss={stats['loss']:.4f} ppl={stats['ppl']:.2f}")
            recorder.log_eval(state.global_step, epoch=min(state.epoch + 1, args.epochs), **stats)
        save_final_weights(f"{args.save_dir}/{stage}_final.pth", model, args.lm_config)
        recorder.finish(status="completed", steps=state.global_step)
    print("Training completed!")
