"""Causal LM pretraining."""

from __future__ import annotations

import argparse

from dataset import build_pretrain_dataset
from lm_training import run_lm
from model import ATTENTION_BACKENDS, set_attention_backend
from train_utils import add_common_train_args, add_model_args, str2bool


def main():
    parser = argparse.ArgumentParser()
    add_common_train_args(
        parser,
        learning_rate=5e-4,
        wandb_project="Whetstone-Pretrain",
        data_path="datasets/pretrain.jsonl",
    )
    add_model_args(parser)
    parser.add_argument(
        "--compile",
        type=str2bool,
        default=False,
        help="torch.compile the training forward and loss: a one-off compile, then fused norm, "
             "activation and cross-entropy kernels. Evaluation and checkpoints use the uncompiled module",
    )
    parser.add_argument(
        "--attention_backend",
        choices=sorted(ATTENTION_BACKENDS),
        default="default",
        help="SDPA backend order: 'cudnn' tries cuDNN's fused attention before flash, 1.5x faster "
             "on an H800; bench_train.py --attention_backends compares them on a card",
    )
    parser.add_argument(
        "--stop_at_step",
        type=int,
        default=0,
        help="pause cleanly after logging, validating (if due), and snapshotting at this global "
             "step without changing the LR schedule total_steps or resume signature",
    )
    args = parser.parse_args()
    set_attention_backend(args.attention_backend)

    run_lm("pretrain", args, build_pretrain_dataset)


if __name__ == "__main__":
    main()
