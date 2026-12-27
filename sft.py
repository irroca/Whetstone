"""Supervised fine-tuning from a pretrained checkpoint."""

from __future__ import annotations

import argparse

from dataset import SFTDataset
from lm_training import run_lm
from train_utils import add_common_train_args, add_model_args


def main():
    parser = argparse.ArgumentParser()
    add_common_train_args(
        parser,
        learning_rate=1e-4,
        wandb_project="Whetstone-SFT",
        data_path="datasets/sft_512.jsonl",
    )
    add_model_args(parser)
    parser.add_argument("--pretrained_path", type=str, default="./results/pretrain_final.pth")
    args = parser.parse_args()

    run_lm("sft", args, SFTDataset)


if __name__ == "__main__":
    main()
