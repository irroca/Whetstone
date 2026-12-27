"""Single-host torchrun support for pretraining and SFT.

The only model passed to evaluation and serialization is the underlying module.
Ranks use different dropout streams but shard one shared epoch permutation.
"""

from __future__ import annotations

import inspect
import os
from contextlib import contextmanager
from itertools import islice

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from runlog import file_fingerprint


@contextmanager
def process_group(args):
    """Configure one process per device. Ordinary python runs need no env vars."""
    args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    args.rank = 0
    if args.world_size == 1:
        yield
        return
    if args.world_size < 1:
        raise ValueError("WORLD_SIZE must be positive")
    if args.device.startswith("cuda"):
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        args.device = f"cuda:{local_rank}"
        backend = "nccl"
    elif args.device == "cpu":
        backend = "gloo"
    else:
        raise ValueError("torchrun requires --device cuda or --device cpu")
    dist.init_process_group(backend=backend)
    try:
        args.rank = dist.get_rank()
        yield
        dist.barrier()  # keep the group alive through the final rank-zero save
    finally:
        dist.destroy_process_group()


def wrap_model(model, args):
    if args.world_size == 1:
        return model
    devices = [torch.cuda.current_device()] if args.device.startswith("cuda") else None
    # RoPE is deterministic. There are no running statistics to synchronize.
    parameters = inspect.signature(DistributedDataParallel).parameters
    sync = "forward_sync_buffers" if "forward_sync_buffers" in parameters else "broadcast_buffers"
    return DistributedDataParallel(model, device_ids=devices, gradient_as_bucket_view=True, **{sync: False})


def token_weighted_batches(loader, args):
    """Weight a mean loss by its share of all targets in an accumulation window.

    This handles masked SFT, unequal document lengths and the short last batch.
    For DDP the denominator stays on-device after a scalar collective.
    """
    iterator = iter(loader)
    while window := list(islice(iterator, args.accumulation_steps)):
        counts = [int(batch[2].sum()) for batch in window]
        total = sum(counts)
        if args.world_size > 1:
            total = torch.tensor(total, device=args.device, dtype=torch.float32)
            dist.all_reduce(total)
        elif not total:
            raise ValueError("No target tokens in accumulation window. Check max_seq_len and the dataset.")
        for batch, count in zip(window, counts):
            # DDP averages the gradients once after the last local backward.
            # If every rank's mask is empty, 0/0 triggers the finite check
            # before a decay-only update can be applied.
            yield batch, (args.world_size * count) / total


def resume_signature(args):
    """A rank-local batch cursor only makes sense for the same data and layout."""
    signature = {k: getattr(args, k) for k in (
        "world_size", "batch_size", "accumulation_steps", "max_seq_len", "seed", "dtype",
        "learning_rate", "total_steps", "warmup_ratio", "weight_decay", "adam_beta1", "adam_beta2",
        "grad_clip", "tokenizer_fingerprint", "max_steps", "epochs", "stage",
    )}
    signature["compile"] = getattr(args, "compile", False)
    signature["backend"] = args.device.split(":")[0]
    signature["attention_backend"] = getattr(args, "attention_backend", "default")
    for field in ("n_heads", "dropout", "rope_theta", "norm_eps"):
        signature[field] = getattr(args.lm_config, field)
    data = file_fingerprint(args.data_path)
    signature["data"] = (data["bytes"], data["head_sha"])
    return signature


def gather_checkpoint_state(args):
    """Only touch this process's GPU. get_rng_state_all creates contexts on peers."""
    rng = {"torch": torch.get_rng_state()}
    if args.device.startswith("cuda"):
        rng["cuda_local"] = torch.cuda.get_rng_state()
    states = [None] * args.world_size
    dist.all_gather_object(states, rng)
    if args.rank == 0:
        return {"signature": resume_signature(args), "rng_by_rank": states}
    return None


def select_checkpoint_rng(checkpoint, args):
    """Validate a full resume and route the appropriate RNG to load_train_state."""
    saved = checkpoint.get("distributed")
    if saved is None and args.world_size == 1:
        if checkpoint.get("warmup_ratio", 0.1) != args.warmup_ratio:
            raise ValueError("Resume warmup_ratio differs from checkpoint")
        return
    if saved is None or args.world_size == 1:
        raise ValueError("Cannot change world_size on resume. Use bare final weights for a fresh run.")
    changed = [key for key, value in resume_signature(args).items() if saved["signature"].get(key) != value]
    if changed:
        raise ValueError(f"DDP resume settings differ from checkpoint: {', '.join(changed)}")
    checkpoint["rng_state"] = saved["rng_by_rank"][args.rank]
