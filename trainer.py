"""The epoch loop shared by the DataLoader stages: pretrain, SFT, distill and DPO.

Each stage supplies how one batch becomes a loss. Everything around it lives
here, so three properties hold for all four stages at once:

* **Logging, evaluation and checkpoints happen right after an optimizer update.**
  Checked on every micro-batch instead, an evaluation due at update 1000 runs
  once for each micro-batch of the window that leaves the count at 1000.
* **A resumed run sees exactly the batches the interrupted one had left.** An
  epoch's order is a permutation seeded by ``seed + epoch``; a checkpoint records
  how many of its batches were consumed, the resumed sampler starts after them
  without loading them, and the RNG state comes back with the weights.
* **No host sync per micro-batch.** Losses and metrics are summed on the device
  and read when logged; token counts come from the mask before it is moved.
"""

from __future__ import annotations

import math
import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler

from distributed_train import gather_checkpoint_state, token_weighted_batches
from losses import masked_cross_entropy
from train_utils import accelerator_type, get_lr, optimizer_step, save_checkpoint, should_evaluate

# step_fn(batch) -> (loss to back-propagate, {name: scalar tensor to log}, target tokens)
StepFn = Callable[[Any], "tuple[torch.Tensor, dict, int]"]


@dataclass
class TrainState:
    epoch: int = 0
    step: int = 0  # batches of ``epoch`` already consumed
    global_step: int = 0  # optimizer updates
    loss: float = float("nan")


class EpochSampler(Sampler):
    """The permutation of ``range(size)`` seeded by ``seed + epoch``, minus its first ``skip``."""

    def __init__(self, size: int, seed: int, epoch: int, skip: int = 0, *, rank: int = 0, world_size: int = 1):
        if not 0 <= rank < world_size:
            raise ValueError("rank must be in [0, world_size)")
        self.size, self.seed, self.epoch, self.skip = size, seed, epoch, skip
        self.rank, self.world_size = rank, world_size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator)
        # Never duplicate a real example just to pad the final distributed step.
        end = self.size - self.size % self.world_size
        return iter(order[self.rank:end:self.world_size][self.skip:].tolist())

    def __len__(self) -> int:
        return max(0, self.size // self.world_size - self.skip)


def batches_per_epoch(dataset, args) -> int:
    world_size = getattr(args, "world_size", 1)
    if len(dataset) < world_size:
        raise ValueError("training dataset must contain at least world_size examples")
    return math.ceil((len(dataset) // world_size) / args.batch_size)


def total_updates(dataset, args) -> int:
    """Optimizer updates in the run, which the LR schedule spans.

    An epoch's trailing partial window is an update too: it is applied at epoch end.
    """
    per_epoch = math.ceil(batches_per_epoch(dataset, args) / args.accumulation_steps)
    total = args.epochs * per_epoch
    max_steps = getattr(args, "max_steps", 0) or 0
    return max(1, min(total, max_steps) if max_steps else total)


class _Meter:
    """Sums since the last log, kept on the device until they are read."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.loss: Optional[torch.Tensor] = None
        self.metrics: dict[str, torch.Tensor] = {}
        self.count = 0

    def add(self, loss: torch.Tensor, metrics: dict, weight: int = 1) -> None:
        loss = loss.detach().float()
        if weight != 1:
            loss = loss * weight
        self.loss = loss if self.loss is None else self.loss + loss
        for key, value in metrics.items():
            value = value.detach().float() if torch.is_tensor(value) else torch.tensor(float(value))
            if weight != 1:
                value = value * weight
            self.metrics[key] = self.metrics[key] + value if key in self.metrics else value
        self.count += weight

    def synchronize(self):
        """Reduce token-weighted losses only at logging boundaries."""
        count = self.loss.new_tensor(self.count, dtype=torch.float64)
        totals = torch.stack([self.loss, *self.metrics.values(), count])
        dist.all_reduce(totals)
        self.loss = totals[0]
        self.metrics = dict(zip(self.metrics, totals[1:-1]))
        self.count = int(totals[-1])

    def read(self) -> tuple[float, dict[str, float]]:
        means = {key: float(value) / max(1, self.count) for key, value in self.metrics.items()}
        return float(self.loss) / max(1, self.count), means


def lm_loss_fn(model, compile: bool = False, ce_chunk_size: int = 2048):
    """``(X, Y, mask) -> masked next-token cross-entropy`` of ``model``.

    For ``Whetstone`` models, ``compile`` compiles the inner forward + chunked
    linear cross-entropy directly on the unwrapped module while calls still
    route through ``DDP.__call__``, preserving C++ reducer hooks without
    Dynamo's ``DDPOptimizer`` splitting the fused Inductor graph.
    """
    raw = model.module if hasattr(model, "module") else model
    if hasattr(raw, "compute_loss"):
        if compile:
            raw.enable_compiled_loss(ce_chunk_size=ce_chunk_size)
        else:
            raw._compiled_loss_fn = None
        return lambda X, Y, mask=None: model(
            X, targets=Y, loss_mask=mask, ce_chunk_size=ce_chunk_size
        )

    def loss_fn(X, Y, mask):
        return masked_cross_entropy(model(X).logits, Y, mask)

    return torch.compile(loss_fn) if compile else loss_fn


def lm_step(model, args, ctx, compile: bool = False, all_targets_valid: bool = False) -> StepFn:
    """Masked next-token cross-entropy: the whole step for pretrain and SFT."""
    loss_fn = lm_loss_fn(model, compile)

    if all_targets_valid:
        def step(batch):
            X, Y, _ = batch
            tokens = int(X.numel())
            X = X.to(args.device, non_blocking=True)
            Y = Y.to(args.device, non_blocking=True)
            with ctx:
                loss = loss_fn(X, Y, None)
            return loss, {"loss": loss}, tokens

        return step

    def step(batch):
        X, Y, mask = batch
        tokens = int(mask.sum())
        X, Y, mask = (t.to(args.device, non_blocking=True) for t in (X, Y, mask))
        with ctx:
            loss = loss_fn(X, Y, mask)
        return loss, {"loss": loss}, tokens

    return step


def _fmt(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def train(
    model,
    optimizer,
    scaler,
    dataset,
    args,
    step_fn: StepFn,
    *,
    state: Optional[TrainState] = None,
    evaluate: Optional[Callable[[], dict]] = None,
    recorder=None,
    wandb=None,
    token_weighted: bool = False,
) -> TrainState:
    """Train from ``state`` to the end of ``args.epochs``, or ``args.max_steps`` updates.

    ``evaluate()`` returns held-out metrics and runs every ``args.val_every``
    updates. ``model`` is the module whose gradients are clipped and whose
    weights are checkpointed; ``step_fn`` may run a compiled wrapper of it.
    LM stages opt into weighting by valid targets across a full accumulation
    window. Other stages retain their per-microbatch objective.
    """
    state = state or TrainState()
    args.total_steps = getattr(args, "total_steps", None) or total_updates(dataset, args)
    max_steps = getattr(args, "max_steps", 0) or 0
    stop_at_step = getattr(args, "stop_at_step", 0) or 0
    if max_steps and state.global_step >= max_steps:
        return state
    if stop_at_step and state.global_step >= stop_at_step:
        return state
    batches = batches_per_epoch(dataset, args)
    world_size = getattr(args, "world_size", 1)
    rank = getattr(args, "rank", 0)
    distributed = world_size > 1
    token_weighted = token_weighted or distributed
    pin_memory = accelerator_type(args.device) == "cuda"
    meter = _Meter()
    last: dict = {}

    def checkpoint(name: str, epoch: int, consumed: int) -> None:
        extra = {}
        if hasattr(args, "warmup_ratio"):
            extra["warmup_ratio"] = args.warmup_ratio
        if distributed:
            extra["distributed"] = gather_checkpoint_state(args)
            if rank != 0:
                return
        save_checkpoint(
            f"{args.save_dir}/{name}_checkpoint.pth", model.module if distributed else model,
            optimizer, scaler, epoch, consumed, state.global_step, state.loss, args.lm_config, **extra,
        )

    def log(epoch: int, consumed: int, lr: float, grad_norm: float) -> None:
        if distributed:
            meter.synchronize()
            if recorder is not None:
                recorder.add_tokens(meter.count)
        state.loss, metrics = meter.read()
        meter.reset()
        if rank != 0:
            return
        print(
            f"Epoch[{epoch + 1}/{args.epochs}] ({consumed}/{batches}) "
            + " ".join(f"{key}={value:.4f}" for key, value in metrics.items())
            + f" lr={lr:.7f} global_step={state.global_step}"
        )
        if recorder is not None:
            recorder.log(state.global_step, epoch=epoch + 1, **metrics, lr=lr, grad_norm=grad_norm)
        if wandb is not None:
            wandb.log({**metrics, "lr": lr, "global_step": state.global_step})

    def update(epoch: int, consumed: int) -> bool:
        """Apply one optimizer update and what follows it. True when the run is over."""
        lr = get_lr(state.global_step + 1, args.total_steps, args.learning_rate,
                    getattr(args, "warmup_ratio", 0.1))
        for group in optimizer.param_groups:
            group["lr"] = lr
        # DDP has reduced the gradients, but an invalid loss can have finite
        # derivatives. Tell every rank to abort the update in that case.
        checked_loss = meter.loss
        if distributed:
            checked_loss = checked_loss.clone()
            dist.all_reduce(checked_loss)
        grad_norm = optimizer_step(model, optimizer, scaler, args.grad_clip, loss=checked_loss)
        state.global_step += 1
        state.step = consumed
        last.update(epoch=epoch, consumed=consumed, lr=lr, grad_norm=grad_norm)
        done = bool(max_steps) and state.global_step >= max_steps
        stopped = bool(stop_at_step) and state.global_step >= stop_at_step and not done
        if state.global_step == 1 or (args.log_step and state.global_step % args.log_step == 0) or done or stopped:
            log(**last)
        if evaluate is not None and (should_evaluate(state.global_step, args) or (stopped and args.val_every)):
            stats = evaluate()
            print("  val: " + " ".join(f"{key}={_fmt(value)}" for key, value in stats.items()))
            if recorder is not None:
                recorder.log_eval(state.global_step, epoch=epoch + 1, **stats)
            if wandb is not None:
                wandb.log({**{f"val_{k}": v for k, v in stats.items()}, "global_step": state.global_step})
        if (args.save_step and state.global_step % args.save_step == 0) or stopped:
            checkpoint("latest", epoch, consumed)
            if stopped and rank == 0:
                latest = f"{args.save_dir}/latest_checkpoint.pth"
                snap = f"{args.save_dir}/step_{state.global_step}_checkpoint.pth"
                if os.path.exists(latest) and not os.path.exists(snap):
                    os.link(latest, snap)
        return done or stopped

    model.train()
    for epoch in range(state.epoch, args.epochs):
        skip = state.step if epoch == state.epoch else 0
        state.epoch, state.step = epoch, skip
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=EpochSampler(len(dataset), args.seed, epoch, skip * args.batch_size,
                                 rank=rank, world_size=world_size),
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=(args.num_workers > 0 and pin_memory and args.epochs == 1),
            # Each iterator draws a worker seed; from the global RNG, that draw would
            # put a resumed run one step behind the dropout stream it restored.
            generator=torch.Generator().manual_seed(args.seed + epoch),
        )
        all_valid = getattr(dataset, "all_targets_valid", False)
        weighted = (
            token_weighted_batches(loader, args, all_targets_valid=all_valid)
            if token_weighted else ((batch, None) for batch in loader)
        )
        for step, (batch, weight) in enumerate(weighted, start=skip):
            flush = (step + 1) % args.accumulation_steps == 0 or step + 1 == batches
            # DDP's no_sync must cover both forward and backward.
            with model.no_sync() if distributed and not flush else nullcontext():
                loss, metrics, tokens = step_fn(batch)
                scaled = loss * weight if token_weighted else loss / args.accumulation_steps
                (scaler.scale(scaled) if scaler is not None else scaled).backward()
            meter.add(loss, metrics, tokens if token_weighted else 1)
            if recorder is not None and not distributed:
                recorder.add_tokens(tokens)
            if flush and update(epoch, step + 1):
                return state
        state.epoch, state.step = epoch + 1, 0
        if meter.loss is not None and epoch + 1 == args.epochs:
            log(**last)
        checkpoint(f"epoch_{epoch + 1}", epoch + 1, 0)
    return state
