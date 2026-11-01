"""Frozen-encoder depth adaptation.

The pretrained detector is never optimized. Every epoch trains the transferred
DPT under the adopted recipe, evaluates the EMA shadow on the collection
validation split, and selects ``depth_head.pt`` by validation loss only. Held-out
NYUv2/KITTI/DA-2K/DIODE images never enter this loop.

A run is resumable: ``training_state.pt`` stores the raw head, EMA shadow,
optimizer moments, schedule position and RNG state. The base fingerprint is
checked before and after, so silent encoder drift fails loudly.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset
from tqdm.auto import tqdm  # type: ignore[import-untyped]

from omni.depth_training.core.diagnostics import pseudo_label_diagnostics
from omni.depth_training.training.epoch import train_epoch, validate_epoch
from omni.depth_training.training.epoch_utils import BatchPlan, EpochSummary, plan_epoch
from omni.depth_training.training.optim import ModelEMA, WarmupCosine, adamw, set_adaptation_stage
from omni.depth_training.training.recipe import DepthRecipe
from omni.depth_training.training.run_setup import (
    _assert_base_unchanged,
    _freeze_base,
    _group_learning_rate,
    _log_epoch,
    _open_run,
    _seed,
    _submodule,
    _validate_fit_args,
)
from omni.depth_training.training.run_state import RunState, RunWriter, _using_state


def train_depth(
    model: nn.Module,
    train_data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]],
    val_data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]],
    recipe: DepthRecipe,
    output: Path,
    *,
    device: torch.device,
    precision: str = "fp32",
    resume: Path | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Adapt ``model.depth_head`` and return the run summary.

    ``output`` must be a fresh directory unless ``resume`` points at a previous
    run (directory or ``training_state.pt``), in which case ``output`` must be
    that run's directory. Existing checkpoints are never overwritten silently.
    """
    _validate_fit_args(device, precision)
    head = _submodule(model, "depth_head")
    run = _open_run(output, recipe, resume)
    if run.start_epoch >= recipe.epochs:
        raise ValueError(f"Run already reached epoch {run.start_epoch}; increase --epochs to continue.")
    base_fingerprint = _freeze_base(model)
    model.to(device)
    _seed(recipe.seed)
    plan = plan_epoch(train_data, recipe, recipe.epochs)
    objects = _build_training(head, recipe, plan, device, precision, run)
    writer = RunWriter(run, recipe, provenance)
    _log_start(run, recipe, plan, val_data, device, precision, provenance)
    _run_epochs(model, head, train_data, val_data, recipe, run, objects, writer, device, precision)
    if not (run.output / "depth_head.pt").is_file():
        raise ValueError("Training produced no supervised images and no checkpoint.")
    _assert_base_unchanged(model, base_fingerprint)
    return {
        "history": run.history,
        "best_loss": run.best,
        "best_epoch": run.best_epoch,
        "output": str(run.output),
        "resumed_from": str(run.state_path) if run.state_path is not None else None,
        "base_fingerprint": base_fingerprint,
        "base_unchanged": True,
    }


@dataclass
class _TrainingObjects:
    optimizer: torch.optim.Optimizer
    scheduler: WarmupCosine
    ema: ModelEMA
    scaler: torch.amp.GradScaler


def _build_training(
    head: nn.Module,
    recipe: DepthRecipe,
    plan: BatchPlan,
    device: torch.device,
    precision: str,
    run: RunState,
) -> _TrainingObjects:
    """Build the optimizer, schedule, EMA and scaler, restoring them when resuming.

    Resuming loads the saved head, EMA, optimizer and scheduler state into the new
    objects and restores the Python and Torch RNG streams.

    Args:
        head: Depth head being adapted; loaded in place from the saved state.
        recipe: Recipe supplying learning rates, schedule and EMA decay.
        plan: Epoch shape giving the total optimizer step count.
        device: Device training runs on.
        precision: Requested arithmetic mode; fp16 on CUDA enables the scaler.
        run: Run state whose saved artifacts are restored when it carries a state.

    Returns:
        The four training objects for this run.
    """
    optimizer = adamw(head, recipe)
    scheduler = WarmupCosine(optimizer, plan.steps, recipe)
    ema = ModelEMA(head, recipe.ema_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    if run.state is not None:
        head.load_state_dict(run.state["head"], strict=True)
        ema.load_state_dict(run.state["ema"])
        optimizer.load_state_dict(run.state["optimizer"])
        scheduler.load_state_dict(run.state["scheduler"])
        random.setstate(run.state["python_random"])
        torch.set_rng_state(run.state["torch_rng"])
    return _TrainingObjects(optimizer, scheduler, ema, scaler)


def _log_start(
    run: RunState,
    recipe: DepthRecipe,
    plan: BatchPlan,
    val_data: Any,
    device: torch.device,
    precision: str,
    provenance: dict[str, Any] | None,
) -> None:
    """Print the run banner before the first epoch.

    Args:
        run: Run state supplying the output directory and the first epoch.
        recipe: Recipe supplying the epoch horizon, batch shape and seed.
        plan: Training-side epoch shape used for the sample count.
        val_data: validation data, counted for the banner only.
        device: Device training runs on.
        precision: Requested arithmetic mode.
        provenance: Optional run metadata; its ``variant`` is shown when present.
    """
    variant = provenance.get("variant", "unknown") if provenance else "unknown"
    tqdm.write(
        f"Depth training | variant={variant} device={device} precision={precision} "
        f"train={plan.samples} val={plan_epoch(val_data, recipe).samples} "
        f"epochs={run.start_epoch + 1}-{recipe.epochs} "
        f"batch={recipe.batch_size}x{recipe.accumulation} (effective={recipe.effective_batch_size}) "
        f"seed={recipe.seed}"
    )
    tqdm.write(f"Output: {run.output}")


def _run_epochs(
    model: nn.Module,
    head: nn.Module,
    train_data: Any,
    val_data: Any,
    recipe: DepthRecipe,
    run: RunState,
    objects: _TrainingObjects,
    writer: RunWriter,
    device: torch.device,
    precision: str,
) -> None:
    """Run the remaining epochs until the horizon is reached or early stopping fires.

    Args:
        model: Detector with the frozen base and the depth head.
        head: Depth head being adapted.
        train_data: Collection training split.
        val_data: Collection validation split used for checkpoint selection.
        recipe: Adaptation recipe.
        run: Run state updated in place after every epoch.
        objects: Optimizer, schedule, EMA and scaler for the run.
        writer: Writer for checkpoints, history and state.
        device: Device training runs on.
        precision: Requested arithmetic mode.
    """
    for epoch in range(run.start_epoch, recipe.epochs):
        if _run_epoch(model, head, train_data, val_data, recipe, run, objects, writer, device, precision, epoch):
            break


def _run_epoch(
    model: nn.Module,
    head: nn.Module,
    train_data: Any,
    val_data: Any,
    recipe: DepthRecipe,
    run: RunState,
    objects: _TrainingObjects,
    writer: RunWriter,
    device: torch.device,
    precision: str,
    epoch: int,
) -> bool:
    """Train and validate one epoch, checkpointing only on validation improvement.

    Args:
        model: Detector with the frozen base and the depth head.
        head: Depth head being adapted.
        train_data: Collection training split.
        val_data: Collection validation split used for checkpoint selection.
        recipe: Adaptation recipe.
        run: Run state updated in place: best loss, best epoch and history.
        objects: Optimizer, schedule, EMA and scaler for the run.
        writer: Writer for checkpoints, history and state.
        device: Device training runs on.
        precision: Requested arithmetic mode.
        epoch: Zero-based index of the epoch to run.

    Returns:
        Whether early stopping asked to end the run after this epoch.
    """
    stage = set_adaptation_stage(head, epoch, recipe)
    started = time.perf_counter()
    train_stats, validation = _train_and_validate(
        model, head, train_data, val_data, recipe, objects, device, precision, epoch
    )
    diagnostics = pseudo_label_diagnostics(validation.samples)
    improved = validation.loss < run.best
    if improved:
        run.best, run.best_epoch = validation.loss, epoch
        writer.checkpoint(model, head, objects.ema, epoch, run.best, stage, diagnostics)
    row = _epoch_row(
        recipe, run, train_stats, validation, diagnostics, objects.optimizer, stage, epoch, improved, started
    )
    run.history.append(row)
    writer.append_history(row)
    _log_epoch(
        recipe, row, train_stats, validation, diagnostics, row["lr"], row["lr_preserve"], row["elapsed_seconds"]
    )
    writer.state_checkpoint(
        head, objects.ema, objects.optimizer, objects.scheduler, epoch, run.best, run.best_epoch
    )
    return _should_stop(recipe, run, epoch)


def _train_and_validate(
    model: nn.Module,
    head: nn.Module,
    train_data: Any,
    val_data: Any,
    recipe: DepthRecipe,
    objects: _TrainingObjects,
    device: torch.device,
    precision: str,
    epoch: int,
) -> tuple[EpochSummary, EpochSummary]:
    """Run one training pass and one validation pass on the EMA shadow.

    Args:
        model: Detector with the frozen base and the depth head.
        head: Depth head being adapted; updated by the training pass.
        train_data: Collection training split.
        val_data: Collection validation split used for checkpoint selection.
        recipe: Adaptation recipe.
        objects: Optimizer, schedule, EMA and scaler for the run.
        device: Device training runs on.
        precision: Requested arithmetic mode.
        epoch: Zero-based index of the epoch being run.

    Returns:
        Per-epoch summaries of both passes.
            train_stats: Training loss and supervision counts.
            validation: EMA validation loss and supervision counts.

    Raises:
        ValueError: If either pass supervised no images and produced a non-finite loss.
    """
    train_stats = train_epoch(
        model,
        head,
        train_data,
        recipe,
        device,
        precision,
        epoch,
        optimizer=objects.optimizer,
        scheduler=objects.scheduler,
        ema=objects.ema,
        scaler=objects.scaler,
    )
    if not math.isfinite(train_stats.loss):
        raise ValueError("Training produced no supervised images; refusing to select a checkpoint.")
    with torch.no_grad(), _using_state(head, objects.ema.state_dict()):
        validation = validate_epoch(
            model, head, val_data, recipe, device, precision, epoch, diagnostics=recipe.val_diagnostics
        )
    if not math.isfinite(validation.loss):
        raise ValueError("Validation produced no supervised images; refusing to fall back to training loss.")
    return train_stats, validation


def _should_stop(recipe: DepthRecipe, run: RunState, epoch: int) -> bool:
    """Decide whether patience on the collection-validation loss is exhausted.

    Args:
        recipe: Recipe supplying the patience in epochs.
        run: Run state holding the best epoch so far.
        epoch: Zero-based index of the epoch just finished.

    Returns:
        Whether to stop; a message is printed first when stopping.
    """
    if epoch - run.best_epoch < recipe.patience:
        return False
    tqdm.write(
        f"Early stopping after epoch {epoch + 1}; best collection-validation loss "
        f"was at epoch {run.best_epoch + 1}."
    )
    return True


def _epoch_row(
    recipe: DepthRecipe,
    run: RunState,
    train_stats: EpochSummary,
    validation: EpochSummary,
    diagnostics: dict[str, float],
    optimizer: torch.optim.Optimizer,
    stage: str,
    epoch: int,
    improved: bool,
    started: float,
) -> dict[str, Any]:
    """Assemble the history record written for one epoch.

    Args:
        recipe: Unused; kept so every per-epoch call takes the same arguments.
        run: Run state supplying the best loss and best epoch.
        train_stats: Training summary for the epoch.
        validation: Collection-validation summary for the epoch.
        diagnostics: Teacher-label diagnostics for the epoch.
        optimizer: Source of the reported adapter and preserve learning rates.
        stage: Adaptation stage name for the epoch.
        epoch: Zero-based index of the epoch.
        improved: Whether validation loss beat the run best.
        started: ``time.perf_counter`` reading taken before the epoch began.

    Returns:
        The row appended to ``history.jsonl``.
    """
    elapsed = time.perf_counter() - started
    return {
        "epoch": epoch,
        "stage": stage,
        "train_loss": train_stats.loss,
        "train_images": train_stats.images,
        "train_skipped": train_stats.skipped,
        "val_loss": validation.loss,
        "val_images": validation.images,
        "val_skipped": validation.skipped,
        "monitored_loss": validation.loss,
        "best_loss": run.best,
        "best_epoch": run.best_epoch,
        "improved": improved,
        "lr": _group_learning_rate(optimizer, "adapter"),
        "lr_preserve": _group_learning_rate(optimizer, "preserve"),
        "diagnostics": diagnostics,
        "parts": train_stats.loss_parts,
        "val_parts": validation.loss_parts,
        "elapsed_seconds": elapsed,
    }
