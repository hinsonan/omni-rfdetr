"""Frozen-encoder depth adaptation: start a run, then drive its epochs.

The pretrained detector is never optimized. Every epoch trains the transferred
DPT under the adopted recipe, evaluates the EMA shadow on the collection
validation split, and selects ``depth_head.pt`` by validation loss only. Held-out
NYUv2/KITTI/DA-2K/DIODE images never enter this loop.

A run is resumable: ``training_state.pt`` stores the raw head, EMA shadow,
optimizer moments, schedule position and RNG state. The base fingerprint is
checked before and after, so silent encoder drift fails loudly.

Reading order: ``train_depth`` first, then the helpers it calls, in the order it
calls them — open or resume the run, freeze and fingerprint the base, build the
training objects, then the per-epoch loop.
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

from omni.core.storage import atomic_torch
from omni.depth.core.checkpoint import save_depth_head
from omni.depth.training.epoch import (
    BatchPlan,
    EpochSummary,
    plan_epoch,
    train_epoch,
    validate_epoch,
)
from omni.depth.training.optim import adamw, set_adaptation_stage
from omni.depth.training.recipe import DepthRecipe
from omni.metrics.depth import depth_diagnostics
from omni.training.common.artifacts import (
    CHECKPOINT_DIR,
    checkpoint_path,
    environment_state,
    memory_peak,
    reset_memory_peak,
    run_identity,
    start_manifest,
    verify_resume,
)
from omni.training.common.optim import ModelEMA, WarmupCosine
from omni.training.common.publish import EpochPublisher
from omni.training.common.run_state import (
    RunState,
    append_history,
    open_run,
    restore_rng,
    save_training_state,
    using_state,
)
from omni.training.common.worker import ReportWorker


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
    keep_checkpoints: int = 3,
    report: bool = True,
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """Adapt ``model.depth_head`` and return the run summary.

    ``output`` must be a fresh directory unless ``resume`` points at a previous
    run (directory or ``training_state.pt``), in which case ``output`` must be
    that run's directory. Existing checkpoints are never overwritten silently.

    Args:
        model: Detector with the frozen base and the depth head.
        train_data: Collection training split.
        val_data: Collection validation split used for checkpoint selection.
        recipe: Adaptation recipe.
        output: Fresh run directory, or the directory being resumed.
        device: Device training runs on.
        precision: Requested arithmetic mode.
        resume: Previous run directory or its ``training_state.pt``.
        provenance: Collection provenance recorded in ``run.json`` and checkpoints.
        keep_checkpoints: Newest periodic checkpoints to keep; the best is always kept.
        report: Whether to run the background plot worker.
        allow_mismatch: Resume even when the recorded identity differs; recorded in ``run.json``.

    Returns:
        History, best loss and epoch, output path, resume source, and base identity.
    """
    _validate_fit_args(device, precision)
    head = _submodule(model, "depth_head")
    run = open_run(output, resume, recipe)
    if run.start_epoch >= recipe.epochs:
        raise ValueError(f"Run already reached epoch {run.start_epoch}; increase --epochs to continue.")
    base_fingerprint = _freeze_base(model)
    if run.state is not None:
        _validate_resume_base(run.output, base_fingerprint, getattr(model, "variant", None))
    identity = run_identity(
        variant=getattr(model, "variant", None), precision=precision, recipe=recipe.to_dict(), provenance=provenance
    )
    if run.state is None:
        start_manifest(run.output, identity=identity, environment=environment_state(device))
    else:
        verify_resume(run.output, identity, allow_mismatch=allow_mismatch)
    (run.output / CHECKPOINT_DIR).mkdir(exist_ok=True)
    model.to(device)
    _seed(recipe.seed)
    plan = plan_epoch(train_data, recipe, recipe.epochs)
    reporter = ReportWorker(run.output) if report else None
    publisher = EpochPublisher(run.output, keep_checkpoints=keep_checkpoints, reporter=reporter)
    objects = _build_training(head, recipe, plan, device, precision, run, publisher)
    status = "failed"
    if reporter is not None:
        reporter.start()
    try:
        _log_start(run, recipe, plan, val_data, device, precision, provenance)
        _run_epochs(model, head, train_data, val_data, recipe, run, objects, provenance, device, precision)
        if not (run.output / "depth_head.pt").is_file():
            raise ValueError("Training produced no supervised images and no checkpoint.")
        _assert_base_unchanged(model, base_fingerprint)
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        publisher.finish(
            status=status,
            final_epoch=run.history[-1]["epoch"] if run.history else None,
            best_epoch=run.best_epoch if run.history else None,
        )
    return {
        "history": run.history,
        "best_loss": run.best,
        "best_epoch": run.best_epoch,
        "output": str(run.output),
        "resumed_from": str(run.state_path) if run.state_path is not None else None,
        "base_fingerprint": base_fingerprint,
        "base_unchanged": True,
    }



def _validate_fit_args(device: torch.device, precision: str) -> None:
    """Reject precision choices the training loop cannot honor.

    Args:
        device: Device training will run on.
        precision: Requested arithmetic mode for the depth head.

    Raises:
        ValueError: If the precision is unknown, or a non-fp32 mode is asked for on CPU.
    """
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be fp32, fp16 or bf16.")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU training supports fp32 only.")


def _seed(seed: int) -> None:
    """Seed the Python and Torch RNGs used by sampling and augmentation.

    Args:
        seed: Seed applied to ``random`` and to Torch's default CPU generator.
    """
    random.seed(seed)
    torch.manual_seed(seed)


def _freeze_base(model: nn.Module) -> str | None:
    """Freeze the pretrained base in place and fingerprint it before training.

    The fingerprint is compared every epoch so silent encoder drift fails loudly.

    Args:
        model: Detector whose ``base`` submodule must stay frozen.

    Returns:
        Fingerprint of the base as found, or ``None`` when the model has no base module.

    Raises:
        RuntimeError: If a base parameter is still trainable after freezing.
    """
    base = getattr(model, "base", None)
    if not isinstance(base, nn.Module):
        return None
    from omni.prompts import fingerprint

    base_fingerprint = fingerprint(base)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    if any(parameter.requires_grad for parameter in base.parameters()):
        raise RuntimeError("Frozen base still exposes trainable parameters.")
    return base_fingerprint


def _validate_resume_base(output: Path, expected: str | None, variant: str | None) -> None:
    """Require the resumed run's best checkpoint to identify the same base.

    Args:
        output: Original run directory containing the best depth checkpoint.
        expected: Fingerprint of the base supplied for this resume.
        variant: Variant supplied for this resume.

    Raises:
        ValueError: If the checkpoint or base identity is missing or incompatible.
    """
    path = output / "depth_head.pt"
    if not path.is_file() or expected is None:
        raise ValueError("Cannot verify the original base for this depth resume.")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema") != 1
        or checkpoint.get("kind") != "omni-depth-head"
        or checkpoint.get("variant") != variant
        or checkpoint.get("base_fingerprint") != expected
    ):
        raise ValueError("Depth resume checkpoint belongs to a different or unidentified base.")


def _submodule(model: nn.Module, name: str) -> nn.Module:
    """``nn.Module.__getattr__`` is untyped; require a real child module."""
    value = getattr(model, name, None)
    if not isinstance(value, nn.Module):
        raise ValueError(f"Model has no {name.replace('_', ' ')}.")
    return value


def _assert_base_unchanged(model: nn.Module, expected: str | None) -> None:
    """Verify the frozen base still matches its pre-training fingerprint.

    Args:
        model: Detector whose ``base`` submodule was frozen.
        expected: Fingerprint recorded by ``_freeze_base``; ``None`` skips the check.

    Raises:
        RuntimeError: If the base fingerprint changed during training.
    """
    if expected is None:
        return
    base = getattr(model, "base", None)
    if not isinstance(base, nn.Module):
        return
    from omni.prompts import fingerprint

    if fingerprint(base) != expected:
        raise RuntimeError("Frozen base changed during training; checkpoint is invalid.")


@dataclass
class _TrainingObjects:
    optimizer: torch.optim.Optimizer
    scheduler: WarmupCosine
    ema: ModelEMA
    scaler: torch.amp.GradScaler
    publisher: EpochPublisher


def _build_training(
    head: nn.Module,
    recipe: DepthRecipe,
    plan: BatchPlan,
    device: torch.device,
    precision: str,
    run: RunState,
    publisher: EpochPublisher,
) -> _TrainingObjects:
    """Build the optimizer, schedule, EMA and scaler, restoring them when resuming.

    Resuming loads the saved head, EMA, optimizer, scheduler and scaler state into
    the new objects and restores the Python, NumPy and Torch RNG streams.

    Args:
        head: Depth head being adapted; loaded in place from the saved state.
        recipe: Recipe supplying learning rates, schedule and EMA decay.
        plan: Epoch shape giving the total optimizer step count.
        device: Device training runs on.
        precision: Requested arithmetic mode; fp16 on CUDA enables the scaler.
        run: Run state whose saved artifacts are restored when it carries a state.
        publisher: Per-epoch commit point carried with the objects.

    Returns:
        The training objects for this run.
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
        if scaler.is_enabled() and run.state.get("scaler"):
            scaler.load_state_dict(run.state["scaler"])
        restore_rng(run.state)
    return _TrainingObjects(optimizer, scheduler, ema, scaler, publisher)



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
    provenance: dict[str, Any] | None,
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
        provenance: Optional run metadata recorded in the checkpoint.
        device: Device training runs on.
        precision: Requested arithmetic mode.
    """
    for epoch in range(run.start_epoch, recipe.epochs):
        if _run_epoch(
            model, head, train_data, val_data, recipe, run, objects, provenance, device, precision, epoch
        ):
            break


def _head_payload(
    recipe: DepthRecipe,
    provenance: dict[str, Any] | None,
    model: nn.Module,
    head: nn.Module,
    ema: ModelEMA,
    epoch: int,
    best: float,
    stage: str,
    diagnostics: dict[str, float],
) -> dict[str, Any]:
    """Build the schema-1 depth checkpoint payload from the EMA head.

    Args:
        recipe: Recipe recorded in the checkpoint metadata.
        provenance: Optional run metadata recorded in the checkpoint metadata.
        model: Detector the checkpoint schema is built from.
        head: Depth head whose EMA shadow is written.
        ema: EMA shadow installed for the save and always restored.
        epoch: Zero-based index of the epoch the snapshot describes.
        best: Best collection-validation loss so far.
        stage: Adaptation stage name for the epoch.
        diagnostics: Teacher-label diagnostics for the epoch.

    Returns:
        The payload, ready for ``atomic_torch``.
    """
    metadata = {
        "recipe": recipe.to_dict(),
        "epoch": epoch,
        "best_val_loss": best,
        "stage": stage,
        "selection": "EMA collection validation loss; never NYUv2, KITTI, DA-2K or DIODE",
        "weights": "ema",
        "diagnostics": diagnostics,
        "provenance": provenance or {},
    }
    with using_state(head, ema.shadow):
        return save_depth_head(model, trained=True, metadata=metadata)



def _run_epoch(
    model: nn.Module,
    head: nn.Module,
    train_data: Any,
    val_data: Any,
    recipe: DepthRecipe,
    run: RunState,
    objects: _TrainingObjects,
    provenance: dict[str, Any] | None,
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
        provenance: Optional run metadata recorded in the checkpoint.
        device: Device training runs on.
        precision: Requested arithmetic mode.
        epoch: Zero-based index of the epoch to run.

    Returns:
        Whether early stopping asked to end the run after this epoch.
    """
    stage = set_adaptation_stage(head, epoch, recipe)
    started = time.perf_counter()
    reset_memory_peak(device)
    train_stats, validation = _train_and_validate(
        model, head, train_data, val_data, recipe, objects, device, precision, epoch
    )
    memory = memory_peak(device)
    diagnostics = depth_diagnostics(validation.samples)
    improved = validation.loss < run.best
    if improved:
        run.best, run.best_epoch = validation.loss, epoch
    payload = _head_payload(
        recipe, provenance, model, head, objects.ema, epoch, run.best, stage, diagnostics
    )
    if improved:
        atomic_torch(run.output / "depth_head.pt", payload)
    atomic_torch(checkpoint_path(run.output, epoch), payload)
    row = _epoch_row(
        recipe, run, train_stats, validation, diagnostics, objects.optimizer, stage, epoch, improved, started
    )
    row.update(memory)
    run.history.append(row)
    append_history(run, row)
    _log_epoch(
        recipe, row, train_stats, validation, diagnostics, row["lr"], row["lr_preserve"], row["elapsed_seconds"]
    )
    save_training_state(
        run.output,
        recipe,
        head,
        objects.ema,
        objects.optimizer,
        objects.scheduler,
        epoch=epoch,
        best_loss=run.best,
        best_epoch=run.best_epoch,
        scaler=objects.scaler,
    )
    objects.publisher.commit(epoch, history_rows=len(run.history), best_epoch=run.best_epoch)
    return _should_stop(recipe, run, epoch)


def _log_epoch(
    recipe: DepthRecipe,
    row: dict[str, Any],
    train_stats: EpochSummary,
    validation: EpochSummary,
    diagnostics: dict[str, float],
    lr_adapter: float,
    lr_preserve: float,
    elapsed: float,
) -> None:
    """Print one epoch's losses, supervision counts, learning rates and diagnostics.

    Args:
        recipe: Recipe supplying the epoch horizon.
        row: History record already appended for this epoch.
        train_stats: Training summary for the epoch.
        validation: Collection-validation summary for the epoch.
        diagnostics: Teacher-label diagnostics; omitted from the output when empty.
        lr_adapter: Current learning rate of the adapter parameter groups.
        lr_preserve: Current learning rate of the preserve parameter groups.
        elapsed: Wall-clock seconds spent in the epoch.
    """
    tqdm.write(
        f"Epoch {row['epoch'] + 1}/{recipe.epochs} stage={row['stage']} "
        f"train_loss={train_stats.loss:.5f} val_loss={validation.loss:.5f} "
        f"best_val_loss={row['best_loss']:.5f}@{row['best_epoch'] + 1} improved={row['improved']} "
        f"train_images={train_stats.images} val_images={validation.images} "
        f"train_skipped={train_stats.skipped} val_skipped={validation.skipped} "
        f"lr_adapter={lr_adapter:.3e} lr_preserve={lr_preserve:.3e} elapsed={elapsed:.1f}s"
    )
    tqdm.write(f"  train loss parts: {_format_parts(train_stats.loss_parts)}")
    tqdm.write(f"  val loss parts:   {_format_parts(validation.loss_parts)}")
    if diagnostics:
        tqdm.write(f"  collection-val teacher-label diagnostics: {_format_parts(diagnostics)}")


def _format_parts(parts: dict[str, float]) -> str:
    """Render named loss components as one sorted ``name=value`` line.

    Args:
        parts: Loss component totals or means keyed by name.

    Returns:
        Space-separated ``name=value`` pairs, or ``"none"`` when there are no parts.
    """
    if not parts:
        return "none"
    return " ".join(f"{name}={value:.4f}" for name, value in sorted(parts.items()))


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
    with torch.no_grad(), using_state(head, objects.ema.shadow):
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


def _group_learning_rate(optimizer: torch.optim.Optimizer, role: str) -> float:
    """Learning rate of the group for ``role`` ("adapter" or "preserve").

    Heads without adapter projections have only ``preserve_*`` groups, so the
    adapter rate is reported as the preserve rate rather than a made-up value.
    """
    for group in optimizer.param_groups:
        if str(group.get("name", "")).startswith(role):
            return float(group["lr"])
    if role == "adapter":
        return _group_learning_rate(optimizer, "preserve")
    raise ValueError(f"No optimizer parameter group for role {role!r}.")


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
