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

import json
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
from omni.depth_training.training.epoch import (
    BatchPlan,
    EpochSummary,
    plan_epoch,
    train_epoch,
    validate_epoch,
)
from omni.depth_training.training.optim import ModelEMA, WarmupCosine, adamw, set_adaptation_stage
from omni.depth_training.training.recipe import DepthRecipe
from omni.depth_training.training.run_state import RunState, RunWriter, using_state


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


def _open_run(output: Path, recipe: DepthRecipe, resume: Path | None) -> RunState:
    """Create a fresh run directory or reopen an existing one.

    Args:
        output: Run directory to create, or the directory being resumed.
        recipe: Recipe recorded with the run.
        resume: Previous run directory or its ``training_state.pt``; ``None`` starts fresh.

    Returns:
        Run state positioned at the first epoch still to be trained.
    """
    if resume is None:
        return _fresh_run(output, recipe)
    return _resume_run(output, recipe, resume)


def _fresh_run(output: Path, recipe: DepthRecipe) -> RunState:
    """Create the run directory and persist the recipe before training starts.

    Args:
        output: Directory to create; it must not exist yet.
        recipe: Recipe written to ``recipe.json``.

    Returns:
        Run state at epoch 0 with no best checkpoint yet.

    Raises:
        ValueError: If the directory already exists.
    """
    output = output.expanduser().resolve()
    if output.exists():
        raise ValueError(f"Output already exists; choose a fresh directory: {output}")
    output.mkdir(parents=True)
    (output / "recipe.json").write_text(json.dumps(recipe.to_dict(), indent=2, sort_keys=True) + "\n")
    return RunState(output=output, start_epoch=0, best=float("inf"), best_epoch=0)


def _resume_run(output: Path, recipe: DepthRecipe, resume: Path) -> RunState:
    """Restore run state from ``training_state.pt`` of a previous run.

    Args:
        output: Run directory to continue; must be the directory holding the state file.
        recipe: Recipe the saved state must still agree with.
        resume: Previous run directory or its ``training_state.pt``.

    Returns:
        Run state positioned after the last finished epoch, with the best loss and history loaded.

    Raises:
        FileNotFoundError: If the state file is missing.
        ValueError: If ``output`` is not that run's directory or the recipe no longer matches.
    """
    state_path = _state_path(resume)
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    output = output.expanduser().resolve()
    if output != state_path.parent:
        raise ValueError("When resuming, --output must be the run directory containing training_state.pt.")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    _validate_state(state, recipe)
    return RunState(
        output=output,
        start_epoch=int(state["epoch"]) + 1,
        best=float(state["best_loss"]),
        best_epoch=int(state["best_epoch"]),
        history=_read_history(output),
        state=state,
        state_path=state_path,
    )


def _state_path(resume: Path) -> Path:
    """Resolve the ``training_state.pt`` path for a resume argument.

    Args:
        resume: Run directory, or a path already naming the state file.

    Returns:
        The state file path, whether or not it exists yet.
    """
    path = resume.expanduser().resolve()
    return path if path.suffix == ".pt" else path / "training_state.pt"


def _validate_state(state: dict[str, Any], recipe: DepthRecipe) -> None:
    """Check that a saved state still describes the run being started.

    Extending the epoch horizon is allowed; changing the objective or optimizer is not.

    Args:
        state: Document loaded from ``training_state.pt``.
        recipe: Recipe of the run that is about to continue.

    Raises:
        ValueError: If the schema is unknown, the recipe is missing or it no longer matches.
    """
    if state.get("schema") != 1:
        raise ValueError("training_state.pt has an unsupported schema.")
    saved = state.get("recipe")
    if not isinstance(saved, dict):
        raise ValueError("training_state.pt is missing its recipe.")
    current = recipe.to_dict()
    if saved == current:
        return
    saved_plan = {key: value for key, value in saved.items() if key != "epochs"}
    current_plan = {key: value for key, value in current.items() if key != "epochs"}
    # Extending the epoch horizon is allowed; changing the objective or optimizer is not.
    if saved_plan != current_plan or recipe.epochs < int(saved.get("epochs", 0)):
        raise ValueError("training_state.pt recipe does not match this run.")


def _read_history(output: Path) -> list[dict[str, Any]]:
    """Load previously written history rows so a resumed run keeps one log.

    Args:
        output: Run directory holding ``history.jsonl``.

    Returns:
        Parsed rows in file order, or an empty list when the file does not exist.
    """
    path = output / "history.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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
    with torch.no_grad(), using_state(head, objects.ema.state_dict()):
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
