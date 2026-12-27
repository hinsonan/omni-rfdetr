"""Frozen-encoder depth adaptation: start a run, then drive its epochs.

The pretrained detector is never optimized. Every epoch trains the transferred
DPT (plus optional depth-only head/encoder layers) under the adopted recipe,
evaluates the EMA shadow on the collection validation split with full-validation
dense and ordinal diagnostics, and selects ``checkpoints/best_model/best_model.pt``
by the recipe's fixed ``selection_metric`` (source-macro aligned inverse-depth
``abs_rel`` by default). Held-out NYUv2/KITTI/DA-2K/DIODE images never enter this loop.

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
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from torch.utils.data import Dataset
from tqdm.auto import tqdm  # type: ignore[import-untyped]

from omni.core.artifacts import (
    DEPTH_HEAD,
    best_head_path,
    best_task_head_path,
    checkpoint_path,
    environment_state,
    epoch_task_head_path,
    memory_peak,
    reset_memory_peak,
    run_identity,
    start_manifest,
    top_best_epochs,
    update_manifest,
    verify_resume,
    write_json,
)
from omni.core.optim import ModelEMA, WarmupCosine
from omni.core.publish import EpochPublisher
from omni.core.run_state import (
    RunState,
    append_history,
    open_run,
    restore_best_head,
    restore_rng,
    save_training_state,
    using_state,
)
from omni.core.storage import atomic_copy, atomic_torch, atomic_write_bytes, file_record
from omni.core.trainer import BatchPlan, assert_base_unchanged, freeze_base, seed_all, submodule, validate_fit_args
from omni.core.worker import ReportWorker
from omni.depth.core.checkpoint import save_depth_head
from omni.depth.core.validation import flatten_validation_diagnostics
from omni.depth.training.epoch import (
    EpochSummary,
    plan_epoch,
    train_epoch,
    validate_epoch,
)
from omni.depth.training.optim import adamw, set_adaptation_stage
from omni.depth.training.recipe import DepthRecipe
from omni.metrics.depth import depth_diagnostics

_SELECTION_NOTES = {
    "val_loss": (
        "EMA training-split validation loss, guarded by aggregate abs_rel and combined ordinal "
        "pair accuracy within selection_guard_tolerance; never NYUv2, KITTI, DA-2K or DIODE"
    ),
    "val_abs_rel": (
        "EMA training-split validation diagnostic abs_rel, minimized, guarded by combined "
        "ordinal pair accuracy within selection_guard_tolerance; never NYUv2, KITTI, DA-2K or DIODE"
    ),
    "val_delta1": (
        "EMA training-split validation diagnostic delta1, minimized as 1 - delta1, guarded by "
        "aggregate abs_rel and combined ordinal pair accuracy within selection_guard_tolerance; "
        "never NYUv2, KITTI, DA-2K or DIODE"
    ),
    "val_abs_rel_macro": (
        "EMA training-split validation source-macro diagnostic abs_rel, minimized, excluding "
        "sources with fewer than validation_macro_min_images scored images and guarded by "
        "aggregate abs_rel and combined ordinal pair accuracy within selection_guard_tolerance; "
        "never NYUv2, KITTI, DA-2K or DIODE"
    ),
}
_DIAGNOSTIC_KEYS = {
    "val_abs_rel": "abs_rel",
    "val_delta1": "delta1",
    "val_abs_rel_macro": "abs_rel_macro",
}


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
    keep_checkpoints: int = 5,
    keep_best: int = 1,
    report: bool = True,
    allow_mismatch: bool = False,
    depth_pretrained: bool = True,
    arguments: dict[str, Any] | None = None,
    on_run_ready: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Adapt ``model.depth_head`` and return the run summary.

    ``output`` must be a fresh directory unless ``resume`` points at a previous
    run (directory, ``training_state.pt``, or ``state-NNNN.pt``), in
    which case ``output`` must be that run's directory. Existing checkpoints are
    never overwritten silently.

    Args:
        model: Detector with the frozen base and the depth head.
        train_data: Collection training split.
        val_data: Collection validation split used for checkpoint selection.
        recipe: Adaptation recipe.
        output: Fresh run directory, or the directory being resumed.
        device: Device training runs on.
        precision: Requested arithmetic mode.
        resume: Previous run directory, ``training_state.pt``, or an
            ``epoch-NNNN.pt`` checkpoint (top level, or legacy ``checkpoints/``).
        provenance: Collection provenance recorded in ``run.json`` and checkpoints.
        keep_checkpoints: Newest periodic checkpoints to keep; the best epochs are always kept.
        keep_best: Best epochs by validation loss to keep for rollback/restart.
        report: Whether to run the background plot worker.
        allow_mismatch: Resume even when the recorded identity differs; recorded in ``run.json``.
        depth_pretrained: Whether the depth head started from transferred DA-V2 weights;
            ``False`` trains the entire decoder at ``recipe.lr`` from epoch 0.
        arguments: Resolved CLI flags recorded in ``run.json`` so the launch is auditable.
        on_run_ready: Write source artifacts after run provenance is accepted, before any epoch runs.

    Returns:
        History, best loss and epoch, output path, resume source, and base identity.
    """
    validate_fit_args(device, precision)
    if keep_best < 1:
        raise ValueError("keep_best must be at least 1.")
    if not depth_pretrained:
        recipe = recipe.replace(adapt_only_epochs=0, lr_preserve=recipe.lr)
    head = submodule(model, "depth_head")
    run = open_run(output, resume, recipe)
    if run.start_epoch >= recipe.epochs:
        raise ValueError(f"Run already reached epoch {run.start_epoch}; increase --epochs to continue.")
    _prune_stale_validation_artifacts(run.output, run.start_epoch)
    base_fingerprint = freeze_base(model)
    if run.state is not None:
        saved_recipe = run.state.get("recipe", {})
        if saved_recipe.get("selection_metric") != recipe.selection_metric:
            run.best, run.best_epoch = _best_from_history(
                run.history, recipe.selection_metric, run.start_epoch - 1 if run.history else 0
            )
        restore_best_head(run.output, DEPTH_HEAD, run.best_epoch)
        _validate_resume_base(run.output, base_fingerprint, getattr(model, "variant", None))
    identity = run_identity(
        variant=getattr(model, "variant", None), precision=precision, recipe=recipe.to_dict(), provenance=provenance
    )
    if run.state is None:
        start_manifest(
            run.output,
            identity=identity,
            environment=environment_state(device),
            provenance=provenance,
            arguments=arguments,
        )
    else:
        verify_resume(run.output, identity, allow_mismatch=allow_mismatch, saved_recipe=run.state["recipe"])
        update_manifest(run.output, status="running")
    model.to(device)
    seed_all(recipe.seed)
    plan = plan_epoch(train_data, recipe, recipe.epochs)
    reporter = ReportWorker(run.output) if report else None
    publisher = EpochPublisher(run.output, keep_checkpoints=keep_checkpoints, reporter=reporter)
    objects = _build_training(head, recipe, plan, device, precision, run, publisher, keep_best)
    status = "failed"
    if reporter is not None:
        reporter.start()
    try:
        if on_run_ready is not None:
            on_run_ready()
        _log_start(run, recipe, plan, val_data, device, precision, provenance)
        _run_epochs(model, head, train_data, val_data, recipe, run, objects, provenance, device, precision)
        if not best_head_path(run.output).is_file():
            raise ValueError("Training produced no supervised images and no checkpoint.")
        assert_base_unchanged(model, base_fingerprint)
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



def _validate_resume_base(output: Path, expected: str | None, variant: str | None) -> None:
    """Require the resumed run's best checkpoint to identify the same base.

    Args:
        output: Original run directory containing the best depth checkpoint.
        expected: Fingerprint of the base supplied for this resume.
        variant: Variant supplied for this resume.

    Raises:
        ValueError: If the checkpoint or base identity is missing or incompatible.
    """
    path = best_head_path(output)
    # Runs written before best_model/: grouped checkpoints/best_model.pt, then
    # checkpoints/depth_head.pt, then the flat top-level depth_head.pt.
    for legacy in ("checkpoints/best_model.pt", "checkpoints/depth_head.pt", "depth_head.pt"):
        if not path.is_file():
            path = output / legacy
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


@dataclass
class _TrainingObjects:
    optimizer: torch.optim.Optimizer
    scheduler: WarmupCosine
    ema: ModelEMA
    scaler: torch.amp.GradScaler
    publisher: EpochPublisher
    keep_best: int


def _build_training(
    head: nn.Module,
    recipe: DepthRecipe,
    plan: BatchPlan,
    device: torch.device,
    precision: str,
    run: RunState,
    publisher: EpochPublisher,
    keep_best: int,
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
        try:
            head.load_state_dict(run.state["head"], strict=True)
        except RuntimeError as error:
            raise ValueError(
                "The resumed checkpoint was written for a different depth head; start a fresh --output "
                "run when adding --depth-adapters or --depth-attention."
            ) from error
        ema.load_state_dict(run.state["ema"])
        ema.num_updates = int(run.state.get("ema_updates", 0))
        optimizer.load_state_dict(run.state["optimizer"])
        scheduler.load_state_dict(run.state["scheduler"])
        if scaler.is_enabled() and run.state.get("scaler"):
            scaler.load_state_dict(run.state["scaler"])
        restore_rng(run.state)
    return _TrainingObjects(optimizer, scheduler, ema, scaler, publisher, keep_best)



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
        best: Best validation loss so far.
        stage: Adaptation stage name for the epoch.
        diagnostics: Teacher-label diagnostics for the epoch.

    Returns:
        The payload, ready for ``atomic_torch``.
    """
    metadata = {
        "recipe": recipe.to_dict(),
        "epoch": epoch,
        "best_val_loss": _finite_or_none(best),
        "best_objective_value": _finite_or_none(best),
        "best_objective": "minimized; equals best_val_loss when selection_metric is val_loss",
        "stage": stage,
        "selection_metric": recipe.selection_metric,
        "selection": _SELECTION_NOTES[recipe.selection_metric],
        "weights": "ema",
        "diagnostics": diagnostics,
        "head_architecture": getattr(model.depth_head, "architecture", None),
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
    summary, diagnostics = _validation_outputs(recipe, validation)
    objective = _objective(recipe, validation, diagnostics)
    candidate_improves = objective < run.best
    guard = _guard_decision(recipe, run, diagnostics, candidate_improves)
    improved = candidate_improves and not bool(guard.get("rejected"))
    if improved:
        run.best, run.best_epoch = objective, epoch
    payload = _head_payload(
        recipe, provenance, model, head, objects.ema, epoch, run.best, stage, diagnostics
    )
    epoch_checkpoint = checkpoint_path(run.output, epoch)
    atomic_torch(epoch_checkpoint, payload)
    atomic_copy(epoch_checkpoint, epoch_task_head_path(run.output, epoch, DEPTH_HEAD))
    if improved:
        atomic_copy(epoch_checkpoint, best_head_path(run.output))
        atomic_copy(epoch_checkpoint, best_task_head_path(run.output, DEPTH_HEAD))
    checkpoint = file_record(run.output, epoch_checkpoint)
    artifact_paths = _validation_artifact_paths(epoch)
    _write_validation_artifacts(
        run.output,
        recipe,
        provenance,
        model,
        train_stats,
        validation,
        summary,
        diagnostics,
        stage,
        epoch,
        objective,
        improved,
        guard,
        run.best,
        run.best_epoch,
        checkpoint,
        artifact_paths,
    )
    row = _epoch_row(
        recipe,
        run,
        train_stats,
        validation,
        summary,
        diagnostics,
        objects.optimizer,
        stage,
        epoch,
        improved,
        guard,
        started,
        objective,
        artifact_paths,
    )
    row.update(memory)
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
        architecture=getattr(model.depth_head, "architecture", None),
    )
    run.history.append(row)
    append_history(run, row)
    _log_epoch(
        recipe, row, train_stats, validation, diagnostics, row["lr"], row["lr_preserve"], row["elapsed_seconds"]
    )
    protected = top_best_epochs(run.history, keep_best=objects.keep_best, metric="monitored_loss")
    objects.publisher.commit(epoch, history_rows=len(run.history), best_epoch=run.best_epoch, protected=protected)
    return _should_stop(recipe, run, epoch)


def _objective(recipe: DepthRecipe, validation: EpochSummary, diagnostics: dict[str, float]) -> float:
    """Return the minimized selection objective for one epoch.

    Every selection metric becomes lower-is-better so ``run.best`` and the
    ``monitored_loss`` history column keep one direction: ``val_delta1`` is
    stored as ``1 - delta1``.

    Args:
        recipe: Recipe naming the selection metric.
        validation: Validation summary for the epoch.
        diagnostics: Evaluator-aligned means for the epoch.

    Returns:
        The objective to minimize; ``inf`` when a diagnostic metric has no scored images.
    """
    value, higher_is_better = _monitored_value(recipe, validation, diagnostics)
    return 1.0 - value if higher_is_better else value


def _best_from_history(
    history: list[dict[str, Any]], selection_metric: str, fallback_epoch: int
) -> tuple[float, int]:
    """Find the best finite historical objective for a selection metric.

    Args:
        history: Completed epoch rows from the resumed run.
        selection_metric: Metric whose minimized objective should be selected.
        fallback_epoch: Epoch to retain when no history row has a finite value.

    Returns:
        The best objective and its epoch, or ``(inf, fallback_epoch)`` when unavailable.
    """
    best = float("inf")
    best_epoch = fallback_epoch
    for row in history:
        if row.get("guard_rejected"):
            continue
        if selection_metric == "val_loss":
            raw_value = row.get("val_loss")
        else:
            raw_value = _finite_or_none(row.get(selection_metric))
            if raw_value is None:
                diagnostics = row.get("diagnostics")
                key = _DIAGNOSTIC_KEYS[selection_metric]
                raw_value = diagnostics.get(key) if isinstance(diagnostics, dict) else None
        objective = _finite_or_none(raw_value)
        if objective is None:
            continue
        if selection_metric == "val_delta1":
            objective = 1.0 - objective
        if math.isfinite(objective) and objective < best:
            best, best_epoch = objective, int(row.get("epoch", fallback_epoch))
    return best, best_epoch


def _monitored_value(
    recipe: DepthRecipe, validation: EpochSummary, diagnostics: dict[str, float]
) -> tuple[float, bool]:
    """Read the epoch's selection metric and whether larger values are better.

    Diagnostic metrics are averaged over scored images (or source-macro averaged
    for ``val_abs_rel_macro``). An epoch without a finite selected value gets the
    worst value for its direction, so it can never become best.

    Args:
        recipe: Recipe naming the selection metric.
        validation: Validation summary supplying ``loss`` for ``val_loss``.
        diagnostics: Flat validation diagnostics with counts and metric means.

    Returns:
        ``(value, higher_is_better)`` for the selected metric.
    """
    if recipe.selection_metric == "val_loss":
        return validation.loss, False
    higher_is_better = recipe.selection_metric == "val_delta1"
    if not diagnostics:
        return (-math.inf if higher_is_better else math.inf), higher_is_better
    key = _DIAGNOSTIC_KEYS[recipe.selection_metric]
    value = _finite_or_none(diagnostics.get(key))
    if diagnostics.get("images", 0.0) < 1 or value is None:
        return (-math.inf if higher_is_better else math.inf), higher_is_better
    return value, higher_is_better


def _validation_outputs(
    recipe: DepthRecipe, validation: EpochSummary
) -> tuple[dict[str, Any], dict[str, float]]:
    """Return nested validation summary and flat history diagnostics for one epoch.

    Prefers diagnostics computed during the validation loop. Only legacy or
    injected summaries without them fall back to scoring stored samples, keeping
    the old ``depth_diagnostics`` compatibility path.

    Args:
        recipe: Recipe indicating whether diagnostics are disabled.
        validation: Validation epoch summary.

    Returns:
        ``(summary, flat_diagnostics)`` where both mappings are JSON-safe.
    """
    raw = validation.diagnostics
    if isinstance(raw, Mapping) and raw:
        if "dense" in raw or "sources" in raw:
            summary = dict(raw)
            return summary, flatten_validation_diagnostics(summary)
        flat = _finite_mapping(raw)
        return {"flat": flat}, flat
    if recipe.val_diagnostics == 0:
        return {}, {}
    fallback = depth_diagnostics(validation.samples)
    if isinstance(fallback, Mapping) and fallback:
        flat = _finite_mapping(fallback)
        return {"flat": flat}, flat
    return {}, {}


def _finite_mapping(values: Mapping[str, Any]) -> dict[str, float]:
    """Copy a mapping while keeping only keys with finite numeric values.

    Args:
        values: Candidate diagnostics mapping.

    Returns:
        JSON-safe mapping of finite floats.
    """
    result: dict[str, float] = {}
    for key, value in values.items():
        number = _finite_or_none(value)
        if number is not None:
            result[str(key)] = number
    return result


def _finite_or_none(value: Any) -> float | None:
    """Convert a real number to float, returning ``None`` for nonfinite or non-numeric values.

    Args:
        value: Candidate scalar.

    Returns:
        The finite float, or ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _row_for_epoch(history: Sequence[dict[str, Any]], epoch: int) -> dict[str, Any] | None:
    """Find the latest history row for one epoch.

    Args:
        history: Recorded history rows.
        epoch: Zero-based epoch index to find.

    Returns:
        The matching row, or ``None`` when absent.
    """
    for row in reversed(history):
        if int(row.get("epoch", -1)) == int(epoch):
            return cast(dict[str, Any], row)
    return None


def _row_metric(row: Mapping[str, Any] | None, top_key: str, diagnostic_key: str) -> float | None:
    """Read a metric from a history row's top level, falling back to its diagnostics.

    Args:
        row: History row, or ``None``.
        top_key: Top-level history key.
        diagnostic_key: Nested ``diagnostics`` key used by older rows.

    Returns:
        The finite metric value, or ``None`` when the row lacks it.
    """
    if row is None:
        return None
    value = _finite_or_none(row.get(top_key))
    if value is not None:
        return value
    diagnostics = row.get("diagnostics")
    if isinstance(diagnostics, Mapping):
        return _finite_or_none(diagnostics.get(diagnostic_key))
    return None


def _guard_decision(
    recipe: DepthRecipe,
    run: RunState,
    diagnostics: Mapping[str, float],
    objective_improved: bool,
) -> dict[str, Any]:
    """Check the selection guard against the currently selected best history row.

    Args:
        recipe: Recipe supplying the tolerance and tie-breaking policy.
        run: Run state whose history holds the selected best epoch.
        diagnostics: Candidate epoch flat diagnostics.
        objective_improved: Whether the candidate strictly beat the best objective.

    Returns:
        JSON-safe guard record with candidate/best values, rejection flag and reasons.
    """
    tolerance = float(recipe.selection_guard_tolerance)
    candidate_abs = _finite_or_none(diagnostics.get("abs_rel"))
    candidate_pair = _finite_or_none(diagnostics.get("ordinal_combined_pair_accuracy"))
    best_epoch = int(run.best_epoch)
    best_row = _row_for_epoch(run.history, best_epoch) if run.history else None
    best_abs = _row_metric(best_row, "val_abs_rel", "abs_rel")
    best_pair = _row_metric(best_row, "val_pair_accuracy_combined", "ordinal_combined_pair_accuracy")
    result: dict[str, Any] = {
        "applied": False,
        "rejected": False,
        "tolerance": tolerance,
        "candidate": {
            "val_abs_rel": candidate_abs,
            "val_pair_accuracy_combined": candidate_pair,
        },
        "best": {
            "epoch": best_epoch if best_row is not None else None,
            "val_abs_rel": best_abs,
            "val_pair_accuracy_combined": best_pair,
        },
        "reasons": [],
    }
    if not objective_improved:
        return result
    if best_row is None or best_abs is None or best_pair is None:
        result["note"] = "selected best row lacks guard metrics; improvement allowed"
        return result
    reasons: list[str] = []
    if candidate_abs is None:
        reasons.append("missing_val_abs_rel")
    elif candidate_abs > best_abs + tolerance:
        reasons.append("val_abs_rel_degraded")
    if candidate_pair is None:
        reasons.append("missing_pair_accuracy_combined")
    elif candidate_pair < best_pair - tolerance:
        reasons.append("pair_accuracy_combined_degraded")
    result["applied"] = True
    result["rejected"] = bool(reasons)
    result["reasons"] = reasons
    return result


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
    best_loss = row.get("best_loss")
    best_text = f"{best_loss:.5f}" if isinstance(best_loss, (int, float)) else "n/a"
    tqdm.write(
        f"Epoch {row['epoch'] + 1}/{recipe.epochs} stage={row['stage']} "
        f"selection={recipe.selection_metric} train_loss={train_stats.loss:.5f} val_loss={validation.loss:.5f} "
        f"best={best_text}@{row['best_epoch'] + 1} improved={row['improved']} "
        f"train_images={train_stats.images} val_images={validation.images} "
        f"train_skipped={train_stats.skipped} val_skipped={validation.skipped} "
        f"lr_adapter={lr_adapter:.3e} lr_preserve={lr_preserve:.3e} elapsed={elapsed:.1f}s"
    )
    tqdm.write(f"  train loss parts: {_format_parts(train_stats.loss_parts)}")
    tqdm.write(f"  val loss parts:   {_format_parts(validation.loss_parts)}")
    if validation.source_losses:
        tqdm.write(f"  val sources:      {_format_sources(validation.source_losses)}")
    if diagnostics:
        tqdm.write(
            f"  validation teacher-label diagnostics: {_format_parts(diagnostics)} "
            f"failure_rate={row['failure_rate']:.4f}"
        )


def _format_sources(sources: dict[str, dict[str, float]]) -> str:
    """Render per-source validation loss and image counts on one line.

    Args:
        sources: Map of source name to its ``loss`` and ``images`` entries.

    Returns:
        Space-separated ``name=loss@images`` pairs in name order.
    """
    return " ".join(
        f"{name}={stats['loss']:.5f}@{int(stats['images'])}" for name, stats in sorted(sources.items())
    )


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
    """Decide whether patience on the validation loss is exhausted.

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
        f"Early stopping after epoch {epoch + 1}; best selection objective "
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
    summary: Mapping[str, Any],
    diagnostics: dict[str, float],
    optimizer: torch.optim.Optimizer,
    stage: str,
    epoch: int,
    improved: bool,
    guard: Mapping[str, Any],
    started: float,
    objective: float,
    artifacts: Mapping[str, str],
) -> dict[str, Any]:
    """Assemble the history record written for one epoch.

    Args:
        recipe: Supplies the selection metric recorded with the row.
        run: Run state supplying the best loss and best epoch.
        train_stats: Training summary for the epoch.
        validation: Collection-validation summary for the epoch.
        summary: Nested validation summary with per-source dense/ordinal blocks.
        diagnostics: Flat teacher-label diagnostics for the epoch.
        optimizer: Source of the reported adapter and preserve learning rates.
        stage: Adaptation stage name for the epoch.
        epoch: Zero-based index of the epoch.
        improved: Whether the selection objective beat the run best and passed the guard.
        guard: Selection-guard decision record for this epoch.
        started: ``time.perf_counter`` reading taken before the epoch began.
        objective: Minimized selection objective computed for this epoch.
        artifacts: Relative paths of this epoch's validation artifacts.

    Returns:
        The row appended to ``history.jsonl``.
    """
    elapsed = time.perf_counter() - started
    scored = diagnostics.get("images", 0.0)
    failed = diagnostics.get("failures", 0.0)
    sources = summary.get("sources")
    validation_sources = dict(sources) if isinstance(sources, Mapping) else {}
    return {
        "epoch": epoch,
        "stage": stage,
        "train_loss": train_stats.loss,
        "train_images": train_stats.images,
        "train_skipped": train_stats.skipped,
        "val_loss": validation.loss,
        "val_images": validation.images,
        "val_skipped": validation.skipped,
        "val_sources": validation.source_losses,
        "validation_sources": validation_sources,
        "val_abs_rel": _finite_or_none(diagnostics.get("abs_rel")),
        "val_delta1": _finite_or_none(diagnostics.get("delta1")),
        "val_abs_rel_macro": _finite_or_none(diagnostics.get("abs_rel_macro")),
        "val_pair_accuracy_combined": _finite_or_none(diagnostics.get("ordinal_combined_pair_accuracy")),
        "selection_metric": recipe.selection_metric,
        "selection": _SELECTION_NOTES[recipe.selection_metric],
        "failure_rate": failed / (scored + failed) if scored + failed else 0.0,
        "monitored_loss": _finite_or_none(objective),
        "best_loss": _finite_or_none(run.best),
        "best_epoch": run.best_epoch,
        "improved": improved,
        "guard_rejected": bool(guard.get("rejected")),
        "guard_reasons": list(guard.get("reasons", [])),
        "guard": dict(guard),
        "lr": _group_learning_rate(optimizer, "adapter"),
        "lr_preserve": _group_learning_rate(optimizer, "preserve"),
        "diagnostics": diagnostics,
        "parts": train_stats.loss_parts,
        "val_parts": validation.loss_parts,
        "elapsed_seconds": elapsed,
        **dict(artifacts),
    }


def _prune_stale_validation_artifacts(output: Path, start_epoch: int) -> None:
    """Remove validation artifacts from epochs truncated by a resume or rollback.

    Args:
        output: Run directory.
        start_epoch: First epoch that will be trained after the resume; artifacts
            at or beyond this epoch index belong to discarded future epochs.
    """
    root = output / "validation"
    if not root.is_dir():
        return
    for directory in sorted(root.glob("epoch-*")):
        suffix = directory.name[len("epoch-") :]
        if suffix.isdigit() and int(suffix) >= start_epoch:
            shutil.rmtree(directory)
    remaining = sorted(
        (int(path.parent.name[len("epoch-") :]), path)
        for path in root.glob("epoch-*/metrics.json")
        if path.parent.name[len("epoch-") :].isdigit()
    )
    latest = root / "latest.json"
    if remaining and remaining[-1][0] < start_epoch:
        last_epoch = remaining[-1][0]
        artifact_paths = _validation_artifact_paths(last_epoch)
        write_json(
            latest,
            {
                "schema": 1,
                "kind": "omni-depth-validation-latest",
                "epoch": last_epoch,
                "metrics": artifact_paths["validation_metrics"],
                "per_image": artifact_paths["validation_per_image"],
                "failures": artifact_paths["validation_failures"],
                "plot": artifact_paths["validation_plot"],
            },
        )
    elif latest.exists() and not remaining:
        latest.unlink(missing_ok=True)


def _validation_artifact_paths(epoch: int) -> dict[str, str]:
    """Return relative validation artifact paths for one epoch.

    Args:
        epoch: Zero-based epoch index.

    Returns:
        Mapping of history/artifact keys to run-relative posix paths.
    """
    base = f"validation/epoch-{epoch:04d}"
    return {
        "validation_metrics": f"{base}/metrics.json",
        "validation_per_image": f"{base}/per_image.jsonl",
        "validation_failures": f"{base}/failures.json",
        "validation_plot": f"{base}/metrics.png",
    }


def _write_validation_artifacts(
    output: Path,
    recipe: DepthRecipe,
    provenance: dict[str, Any] | None,
    model: nn.Module,
    train_stats: EpochSummary,
    validation: EpochSummary,
    summary: Mapping[str, Any],
    diagnostics: Mapping[str, float],
    stage: str,
    epoch: int,
    objective: float,
    improved: bool,
    guard: Mapping[str, Any],
    best_objective: float,
    best_epoch: int,
    checkpoint: Mapping[str, Any],
    artifacts: Mapping[str, str],
) -> None:
    """Write one epoch's validation metrics, per-image rows, failures and pointer.

    Args:
        output: Run directory.
        recipe: Recipe recorded in the metrics metadata.
        provenance: Optional run provenance recorded in metadata.
        model: Detector supplying the depth-head architecture label.
        train_stats: Training summary supplying loss and loss parts.
        validation: Validation summary supplying loss and per-source losses.
        summary: Nested validation summary with dense/ordinal/per-source blocks.
        diagnostics: Flat validation diagnostics.
        stage: Adaptation stage name.
        epoch: Zero-based epoch index.
        objective: Minimized selection objective.
        improved: Whether this epoch was selected as improved.
        guard: Selection-guard decision record.
        best_objective: Best selection objective so far after this epoch.
        best_epoch: Epoch of the selected best objective.
        checkpoint: Record of the written epoch checkpoint with path and sha256.
        artifacts: Relative artifact paths from ``_validation_artifact_paths``.
    """
    metrics_path = output / artifacts["validation_metrics"]
    dense_raw = summary.get("dense")
    dense: Mapping[str, Any] = dense_raw if isinstance(dense_raw, Mapping) else {}
    ordinal_raw = summary.get("ordinal")
    ordinal: Mapping[str, Any] = ordinal_raw if isinstance(ordinal_raw, Mapping) else {}
    macro_raw = summary.get("macro")
    macro: Mapping[str, Any] = macro_raw if isinstance(macro_raw, Mapping) else {}
    sources_raw = summary.get("sources")
    sources: Mapping[str, Any] = sources_raw if isinstance(sources_raw, Mapping) else {}
    aggregate = {**dict(dense), **dict(ordinal)}
    visited = summary.get("visited", len(validation.records))
    failed = summary.get("failures", len(validation.failures))
    skipped = summary.get("skipped", sum(1 for r in validation.records if r.get("status") == "skipped"))
    summary_enabled = bool(summary)
    aggregate_images = int(summary.get("images", validation.images) or 0) if summary_enabled else 0
    payload = {
        "schema": 1,
        "kind": "omni-depth-validation-metrics",
        "epoch": epoch,
        "diagnostics_enabled": summary_enabled,
        "stage": stage,
        "selection_metric": recipe.selection_metric,
        "selection": _SELECTION_NOTES[recipe.selection_metric],
        "objective": _finite_or_none(objective),
        "improved": improved,
        "guard": dict(guard),
        "best_objective": _finite_or_none(best_objective),
        "best_epoch": int(best_epoch),
        "weights": "ema",
        "checkpoint": dict(checkpoint),
        "recipe": recipe.to_dict(),
        "head_architecture": getattr(model.depth_head, "architecture", None),
        "provenance": provenance or {},
        "train_loss": _finite_or_none(train_stats.loss),
        "val_loss": _finite_or_none(validation.loss),
        "train_images": train_stats.images,
        "train_skipped": train_stats.skipped,
        "val_images": validation.images,
        "val_skipped": validation.skipped,
        "coverage": {
            "visited": int(visited) if isinstance(visited, (int, float)) else 0,
            "images": aggregate_images,
            "skipped": int(skipped) if isinstance(skipped, (int, float)) else 0,
            "failures": int(failed) if isinstance(failed, (int, float)) else 0,
        },
        "images": aggregate_images,
        "skipped": int(skipped) if isinstance(skipped, (int, float)) else 0,
        "failures": int(failed) if isinstance(failed, (int, float)) else 0,
        "loss_parts": {
            "train": dict(train_stats.loss_parts),
            "validation": dict(validation.loss_parts),
        },
        "val_sources": dict(validation.source_losses),
        "aggregate": aggregate,
        "dense": dict(dense),
        "ordinal": dict(ordinal),
        "macro": dict(macro),
        "macro_sources": list(summary.get("macro_sources", [])),
        "excluded_sources": list(summary.get("excluded_sources", [])),
        "sources": dict(sources),
        "per_source": dict(sources),
        "diagnostics": dict(diagnostics),
        "summary": dict(summary),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(metrics_path, payload)
    lines = "".join(
        json.dumps(record, sort_keys=True, allow_nan=False) + "\n" for record in validation.records
    )
    atomic_write_bytes(output / artifacts["validation_per_image"], lines.encode())
    write_json(output / artifacts["validation_failures"], validation.failures)
    write_json(
        output / "validation" / "latest.json",
        {
            "schema": 1,
            "kind": "omni-depth-validation-latest",
            "epoch": epoch,
            "metrics": artifacts["validation_metrics"],
            "per_image": artifacts["validation_per_image"],
            "failures": artifacts["validation_failures"],
            "plot": artifacts["validation_plot"],
        },
    )

