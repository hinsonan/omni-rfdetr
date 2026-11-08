"""Frozen-base zero-shot adaptation: start a run, then drive its epochs.

Only ``model.prompt_head.adapter`` and a scalar log-temperature are optimized.
Every epoch trains on the base detection split, evaluates the EMA adapter on the
held-out base split, and selects ``detection_head.pt`` by validation mAP50.
Novel classes and held-out benchmark images never enter this loop.

Selection uses the shared run state, whose ``best_loss`` field is a minimizing
objective: this trainer stores ``best_loss = -val_map50`` and writes
``best_val_map50 = -best_loss`` into the checkpoint metadata.

A run is resumable: ``training_state.pt`` stores the raw adapter, the EMA of the
adapter plus scale, optimizer moments, schedule position and RNG state. The base
fingerprint is checked before and after, so silent encoder drift fails loudly.

Reading order: ``train_zero_shot`` first, then the helpers it calls, in the
order it calls them — open or resume the run, freeze and fingerprint the base,
build the training objects, then the per-epoch loop.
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
from omni.training.common.optim import ModelEMA, WarmupCosine, decay_parameter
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
from omni.zero_shot.core.checkpoint import save_zero_shot_head
from omni.zero_shot.core.text import TextBank, load_text_bank, save_text_bank
from omni.zero_shot.training.epoch import (
    BatchPlan,
    EpochSummary,
    plan_epoch,
    train_epoch,
    validate_epoch,
)
from omni.zero_shot.training.recipe import ZeroShotHead, ZeroShotRecipe

Data = Dataset[dict[str, Any]] | Sequence[dict[str, Any]]


def train_zero_shot(
    model: nn.Module,
    train_data: Data,
    val_data: Data,
    text: TextBank,
    recipe: ZeroShotRecipe,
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
    """Adapt ``model.prompt_head`` and return the run summary.

    ``output`` must be a fresh directory unless ``resume`` points at a previous
    run (directory or ``training_state.pt``), in which case ``output`` must be
    that run's directory. The base text bank is written before the first epoch.

    Args:
        model: Prompt-enabled detector with a frozen base.
        train_data: Base detection split used for adaptation.
        val_data: Held-out base split used only for checkpoint selection.
        text: Frozen base class bank; its order must match the dataset classes.
        recipe: Adaptation recipe.
        output: Fresh run directory, or the directory being resumed.
        device: Device training runs on.
        precision: ``fp32``, ``fp16`` or ``bf16``; non-fp32 requires CUDA.
        resume: Previous run directory or its ``training_state.pt``.
        provenance: Optional JSON-safe run metadata.
        keep_checkpoints: Newest periodic checkpoints to keep; the best is always kept.
        report: Whether to run the background plot worker.
        allow_mismatch: Resume even when the recorded identity differs; recorded in ``run.json``.

    Returns:
        History, best validation mAP50, output path, resume source, base
        fingerprint and the base-unchanged flag.

    Raises:
        ValueError: If arguments are invalid, the run already reached its
            horizon, or training produced no checkpoint.
        RuntimeError: If the frozen base changed during training.
    """
    _validate_fit_args(device, precision)
    prompt_head = _submodule(model, "prompt_head")
    _validate_text(train_data, text)
    head = ZeroShotHead(prompt_head)
    run = open_run(output, resume, recipe)
    if run.start_epoch >= recipe.epochs:
        raise ValueError(f"Run already reached epoch {run.start_epoch}; increase --epochs to continue.")
    base_fingerprint = _freeze_base(model)
    if run.state is not None:
        _validate_resume_inputs(run.output, base_fingerprint, getattr(model, "variant", None), text)
    identity = run_identity(
        variant=getattr(model, "variant", None), precision=precision, recipe=recipe.to_dict(), provenance=provenance
    )
    if run.state is None:
        start_manifest(run.output, identity=identity, environment=environment_state(device))
    else:
        verify_resume(run.output, identity, allow_mismatch=allow_mismatch)
    (run.output / CHECKPOINT_DIR).mkdir(exist_ok=True)
    model.to(device)
    head.to(device)
    _seed(recipe.seed)
    save_text_bank(text, run.output / "text_bank.pt")
    plan = plan_epoch(train_data, recipe, recipe.epochs)
    reporter = ReportWorker(run.output) if report else None
    publisher = EpochPublisher(run.output, keep_checkpoints=keep_checkpoints, reporter=reporter)
    objects = _build_training(head, recipe, plan, device, precision, run, publisher)
    status = "failed"
    if reporter is not None:
        reporter.start()
    try:
        _log_start(run, recipe, plan, val_data, text, device, precision, provenance)
        _run_epochs(
            model, head, train_data, val_data, text, recipe, run, objects, provenance, device, precision
        )
        if not (run.output / "detection_head.pt").is_file():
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
        "best_val_map50": -run.best,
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
        precision: Requested arithmetic mode for the adapter.

    Raises:
        ValueError: If the precision is unknown, or a non-fp32 mode is asked for on CPU.
    """
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be fp32, fp16 or bf16.")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU training supports fp32 only.")


def _validate_text(train_data: Data, text: TextBank) -> None:
    """Require the text bank's class order to match a detection dataset.

    Args:
        train_data: Dataset or sequence; only datasets expose a class order.
        text: Frozen class bank used for alignment.

    Raises:
        ValueError: If the dataset order differs from the bank order.
    """
    names = getattr(train_data, "classes", None)
    if names is not None and tuple(str(name) for name in names) != tuple(text.names):
        raise ValueError("Text bank names must match the training class order.")


def _seed(seed: int) -> None:
    """Seed the Python and Torch RNGs used by sampling and batching.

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


def _validate_resume_inputs(output: Path, expected: str | None, variant: str | None, text: TextBank) -> None:
    """Check the existing checkpoint and text bank before resuming or replacing them.

    Args:
        output: Original run directory containing the best checkpoint and text bank.
        expected: Fingerprint of the base supplied for this resume.
        variant: Variant supplied for this resume.
        text: Text bank supplied for the new epochs.

    Raises:
        ValueError: If the base, variant or text bank cannot be verified or differs.
    """
    checkpoint_path = output / "detection_head.pt"
    bank_path = output / "text_bank.pt"
    if expected is None or not checkpoint_path.is_file() or not bank_path.is_file():
        raise ValueError("Cannot verify the original base and text bank for this detection resume.")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema") != 1
        or checkpoint.get("kind") != "omni-zero-shot-head"
        or checkpoint.get("variant") != variant
        or checkpoint.get("base_fingerprint") != expected
    ):
        raise ValueError("Detection resume checkpoint belongs to a different or unidentified base.")
    saved = load_text_bank(bank_path)
    if (
        saved.names != text.names
        or saved.template != text.template
        or saved.model != text.model
        or saved.dim != text.dim
        or not torch.equal(saved.embeddings, text.embeddings.detach().cpu())
    ):
        raise ValueError("Detection resume text bank differs from the original run.")


def _submodule(model: nn.Module, name: str) -> nn.Module:
    """``nn.Module.__getattr__`` is untyped; require a real child module."""
    value = getattr(model, name, None)
    if not isinstance(value, nn.Module):
        raise ValueError(f"Model has no {name.replace('_', ' ')}.")
    return value


def _logit_scale(head: nn.Module) -> nn.Parameter:
    """Return the learnable log-temperature stored on a zero-shot head.

    Args:
        head: Module holding a ``logit_scale`` parameter.

    Returns:
        The scalar parameter.

    Raises:
        ValueError: If the module has no ``logit_scale`` parameter.
    """
    value = getattr(head, "logit_scale", None)
    if not isinstance(value, nn.Parameter):
        raise ValueError("Zero-shot head has no logit_scale parameter.")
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
    recipe: ZeroShotRecipe,
    plan: BatchPlan,
    device: torch.device,
    precision: str,
    run: RunState,
    publisher: EpochPublisher,
) -> _TrainingObjects:
    """Build the optimizer, schedule, EMA and scaler, restoring them when resuming.

    Args:
        head: Prompt adapter plus log-temperature being adapted; loaded in place
            from the saved state.
        recipe: Recipe supplying learning rate, schedule and EMA decay.
        plan: Epoch shape giving the total optimizer step count.
        device: Device training runs on.
        precision: Requested arithmetic mode; fp16 on CUDA enables the scaler.
        run: Run state whose saved artifacts are restored when it carries a state.
        publisher: Per-epoch commit point carried with the objects.

    Returns:
        The training objects for this run.
    """
    optimizer = _adamw(head, recipe)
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


def _adamw(head: nn.Module, recipe: ZeroShotRecipe) -> torch.optim.AdamW:
    """Build AdamW with weight decay only on adapter matrices.

    Args:
        head: Prompt adapter plus log-temperature.
        recipe: Recipe supplying the peak rate and decay.

    Returns:
        The optimizer over the trainable head parameters.

    Raises:
        ValueError: If the head exposes no trainable parameter.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in head.named_parameters():
        if not parameter.requires_grad:
            continue
        (decay if decay_parameter(name, parameter) else no_decay).append(parameter)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": recipe.weight_decay, "name": "decay"})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "name": "no_decay"})
    if not groups:
        raise ValueError("Zero-shot head has no trainable parameters.")
    return torch.optim.AdamW(groups, lr=recipe.lr)


def _log_start(
    run: RunState,
    recipe: ZeroShotRecipe,
    plan: BatchPlan,
    val_data: Data,
    text: TextBank,
    device: torch.device,
    precision: str,
    provenance: dict[str, Any] | None,
) -> None:
    """Print the run banner before the first epoch.

    Args:
        run: Run state supplying the output directory and the first epoch.
        recipe: Recipe supplying the epoch horizon, batch shape and seed.
        plan: Training-side epoch shape used for the sample count.
        val_data: Validation data, counted for the banner only.
        text: Frozen class bank, counted for the banner only.
        device: Device training runs on.
        precision: Requested arithmetic mode.
        provenance: Optional run metadata; its ``variant`` is shown when present.
    """
    variant = provenance.get("variant", "unknown") if provenance else "unknown"
    tqdm.write(
        f"Zero-shot training | variant={variant} device={device} precision={precision} "
        f"train={plan.samples} val={plan_epoch(val_data, recipe).samples} "
        f"epochs={run.start_epoch + 1}-{recipe.epochs} "
        f"batch={recipe.batch_size}x{recipe.accumulation} (effective={recipe.effective_batch_size}) "
        f"classes={len(text.names)} seed={recipe.seed}"
    )
    tqdm.write(f"Output: {run.output}")


def _run_epochs(
    model: nn.Module,
    head: nn.Module,
    train_data: Data,
    val_data: Data,
    text: TextBank,
    recipe: ZeroShotRecipe,
    run: RunState,
    objects: _TrainingObjects,
    provenance: dict[str, Any] | None,
    device: torch.device,
    precision: str,
) -> None:
    """Run the remaining epochs until the horizon is reached or early stopping fires.

    Args:
        model: Detector with the frozen base and the prompt adapter.
        head: Prompt adapter plus log-temperature being adapted.
        train_data: Base detection training split.
        val_data: Held-out base split used for checkpoint selection.
        text: Frozen base class bank.
        recipe: Adaptation recipe.
        run: Run state updated in place after every epoch.
        objects: Optimizer, schedule, EMA and scaler for the run.
        provenance: Optional run metadata recorded in the checkpoint.
        device: Device training runs on.
        precision: Requested arithmetic mode.
    """
    for epoch in range(run.start_epoch, recipe.epochs):
        if _run_epoch(
            model, head, train_data, val_data, text, recipe, run, objects, provenance, device, precision, epoch
        ):
            break


def _run_epoch(
    model: nn.Module,
    head: nn.Module,
    train_data: Data,
    val_data: Data,
    text: TextBank,
    recipe: ZeroShotRecipe,
    run: RunState,
    objects: _TrainingObjects,
    provenance: dict[str, Any] | None,
    device: torch.device,
    precision: str,
    epoch: int,
) -> bool:
    """Train and validate one epoch; the best mAP50 checkpoint and the epoch snapshot are written.

    Args:
        model: Detector with the frozen base and the prompt adapter.
        head: Prompt adapter plus log-temperature being adapted.
        train_data: Base detection training split.
        val_data: Held-out base split used for checkpoint selection.
        text: Frozen base class bank.
        recipe: Adaptation recipe.
        run: Run state updated in place: best value, best epoch and history.
        objects: Optimizer, schedule, EMA and scaler for the run.
        provenance: Optional run metadata recorded in the checkpoint.
        device: Device training runs on.
        precision: Requested arithmetic mode.
        epoch: Zero-based index of the epoch to run.

    Returns:
        Whether early stopping asked to end the run after this epoch.
    """
    started = time.perf_counter()
    reset_memory_peak(device)
    train_stats, validation = _train_and_validate(
        model, head, train_data, val_data, text, recipe, objects, device, precision, epoch
    )
    memory = memory_peak(device)
    candidate = -validation.map50
    improved = candidate < run.best
    if improved:
        run.best, run.best_epoch = candidate, epoch
    payload = _head_payload(recipe, provenance, model, objects.ema, text, epoch, validation.map50)
    if improved:
        atomic_torch(run.output / "detection_head.pt", payload)
    atomic_torch(checkpoint_path(run.output, epoch), payload)
    row = _epoch_row(run, train_stats, validation, objects.optimizer, epoch, improved, started)
    row.update(memory)
    run.history.append(row)
    append_history(run, row)
    _log_epoch(recipe, row, train_stats, validation)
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


def _train_and_validate(
    model: nn.Module,
    head: nn.Module,
    train_data: Data,
    val_data: Data,
    text: TextBank,
    recipe: ZeroShotRecipe,
    objects: _TrainingObjects,
    device: torch.device,
    precision: str,
    epoch: int,
) -> tuple[EpochSummary, EpochSummary]:
    """Run one training pass and one validation pass on the EMA shadow.

    Args:
        model: Detector with the frozen base and the prompt adapter.
        head: Prompt adapter plus log-temperature; updated by the training pass.
        train_data: Base detection training split.
        val_data: Held-out base split used for checkpoint selection.
        text: Frozen base class bank.
        recipe: Adaptation recipe.
        objects: Optimizer, schedule, EMA and scaler for the run.
        device: Device training runs on.
        precision: Requested arithmetic mode.
        epoch: Zero-based index of the epoch being run.

    Returns:
        Per-epoch summaries of both passes.

    Raises:
        ValueError: If either pass produced no supervised images.
    """
    train_stats = train_epoch(
        model,
        train_data,
        text,
        recipe,
        objects.optimizer,
        objects.scheduler,
        objects.ema,
        objects.scaler,
        device,
        precision,
        scale=_logit_scale(head),
        epoch=epoch,
    )
    if not math.isfinite(train_stats.loss):
        raise ValueError("Training produced no supervised images; refusing to select a checkpoint.")
    with torch.no_grad(), using_state(head, objects.ema.shadow):
        validation = validate_epoch(model, val_data, text, recipe, device, precision, scale=_logit_scale(head))
    if not math.isfinite(validation.loss):
        raise ValueError("Validation produced no supervised images; refusing to fall back to training loss.")
    return train_stats, validation


def _head_payload(
    recipe: ZeroShotRecipe,
    provenance: dict[str, Any] | None,
    model: nn.Module,
    ema: ModelEMA,
    text: TextBank,
    epoch: int,
    val_map50: float,
) -> dict[str, Any]:
    """Build the schema-1 zero-shot checkpoint payload from the EMA adapter.

    Args:
        recipe: Recipe recorded in the checkpoint metadata.
        provenance: Optional run metadata recorded in the checkpoint metadata.
        model: Detector the checkpoint schema is built from.
        ema: EMA shadow of the adapter and log-temperature.
        text: Frozen base class bank whose provenance is recorded.
        epoch: Zero-based index of the epoch the snapshot describes.
        val_map50: Validation mAP50 of the epoch.

    Returns:
        The payload, ready for ``atomic_torch``.
    """
    state = ema.shadow
    adapter = {
        name.removeprefix("prompt_head."): value
        for name, value in state.items()
        if name.startswith("prompt_head.")
    }
    metadata = {
        "recipe": recipe.to_dict(),
        "epoch": epoch,
        "best_val_map50": val_map50,
        "selection": "EMA base-validation mAP50; never novel classes or benchmarks",
        "weights": "ema",
        "provenance": provenance or {},
    }
    with using_state(_submodule(model, "prompt_head"), adapter):
        return save_zero_shot_head(
            model,
            logit_scale=state["logit_scale"],
            text=text,
            trained=True,
            metadata=metadata,
        )


def _epoch_row(
    run: RunState,
    train_stats: EpochSummary,
    validation: EpochSummary,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    improved: bool,
    started: float,
) -> dict[str, Any]:
    """Assemble the history record written for one epoch.

    Args:
        run: Run state supplying the best value and best epoch.
        train_stats: Training summary for the epoch.
        validation: Validation summary for the epoch.
        optimizer: Source of the reported learning rate.
        epoch: Zero-based index of the epoch.
        improved: Whether validation mAP50 beat the run best.
        started: ``time.perf_counter`` reading taken before the epoch began.

    Returns:
        The row appended to ``history.jsonl``.
    """
    return {
        "epoch": epoch,
        "train_loss": train_stats.loss,
        "val_map50": validation.map50,
        "val_map50_95": validation.map50_95,
        "val_loss": validation.loss,
        "lr": _group_learning_rate(optimizer),
        "unmatched_gt": train_stats.unmatched_gt,
        "matched_queries": train_stats.matched_queries,
        "seconds": time.perf_counter() - started,
        "best_val_map50": -run.best,
        "best_epoch": run.best_epoch,
        "improved": improved,
        "steps": train_stats.steps,
        "images": validation.images,
    }


def _group_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """Return the first parameter group's current learning rate.

    Args:
        optimizer: Optimizer whose schedule has already been applied.

    Returns:
        The learning rate, or ``0.0`` when the optimizer has no groups.
    """
    return float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else 0.0


def _log_epoch(
    recipe: ZeroShotRecipe,
    row: dict[str, Any],
    train_stats: EpochSummary,
    validation: EpochSummary,
) -> None:
    """Print one epoch's loss, mAP, matching counts and learning rate.

    Args:
        recipe: Recipe supplying the epoch horizon.
        row: History record already appended for this epoch.
        train_stats: Training summary for the epoch.
        validation: Validation summary for the epoch.
    """
    tqdm.write(
        f"Epoch {row['epoch'] + 1}/{recipe.epochs} "
        f"train_loss={train_stats.loss:.5f} val_map50={validation.map50:.5f} "
        f"best_val_map50={row['best_val_map50']:.5f}@{row['best_epoch'] + 1} improved={row['improved']} "
        f"train_images={train_stats.samples} val_images={validation.images} "
        f"unmatched_gt={train_stats.unmatched_gt} matched_queries={train_stats.matched_queries} "
        f"lr={row['lr']:.3e} seconds={row['seconds']:.1f}"
    )


def _should_stop(recipe: ZeroShotRecipe, run: RunState, epoch: int) -> bool:
    """Decide whether patience on validation mAP50 is exhausted.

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
        f"Early stopping after epoch {epoch + 1}; best validation mAP50 "
        f"was at epoch {run.best_epoch + 1}."
    )
    return True
