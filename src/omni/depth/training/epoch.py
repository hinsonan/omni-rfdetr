"""One training or validation epoch over a depth dataset."""

from __future__ import annotations

import math
import os
import random
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence, Sized
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler, SequentialSampler
from torchvision.transforms import functional as tvf  # type: ignore[import-untyped]
from tqdm.auto import tqdm  # type: ignore[import-untyped]

from omni.core.optim import ModelEMA, WarmupCosine, trainable
from omni.core.trainer import BatchPlan, require_finite, seed_worker, set_base_eval
from omni.depth.core.diagnostics import DiagnosticSample
from omni.depth.core.validation import (
    sample_seed,
    score_validation_image,
    summarize_validation_records,
    validation_record,
)
from omni.depth.training.fill import batch_sampler_for
from omni.depth.training.losses import LossResult, adaptation_loss
from omni.depth.training.recipe import DepthRecipe

Data = Dataset[dict[str, Any]] | Sequence[dict[str, Any]]


@dataclass
class EpochSummary:
    """Per-image mean loss plus supervision counts for one epoch.

    ``source_losses`` maps each source tag to its mean loss and supervised image count.
    """

    loss: float
    images: int
    skipped: int
    loss_parts: dict[str, float]
    samples: list[DiagnosticSample] = field(default_factory=list)
    source_losses: dict[str, dict[str, float]] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)


def plan_epoch(data: Any, recipe: DepthRecipe, epochs: int = 1, *, apply_limit: bool = True) -> BatchPlan:
    """Count samples, batches and optimizer steps without touching the data.

    Args:
        data: Dataset or sequence being planned.
        recipe: Recipe supplying the sample and batch caps.
        epochs: Number of epochs the plan spans.
        apply_limit: Whether ``recipe.limit_samples`` applies. Validation over a
            teacher-cache dataset is deliberately not truncated, so its count must
            not be either.

    Returns:
        The sample, batch and step counts the epoch loop will actually produce.
    """
    samples = len(data)
    if apply_limit and recipe.limit_samples is not None:
        samples = min(samples, recipe.limit_samples)
    batches = math.ceil(samples / recipe.batch_size)
    if recipe.limit_batches is not None:
        batches = min(batches, recipe.limit_batches)
    steps_per_epoch = math.ceil(max(batches, 1) / recipe.accumulation)
    return BatchPlan(samples=samples, batches=batches, steps=max(1, steps_per_epoch * max(epochs, 1)))


@dataclass
class BatchOutput:
    target: Tensor
    valid: Tensor
    upsampled: Tensor
    native: Tensor
    result: LossResult
    sky: Tensor | None = None
    skip_reasons: list[str | None] = field(default_factory=list)


def train_epoch(
    model: nn.Module,
    head: nn.Module,
    data: Data,
    recipe: DepthRecipe,
    device: torch.device,
    precision: str,
    epoch: int,
    *,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosine,
    ema: ModelEMA,
    scaler: torch.amp.GradScaler,
) -> EpochSummary:
    model.train(True)
    set_base_eval(model)
    loader = _iter_batches(data, recipe, epoch, train=True, device=device)
    optimizer.zero_grad(set_to_none=True)
    photometric_generator = torch.Generator().manual_seed(recipe.seed + epoch)
    ranking_generator = torch.Generator(device=device).manual_seed(recipe.seed + epoch)
    accumulator = _TrainAccumulator(head, optimizer, scheduler, ema, scaler, recipe)
    progress = _progress(loader, data, recipe, epoch, train=True)
    for batch_index, batch in enumerate(progress):
        if recipe.limit_batches is not None and batch_index >= recipe.limit_batches:
            break
        output = _forward_batch(
            model,
            batch,
            recipe,
            device,
            precision,
            train=True,
            photometric_generator=photometric_generator,
            ranking_generator=ranking_generator,
        )
        accumulator.add(output)
        _set_postfix(progress, accumulator.total_loss, accumulator.total_images, accumulator.skipped)
    accumulator.flush()
    return accumulator.summary()


@dataclass
class _TrainAccumulator:
    head: nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: WarmupCosine
    ema: ModelEMA
    scaler: torch.amp.GradScaler
    recipe: DepthRecipe
    total_loss: float = 0.0
    total_images: int = 0
    skipped: int = 0
    part_totals: dict[str, float] = field(default_factory=dict)
    pending_batches: int = 0
    pending_images: int = 0

    def add(self, output: BatchOutput) -> None:
        self.skipped += output.result.skipped
        if not output.result.supervised:
            return
        require_finite(output.result.total, "depth loss")
        supervised = output.result.supervised
        self.total_loss += float(output.result.total.detach()) * supervised
        self.total_images += supervised
        for key, value in output.result.parts.items():
            self.part_totals[key] = self.part_totals.get(key, 0.0) + value * supervised
        self.scaler.scale(output.result.total * supervised).backward()  # type: ignore[no-untyped-call]
        self.pending_batches += 1
        self.pending_images += supervised
        if self.pending_batches == self.recipe.accumulation:
            self.flush()

    def flush(self) -> None:
        if not self.pending_batches:
            return
        _opt_step(
            self.head,
            self.optimizer,
            self.scheduler,
            self.ema,
            self.recipe,
            self.pending_images,
            self.scaler,
        )
        self.pending_batches = 0
        self.pending_images = 0

    def summary(self) -> EpochSummary:
        return _summarize(self.total_loss, self.total_images, self.skipped, self.part_totals, [])


def validate_epoch(
    model: nn.Module,
    head: nn.Module,
    data: Data,
    recipe: DepthRecipe,
    device: torch.device,
    precision: str,
    epoch: int,
    *,
    diagnostics: int | None = None,
) -> EpochSummary:
    del head  # Validation runs the EMA shadow installed by the caller.
    model.train(False)
    set_base_eval(model)
    val_recipe = recipe.replace(ssi_trim=0.0)
    loader = _iter_batches(data, val_recipe, epoch, train=False, device=device)
    ranking_generator = torch.Generator(device=device).manual_seed(val_recipe.seed + 10_000)
    plan = plan_epoch(data, val_recipe, apply_limit=not getattr(data, "needs_fill", False))
    planned_samples = (
        plan.samples
        if val_recipe.limit_batches is None
        else min(plan.samples, val_recipe.limit_batches * val_recipe.batch_size)
    )
    selected = _diagnostic_indices(planned_samples, diagnostics)
    metrics_enabled = diagnostics is None or diagnostics > 0
    collect_samples = diagnostics is not None and diagnostics > 0
    total_loss = 0.0
    total_images = 0
    skipped = 0
    seen_index = 0
    part_totals: dict[str, float] = {}
    samples: list[DiagnosticSample] = []
    source_totals: dict[str, float] = {}
    source_counts: dict[str, int] = {}
    records_by_index: dict[int, dict[str, Any]] = {}
    pending: deque[tuple[int, Future[dict[str, Any]], str, str, int, float]] = deque()
    workers = min(8, os.cpu_count() or 1)
    executor = ThreadPoolExecutor(max_workers=workers) if metrics_enabled and selected else None
    pending_limit = max(workers * 2, 2)
    progress = _progress(loader, data, val_recipe, epoch, train=False)
    try:
        for batch_index, batch in enumerate(progress):
            if val_recipe.limit_batches is not None and batch_index >= val_recipe.limit_batches:
                break
            output = _forward_batch(
                model,
                batch,
                val_recipe,
                device,
                precision,
                train=False,
                photometric_generator=None,
                ranking_generator=ranking_generator,
            )
            skipped += output.result.skipped
            if output.result.supervised:
                require_finite(output.result.total, "validation loss")
                total_loss += float(output.result.total.detach()) * output.result.supervised
                total_images += output.result.supervised
                for key, value in output.result.parts.items():
                    part_totals[key] = part_totals.get(key, 0.0) + value * output.result.supervised
                for source, (loss_sum, count) in _batch_source_losses(batch, output, val_recipe, device).items():
                    source_totals[source] = source_totals.get(source, 0.0) + loss_sum
                    source_counts[source] = source_counts.get(source, 0) + count
            if metrics_enabled and selected:
                _score_validation_batch(
                    batch,
                    output,
                    selected,
                    seen_index,
                    val_recipe,
                    samples,
                    records_by_index,
                    pending,
                    executor,
                    pending_limit,
                    collect_samples,
                )
            seen_index += len(batch)
            _set_postfix(progress, total_loss, total_images, skipped)
        while pending:
            _drain_validation_future(pending, records_by_index)
        if metrics_enabled and selected:
            _record_unlabelled_validation(loader, data, selected, records_by_index)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
    records = [records_by_index[index] for index in sorted(records_by_index)]
    failures = [
        {
            "sample_id": record["sample_id"],
            "source": record["source"],
            "status": record["status"],
            "reason": record["reason"],
        }
        for record in records
        if record.get("status") != "ok"
    ]
    validation_summary = (
        summarize_validation_records(records, macro_min_images=val_recipe.validation_macro_min_images)
        if metrics_enabled and records
        else {}
    )
    summary = _summarize(total_loss, total_images, skipped, part_totals, samples)
    summary.source_losses = {
        source: {"loss": source_totals[source] / count, "images": float(count)}
        for source, count in source_counts.items()
    }
    summary.diagnostics = validation_summary
    summary.records = records
    summary.failures = failures
    return summary


def _source_of(sample: Mapping[str, Any]) -> str:
    """Tag one sample with its source: explicit ``source``, else its top-level directory.

    Args:
        sample: Trainer sample, optionally carrying ``source`` or a ``sample_id``.

    Returns:
        The source name; ``root`` for flat or unidentified samples.
    """
    explicit = sample.get("source")
    if explicit:
        return str(explicit)
    sample_id = str(sample.get("sample_id", ""))
    return sample_id.split("/", 1)[0] if "/" in sample_id else "root"


def _batch_source_losses(
    batch: list[dict[str, Any]], output: BatchOutput, recipe: DepthRecipe, device: torch.device
) -> dict[str, tuple[float, int]]:
    """Split one validation batch's loss into per-source sums and supervised counts.

    A single-source batch reuses the batch loss. A mixed batch recomputes the loss on
    each source's slice with its own generator, so the batch-level validation loss is
    left untouched.

    Args:
        batch: Samples in the same order as the output tensors.
        output: Forward output for the batch.
        recipe: Validation recipe (``ssi_trim`` already zero).
        device: Device the output tensors live on.

    Returns:
        Map of source to ``(summed loss, supervised images)``, sources with no supervision omitted.
    """
    groups: dict[str, list[int]] = {}
    for index, sample in enumerate(batch):
        groups.setdefault(_source_of(sample), []).append(index)
    if len(groups) == 1:
        (source,) = groups
        return {source: (float(output.result.total.detach()) * output.result.supervised, output.result.supervised)}
    generator = torch.Generator(device=device).manual_seed(recipe.seed + 20_000)
    losses: dict[str, tuple[float, int]] = {}
    for source, indices in groups.items():
        picked = torch.tensor(indices, device=output.target.device)
        result = adaptation_loss(
            output.upsampled[picked],
            output.target[picked],
            output.valid[picked],
            recipe,
            native=output.native[picked],
            generator=generator,
            sky=None if output.sky is None else output.sky[picked],
        )
        if result.supervised:
            require_finite(result.total, "validation loss")
            losses[source] = (float(result.total.detach()) * result.supervised, result.supervised)
    return losses


def _score_validation_batch(
    batch: list[dict[str, Any]],
    output: BatchOutput,
    selected: set[int],
    start_index: int,
    recipe: DepthRecipe,
    samples: list[DiagnosticSample],
    records: dict[int, dict[str, Any]],
    pending: deque[tuple[int, Future[dict[str, Any]], str, str, int, float]],
    executor: ThreadPoolExecutor | None,
    pending_limit: int,
    collect_samples: bool,
) -> None:
    """Queue numpy scoring for selected validation images without retaining maps.

    Args:
        batch: Samples in the same order as the output tensors.
        output: Forward batch tensors and per-image skip reasons.
        selected: Dataset indices chosen for diagnostics.
        start_index: Dataset index of the first item in the batch.
        recipe: Validation recipe with ordinal settings and seed.
        samples: Legacy sample accumulator filled only for batch sample requests.
        records: Mapping updated with completed per-image records.
        pending: Bounded in-flight future queue.
        executor: CPU worker pool, or ``None`` when scoring is disabled.
        pending_limit: Maximum in-flight futures before draining the oldest.
        collect_samples: Whether to retain the selected arrays for legacy callers.
    """
    for offset in range(int(output.upsampled.shape[0])):
        sample = batch[offset] if offset < len(batch) else {}
        index = int(sample.get("index", start_index + offset))
        if index not in selected:
            continue
        raw_id = sample.get("sample_id")
        sample_id = str(raw_id) if raw_id is not None and str(raw_id) != "" else str(index)
        source = _source_of(sample)
        prediction = output.upsampled[offset].detach().float().cpu().numpy()
        target = output.target[offset].detach().float().cpu().numpy()
        valid = output.valid[offset].detach().bool().cpu().numpy()
        valid_pixels = int(valid.sum())
        total_pixels = int(target.size) if target.ndim > 0 else 0
        valid_fraction = valid_pixels / total_pixels if total_pixels else 0.0
        reason = output.skip_reasons[offset] if offset < len(output.skip_reasons) else None
        if reason == "low_valid_fraction":
            depth = sample.get("targets", {}).get("depth", {}) if isinstance(sample, Mapping) else {}
            recorded = depth.get("source_valid_fraction") if isinstance(depth, Mapping) else None
            if isinstance(recorded, (int, float)) and not isinstance(recorded, bool):
                valid_fraction = float(recorded)
                valid_pixels = int(round(valid_fraction * total_pixels))
        if reason is not None:
            records[index] = validation_record(
                sample_id,
                source,
                valid_pixels=valid_pixels,
                valid_fraction=valid_fraction,
                status="skipped",
                reason=reason,
            )
            continue
        if collect_samples:
            samples.append(DiagnosticSample(prediction, target, valid))
        if executor is None:
            continue
        seed = sample_seed(str(raw_id) if raw_id is not None else None, index, recipe.seed)
        future = executor.submit(
            score_validation_image,
            prediction,
            target,
            valid,
            sample_id=sample_id,
            source=source,
            seed=seed,
            global_pairs=recipe.ordinal_global_pairs,
            local_pairs=recipe.ordinal_local_pairs,
            local_radius=recipe.ordinal_local_radius,
            global_gap_factor=recipe.ordinal_global_gap_factor,
            local_gap_factor=recipe.ordinal_local_gap_factor,
        )
        pending.append((index, future, sample_id, source, valid_pixels, valid_fraction))
        while len(pending) >= pending_limit:
            _drain_validation_future(pending, records)


def _record_unlabelled_validation(
    loader: Any, data: Any, selected: set[int], records: dict[int, dict[str, Any]]
) -> None:
    """Record validation images the cache-fill sampler dropped without yielding a batch.

    Args:
        loader: Validation data loader whose batch sampler may expose skipped indices.
        data: Validation dataset, possibly exposing ``rows`` metadata.
        selected: Dataset indices chosen for diagnostics.
        records: Per-image record mapping updated in place.
    """
    sampler = getattr(loader, "batch_sampler", None)
    skipped = getattr(sampler, "skipped_indices", None)
    if not isinstance(skipped, (list, tuple, set)):
        return
    rows = getattr(data, "rows", None)
    for index in sorted({int(item) for item in skipped}):
        if index not in selected or index in records:
            continue
        row = rows[index] if isinstance(rows, list) and 0 <= index < len(rows) else {}
        raw_id = row.get("sample_id") if isinstance(row, Mapping) else None
        sample_id = str(raw_id) if raw_id is not None and str(raw_id) != "" else str(index)
        source = _source_of(row) if isinstance(row, Mapping) else "root"
        records[index] = validation_record(
            sample_id,
            source,
            valid_pixels=0,
            valid_fraction=0.0,
            status="failed",
            reason="unlabelled_image",
        )


def _drain_validation_future(
    pending: deque[tuple[int, Future[dict[str, Any]], str, str, int, float]],
    records: dict[int, dict[str, Any]],
) -> None:
    """Resolve the oldest queued scoring future, recording unexpected errors.

    Args:
        pending: In-flight future queue; the oldest entry is removed.
        records: Mapping updated with the finished per-image record.
    """
    index, future, sample_id, source, valid_pixels, valid_fraction = pending.popleft()
    try:
        records[index] = future.result()
    except Exception as error:  # noqa: BLE001 - one bad image must not abort validation
        records[index] = validation_record(
            sample_id,
            source,
            valid_pixels=valid_pixels,
            valid_fraction=valid_fraction,
            status="failed",
            reason=f"{type(error).__name__}: {error}",
        )


def _diagnostic_indices(total_samples: int, count: int | None) -> set[int]:
    """Select validation sample indices for full, disabled or strided diagnostics.

    Args:
        total_samples: Number of validation samples visited during the pass.
        count: ``None`` for every image, ``0`` to disable, or a positive cap.

    Returns:
        Set of zero-based sample indices to capture.
    """
    if total_samples <= 0:
        return set()
    if count is None:
        return set(range(total_samples))
    if count <= 0:
        return set()
    if count >= total_samples:
        return set(range(total_samples))
    return {int(index * total_samples / count) for index in range(count)}


def _forward_batch(
    model: nn.Module,
    batch: list[dict[str, Any]],
    recipe: DepthRecipe,
    device: torch.device,
    precision: str,
    *,
    train: bool,
    photometric_generator: torch.Generator | None,
    ranking_generator: torch.Generator,
) -> BatchOutput:
    """Run one batch through the model and score it against inverse-depth targets.

    Photometric augmentation runs only when training and a generator is supplied;
    the prediction is bilinearly upsampled to the target grid before scoring.

    Args:
        model: Depth backbone returning per-pixel inverse-depth maps.
        batch: Collated samples holding image, inverse-depth target and valid mask.
        recipe: Loss, augmentation and precision settings for this run.
        device: Device the batch and autocast context use.
        precision: ``fp32``, ``fp16`` or ``bf16``; autocast is enabled on CUDA only.
        train: Whether to apply photometric augmentation.
        photometric_generator: Seeded augmentation RNG, or ``None`` to skip jitter.
        ranking_generator: Seeded RNG for ranking-based loss terms.

    Returns:
        Predictions, targets, masks and the computed loss result for the batch.
    """
    images, target, valid = _stack(batch, device)
    low_fraction = _apply_min_source_valid_fraction(batch, valid, recipe)
    sky = _stack_sky(batch, device)
    if train and recipe.photometric and photometric_generator is not None:
        images = _photometric(images, recipe, photometric_generator)
    normalized = _normalize(images, model.means, model.stds)
    autocast = device.type == "cuda" and precision != "fp32"
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast):
        output = model(normalized, tasks={"depth"})
    native = as_batch_maps(output["pred_depth"]).float()
    upsampled = (
        F.interpolate(native.unsqueeze(1), size=target.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        if native.shape[-2:] != target.shape[-2:]
        else native
    )
    result = adaptation_loss(
        upsampled, target, valid, recipe, native=native, generator=ranking_generator, sky=sky
    )
    skip_reasons = [] if train else _batch_skip_reasons(valid, recipe, low_fraction, sky)
    return BatchOutput(
        target=target,
        valid=valid,
        upsampled=upsampled,
        native=native,
        result=result,
        sky=sky,
        skip_reasons=skip_reasons,
    )


def _apply_min_source_valid_fraction(batch: list[dict[str, Any]], valid: Tensor, recipe: DepthRecipe) -> list[bool]:
    """Zero masks for images whose recorded source valid fraction is below the threshold.

    Args:
        batch: Collated samples with optional ``targets.depth.source_valid_fraction``.
        valid: ``[B,H,W]`` boolean validity mask updated in place.
        recipe: Recipe holding ``min_source_valid_fraction``.

    Returns:
        Per-image flags marking masks zeroed by the minimum fraction rule.
    """
    low = [False] * int(valid.shape[0])
    for index, sample in enumerate(batch):
        targets = sample.get("targets") if isinstance(sample, Mapping) else None
        depth = targets.get("depth") if isinstance(targets, Mapping) else None
        fraction = depth.get("source_valid_fraction") if isinstance(depth, Mapping) else None
        if fraction is None:
            continue
        if float(fraction) < recipe.min_source_valid_fraction:
            valid[index] = False
            low[index] = True
    return low


def _stack_sky(batch: list[dict[str, Any]], device: torch.device) -> Tensor | None:
    """Stack optional boolean sky masks, treating missing masks as all-false.

    Mixing labelled and unlabelled samples in one batch must not silently change
    sky handling for the labelled images, so a sample without ``sky_mask`` gets an
    all-false mask whenever another sample in the batch provides one.

    Args:
        batch: Collated samples with optional ``targets.depth.sky_mask``.
        device: Device the stacked mask is moved to.

    Returns:
        ``[B,H,W]`` boolean sky mask, or ``None`` when no sample carries one.
    """
    raw: list[Any] = []
    shape: tuple[int, ...] | None = None
    for sample in batch:
        targets = sample.get("targets") if isinstance(sample, Mapping) else None
        depth = targets.get("depth") if isinstance(targets, Mapping) else None
        mask = depth.get("sky_mask") if isinstance(depth, Mapping) else None
        if mask is not None:
            tensor = torch.as_tensor(mask).bool()
            shape = tuple(tensor.shape)
            raw.append(tensor)
        else:
            raw.append(None)
    if shape is None:
        return None
    masks = [
        torch.zeros(shape, dtype=torch.bool, device=device) if item is None else item.to(device)
        for item in raw
    ]
    return torch.stack(masks)


def _batch_skip_reasons(
    valid: Tensor, recipe: DepthRecipe, low_fraction: Sequence[bool], sky: Tensor | None = None
) -> list[str | None]:
    """Classify each image's loss skip reason from its effective validity mask.

    Args:
        valid: ``[B,H,W]`` boolean validity mask after source-fraction filtering.
        recipe: Recipe supplying erosion radius and minimum valid pixels.
        low_fraction: Per-image flags for the minimum source fraction rule.
        sky: Optional ``[B,H,W]`` sky mask excluded from global normalization.

    Returns:
        Per-image ``"low_valid_fraction"``, ``"insufficient_valid_pixels"`` or ``None``.
    """
    usable = _erode_valid(valid, recipe.mask_erode_px) if recipe.mask_erode_px > 0 else valid
    reasons: list[str | None] = []
    for index in range(int(valid.shape[0])):
        if index < len(low_fraction) and low_fraction[index]:
            reasons.append("low_valid_fraction")
            continue
        non_sky = usable[index] if sky is None else usable[index] & ~sky[index]
        if int(usable[index].sum()) < recipe.min_valid_pixels or int(non_sky.sum()) < recipe.min_valid_pixels:
            reasons.append("insufficient_valid_pixels")
        else:
            reasons.append(None)
    return reasons


def _erode_valid(valid: Tensor, radius: int) -> Tensor:
    """Erode a batch of validity masks by ``radius`` pixels matching the loss.

    Args:
        valid: ``[B,H,W]`` boolean validity mask.
        radius: Erosion radius in pixels.

    Returns:
        The eroded boolean mask with the same shape.
    """
    invalid = (~valid).float()[:, None, :, :]
    grown = F.max_pool2d(invalid, kernel_size=2 * radius + 1, stride=1, padding=radius)
    return ~grown.bool()[:, 0]


def _opt_step(
    head: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosine,
    ema: ModelEMA,
    recipe: DepthRecipe,
    images: int,
    scaler: torch.amp.GradScaler,
) -> None:
    """Apply one accumulated optimizer step with scaling, clipping and EMA update.

    Args:
        head: Module whose trainable parameters receive the step.
        optimizer: Optimizer paired with ``head``.
        scheduler: Warmup/cosine schedule advanced once per applied step.
        ema: Shadow weights refreshed after a successful step.
        recipe: Supplies the gradient clipping norm.
        images: Supervised images in the accumulation; gradients are divided by it.
        scaler: AMP gradient scaler; on overflow the step, schedule and EMA are skipped.

    Raises:
        ValueError: If the accumulation holds no supervised images.
    """
    if images < 1:
        raise ValueError("Optimizer step needs supervised images.")
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    for parameter in trainable(head):
        if parameter.grad is not None:
            parameter.grad.div_(images)
    torch.nn.utils.clip_grad_norm_(tuple(trainable(head)), recipe.grad_clip)
    if scaler.is_enabled():
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            optimizer.zero_grad(set_to_none=True)
            return
    else:
        optimizer.step()
    scheduler.step()
    ema.update(head)
    optimizer.zero_grad(set_to_none=True)


def _iter_batches(
    data: Data, recipe: DepthRecipe, epoch: int, train: bool, device: torch.device
) -> Iterable[list[dict[str, Any]]]:
    """Yield batches for one epoch, seeding shuffling and workers from the epoch.

    Args:
        data: Dataset or in-memory sequence of samples.
        recipe: Batch size, worker count and sample limits.
        epoch: Offset added to the recipe seed so a resume replays the same order.
        train: Whether to shuffle.
        device: Target device; CUDA enables pinned host memory on the loader.

    Returns:
        An iterable of collated sample lists; datasets go through a ``DataLoader``.
    """
    if isinstance(data, Dataset):
        source: Dataset[dict[str, Any]] = data
        if hasattr(source, "set_epoch"):
            source.set_epoch(epoch)
        needs_fill = bool(getattr(source, "needs_fill", False))
        generator = torch.Generator().manual_seed(recipe.seed + epoch)
        if train:
            # The pre-refactor loader consumed one int64 from this generator as its
            # base seed before shuffling; keep that draw so the same seed replays
            # the same epoch order as before.
            torch.empty((), dtype=torch.int64).random_(generator=generator)
        sized = cast(Sized, source)
        base: Any = RandomSampler(sized, generator=generator) if train else SequentialSampler(sized)
        if recipe.limit_samples is not None and (train or not needs_fill):
            base = _LimitedSampler(base, recipe.limit_samples)
        sampler = batch_sampler_for(
            source,
            base,
            batch_size=recipe.batch_size,
            needs_fill=needs_fill,
        )
        worker_init = partial(seed_worker, seed=recipe.seed + epoch) if recipe.workers else None
        workers = recipe.workers
        return DataLoader(
            source,
            batch_sampler=sampler,
            num_workers=workers,
            # The collate list is stacked on the main thread, which produces a
            # pageable tensor, so pinning individual samples cannot enable an
            # asynchronous copy.
            collate_fn=getattr(source, "collate_fn", _identity),
            persistent_workers=False,
            worker_init_fn=worker_init,
            # A cache-filling dataset already blocks on the teacher per batch; a
            # second prefetch level would run several fills before the first step.
            prefetch_factor=(1 if needs_fill else 2) if workers else None,
        )
    rows = list(data)
    if recipe.limit_samples is not None:
        rows = rows[: recipe.limit_samples]
    if train:
        order = list(range(len(rows)))
        random.Random(recipe.seed + epoch).shuffle(order)
        rows = [rows[index] for index in order]
    return (rows[start : start + recipe.batch_size] for start in range(0, len(rows), recipe.batch_size))


class _LimitedSampler(Sampler[int]):
    """Yield at most ``limit`` indices from a base sampler.

    Replacing the ``LimitedDataset`` wrapper keeps ``needs_fill`` visible to the batch
    sampler, which the wrapper hid.
    """

    def __init__(self, base: Any, limit: int) -> None:
        self.base = base
        self.limit = max(0, int(limit))

    def __iter__(self) -> Iterator[int]:
        """Yield the first ``limit`` indices, in the base sampler's order."""
        for position, index in enumerate(self.base):
            if position >= self.limit:
                return
            yield int(index)

    def __len__(self) -> int:
        """Number of indices this sampler can yield."""
        return min(self.limit, len(self.base))



def _stack(batch: list[dict[str, Any]], device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """Stack a collated batch into image, inverse-depth target and mask tensors.

    Args:
        batch: Samples holding ``image`` and ``targets.depth`` entries.
        device: Device the stacked tensors are moved to.

    Returns:
        ``[B,3,H,W]`` images, ``[B,H,W]`` inverse-depth targets and the matching valid mask.

    Raises:
        ValueError: If the stacked shapes do not match the expected image/depth layout.
    """
    images = torch.stack([sample["image"] for sample in batch])
    target = torch.stack([sample["targets"]["depth"]["inverse_depth"] for sample in batch])
    valid = torch.stack([sample["targets"]["depth"]["valid_mask"] for sample in batch])
    if images.ndim != 4 or target.ndim != 3 or valid.shape != target.shape:
        raise ValueError("Expected image [B,3,H,W] and depth/mask [B,H,W] from the collate list.")
    return images.to(device), target.to(device), valid.to(device)


def _normalize(images: Tensor, means: Any, stds: Any) -> Tensor:
    """Normalize images channel-wise with per-channel means and standard deviations.

    Args:
        images: ``[B,3,H,W]`` images in ``[0,1]``.
        means: Per-channel means, broadcast over batch and spatial axes.
        stds: Per-channel standard deviations in the same channel order.

    Returns:
        The normalized image batch.
    """
    mean = images.new_tensor(means).view(1, -1, 1, 1)
    std = images.new_tensor(stds).view(1, -1, 1, 1)
    return (images - mean) / std


def _photometric(images: Tensor, recipe: DepthRecipe, generator: torch.Generator) -> Tensor:
    """Apply brightness, contrast, saturation and hue jitter image by image.

    Each image consumes exactly four uniform draws in a fixed order, so a resume
    replaying the same seed reproduces the same augmentation stream.

    Args:
        images: ``[B,3,H,W]`` images in ``[0,1]``.
        recipe: Jitter spans for each operation, applied symmetrically.
        generator: Seeded RNG driving the draws.

    Returns:
        The adjusted images clamped back to ``[0,1]``.
    """
    adjusted = []
    for image in images:
        brightness = 1.0 + _uniform(generator, recipe.brightness)
        contrast = 1.0 + _uniform(generator, recipe.contrast)
        saturation = 1.0 + _uniform(generator, recipe.saturation)
        hue = _uniform(generator, min(recipe.hue, 0.5))
        image = tvf.adjust_brightness(image, brightness)
        image = tvf.adjust_contrast(image, max(contrast, 0.0))
        image = tvf.adjust_saturation(image, max(saturation, 0.0))
        image = tvf.adjust_hue(image, hue)
        adjusted.append(image.clamp(0, 1))
    return torch.stack(adjusted)


def _uniform(generator: torch.Generator, span: float) -> float:
    """Draw a symmetric jitter in ``[-span, span]`` from the augmentation stream.

    A zero span returns ``0.0`` without consuming a draw, so disabling one
    operation leaves the rest of the RNG order unchanged.

    Args:
        generator: Seeded RNG driving the draw.
        span: Maximum absolute jitter.

    Returns:
        The sampled offset.
    """
    if span == 0:
        return 0.0
    return (torch.rand(1, generator=generator).item() * 2.0 - 1.0) * span


def _progress(
    loader: Iterable[list[dict[str, Any]]], data: Any, recipe: DepthRecipe, epoch: int, *, train: bool
) -> Any:
    """Wrap a batch iterator in a tqdm bar labelled for train or validation.

    Args:
        loader: Batch iterator to consume.
        data: Dataset the loader iterates, used for the batch total.
        recipe: Recipe supplying batch size and epoch horizon.
        epoch: Zero-based epoch index.
        train: Labels the bar as the training pass rather than validation.

    Returns:
        The tqdm-wrapped iterator.
    """
    return tqdm(
        loader,
        total=plan_epoch(data, recipe).batches,
        desc=f"{'train' if train else 'validation'} {epoch + 1}/{recipe.epochs}",
        unit="batch",
        dynamic_ncols=True,
        leave=False,
    )


def _set_postfix(progress: Any, total_loss: float, total_images: int, skipped: int) -> None:
    """Show the running per-image loss and supervision counts on the bar.

    Args:
        progress: Bar returned by ``_progress``; its postfix is overwritten.
        total_loss: Summed loss over supervised images so far.
        total_images: Supervised images so far.
        skipped: Images without usable supervision so far.
    """
    progress.set_postfix(
        loss=f"{total_loss / total_images:.4f}" if total_images else "n/a",
        supervised=total_images,
        skipped=skipped,
        refresh=False,
    )


def _summarize(
    total_loss: float,
    total_images: int,
    skipped: int,
    part_totals: dict[str, float],
    samples: list[DiagnosticSample],
) -> EpochSummary:
    """Turn running totals into a per-image mean loss and supervision counts.

    Args:
        total_loss: Summed loss over supervised images.
        total_images: Number of supervised images.
        skipped: Images without usable supervision.
        part_totals: Summed loss components keyed by name.
        samples: Diagnostic samples collected during the pass.

    Returns:
        The epoch summary; the loss is NaN when no image was supervised.
    """
    if total_images == 0:
        return EpochSummary(float("nan"), 0, skipped, {}, samples)
    return EpochSummary(
        total_loss / total_images,
        total_images,
        skipped,
        {key: value / total_images for key, value in part_totals.items()},
        samples,
    )


def as_batch_maps(value: Tensor) -> Tensor:
    if value.ndim == 4 and value.shape[1] == 1:
        return value[:, 0]
    if value.ndim == 3:
        return value
    raise ValueError(f"Depth head must return [B,H,W] or [B,1,H,W], got {tuple(value.shape)}.")


def _identity(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the collated batch unchanged, the default when a dataset has no collate."""
    return batch
