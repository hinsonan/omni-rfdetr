"""One training or validation epoch over a detection dataset.

The frozen detector supplies query boxes and pooled regions; only the prompt
adapter and its log-temperature receive gradients. Training targets come from
greedy query matching against the base annotations, and validation reports
COCO-style mAP over the base class bank. Normalized xyxy boxes are passed to the
metric unchanged for both detections and ground truth because IoU is
scale-invariant.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm.auto import tqdm  # type: ignore[import-untyped]

from omni.training.common.optim import ModelEMA, WarmupCosine, trainable
from omni.zero_shot.core.dataset import collate
from omni.zero_shot.core.matching import match_queries
from omni.zero_shot.core.metrics import detection_metrics
from omni.zero_shot.core.text import TextBank
from omni.zero_shot.training.losses import (
    focal_alignment_loss,
    prototype_alignment_loss,
)
from omni.zero_shot.training.recipe import ZeroShotHead, ZeroShotRecipe

Data = Dataset[dict[str, Any]] | Sequence[dict[str, Any]]


@dataclass(frozen=True)
class BatchPlan:
    """Deterministic epoch shape: samples, batches per epoch, optimizer steps total."""

    samples: int
    batches: int
    steps: int


@dataclass
class EpochSummary:
    """Training or validation totals for one epoch.

    Training fills ``steps``, ``samples`` and the matching counts; validation
    fills ``map50``, ``map50_95`` and ``images``. ``loss`` is the image-count
    weighted mean of the per-batch focal losses in both passes.
    """

    loss: float
    steps: int = 0
    samples: int = 0
    unmatched_gt: int = 0
    matched_queries: int = 0
    seconds: float = 0.0
    map50: float = 0.0
    map50_95: float = 0.0
    images: int = 0


def plan_epoch(data: Any, recipe: ZeroShotRecipe, epochs: int = 1) -> BatchPlan:
    """Count samples, batches and optimizer steps without touching the data.

    Args:
        data: Dataset or sequence whose length bounds the epoch.
        recipe: Batch size, accumulation and optional sample/batch caps.
        epochs: Number of epochs to size the schedule for.

    Returns:
        The planned sample, batch and total optimizer-step counts.
    """
    samples = len(data)
    if recipe.limit_samples is not None:
        samples = min(samples, recipe.limit_samples)
    batches = math.ceil(samples / recipe.batch_size) if samples else 0
    if recipe.limit_batches is not None:
        batches = min(batches, recipe.limit_batches)
    steps_per_epoch = math.ceil(max(batches, 1) / recipe.accumulation)
    return BatchPlan(samples=samples, batches=batches, steps=max(1, steps_per_epoch * max(epochs, 1)))


def train_epoch(
    model: nn.Module,
    data: Data,
    text: TextBank,
    recipe: ZeroShotRecipe,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosine,
    ema: ModelEMA,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    precision: str,
    *,
    scale: nn.Parameter,
    epoch: int = 0,
) -> EpochSummary:
    """Run one training pass and return its loss and matching totals.

    Args:
        model: Detector with a frozen base and a trainable ``prompt_head``.
        data: Detection dataset or sequence of prebuilt samples.
        text: Frozen class bank supplying ``[classes, 768]`` embeddings.
        recipe: Batch, accumulation, focal and matching settings.
        optimizer: AdamW over the adapter and log-temperature.
        scheduler: Warmup/cosine schedule advanced once per optimizer step.
        ema: Shadow of the prompt adapter and scale.
        scaler: AMP gradient scaler; disabled on CPU and fp32.
        device: Device the batch and autocast context use.
        precision: ``fp32``, ``fp16`` or ``bf16``; autocast is enabled on CUDA only.
        scale: Learnable log-temperature parameter owned by the trainer.
        epoch: Zero-based epoch index used to seed shuffling and workers.

    Returns:
        The image-count weighted mean batch loss, step count, sample count and matching
        totals for the pass.

    Raises:
        NotImplementedError: If ``recipe.proto_weight`` is positive.
        ValueError: If the loss is not finite.
    """
    if recipe.proto_weight > 0:
        prototype_alignment_loss()
    model.train(True)
    set_base_eval(model)
    head = ZeroShotHead(_prompt_head(model), scale)
    loader = _iter_batches(data, recipe, epoch, train=True)
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    total_loss = 0.0
    total_images = 0
    unmatched = 0
    matched = 0
    steps = 0
    pending = 0
    progress = _progress(loader, data, recipe, epoch, train=True)
    for batch_index, batch in enumerate(progress):
        if recipe.limit_batches is not None and batch_index >= recipe.limit_batches:
            break
        images = batch["image"].to(device)
        boxes, logits = _query_logits(model, images, text, scale, device, precision)
        targets, stats = _targets(boxes, batch, len(text.names), recipe, device)
        result = focal_alignment_loss(
            logits,
            targets,
            alpha=recipe.focal_alpha,
            gamma=recipe.focal_gamma,
        )
        _require_finite(result.loss, "training loss")
        scaler.scale(result.loss / recipe.accumulation).backward()  # type: ignore[no-untyped-call]
        total_loss += float(result.loss.detach()) * images.shape[0]
        total_images += images.shape[0]
        unmatched += stats["unmatched_gt"]
        matched += stats["matched_queries"]
        pending += 1
        if pending == recipe.accumulation:
            _opt_step(head, optimizer, scheduler, ema, scaler)
            steps += 1
            pending = 0
        _set_postfix(progress, total_loss, total_images, unmatched)
    if pending:
        _opt_step(head, optimizer, scheduler, ema, scaler, gradient_factor=recipe.accumulation / pending)
        steps += 1
    return EpochSummary(
        loss=total_loss / total_images if total_images else float("nan"),
        steps=steps,
        samples=total_images,
        unmatched_gt=unmatched,
        matched_queries=matched,
        seconds=time.perf_counter() - started,
        images=total_images,
    )


def validate_epoch(
    model: nn.Module,
    data: Data,
    text: TextBank,
    recipe: ZeroShotRecipe,
    device: torch.device,
    precision: str,
    *,
    scale: Tensor | None = None,
) -> EpochSummary:
    """Score the installed adapter on the held-out base split.

    Detections keep only each query's best class when its cosine score is above
    zero. Both detections and ground truth stay in normalized xyxy: IoU is
    invariant to a shared positive scale, so the metric needs no pixel boxes.

    Args:
        model: Detector whose ``prompt_head`` currently holds the EMA weights.
        data: Detection dataset or sequence of prebuilt samples.
        text: Frozen base class bank; its name order must match label ids.
        recipe: Batch, matching and limit settings.
        device: Device the batch and autocast context use.
        precision: ``fp32``, ``fp16`` or ``bf16``; autocast is enabled on CUDA only.
        scale: Installed log-temperature for focal loss; ``None`` retains unscaled loss.

    Returns:
        Image-count weighted mean batch focal loss plus mAP50 and mAP50-95.

    Raises:
        ValueError: If the dataset class order differs from the text bank.
    """
    model.train(False)
    set_base_eval(model)
    classes = _class_names(data, text)
    loader = _iter_batches(data, recipe, 0, train=False)
    detections: list[dict[str, Any]] = []
    ground_truth: list[dict[str, Any]] = []
    total_loss = 0.0
    images = 0
    unmatched = 0
    matched = 0
    started = time.perf_counter()
    with torch.no_grad():
        progress = _progress(loader, data, recipe, 0, train=False)
        for batch_index, batch in enumerate(progress):
            if recipe.limit_batches is not None and batch_index >= recipe.limit_batches:
                break
            image_tensor = batch["image"].to(device)
            boxes, scores = _query_embeddings(model, image_tensor, text, device, precision)
            targets, stats = _targets(boxes, batch, len(classes), recipe, device)
            result = focal_alignment_loss(
                scores if scale is None else scale.exp() * scores,
                targets,
                alpha=recipe.focal_alpha,
                gamma=recipe.focal_gamma,
            )
            total_loss += float(result.loss) * image_tensor.shape[0]
            images += image_tensor.shape[0]
            unmatched += stats["unmatched_gt"]
            matched += stats["matched_queries"]
            _collect_detections(boxes, scores, batch, classes, detections, ground_truth)
            _set_postfix(progress, total_loss, images, unmatched)
    metrics = detection_metrics(detections, ground_truth, classes)
    return EpochSummary(
        loss=total_loss / images if images else float("nan"),
        samples=images,
        unmatched_gt=unmatched,
        matched_queries=matched,
        seconds=time.perf_counter() - started,
        map50=float(metrics["mAP50"]),
        map50_95=float(metrics["mAP50_95"]),
        images=images,
    )


def _encode_queries(model: nn.Module, images: Tensor) -> tuple[Tensor, Tensor]:
    """Run the frozen detector's query encoder and return boxes and regions.

    Args:
        model: Detector exposing ``encode_queries``.
        images: Normalized ``[B,3,S,S]`` batch.

    Returns:
        ``[B,Q,4]`` normalized boxes and ``[B*Q,384]`` pooled regions.

    Raises:
        ValueError: If the model has no callable ``encode_queries``.
    """
    encoder: Any = getattr(model, "encode_queries", None)
    if not callable(encoder):
        raise ValueError("Model has no encode_queries method.")
    with torch.no_grad():
        boxes, pooled = encoder(images)
    return boxes, pooled


def _prompt_head(model: nn.Module) -> nn.Module:
    """Return the prompt adapter as a module, rejecting a missing head.

    Args:
        model: Detector that should expose a ``prompt_head`` child.

    Returns:
        The prompt adapter module.

    Raises:
        ValueError: If ``prompt_head`` is absent or is not a module.
    """
    head = getattr(model, "prompt_head", None)
    if not isinstance(head, nn.Module):
        raise ValueError("Model has no prompt head.")
    return head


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


def _query_logits(
    model: nn.Module,
    images: Tensor,
    text: TextBank,
    scale: nn.Parameter,
    device: torch.device,
    precision: str,
) -> tuple[Tensor, Tensor]:
    """Return frozen query boxes and scaled float32 alignment logits.

    Args:
        model: Detector with ``encode_queries`` and a trainable ``prompt_head``.
        images: Normalized ``[B,3,S,S]`` batch.
        text: Frozen class bank.
        scale: Learnable log-temperature parameter.
        device: Device the batch and autocast context use.
        precision: Requested arithmetic mode.

    Returns:
        ``[B,Q,4]`` normalized xyxy boxes and ``[B,Q,C]`` float32 logits.
    """
    boxes, scores = _query_embeddings(model, images, text, device, precision)
    return boxes, scale.exp() * scores


def _query_embeddings(
    model: nn.Module,
    images: Tensor,
    text: TextBank,
    device: torch.device,
    precision: str,
) -> tuple[Tensor, Tensor]:
    """Pool frozen queries, adapt them and score against the text bank.

    Args:
        model: Detector with ``encode_queries`` and a trainable ``prompt_head``.
        images: Normalized ``[B,3,S,S]`` batch.
        text: Frozen class bank supplying ``[classes, 768]`` embeddings.
        device: Device the batch and autocast context use.
        precision: Requested arithmetic mode; autocast runs on CUDA only.

    Returns:
        ``[B,Q,4]`` normalized xyxy boxes and ``[B,Q,C]`` float32 cosine scores.
    """
    boxes, pooled = _encode_queries(model, images)
    queries = boxes.shape[1]
    pooled = pooled.reshape(images.shape[0], queries, -1)
    enabled, dtype = _amp(device, precision)
    embeddings = text.embeddings.to(device)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled):
        adapted = F.normalize(_prompt_head(model)(pooled), dim=-1)
        scores = adapted @ embeddings.T
    return boxes, scores.float()


def _targets(
    boxes: Tensor,
    batch: dict[str, Any],
    num_classes: int,
    recipe: ZeroShotRecipe,
    device: torch.device,
) -> tuple[Tensor, dict[str, int]]:
    """Match every image's frozen queries to its ground truth.

    Args:
        boxes: ``[B,Q,4]`` normalized xyxy query boxes.
        batch: Collated samples holding per-image ``boxes`` and ``labels``.
        num_classes: Width of the text bank.
        recipe: Assignment thresholds.
        device: Device the ground truth is moved to.

    Returns:
        Stacked ``[B,Q,C]`` targets plus summed matched/unmatched counts.
    """
    targets: list[Tensor] = []
    unmatched = 0
    matched = 0
    for index in range(boxes.shape[0]):
        target, stats = match_queries(
            boxes[index],
            batch["boxes"][index].to(device),
            batch["labels"][index].to(device),
            num_classes,
            match_iou=recipe.match_iou,
            ignore_iou=recipe.ignore_iou,
        )
        targets.append(target)
        unmatched += stats["unmatched_gt"]
        matched += stats["matched_queries"]
    return torch.stack(targets), {"unmatched_gt": unmatched, "matched_queries": matched}


def _collect_detections(
    boxes: Tensor,
    scores: Tensor,
    batch: dict[str, Any],
    classes: Sequence[str],
    detections: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
) -> None:
    """Append one detection and one ground-truth mapping per image.

    Args:
        boxes: ``[B,Q,4]`` normalized xyxy query boxes.
        scores: ``[B,Q,C]`` cosine scores.
        batch: Collated samples holding per-image ground-truth boxes and labels.
        classes: Class names indexed by the text-bank columns.
        detections: Output list extended in place.
        ground_truth: Output list extended in place.
    """
    for index in range(boxes.shape[0]):
        best_score, best_class = scores[index].max(dim=-1)
        keep = best_score > 0.0
        detections.append(
            {
                "boxes": boxes[index][keep].detach().cpu(),
                "scores": best_score[keep].detach().cpu(),
                "labels": [classes[int(value)] for value in best_class[keep].detach().cpu().tolist()],
            }
        )
        labels = batch["labels"][index].detach().cpu().tolist()
        ground_truth.append(
            {
                "boxes": batch["boxes"][index].detach().cpu(),
                "labels": [classes[int(value)] for value in labels],
            }
        )


def _class_names(data: Data, text: TextBank) -> tuple[str, ...]:
    """Return the class order used by ground-truth label ids.

    Args:
        data: Dataset or sequence; datasets expose a ``classes`` attribute.
        text: Frozen text bank whose columns index the detections.

    Returns:
        The dataset class order when available, otherwise the bank order.

    Raises:
        ValueError: If the dataset order differs from the text bank order.
    """
    names = getattr(data, "classes", None)
    if names is None:
        return tuple(text.names)
    classes = tuple(str(name) for name in names)
    if classes != tuple(text.names):
        raise ValueError("Text bank names must match the dataset class order.")
    return classes


def _iter_batches(
    data: Data,
    recipe: ZeroShotRecipe,
    epoch: int,
    train: bool,
) -> Iterable[dict[str, Any]]:
    """Yield collated batches for one epoch, seeding order and workers.

    Args:
        data: Dataset or in-memory sequence of samples.
        recipe: Batch size, worker count and sample limits.
        epoch: Offset added to the recipe seed so a resume replays the same order.
        train: Whether to shuffle.

    Returns:
        An iterable of collated batches; datasets go through a ``DataLoader``.
    """
    if isinstance(data, Dataset):
        source: Dataset[dict[str, Any]] = data
        if recipe.limit_samples is not None:
            source = Subset(source, range(min(len(source), recipe.limit_samples)))  # type: ignore[arg-type]
        return DataLoader(
            source,
            batch_size=recipe.batch_size,
            shuffle=train,
            num_workers=recipe.workers,
            collate_fn=collate,
            persistent_workers=False,
            worker_init_fn=partial(_seed_worker, seed=recipe.seed + epoch) if recipe.workers else None,
            generator=torch.Generator().manual_seed(recipe.seed + epoch),
        )
    rows = list(data)
    if recipe.limit_samples is not None:
        rows = rows[: recipe.limit_samples]
    if train:
        order = list(range(len(rows)))
        random.Random(recipe.seed + epoch).shuffle(order)
        rows = [rows[index] for index in order]
    return (collate(rows[start : start + recipe.batch_size]) for start in range(0, len(rows), recipe.batch_size))


def _opt_step(
    head: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosine,
    ema: ModelEMA,
    scaler: torch.amp.GradScaler,
    *,
    gradient_factor: float = 1.0,
) -> None:
    """Apply one accumulated optimizer step with clipping, schedule and EMA.

    Args:
        head: Prompt adapter plus log-temperature receiving the step.
        optimizer: Optimizer paired with ``head``.
        scheduler: Warmup/cosine schedule advanced once per applied step.
        ema: Shadow weights refreshed after a successful step.
        scaler: AMP gradient scaler; on overflow the step, schedule and EMA are skipped.
        gradient_factor: Correction for a final, incomplete accumulation group.
    """
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    if gradient_factor != 1.0:
        for parameter in trainable(head):
            if parameter.grad is not None:
                parameter.grad.mul_(gradient_factor)
    torch.nn.utils.clip_grad_norm_(tuple(trainable(head)), 1.0)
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
    scale = _logit_scale(head)
    with torch.no_grad():
        scale.clamp_(1.0, math.log(100.0))
    ema.update(head)
    optimizer.zero_grad(set_to_none=True)


def _amp(device: torch.device, precision: str) -> tuple[bool, torch.dtype]:
    """Return whether autocast runs and the dtype it uses.

    Args:
        device: Device training or validation runs on.
        precision: ``fp32``, ``fp16`` or ``bf16``.

    Returns:
        ``(enabled, dtype)``; autocast is enabled only on CUDA with non-fp32.
    """
    enabled = device.type == "cuda" and precision != "fp32"
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return enabled, dtype


def _seed_worker(worker_id: int, *, seed: int) -> None:
    """Seed Python, NumPy and torch in a data-loader worker from its id.

    Args:
        worker_id: Index assigned by the loader, added to the base seed.
        seed: Base seed derived from the recipe seed and epoch.
    """
    import numpy as np

    worker_seed = seed + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _progress(
    loader: Iterable[dict[str, Any]],
    data: Data,
    recipe: ZeroShotRecipe,
    epoch: int,
    *,
    train: bool,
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


def _set_postfix(progress: Any, total_loss: float, images: int, unmatched: int) -> None:
    """Show the running per-image loss and unmatched count on the bar.

    Args:
        progress: Bar returned by ``_progress``; its postfix is overwritten.
        total_loss: Summed per-image loss so far.
        images: Images processed so far.
        unmatched: Ground-truth boxes without a matched query so far.
    """
    progress.set_postfix(
        loss=f"{total_loss / images:.4f}" if images else "n/a",
        images=images,
        unmatched=unmatched,
        refresh=False,
    )


def _require_finite(value: Tensor, label: str) -> None:
    """Fail fast instead of training on a NaN or infinite loss.

    Args:
        value: Scalar tensor just produced by a loss.
        label: Quantity name quoted in the error message.

    Raises:
        ValueError: If the value is not finite.
    """
    if not torch.isfinite(value):
        raise ValueError(f"Non-finite {label}; refusing to continue.")


def set_base_eval(model: nn.Module) -> None:
    """Keep the frozen base in eval mode (BatchNorm/dropout off) every epoch."""
    base = getattr(model, "base", None)
    if isinstance(base, nn.Module):
        base.eval()
