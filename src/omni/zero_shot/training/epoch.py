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
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.ops import batched_nms  # type: ignore[import-untyped]
from tqdm.auto import tqdm  # type: ignore[import-untyped]

from omni.core.optim import ModelEMA, WarmupCosine, trainable
from omni.core.trainer import BatchPlan, require_finite, seed_worker, set_base_eval
from omni.metrics.detection import detection_map
from omni.zero_shot.core.dataset import collate
from omni.zero_shot.core.matching import match_queries
from omni.zero_shot.core.text import TextBank
from omni.zero_shot.eval.lvis import LVIS_MAX_DETS, evaluate_lvis_boxes, to_lvis_results
from omni.zero_shot.training.losses import (
    focal_alignment_loss,
    prototype_alignment_loss,
)
from omni.zero_shot.training.recipe import ZeroShotHead, ZeroShotRecipe, logit_scale_parameter

Data = Dataset[dict[str, Any]] | Sequence[dict[str, Any]]


@dataclass
class EpochSummary:
    """Training or validation totals for one epoch.

    Training fills ``steps``, ``samples`` and the matching counts; validation
    fills ``map50``, ``map50_95`` (torchmetrics COCO mAP) and ``images``. ``loss`` is
    the image-count weighted mean of the per-batch loss; ``loss_terms`` holds
    the individual focal and mixup components.
    """

    loss: float
    steps: int = 0
    samples: int = 0
    unmatched_gt: int = 0
    matched_queries: int = 0
    seconds: float = 0.0
    map50: float = 0.0
    map50_95: float = 0.0
    ap75: float | None = None
    apc: float | None = None
    apf: float | None = None
    images: int = 0
    loss_terms: dict[str, float] = field(default_factory=dict)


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
    bias: nn.Parameter | None = None,
    epoch: int = 0,
) -> EpochSummary:
    """Run one training pass and return its loss and matching totals.

    Args:
        model: Detector with a frozen base and a trainable ``prompt_head``.
        data: Detection dataset or sequence of prebuilt samples.
        text: Frozen class bank supplying ``[classes, 768]`` embeddings.
        recipe: Batch, accumulation, focal and matching settings.
        optimizer: AdamW over the adapter, log-temperature and logit bias.
        scheduler: Warmup/cosine schedule advanced once per optimizer step.
        ema: Shadow of the prompt adapter, scale and bias.
        scaler: AMP gradient scaler; disabled on CPU and fp32.
        device: Device the batch and autocast context use.
        precision: ``fp32``, ``fp16`` or ``bf16``; autocast is enabled on CUDA only.
        scale: Learnable log-temperature parameter owned by the trainer.
        bias: Learnable scalar logit bias parameter; initialized from recipe if omitted.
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
    head = ZeroShotHead(_prompt_head(model), scale, bias, logit_bias_init=recipe.logit_bias_init)
    loader = _iter_batches(data, recipe, epoch, train=True)
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    total_loss = 0.0
    total_images = 0
    term_totals: dict[str, float] = {}
    unmatched = 0
    matched = 0
    steps = 0
    pending = 0
    avg_positives: float | None = None
    text_embeddings = text.embeddings.to(device).float()
    template_embeddings = (
        text.template_embeddings.to(device).float() if text.template_embeddings is not None else None
    )
    progress = _progress(loader, data, recipe, epoch, train=True)
    for batch_index, batch in enumerate(progress):
        if recipe.limit_batches is not None and batch_index >= recipe.limit_batches:
            break
        images = batch["image"].to(device)
        boxes, scores, feature_map = _query_embeddings(
            model,
            images,
            text_embeddings,
            device,
            precision,
            template_embeddings=template_embeddings,
        )
        targets, stats = _targets(boxes, batch, len(text.names), recipe, device)
        combined_scores, combined_targets, mixup_loss = _with_gt_supervision(
            model,
            scores,
            targets,
            feature_map,
            batch,
            text_embeddings,
            device,
            precision,
            mixup_alpha=recipe.mixup_alpha if recipe.mixup_weight > 0 else None,
            template_embeddings=template_embeddings,
        )
        if recipe.federated_negatives is not None:
            combined_targets = _sample_federated_negatives(combined_targets, recipe.federated_negatives)
        normalizer, avg_positives = _batch_normalizer(combined_targets, images.shape[0], avg_positives)
        result = focal_alignment_loss(
            scale.exp() * combined_scores,
            combined_targets,
            alpha=recipe.focal_alpha,
            gamma=recipe.focal_gamma,
            logit_bias=head.logit_bias,
            normalizer=normalizer,
        )
        batch_loss = result.loss
        term_values = {"focal": float(result.loss.detach())}
        if mixup_loss is not None and recipe.mixup_weight > 0:
            weighted_mixup = recipe.mixup_weight * mixup_loss
            batch_loss = batch_loss + weighted_mixup
            term_values["mixup"] = float(weighted_mixup.detach())
        require_finite(batch_loss, "training loss")
        scaler.scale(batch_loss / recipe.accumulation).backward()  # type: ignore[no-untyped-call]
        total_loss += float(batch_loss.detach()) * images.shape[0]
        total_images += images.shape[0]
        for name, value in term_values.items():
            term_totals[name] = term_totals.get(name, 0.0) + value * images.shape[0]
        unmatched += stats["unmatched_gt"]
        matched += stats["matched_queries"]
        pending += 1
        if pending == recipe.accumulation:
            _opt_step(head, optimizer, scheduler, ema, scaler, max_logit_scale=recipe.max_logit_scale)
            steps += 1
            pending = 0
        _set_postfix(progress, total_loss, total_images, unmatched)
    if pending:
        _opt_step(
            head,
            optimizer,
            scheduler,
            ema,
            scaler,
            gradient_factor=recipe.accumulation / pending,
            max_logit_scale=recipe.max_logit_scale,
        )
        steps += 1
    return EpochSummary(
        loss=total_loss / total_images if total_images else float("nan"),
        steps=steps,
        samples=total_images,
        unmatched_gt=unmatched,
        matched_queries=matched,
        seconds=time.perf_counter() - started,
        images=total_images,
        loss_terms={name: value / total_images for name, value in term_totals.items()} if total_images else {},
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
    bias: Tensor | float | None = None,
    lvis_gt_path: Path | None = None,
    source_category_ids: dict[str, int] | None = None,
) -> EpochSummary:
    """Score the installed adapter on the held-out base split.

    Detections use calibrated probabilities (when ``scale`` is given), multi-label
    top-K over ``[Q, C]`` and class-aware ``batched_nms``. Both detections and
    ground truth stay in normalized xyxy because IoU is scale-invariant.

    Args:
        model: Detector whose ``prompt_head`` currently holds the EMA weights.
        data: Detection dataset or sequence of prebuilt samples.
        text: Frozen base class bank; its name order must match label ids.
        recipe: Batch, matching and limit settings.
        device: Device the batch and autocast context use.
        precision: ``fp32``, ``fp16`` or ``bf16``; autocast is enabled on CUDA only.
        scale: Installed log-temperature for focal loss and calibration; ``None``
            retains unscaled cosine scores.
        bias: Installed scalar logit bias for focal loss and calibration.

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
    bias_value: Tensor | float = 0.0 if bias is None else bias
    det_threshold = 0.001 if scale is not None else 0.0
    use_lvis = lvis_gt_path is not None and lvis_gt_path.is_file() and bool(source_category_ids)
    top_k = LVIS_MAX_DETS if use_lvis else 100
    class_to_index = {name: idx for idx, name in enumerate(classes)}
    lvis_predictions: list[dict[str, Any]] = []
    text_embeddings, template_embeddings, text_prepared = _prepared_text(model, text, device)
    with torch.no_grad():
        progress = _progress(loader, data, recipe, 0, train=False)
        for batch_index, batch in enumerate(progress):
            if recipe.limit_batches is not None and batch_index >= recipe.limit_batches:
                break
            image_tensor = batch["image"].to(device)
            boxes, scores, _ = _query_embeddings(
                model,
                image_tensor,
                text_embeddings,
                device,
                precision,
                template_embeddings=template_embeddings,
                text_prepared=text_prepared,
            )
            targets, stats = _targets(boxes, batch, len(classes), recipe, device)
            scaled = scores if scale is None else scale.exp() * scores
            result = focal_alignment_loss(
                scaled,
                targets,
                alpha=recipe.focal_alpha,
                gamma=recipe.focal_gamma,
                logit_bias=bias_value,
            )
            total_loss += float(result.loss) * image_tensor.shape[0]
            images += image_tensor.shape[0]
            unmatched += stats["unmatched_gt"]
            matched += stats["matched_queries"]
            det_scores = torch.sigmoid(scaled + bias_value) if scale is not None else scores
            prev_len = len(detections)
            _collect_detections(
                boxes,
                det_scores,
                batch,
                classes,
                detections,
                ground_truth,
                threshold=det_threshold,
                top_k=top_k,
            )
            if use_lvis:
                _append_lvis_predictions(detections[prev_len:], batch, class_to_index, lvis_predictions)
            _set_postfix(progress, total_loss, images, unmatched)
    ap75: float | None = None
    apc: float | None = None
    apf: float | None = None
    if use_lvis and lvis_gt_path is not None and source_category_ids is not None and lvis_predictions:
        lvis_results = to_lvis_results(
            lvis_predictions,
            class_names=classes,
            source_category_ids=source_category_ids,
            max_dets=LVIS_MAX_DETS,
        )
        metrics = evaluate_lvis_boxes(
            lvis_gt_path,
            lvis_results,
            image_ids=[pred["image_id"] for pred in lvis_predictions],
            category_ids=[source_category_ids[name] for name in classes],
        )
        map50 = metrics["AP50"]
        map50_95 = metrics["AP"]
        ap75 = metrics["AP75"] if metrics["AP75"] >= 0.0 else None
        apc = metrics["APc"] if metrics["APc"] >= 0.0 else None
        apf = metrics["APf"] if metrics["APf"] >= 0.0 else None
    else:
        coco = detection_map(detections, ground_truth, classes)
        map50 = coco["mAP50"]
        map50_95 = coco["mAP50_95"]
    return EpochSummary(
        loss=total_loss / images if images else float("nan"),
        samples=images,
        unmatched_gt=unmatched,
        matched_queries=matched,
        seconds=time.perf_counter() - started,
        map50=map50,
        map50_95=map50_95,
        ap75=ap75,
        apc=apc,
        apf=apf,
        images=images,
    )


def _encode_queries(
    model: nn.Module,
    images: Tensor,
    device: torch.device,
    precision: str,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | Sequence[Tensor] | None]:
    """Run the frozen detector's query encoder and return boxes, regions and context.

    Args:
        model: Detector exposing ``encode_queries_with_context`` or ``encode_queries``.
        images: Normalized ``[B,3,S,S]`` batch.
        device: Device the frozen forward runs on.
        precision: Requested arithmetic mode; uses bf16 autocast on CUDA when ``bf16``.

    Returns:
        ``(boxes, pooled, queries, feature_map)`` where ``queries`` and
        ``feature_map`` are ``None`` for stub models without context encoding.

    Raises:
        ValueError: If the model exposes neither query encoding method.
    """
    bf16_frozen = device.type == "cuda" and precision == "bf16"
    context_encoder: Any = getattr(model, "encode_queries_with_context", None)
    if callable(context_encoder):
        # The frozen forward runs under no_grad inside the model, while pooling the
        # encoder levels stays outside it so multi-level fusion receives gradients.
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16_frozen):
            boxes, pooled, queries, feature_map = context_encoder(images)
        return boxes, pooled, queries, feature_map
    encoder: Any = getattr(model, "encode_queries", None)
    if not callable(encoder):
        raise ValueError("Model has no encode_queries method.")
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16_frozen):
        boxes, pooled = encoder(images)
    return boxes, pooled, None, None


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


def _prepared_text(
    model: nn.Module,
    text: TextBank,
    device: torch.device,
) -> tuple[Tensor, Tensor | None, bool]:
    """Prepare one text bank once for validation without gradient tracking.

    Args:
        model: Detector owning the prompt head that folds and adapts text vectors.
        text: Frozen base class bank.
        device: Device the embeddings are placed on.

    Returns:
        ``(embeddings, template_embeddings, prepared)`` for scoring calls; when a
        prompt head prepared the bank, template embeddings are ``None`` and
        ``prepared`` is true.
    """
    head = _prompt_head(model)
    embeddings = text.embeddings.to(device).float()
    template_embeddings = (
        text.template_embeddings.to(device).float() if text.template_embeddings is not None else None
    )
    prepare = getattr(head, "prepare_text", None)
    if callable(prepare) and callable(getattr(head, "score", None)):
        with torch.no_grad():
            embeddings = prepare(embeddings, template_embeddings)
        return embeddings, None, True
    return embeddings, template_embeddings, False


def _query_embeddings(
    model: nn.Module,
    images: Tensor,
    text_embeddings: Tensor,
    device: torch.device,
    precision: str,
    *,
    template_embeddings: Tensor | None = None,
    text_prepared: bool = False,
) -> tuple[Tensor, Tensor, Tensor | Sequence[Tensor] | None]:
    """Pool frozen queries, adapt them and score against the text bank.

    Args:
        model: Detector with query encoding and a trainable ``prompt_head``.
        images: Normalized ``[B,3,S,S]`` batch.
        text_embeddings: Frozen ``[classes, 768]`` float32 embeddings on ``device``.
        device: Device the batch and autocast context use.
        precision: Requested arithmetic mode; autocast runs on CUDA only.
        template_embeddings: Optional per-template ``[classes, K, 768]`` embeddings.
        text_prepared: Whether ``text_embeddings`` already passed ``prepare_text``.

    Returns:
        ``[B,Q,4]`` normalized xyxy boxes, ``[B,Q,C]`` float32 cosine scores,
        and the optional ``[B,384,Hf,Wf]`` or map-list encoder features.
    """
    boxes, pooled, queries, feature_map = _encode_queries(model, images, device, precision)
    num_queries = boxes.shape[1]
    pooled = pooled.reshape(images.shape[0], num_queries, -1)
    query_ctx = queries.reshape(images.shape[0], num_queries, -1) if queries is not None else None
    enabled, dtype = _amp(device, precision)
    head = _prompt_head(model)
    scorer = getattr(head, "score", None)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled):
        if callable(scorer):
            _, raw_scores = scorer(
                pooled,
                text_embeddings,
                queries=query_ctx,
                template_embeddings=template_embeddings,
                prepared=text_prepared,
            )
            scores = raw_scores
        else:
            adapted = head(pooled, queries=query_ctx) if query_ctx is not None else head(pooled)
            scores = F.normalize(adapted.float(), dim=-1) @ text_embeddings.T
    return boxes, scores.float(), feature_map


def _with_gt_supervision(
    model: nn.Module,
    scores: Tensor,
    targets: Tensor,
    feature_map: Tensor | Sequence[Tensor] | None,
    batch: dict[str, Any],
    text_embeddings: Tensor,
    device: torch.device,
    precision: str,
    *,
    mixup_alpha: float | None = None,
    template_embeddings: Tensor | None = None,
    text_prepared: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Append jittered GT-box pooled scores and targets when a feature map is available.

    Args:
        model: Detector owning ``prompt_head`` with ``pool_regions``.
        scores: ``[B,Q,C]`` query cosine scores.
        targets: ``[B,Q,C]`` query focal targets.
        feature_map: Optional ``[B,384,Hf,Wf]`` encoder map or map list from the frozen backbone.
        batch: Collated batch holding per-image GT ``boxes``, ``labels``, and optional ``federated``.
        text_embeddings: Frozen ``[classes, 768]`` float32 embeddings on ``device``.
        device: Training device.
        precision: Requested arithmetic mode.
        mixup_alpha: Optional Beta concentration parameter for ProxyDet classwise mixup.
        template_embeddings: Optional per-template ``[classes, K, 768]`` embeddings.
        text_prepared: Whether ``text_embeddings`` already passed ``prepare_text``.

    Returns:
        Combined ``[N,C]`` scores, ``[N,C]`` targets, and optional ProxyDet mixup loss.
    """
    if feature_map is None:
        return scores, targets, None
    pool_fn: Any = getattr(_prompt_head(model), "pool_regions", None)
    if not callable(pool_fn):
        return scores, targets, None
    gt_boxes = [_jitter_boxes(item.to(device)) for item in batch["boxes"]]
    gt_labels = [item.to(device) for item in batch["labels"]]
    total_gt = sum(len(item) for item in gt_boxes)
    if total_gt == 0:
        return scores, targets, None
    gt_pooled = pool_fn(feature_map, gt_boxes)
    enabled, dtype = _amp(device, precision)
    head = _prompt_head(model)
    scorer = getattr(head, "score", None)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled):
        if callable(scorer):
            gt_norm, raw_gt_scores = scorer(
                gt_pooled,
                text_embeddings,
                template_embeddings=template_embeddings,
                prepared=text_prepared,
            )
            gt_scores = raw_gt_scores
        else:
            gt_adapted = head(gt_pooled)
            gt_norm = F.normalize(gt_adapted.float(), dim=-1)
            gt_scores = gt_norm @ text_embeddings.T
    num_classes = int(text_embeddings.shape[0])
    flat_labels = torch.cat(gt_labels, dim=0).long()
    gt_targets = gt_scores.new_zeros((total_gt, num_classes), dtype=torch.float32)
    gt_targets[torch.arange(total_gt, device=device), flat_labels] = 1.0
    federated_batch = batch.get("federated")
    if federated_batch is not None:
        offset = 0
        for index, boxes_item in enumerate(gt_boxes):
            count = len(boxes_item)
            federated = federated_batch[index]
            if count > 0 and isinstance(federated, dict):
                _apply_federated_ignore(gt_targets[offset : offset + count], federated, num_classes)
            offset += count
    mixup_loss = (
        _proxy_mixup_loss(gt_norm, flat_labels, text_embeddings, mixup_alpha)
        if mixup_alpha is not None and total_gt >= 2
        else None
    )
    return (
        torch.cat((scores.reshape(-1, num_classes), gt_scores.float()), dim=0),
        torch.cat((targets.reshape(-1, num_classes), gt_targets), dim=0),
        mixup_loss,
    )


def _proxy_mixup_loss(
    region_embeddings: Tensor,
    labels: Tensor,
    text_embeddings: Tensor,
    alpha: float,
) -> Tensor:
    """Compute ProxyDet classwise feature/text mixup alignment loss.

    Args:
        region_embeddings: ``[M,D]`` L2-normalized adapted GT region embeddings.
        labels: ``[M]`` integer class indices for each GT region.
        text_embeddings: ``[C,D]`` L2-normalized base class text embeddings.
        alpha: Beta distribution concentration parameter.

    Returns:
        Scalar cosine alignment loss on interpolated proxy-novel pairs.
    """
    count = int(region_embeddings.shape[0])
    perm = torch.randperm(count, device=region_embeddings.device)
    lam = float(random.betavariate(alpha, alpha))
    mixed_visual = F.normalize(lam * region_embeddings + (1.0 - lam) * region_embeddings[perm], dim=-1)
    target_text = text_embeddings[labels]
    mixed_text = F.normalize(lam * target_text + (1.0 - lam) * target_text[perm], dim=-1)
    return (1.0 - (mixed_visual * mixed_text).sum(dim=-1)).mean()


def _sample_federated_negatives(targets: Tensor, max_negatives: int) -> Tensor:
    """Keep all positive classes plus at most ``max_negatives`` sampled negative classes.

    Args:
        targets: ``[..., C]`` focal targets with ``1`` positive, ``0`` negative, ``-1`` ignore.
        max_negatives: Maximum number of negative class columns to keep active per batch.

    Returns:
        Targets with unsampled negative classes masked to ``-1`` (ignore).
    """
    num_classes = int(targets.shape[-1])
    if max_negatives >= num_classes:
        return targets
    positive_classes = (targets == 1.0).reshape(-1, num_classes).any(dim=0)
    negative_candidates = torch.nonzero(~positive_classes, as_tuple=False).flatten()
    if int(negative_candidates.numel()) <= max_negatives:
        return targets
    perm = torch.randperm(int(negative_candidates.numel()), device=targets.device)[:max_negatives]
    keep_idx = negative_candidates[perm]
    active_classes = positive_classes.clone()
    active_classes[keep_idx] = True
    masked = targets.clone()
    inactive = ~active_classes
    masked[..., inactive] = torch.where(masked[..., inactive] == 0.0, -1.0, masked[..., inactive])
    return masked


def _jitter_boxes(boxes: Tensor, scale: float = 0.05) -> Tensor:
    """Apply small random coordinate jitter to normalized xyxy boxes.

    Args:
        boxes: ``[N,4]`` normalized xyxy boxes in ``[0, 1]``.
        scale: Maximum relative jitter fraction of box width/height.

    Returns:
        Jittered ``[N,4]`` boxes clamped to ``[0, 1]``, preserving positive area.
    """
    if len(boxes) == 0:
        return boxes
    widths = (boxes[:, 2] - boxes[:, 0]).clamp_min(1e-4)
    heights = (boxes[:, 3] - boxes[:, 1]).clamp_min(1e-4)
    delta = (torch.rand_like(boxes) * 2.0 - 1.0) * scale
    offsets = torch.stack((widths, heights, widths, heights), dim=-1) * delta
    jittered = (boxes + offsets).clamp(0.0, 1.0)
    valid = (jittered[:, 2] > jittered[:, 0] + 1e-4) & (jittered[:, 3] > jittered[:, 1] + 1e-4)
    return torch.where(valid.unsqueeze(-1), jittered, boxes)


def _batch_normalizer(
    targets: Tensor,
    batch_size: int,
    avg_positives: float | None,
) -> tuple[float | None, float | None]:
    """Compute focal loss normalizer and update the running positive-count EMA.

    Args:
        targets: Focal target tensor containing ``1.0`` for positives.
        batch_size: Number of images in the microbatch.
        avg_positives: Previous EMA of positive counts per microbatch.

    Returns:
        ``(normalizer, updated_avg_positives)``; ``normalizer`` is ``None`` when
        the microbatch has positives, and uses the EMA floor when it has none.
    """
    positives = int((targets == 1.0).sum())
    if positives > 0:
        updated = float(positives) if avg_positives is None else 0.9 * avg_positives + 0.1 * float(positives)
        return None, updated
    fallback = avg_positives if avg_positives is not None else float(max(1, batch_size))
    return max(1.0, fallback), avg_positives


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
    federated_batch = batch.get("federated")
    for index in range(boxes.shape[0]):
        target, stats = match_queries(
            boxes[index],
            batch["boxes"][index].to(device),
            batch["labels"][index].to(device),
            num_classes,
            match_iou=recipe.match_iou,
            ignore_iou=recipe.ignore_iou,
        )
        federated = federated_batch[index] if federated_batch is not None else None
        if isinstance(federated, dict):
            _apply_federated_ignore(target, federated, num_classes)
        targets.append(target)
        unmatched += stats["unmatched_gt"]
        matched += stats["matched_queries"]
    return torch.stack(targets), {"unmatched_gt": unmatched, "matched_queries": matched}


def _append_lvis_predictions(
    batch_detections: Sequence[dict[str, Any]],
    batch: dict[str, Any],
    class_to_index: Mapping[str, int],
    output: list[dict[str, Any]],
) -> None:
    """Convert normalized batch detections to pixel-space LVIS prediction records."""
    image_ids = batch.get("image_ids") or [None] * len(batch_detections)
    image_whs = batch.get("image_wh") or [None] * len(batch_detections)
    for det, image_id, wh in zip(batch_detections, image_ids, image_whs, strict=True):
        if image_id is None or wh is None:
            continue
        width, height = float(wh[0]), float(wh[1])
        boxes_xyxy = [
            [float(b[0]) * width, float(b[1]) * height, float(b[2]) * width, float(b[3]) * height]
            for b in det["boxes"].tolist()
        ]
        output.append(
            {
                "image_id": int(image_id),
                "boxes": boxes_xyxy,
                "scores": [float(s) for s in det["scores"].tolist()],
                "labels": [class_to_index[str(name)] for name in det["labels"]],
            }
        )


def _apply_federated_ignore(target: Tensor, federated: dict[str, list[int]], num_classes: int) -> None:
    """Mask unknown and non-exhaustive LVIS classes to ignore (-1) on unmatched queries."""
    verified_neg = set(federated.get("negative", ())) - set(federated.get("not_exhaustive", ()))
    ignore_cols = [col for col in range(num_classes) if col not in verified_neg]
    if not ignore_cols:
        return
    cols = torch.tensor(ignore_cols, dtype=torch.long, device=target.device)
    sub = target[:, cols]
    target[:, cols] = torch.where(sub == 0.0, torch.full_like(sub, -1.0), sub)


def _collect_detections(
    boxes: Tensor,
    scores: Tensor,
    batch: dict[str, Any],
    classes: Sequence[str],
    detections: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    *,
    threshold: float = 0.001,
    nms_iou: float = 0.5,
    top_k: int = 100,
) -> None:
    """Append multi-label top-K NMS detections and ground truth per image.

    Args:
        boxes: ``[B,Q,4]`` normalized xyxy query boxes.
        scores: ``[B,Q,C]`` calibrated probability or cosine scores.
        batch: Collated samples holding per-image ground-truth boxes and labels.
        classes: Class names indexed by the text-bank columns.
        detections: Output list extended in place.
        ground_truth: Output list extended in place.
        threshold: Minimum score to keep.
        nms_iou: IoU threshold for class-aware ``batched_nms``.
        top_k: Maximum detections kept per image.
    """
    num_classes = len(classes)
    pre_nms_k = max(top_k * 10, 1000)
    for index in range(boxes.shape[0]):
        image_boxes = boxes[index].float()
        image_scores = scores[index].float()
        valid = torch.isfinite(image_boxes).all(dim=-1) & (image_boxes[:, 2:] > image_boxes[:, :2]).all(dim=-1)
        flat_scores = image_scores.reshape(-1)
        flat_valid = valid.unsqueeze(-1).expand_as(image_scores).reshape(-1)
        keep = (flat_scores > threshold) & torch.isfinite(flat_scores) & flat_valid
        kept_scores = flat_scores[keep]
        kept_indices = torch.nonzero(keep, as_tuple=False).squeeze(1)
        if len(kept_scores) > pre_nms_k:
            top_scores, top_pos = torch.topk(kept_scores, pre_nms_k)
            kept_scores = top_scores
            kept_indices = kept_indices[top_pos]
        if len(kept_scores):
            query_idx = kept_indices // num_classes
            class_idx = kept_indices % num_classes
            cand_boxes = image_boxes[query_idx]
            selected = batched_nms(cand_boxes, kept_scores, class_idx, nms_iou)[:top_k]
            det_boxes = cand_boxes[selected].detach().cpu()
            det_scores = kept_scores[selected].detach().cpu()
            det_labels = [classes[int(value)] for value in class_idx[selected].detach().cpu().tolist()]
        else:
            det_boxes = image_boxes.new_zeros((0, 4)).cpu()
            det_scores = image_scores.new_zeros((0,)).cpu()
            det_labels = []
        detections.append({"boxes": det_boxes, "scores": det_scores, "labels": det_labels})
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
            worker_init_fn=partial(seed_worker, seed=recipe.seed + epoch) if recipe.workers else None,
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
    max_logit_scale: float | None = None,
) -> None:
    """Apply one accumulated optimizer step with clipping, schedule and EMA.

    Args:
        head: Prompt adapter plus log-temperature receiving the step.
        optimizer: Optimizer paired with ``head``.
        scheduler: Warmup/cosine schedule advanced once per applied step.
        ema: Shadow weights refreshed after a successful step.
        scaler: AMP gradient scaler; on overflow the step, schedule and EMA are skipped.
        gradient_factor: Correction for a final, incomplete accumulation group.
        max_logit_scale: Optional upper bound for ``logit_scale`` (defaults to ``log(100)``).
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
    scale = logit_scale_parameter(head)
    upper = math.log(100.0) if max_logit_scale is None else max_logit_scale
    with torch.no_grad():
        scale.clamp_(1.0, upper)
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


