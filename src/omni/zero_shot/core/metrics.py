"""COCO-style detection metrics for class-name detections, without pycocotools.

Boxes are absolute ``xyxy`` tensors of shape ``[N, 4]``; an empty ``[0, 4]``
tensor is valid. Matching is greedy by descending score per class and IoU
threshold, so a second detection of an already-claimed ground-truth box is a
false positive. AP uses COCO's 101-point interpolation, and classes without any
ground-truth box are reported as ``None`` and left out of the macro mean.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import torch
from torch import Tensor

DEFAULT_IOU_THRESHOLDS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def detection_metrics(
    detections: Sequence[dict[str, Any]],
    ground_truth: Sequence[dict[str, Any]],
    classes: Sequence[str],
    iou_thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
) -> dict[str, Any]:
    """Score per-image detections against ground truth and return COCO-style metrics.

    Args:
        detections: One mapping per image with ``boxes`` ``[N, 4]``, ``scores``
            ``[N]`` and class-name string ``labels`` ``[N]``.
        ground_truth: One mapping per image with ``boxes`` ``[M, 4]`` and
            class-name string ``labels`` ``[M]``.
        classes: Class names to report, usually the evaluated class bank.
        iou_thresholds: IoU thresholds averaged into ``mAP50_95``.

    Returns:
        ``mAP50``, ``mAP50_95``, ``per_class_ap50``, ``num_images``, ``num_gt``
        and ``num_detections``. Classes without ground truth map to ``None``;
        with no ground truth at all, both means are ``0.0`` and
        ``per_class_ap50`` is empty.

    Raises:
        ValueError: If ``detections`` and ``ground_truth`` have different lengths.
    """
    if len(detections) != len(ground_truth):
        raise ValueError("detections and ground_truth must describe the same images.")
    names = _class_names(classes, ground_truth)
    counts = _ground_truth_counts(ground_truth, names)
    num_gt = sum(counts.values())
    if num_gt == 0:
        return {
            "mAP50": 0.0,
            "mAP50_95": 0.0,
            "per_class_ap50": {},
            "num_images": len(detections),
            "num_gt": 0,
            "num_detections": sum(len(image["labels"]) for image in detections),
        }
    per_class_ap50 = _per_class_ap(detections, ground_truth, names, counts, 0.5)
    mean50 = _macro_mean(per_class_ap50.values())
    threshold_means = [
        _macro_mean(_per_class_ap(detections, ground_truth, names, counts, threshold).values())
        for threshold in iou_thresholds
    ]
    return {
        "mAP50": mean50,
        "mAP50_95": float(sum(threshold_means) / len(threshold_means)) if threshold_means else 0.0,
        "per_class_ap50": per_class_ap50,
        "num_images": len(detections),
        "num_gt": num_gt,
        "num_detections": sum(len(image["labels"]) for image in detections),
    }


def iou_matrix(boxes_a: Tensor, boxes_b: Tensor) -> Tensor:
    """Return pairwise IoU ``[A,B]`` for absolute or normalized xyxy boxes, including empties.

    Args:
        boxes_a: Boxes of shape ``[A, 4]`` (any leading shape reshaped to ``[-1, 4]``).
        boxes_b: Boxes of shape ``[B, 4]``.

    Returns:
        An ``[A, B]`` tensor; pairs with zero union score zero.
    """
    a = boxes_a.reshape(-1, 4)
    b = boxes_b.reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return a.new_zeros((len(a), len(b)))
    top_left = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    size = (bottom_right - top_left).clamp_min(0)
    intersection = size[..., 0] * size[..., 1]
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(dim=1)
    area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(dim=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    return torch.where(union > 0, intersection / union, torch.zeros_like(intersection))


def average_precision(
    scores: Tensor, matched: Tensor, num_gt: int, iou: float, *, recall_levels: Tensor | None = None
) -> float:
    """Return 101-point interpolated average precision for one class and threshold.

    Args:
        scores: Detection scores of shape ``[N]``; ties keep their input order.
        matched: Boolean true-positive flags aligned with ``scores``.
        num_gt: Number of ground-truth boxes for this class.
        iou: IoU threshold that produced ``matched``, validated for the record.
        recall_levels: Optional interpolation grid; defaults to 101 equally spaced levels.

    Returns:
        The interpolated AP in ``[0, 1]``, or ``0.0`` when there is nothing to score.

    Raises:
        ValueError: If ``iou`` is outside ``(0, 1]``.
    """
    if not 0.0 < iou <= 1.0:
        raise ValueError("IoU threshold must be in (0, 1].")
    if num_gt <= 0 or scores.numel() == 0:
        return 0.0
    order = torch.argsort(scores, descending=True, stable=True)
    hits = matched[order].to(torch.bool).to(torch.float64)
    true_positives = torch.cumsum(hits, dim=0)
    false_positives = torch.cumsum(1.0 - hits, dim=0)
    recall = true_positives / float(num_gt)
    precision = true_positives / (true_positives + false_positives).clamp_min(1.0)
    envelope = torch.flip(torch.cummax(torch.flip(precision, dims=(0,)), dim=0).values, dims=(0,))
    if recall_levels is None:
        recall_levels = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    indices = torch.searchsorted(recall, recall_levels)
    clipped = indices.clamp_max(recall.numel() - 1)
    values = torch.where(
        indices < recall.numel(),
        envelope[clipped],
        torch.zeros_like(envelope[clipped]),
    )
    return float(values.mean())


def _class_names(classes: Sequence[str], ground_truth: Sequence[dict[str, Any]]) -> list[str]:
    """Return the sorted union of requested classes and ground-truth labels."""
    names = set(classes)
    for image in ground_truth:
        names.update(image["labels"])
    return sorted(names)


def _ground_truth_counts(ground_truth: Sequence[dict[str, Any]], names: Sequence[str]) -> dict[str, int]:
    """Count ground-truth boxes for every reported class.

    Args:
        ground_truth: One mapping per image with ``boxes`` and ``labels``.
        names: Sorted class names to count.

    Returns:
        A mapping from every name to its number of ground-truth boxes.
    """
    counts = dict.fromkeys(names, 0)
    for image in ground_truth:
        for label in image["labels"]:
            if label in counts:
                counts[label] += 1
    return counts


def _per_class_ap(
    detections: Sequence[dict[str, Any]],
    ground_truth: Sequence[dict[str, Any]],
    names: Sequence[str],
    counts: dict[str, int],
    threshold: float,
) -> dict[str, float | None]:
    """Return each class's AP at one IoU threshold, or ``None`` without ground truth.

    Args:
        detections: One mapping per image with ``boxes``, ``scores`` and ``labels``.
        ground_truth: One mapping per image with ``boxes`` and ``labels``.
        names: Sorted class names to report.
        counts: Ground-truth box count per class.
        threshold: IoU threshold for this pass.

    Returns:
        A mapping from every name to its AP, or ``None`` when it has no ground truth.
    """
    result: dict[str, float | None] = {}
    for name in names:
        if counts[name] == 0:
            result[name] = None
            continue
        scores, matched = _class_matches(detections, ground_truth, name, threshold)
        result[name] = average_precision(scores, matched, counts[name], threshold)
    return result


def _class_matches(
    detections: Sequence[dict[str, Any]],
    ground_truth: Sequence[dict[str, Any]],
    name: str,
    threshold: float,
) -> tuple[Tensor, Tensor]:
    """Greedily match one class's detections to unused ground-truth boxes by score.

    Args:
        detections: One mapping per image with ``boxes``, ``scores`` and ``labels``.
        ground_truth: One mapping per image with ``boxes`` and ``labels``.
        name: Class name to match.
        threshold: Minimum IoU for a match.

    Returns:
        Detection scores in descending-score order and aligned boolean
        true-positive flags.
    """
    candidates: list[tuple[float, int, int, Tensor]] = []
    for image_index, detection in enumerate(detections):
        labels = list(detection["labels"])
        boxes = detection["boxes"]
        scores = detection["scores"]
        for detection_index, label in enumerate(labels):
            if label == name:
                candidate = (float(scores[detection_index]), image_index, detection_index, boxes[detection_index])
                candidates.append(candidate)
    if not candidates:
        return torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.bool)
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    claimed: dict[int, set[int]] = {}
    ordered_scores: list[float] = []
    flags: list[bool] = []
    for score, image_index, _detection_index, box in candidates:
        truth = ground_truth[image_index]
        truth_labels = list(truth["labels"])
        used = claimed.get(image_index, set())
        available = [index for index, label in enumerate(truth_labels) if label == name and index not in used]
        is_match = False
        if available:
            ious = iou_matrix(box.reshape(1, 4), truth["boxes"][available])[0]
            best = int(torch.argmax(ious))
            if float(ious[best]) >= threshold:
                claimed.setdefault(image_index, set()).add(available[best])
                is_match = True
        ordered_scores.append(score)
        flags.append(is_match)
    return torch.tensor(ordered_scores, dtype=torch.float64), torch.tensor(flags, dtype=torch.bool)


def _macro_mean(values: Iterable[float | None]) -> float:
    """Average the non-``None`` AP values, returning ``0.0`` when none remain.

    Args:
        values: An iterable of ``float`` or ``None`` AP values.

    Returns:
        The macro mean over scored classes, or ``0.0`` when every value is ``None``.
    """
    scored = [float(value) for value in values if value is not None]
    return float(sum(scored) / len(scored)) if scored else 0.0
