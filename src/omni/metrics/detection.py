"""COCO-style detection mAP through torchmetrics, reported beside the custom 101-point AP."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

COCO_MAX_DETECTIONS = 100


def detection_map(
    detections: Sequence[dict[str, Any]],
    ground_truth: Sequence[dict[str, Any]],
    classes: Sequence[str],
) -> dict[str, float]:
    """Score per-image detections with torchmetrics ``MeanAveragePrecision`` (pycocotools backend).

    Boxes are normalized xyxy and labels are class names, as in the custom metric.
    torchmetrics reports ``-1`` when no ground truth exists; that is mapped to ``0.0``,
    matching the custom metric's convention.

    Args:
        detections: One mapping per image with ``boxes`` ``[N, 4]``, ``scores`` ``[N]`` and
            class-name ``labels`` ``[N]``.
        ground_truth: One mapping per image with ``boxes`` ``[M, 4]`` and class-name ``labels`` ``[M]``.
        classes: Class names in text-bank order; labels are mapped to their index.

    Returns:
        ``mAP50`` and ``mAP50_95`` as floats. As in COCO, only the 100 highest-scoring
        detections per image are kept: torchmetrics reports ``mAP50_95`` at that limit only.
        The custom metric has no cap, so the two can differ on images with more detections.

    Raises:
        ValueError: If the two sequences describe different image counts.
    """
    from torchmetrics.detection import MeanAveragePrecision

    if len(detections) != len(ground_truth):
        raise ValueError("detections and ground_truth must describe the same images.")
    index = {name: position for position, name in enumerate(classes)}
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", backend="pycocotools")
    predictions = [_top_detections(image, index) for image in detections]
    targets = [
        {
            "boxes": _boxes(image["boxes"]),
            "labels": torch.tensor([index[label] for label in image["labels"]], dtype=torch.long),
        }
        for image in ground_truth
    ]
    metric.update(predictions, targets)
    result = metric.compute()
    return {"mAP50": _finite_or_zero(result["map_50"]), "mAP50_95": _finite_or_zero(result["map"])}


def _top_detections(image: dict[str, Any], index: dict[str, int]) -> dict[str, torch.Tensor]:
    """One image's predictions as torchmetrics inputs, limited to the 100 highest scores.

    Args:
        image: Detection mapping with ``boxes``, ``scores`` and class-name ``labels``.
        index: Class name to index.

    Returns:
        ``boxes``, ``scores`` and integer ``labels`` tensors.
    """
    scores = torch.as_tensor(image["scores"], dtype=torch.float32).reshape(-1)
    order = torch.argsort(scores, descending=True)[:COCO_MAX_DETECTIONS]
    boxes = _boxes(image["boxes"])[order]
    labels = torch.tensor([index[image["labels"][position]] for position in order.tolist()], dtype=torch.long)
    return {"boxes": boxes, "scores": scores[order], "labels": labels}


def _boxes(value: Any) -> torch.Tensor:
    """Boxes as a float32 ``[N, 4]`` tensor, including the empty case.

    Args:
        value: Tensor or array-like of boxes.

    Returns:
        A ``[N, 4]`` float32 tensor.
    """
    return torch.as_tensor(value, dtype=torch.float32).reshape(-1, 4)


def _finite_or_zero(value: Any) -> float:
    """Convert a torchmetrics scalar, mapping its no-ground-truth sentinel to zero.

    Args:
        value: Scalar tensor returned by torchmetrics.

    Returns:
        The value as a float, or ``0.0`` when it is the ``-1`` sentinel.
    """
    number = float(value)
    return 0.0 if number < 0.0 else number
