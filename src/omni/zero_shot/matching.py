"""Greedy query-to-ground-truth matching for zero-shot adapter training.

Frozen detector queries are already well placed, so area-ordered greedy matching
is enough and avoids a scipy dependency. Queries outside every ground-truth box
become background; queries in the ignore band contribute no loss.
"""

from __future__ import annotations

import torch
from torch import Tensor


def iou_matrix(boxes_a: Tensor, boxes_b: Tensor) -> Tensor:
    """Return pairwise IoU ``[A,B]`` for normalized xyxy boxes, including empties."""
    a = boxes_a.reshape(-1, 4)
    b = boxes_b.reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return a.new_zeros((len(a), len(b)))
    lower = torch.maximum(a[:, None, :2], b[None, :, :2])
    upper = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = (upper - lower).clamp(min=0)
    intersection = overlap[..., 0] * overlap[..., 1]
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    union = area_a[:, None] + area_b[None, :] - intersection
    return torch.where(union > 0, intersection / union, torch.zeros_like(intersection))


def match_queries(
    query_boxes: Tensor,
    gt_boxes: Tensor,
    gt_labels: Tensor,
    num_classes: int,
    *,
    match_iou: float = 0.5,
    ignore_iou: float = 0.3,
) -> tuple[Tensor, dict[str, int]]:
    """Assign each query a positive, background or ignored class target.

    Ground truth is visited in descending area. A ground-truth box takes the best
    still-unused query at or above ``match_iou``; queries left over are background
    when their best IoU is below ``ignore_iou`` and ignored otherwise. Targets are
    ``[Q,C]`` float32 with ``1`` positive, ``0`` background and ``-1`` ignore.
    """
    if not 0.0 <= ignore_iou <= match_iou <= 1.0:
        raise ValueError("Require 0 <= ignore_iou <= match_iou <= 1.")
    if num_classes < 1:
        raise ValueError("num_classes must be positive.")
    queries = query_boxes.reshape(-1, 4)
    targets = gt_boxes.reshape(-1, 4)
    labels = gt_labels.reshape(-1)
    if len(labels) != len(targets):
        raise ValueError("gt_labels must have one entry per ground-truth box.")
    if len(labels) and (int(labels.min()) < 0 or int(labels.max()) >= num_classes):
        raise ValueError("gt_labels must lie in [0, num_classes).")
    target = queries.new_zeros((len(queries), num_classes), dtype=torch.float32)
    stats = {
        "matched_gt": 0,
        "unmatched_gt": 0,
        "matched_queries": 0,
        "background_queries": len(queries),
    }
    if len(queries) == 0 or len(targets) == 0:
        return target, stats
    ious = iou_matrix(targets, queries)
    areas = (targets[:, 2] - targets[:, 0]).clamp(min=0) * (targets[:, 3] - targets[:, 1]).clamp(min=0)
    used = torch.zeros(len(queries), dtype=torch.bool, device=queries.device)
    for index in torch.argsort(areas, descending=True, stable=True).tolist():
        row = ious[index].masked_fill(used, -1.0)
        best = int(row.argmax())
        if float(row[best]) >= match_iou:
            target[best, int(labels[index])] = 1.0
            used[best] = True
            stats["matched_gt"] += 1
    best_per_query = ious.max(dim=0).values
    for query in (~used).nonzero().flatten().tolist():
        target[query].fill_(0.0 if float(best_per_query[query]) < ignore_iou else -1.0)
    stats["matched_queries"] = int(used.sum())
    stats["unmatched_gt"] = len(targets) - stats["matched_gt"]
    stats["background_queries"] = int((best_per_query[~used] < ignore_iou).sum())
    return target, stats
