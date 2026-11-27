"""Optimal bipartite query-to-ground-truth matching for zero-shot adapter training.

Hungarian matching (``scipy.optimize.linear_sum_assignment``) maximizes total
IoU across ground-truth boxes and frozen detector queries, then filters pairs
below ``match_iou``. Queries outside every ground-truth box become background;
queries in the ignore band contribute no loss.
"""

from __future__ import annotations

import torch
from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]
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

    Hungarian matching pairs ground-truth boxes with queries so total IoU is
    maximized; a pair below ``match_iou`` stays unassigned. Queries left over are
    background when their best IoU is below ``ignore_iou`` and ignored otherwise.
    Targets are ``[Q,C]`` float32 with ``1`` positive, ``0`` background and ``-1``
    ignore.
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
        stats["unmatched_gt"] = len(targets)
        return target, stats
    # scipy needs float32 np arrays and rejects non-finite costs; mixed-precision
    # callers can otherwise hand over bf16 or a NaN IoU from a degenerate box.
    ious = torch.nan_to_num(iou_matrix(targets, queries).float(), nan=0.0, posinf=0.0, neginf=0.0)
    gt_indices, query_indices = linear_sum_assignment(-ious.detach().cpu().numpy())
    used = torch.zeros(len(queries), dtype=torch.bool, device=queries.device)
    for gt_index, query_index in zip(gt_indices.tolist(), query_indices.tolist(), strict=True):
        if float(ious[gt_index, query_index]) >= match_iou:
            target[query_index, int(labels[gt_index])] = 1.0
            used[query_index] = True
            stats["matched_gt"] += 1
    best_per_query = ious.max(dim=0).values
    target[(~used) & ~(best_per_query < ignore_iou)] = -1.0
    stats["matched_queries"] = int(used.sum())
    stats["unmatched_gt"] = len(targets) - stats["matched_gt"]
    stats["background_queries"] = int((best_per_query[~used] < ignore_iou).sum())
    return target, stats
