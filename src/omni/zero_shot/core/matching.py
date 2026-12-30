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

from omni.zero_shot.core.metrics import iou_matrix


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
    ious_cpu = ious.detach().cpu().numpy()
    labels_cpu = labels.detach().cpu().tolist()
    gt_indices, query_indices = linear_sum_assignment(-ious_cpu)
    used_cpu = [False] * len(queries)
    matched_q: list[int] = []
    matched_c: list[int] = []
    for gt_index, query_index in zip(gt_indices.tolist(), query_indices.tolist(), strict=True):
        if float(ious_cpu[gt_index, query_index]) >= match_iou:
            matched_q.append(query_index)
            matched_c.append(int(labels_cpu[gt_index]))
            used_cpu[query_index] = True
            stats["matched_gt"] += 1
    if matched_q:
        target[
            torch.tensor(matched_q, dtype=torch.long, device=queries.device),
            torch.tensor(matched_c, dtype=torch.long, device=queries.device),
        ] = 1.0
    used = torch.tensor(used_cpu, dtype=torch.bool, device=queries.device)
    best_per_query = ious.max(dim=0).values
    target[(~used) & ~(best_per_query < ignore_iou)] = -1.0
    stats["matched_queries"] = len(matched_q)
    stats["unmatched_gt"] = len(targets) - stats["matched_gt"]
    stats["background_queries"] = int((best_per_query[~used] < ignore_iou).sum())
    return target, stats
