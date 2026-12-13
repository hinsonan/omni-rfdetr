"""Detection metrics: perfect scores, misses, absent classes and duplicates."""

from __future__ import annotations

import pytest
import torch

from omni.zero_shot.core.metrics import (
    average_precision,
    detection_metrics,
    iou_matrix,
)


def _image(boxes: list[list[float]], labels: list[str], scores: list[float] | None = None) -> dict:
    """Build one detection or ground-truth image mapping from Python lists."""
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "scores": torch.tensor(scores if scores is not None else [], dtype=torch.float32),
        "labels": labels,
    }


def _truth(boxes: list[list[float]], labels: list[str]) -> dict:
    """Build one ground-truth image mapping from Python lists."""
    return {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "labels": labels}


def test_identical_and_disjoint_boxes() -> None:
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert float(iou_matrix(boxes, boxes)[0, 0]) == 1.0
    disjoint = torch.tensor([[20.0, 20.0, 30.0, 30.0]])
    assert float(iou_matrix(boxes, disjoint)[0, 0]) == 0.0


def test_empty_sets_keep_both_dimensions() -> None:
    empty = torch.zeros((0, 4))
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert tuple(iou_matrix(empty, boxes).shape) == (0, 1)
    assert tuple(iou_matrix(boxes, empty).shape) == (1, 0)


def test_empty_detections_are_zero() -> None:
    assert average_precision(torch.zeros(0), torch.zeros(0, dtype=torch.bool), 1, 0.5) == 0.0


def test_perfect_detections_reach_one() -> None:
    detections = [
        _image([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "dog"], [0.9, 0.8]),
        _image([[5, 5, 15, 15]], ["cat"], [0.7]),
    ]
    ground_truth = [
        _truth([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "dog"]),
        _truth([[5, 5, 15, 15]], ["cat"]),
    ]
    result = detection_metrics(detections, ground_truth, ["cat", "dog"])
    assert result["mAP50"] == 1.0
    assert result["mAP50_95"] == 1.0
    assert result["num_images"] == 2
    assert result["num_gt"] == 3
    assert result["num_detections"] == 3
    assert result["per_class_ap50"] == {"cat": 1.0, "dog": 1.0}


def test_missed_box_lowers_ap() -> None:
    detections = [_image([[0, 0, 10, 10]], ["cat"], [0.9])]
    ground_truth = [_truth([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "cat"])]
    result = detection_metrics(detections, ground_truth, ["cat"])
    assert 0.0 < result["per_class_ap50"]["cat"] < 1.0
    assert 0.0 < result["mAP50"] < 1.0


def test_class_without_ground_truth_is_null_and_excluded() -> None:
    detections = [_image([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "dog"], [0.9, 0.8])]
    ground_truth = [_truth([[0, 0, 10, 10]], ["cat"])]
    result = detection_metrics(detections, ground_truth, ["cat", "dog"])
    assert result["per_class_ap50"]["dog"] is None
    assert result["mAP50"] == result["per_class_ap50"]["cat"] == 1.0


def test_duplicate_detection_counts_as_false_positive() -> None:
    ground_truth = [_truth([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "cat"])]
    clean = [_image([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "cat"], [0.9, 0.8])]
    duplicated = [
        _image([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "cat", "cat"], [0.9, 0.85, 0.8])
    ]
    clean_result = detection_metrics(clean, ground_truth, ["cat"])
    duplicated_result = detection_metrics(duplicated, ground_truth, ["cat"])
    assert clean_result["mAP50"] == 1.0
    assert 0.0 < duplicated_result["mAP50"] < clean_result["mAP50"]


@pytest.mark.parametrize(
    ("detections", "ground_truth", "per_class", "num_gt", "num_detections"),
    [
        pytest.param(
            [_image([], [])], [_truth([[0, 0, 10, 10]], ["cat"])], {"cat": 0.0}, 1, 0, id="no-detections"
        ),
        pytest.param(
            [_image([[0, 0, 10, 10]], ["cat"], [0.9]), _image([], [])],
            [_truth([], []), _truth([], [])],
            {},
            0,
            1,
            id="no-ground-truth",
        ),
    ],
)
def test_empty_side_scores_documented_zero(
    detections: list[dict], ground_truth: list[dict], per_class: dict, num_gt: int, num_detections: int
) -> None:
    result = detection_metrics(detections, ground_truth, ["cat"])
    assert result["mAP50"] == 0.0
    assert result["mAP50_95"] == 0.0
    assert result["per_class_ap50"] == per_class
    assert result["num_images"] == len(detections)
    assert result["num_gt"] == num_gt
    assert result["num_detections"] == num_detections
