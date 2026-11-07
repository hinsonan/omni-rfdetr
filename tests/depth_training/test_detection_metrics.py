"""Detection metrics: perfect scores, misses, absent classes and duplicates."""

from __future__ import annotations

import unittest

import torch

from omni.depth_training.core.detection_metrics import (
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
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": labels,
    }


class IoUTest(unittest.TestCase):
    def test_identical_and_disjoint_boxes(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        self.assertEqual(float(iou_matrix(boxes, boxes)[0, 0]), 1.0)
        disjoint = torch.tensor([[20.0, 20.0, 30.0, 30.0]])
        self.assertEqual(float(iou_matrix(boxes, disjoint)[0, 0]), 0.0)

    def test_empty_sets_keep_both_dimensions(self) -> None:
        empty = torch.zeros((0, 4))
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        self.assertEqual(tuple(iou_matrix(empty, boxes).shape), (0, 1))
        self.assertEqual(tuple(iou_matrix(boxes, empty).shape), (1, 0))


class AveragePrecisionTest(unittest.TestCase):
    def test_perfect_ranking_is_one(self) -> None:
        scores = torch.tensor([0.9, 0.8])
        matched = torch.tensor([True, True])
        self.assertEqual(average_precision(scores, matched, 2, 0.5), 1.0)

    def test_empty_detections_are_zero(self) -> None:
        self.assertEqual(average_precision(torch.zeros(0), torch.zeros(0, dtype=torch.bool), 1, 0.5), 0.0)


class DetectionMetricsTest(unittest.TestCase):
    def test_perfect_detections_reach_one(self) -> None:
        detections = [
            _image([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "dog"], [0.9, 0.8]),
            _image([[5, 5, 15, 15]], ["cat"], [0.7]),
        ]
        ground_truth = [
            _truth([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "dog"]),
            _truth([[5, 5, 15, 15]], ["cat"]),
        ]
        result = detection_metrics(detections, ground_truth, ["cat", "dog"])
        self.assertEqual(result["mAP50"], 1.0)
        self.assertEqual(result["mAP50_95"], 1.0)
        self.assertEqual(result["num_images"], 2)
        self.assertEqual(result["num_gt"], 3)
        self.assertEqual(result["num_detections"], 3)
        self.assertEqual(result["per_class_ap50"], {"cat": 1.0, "dog": 1.0})

    def test_missed_box_lowers_ap(self) -> None:
        detections = [_image([[0, 0, 10, 10]], ["cat"], [0.9])]
        ground_truth = [_truth([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "cat"])]
        result = detection_metrics(detections, ground_truth, ["cat"])
        self.assertGreater(result["per_class_ap50"]["cat"], 0.0)
        self.assertLess(result["per_class_ap50"]["cat"], 1.0)
        self.assertGreater(result["mAP50"], 0.0)
        self.assertLess(result["mAP50"], 1.0)

    def test_class_without_ground_truth_is_null_and_excluded(self) -> None:
        detections = [_image([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "dog"], [0.9, 0.8])]
        ground_truth = [_truth([[0, 0, 10, 10]], ["cat"])]
        result = detection_metrics(detections, ground_truth, ["cat", "dog"])
        self.assertIsNone(result["per_class_ap50"]["dog"])
        self.assertEqual(result["mAP50"], result["per_class_ap50"]["cat"])
        self.assertEqual(result["mAP50"], 1.0)

    def test_empty_detections_score_zero(self) -> None:
        detections = [_image([], [])]
        ground_truth = [_truth([[0, 0, 10, 10]], ["cat"])]
        result = detection_metrics(detections, ground_truth, ["cat"])
        self.assertEqual(result["mAP50"], 0.0)
        self.assertEqual(result["mAP50_95"], 0.0)
        self.assertEqual(result["per_class_ap50"], {"cat": 0.0})
        self.assertEqual(result["num_detections"], 0)

    def test_duplicate_detection_counts_as_false_positive(self) -> None:
        ground_truth = [_truth([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "cat"])]
        clean = [_image([[0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "cat"], [0.9, 0.8])]
        duplicated = [
            _image([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]], ["cat", "cat", "cat"], [0.9, 0.85, 0.8])
        ]
        clean_result = detection_metrics(clean, ground_truth, ["cat"])
        duplicated_result = detection_metrics(duplicated, ground_truth, ["cat"])
        self.assertEqual(clean_result["mAP50"], 1.0)
        self.assertLess(duplicated_result["mAP50"], clean_result["mAP50"])
        self.assertGreater(duplicated_result["mAP50"], 0.0)

    def test_empty_ground_truth_everywhere_is_the_documented_zero(self) -> None:
        detections = [_image([[0, 0, 10, 10]], ["cat"], [0.9]), _image([], [])]
        ground_truth = [_truth([], []), _truth([], [])]
        result = detection_metrics(detections, ground_truth, ["cat"])
        self.assertEqual(result["mAP50"], 0.0)
        self.assertEqual(result["mAP50_95"], 0.0)
        self.assertEqual(result["per_class_ap50"], {})
        self.assertEqual(result["num_images"], 2)
        self.assertEqual(result["num_gt"], 0)
        self.assertEqual(result["num_detections"], 1)


if __name__ == "__main__":
    unittest.main()
