"""Query matching: IoU values, greedy assignment, ignore band and background."""

from __future__ import annotations

import unittest

import torch

from omni.zero_shot.core.matching import iou_matrix, match_queries


class MatchingTest(unittest.TestCase):
    def test_iou_matrix_values_and_empty_inputs(self) -> None:
        boxes_a = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        boxes_b = torch.tensor([[0.0, 0.0, 0.5, 1.0], [0.0, 0.0, 1.0, 0.4]])
        torch.testing.assert_close(iou_matrix(boxes_a, boxes_b), torch.tensor([[0.5, 0.4]]))
        self.assertEqual(tuple(iou_matrix(torch.zeros((0, 4)), boxes_b).shape), (0, 2))
        self.assertEqual(tuple(iou_matrix(boxes_a, torch.zeros((0, 4))).shape), (1, 0))
        self.assertEqual(tuple(iou_matrix(torch.zeros((0, 4)), torch.zeros((0, 4))).shape), (0, 0))

    def test_greedy_assignment_and_background(self) -> None:
        query_boxes = torch.tensor(
            [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.6], [0.9, 0.9, 1.0, 1.0]]
        )
        gt_boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.6]])
        target, stats = match_queries(query_boxes, gt_boxes, torch.tensor([0, 1]), 2)
        torch.testing.assert_close(
            target,
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
        )
        self.assertEqual(stats, {"matched_gt": 2, "unmatched_gt": 0, "matched_queries": 2, "background_queries": 1})

    def test_ignore_band_contributes_no_target(self) -> None:
        query_boxes = torch.tensor([[0.0, 0.0, 1.0, 0.4]])
        gt_boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        target, stats = match_queries(query_boxes, gt_boxes, torch.tensor([0]), 1)
        torch.testing.assert_close(target, torch.full((1, 1), -1.0))
        self.assertEqual(stats, {"matched_gt": 0, "unmatched_gt": 1, "matched_queries": 0, "background_queries": 0})

    def test_bipartite_matching_maximizes_total_iou(self) -> None:
        query_boxes = torch.tensor([[0.0, 0.0, 0.8, 0.8]])
        gt_boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.8, 0.8]])
        target, stats = match_queries(query_boxes, gt_boxes, torch.tensor([0, 1]), 2)
        torch.testing.assert_close(target, torch.tensor([[0.0, 1.0]]))
        self.assertEqual(stats, {"matched_gt": 1, "unmatched_gt": 1, "matched_queries": 1, "background_queries": 0})

    def test_bipartite_matching_beats_greedy_on_overlapping_boxes(self) -> None:
        # GT0 is larger and has higher IoU with Q0 (0.64) than Q1 (0.56),
        # while GT1 only reaches match_iou=0.5 with Q0 (1.0) and not Q1 (0.4).
        # Optimal bipartite matching assigns GT0->Q1 and GT1->Q0 (2 matches).
        gt_boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.8, 0.8]])
        query_boxes = torch.tensor([[0.0, 0.0, 0.8, 0.8], [0.2, 0.2, 1.0, 1.0]])
        target, stats = match_queries(query_boxes, gt_boxes, torch.tensor([0, 1]), 2, match_iou=0.5)
        torch.testing.assert_close(target, torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
        self.assertEqual(stats, {"matched_gt": 2, "unmatched_gt": 0, "matched_queries": 2, "background_queries": 0})

    def test_empty_ground_truth_makes_every_query_background(self) -> None:
        target, stats = match_queries(
            torch.tensor([[0.1, 0.1, 0.2, 0.2], [0.3, 0.3, 0.4, 0.4]]),
            torch.zeros((0, 4)),
            torch.zeros(0),
            3,
        )
        self.assertEqual(tuple(target.shape), (2, 3))
        self.assertFalse(bool(target.any()))
        self.assertEqual(stats, {"matched_gt": 0, "unmatched_gt": 0, "matched_queries": 0, "background_queries": 2})

    def test_empty_queries_return_empty_targets(self) -> None:
        target, stats = match_queries(
            torch.zeros((0, 4)), torch.tensor([[0.0, 0.0, 1.0, 1.0]]), torch.tensor([0]), 2
        )
        self.assertEqual(tuple(target.shape), (0, 2))
        self.assertEqual(stats, {"matched_gt": 0, "unmatched_gt": 1, "matched_queries": 0, "background_queries": 0})

    def test_matched_background_and_ignored_queries_together(self) -> None:
        boxes = torch.tensor(
            [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.4], [2.0, 2.0, 3.0, 3.0]]
        )
        target, stats = match_queries(boxes, boxes[:1], torch.tensor([1]), 2)
        torch.testing.assert_close(target, torch.tensor([[0.0, 1.0], [-1.0, -1.0], [0.0, 0.0]]))
        self.assertEqual(stats, {"matched_gt": 1, "unmatched_gt": 0, "matched_queries": 1, "background_queries": 1})

    def test_threshold_validation(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        with self.assertRaises(ValueError):
            match_queries(boxes, boxes, torch.tensor([0]), 1, match_iou=1.2)
        with self.assertRaises(ValueError):
            match_queries(boxes, boxes, torch.tensor([0]), 1, match_iou=0.5, ignore_iou=0.6)


if __name__ == "__main__":
    unittest.main()
