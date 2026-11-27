"""Sigmoid focal alignment: ordering, ignore masking and target counts."""

from __future__ import annotations

import unittest

import torch

from omni.zero_shot.training.losses import (
    focal_alignment_loss,
    prototype_alignment_loss,
)


class FocalAlignmentTest(unittest.TestCase):
    def test_aligned_logits_score_lower_than_reversed(self) -> None:
        target = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        aligned = torch.tensor([[5.0, -5.0], [-5.0, 5.0], [-5.0, -5.0]])
        aligned_loss = focal_alignment_loss(aligned, target)
        reversed_loss = focal_alignment_loss(-aligned, target)
        self.assertLess(float(aligned_loss.loss), float(reversed_loss.loss))

    def test_loss_decreases_as_logits_grow_more_confident(self) -> None:
        target = torch.tensor([[1.0, 0.0]])
        weak = focal_alignment_loss(torch.tensor([[0.5, -0.5]]), target)
        strong = focal_alignment_loss(torch.tensor([[4.0, -4.0]]), target)
        self.assertLess(float(strong.loss), float(weak.loss))

    def test_ignore_entries_contribute_nothing(self) -> None:
        target = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
        first = focal_alignment_loss(torch.tensor([[5.0, -5.0], [-5.0, 5.0], [-5.0, -5.0]]), target)
        second = focal_alignment_loss(torch.tensor([[5.0, -5.0], [-5.0, 5.0], [50.0, 50.0]]), target)
        torch.testing.assert_close(first.loss, second.loss)
        self.assertEqual(first.positives, 2)
        self.assertEqual(first.negatives, 2)

    def test_counts_exclude_ignore_entries(self) -> None:
        target = torch.tensor([[1.0, 0.0, -1.0], [0.0, -1.0, -1.0]])
        result = focal_alignment_loss(torch.zeros(2, 3), target)
        self.assertEqual(result.positives, 1)
        self.assertEqual(result.negatives, 2)

    def test_rejects_mismatched_shapes_and_bad_parameters(self) -> None:
        with self.assertRaises(ValueError):
            focal_alignment_loss(torch.zeros(2, 3), torch.zeros(2, 2))
        with self.assertRaises(ValueError):
            focal_alignment_loss(torch.zeros(1, 1), torch.zeros(1, 1), alpha=1.5)
        with self.assertRaises(ValueError):
            focal_alignment_loss(torch.zeros(1, 1), torch.zeros(1, 1), gamma=-1.0)

    def test_prototype_stub_is_explicit(self) -> None:
        with self.assertRaises(NotImplementedError):
            prototype_alignment_loss()

    def test_logit_bias_shifts_logits_and_receives_gradient(self) -> None:
        logits = torch.zeros(2, 2)
        target = torch.zeros(2, 2)
        bias = torch.tensor(-4.6, requires_grad=True)
        unbiased = focal_alignment_loss(logits, target)
        biased = focal_alignment_loss(logits, target, logit_bias=bias)
        self.assertLess(float(biased.loss.detach()), float(unbiased.loss))
        biased.loss.backward()
        self.assertIsNotNone(bias.grad)
        self.assertGreater(float(bias.grad), 0.0)

    def test_normalizer_prevents_empty_positive_loss_spike(self) -> None:
        logits = torch.zeros(4, 2)
        target = torch.zeros(4, 2)
        unscaled = focal_alignment_loss(logits, target)
        normalized = focal_alignment_loss(logits, target, normalizer=10.0)
        torch.testing.assert_close(normalized.loss, unscaled.loss / 10.0)
        with self.assertRaises(ValueError):
            focal_alignment_loss(logits, target, normalizer=0.0)


if __name__ == "__main__":
    unittest.main()
