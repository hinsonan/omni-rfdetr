"""Loss invariants, masking, trimming, ordinal ordering and representation."""

from __future__ import annotations

import unittest

import torch
from torch.nn import functional as F  # noqa: N812

from omni.depth_training.losses import adaptation_loss, align_positive_scale
from omni.depth_training.recipe import DepthRecipe


def _pattern(height: int = 32, width: int = 40) -> torch.Tensor:
    y = torch.linspace(0.25, 1.8, height)
    x = torch.linspace(0.4, 1.4, width)
    return y[:, None] * x[None, :] + 0.2


class LossTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.target = _pattern()
        self.valid = torch.ones_like(self.target, dtype=torch.bool)

    def test_positive_affine_invariance_and_exact_fit(self) -> None:
        recipe = DepthRecipe(ranking_weight=0.0, order_penalty=0.0)
        prediction = 2.5 * self.target + 0.4
        first = adaptation_loss(prediction, self.target, self.valid, recipe).total
        second = adaptation_loss(7.0 * prediction + 3.0, self.target, self.valid, recipe).total
        torch.testing.assert_close(first, second, rtol=1e-5, atol=1e-6)
        self.assertLess(float(first), 1e-4)
        self.assertIn("ssi", adaptation_loss(prediction, self.target, self.valid, recipe).parts)

    def test_constant_and_reversed_maps_are_penalized(self) -> None:
        recipe = DepthRecipe()
        perfect = 2.0 * self.target + 0.1
        reference = adaptation_loss(perfect, self.target, self.valid, recipe).total
        constant = adaptation_loss(torch.ones_like(self.target), self.target, self.valid, recipe).total
        reversed_map = self.target.max() + self.target.min() - self.target
        reversed_loss = adaptation_loss(reversed_map, self.target, self.valid, recipe).total
        self.assertGreater(float(constant), float(reference))
        self.assertGreater(float(reversed_loss), float(reference))

    def test_order_guard_has_gradient_for_reversed_prediction(self) -> None:
        from omni.depth_training.losses import _align, _alignment_penalty

        prediction = (self.target.max() + self.target.min() - self.target).requires_grad_()
        _, _, stats = _align(prediction, self.target, self.valid, 0.0, 16)
        penalty = _alignment_penalty(stats, prediction, self.target, self.valid)
        gradient = torch.autograd.grad(penalty, prediction)[0]
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().sum()), 0.0)
        after = prediction.detach() - 0.01 * gradient
        _, _, next_stats = _align(after, self.target, self.valid, 0.0, 16)
        self.assertGreater(float(next_stats["covariance"]), float(stats["covariance"].detach()))

    def test_images_below_the_pixel_floor_are_skipped(self) -> None:
        recipe = DepthRecipe()
        valid = self.valid.clone()
        valid.view(-1)[15:] = False
        result = adaptation_loss(2.0 * self.target, self.target, valid, recipe)
        self.assertEqual(result.supervised, 0)
        self.assertEqual(result.skipped, 1)
        self.assertEqual(float(result.total), 0.0)

    def test_batch_mean_matches_weighted_single_images(self) -> None:
        recipe = DepthRecipe(ranking_weight=0.0)
        batch = torch.stack([2.0 * self.target, 2.0 * self.target + 0.5, 2.0 * self.target - 0.2])
        masks = torch.ones_like(batch, dtype=torch.bool)
        masks[2].view(-1)[:8] = False
        whole = adaptation_loss(batch, self.target.repeat(3, 1, 1), masks, recipe)
        singles = [adaptation_loss(batch[index], self.target, masks[index], recipe) for index in range(3)]
        expected = sum(single.total * single.supervised for single in singles) / sum(
            single.supervised for single in singles
        )
        torch.testing.assert_close(whole.total, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(whole.supervised, 3)

    def test_ordinal_term_prefers_true_order(self) -> None:
        recipe = DepthRecipe(gradient_weight=0.0, order_penalty=0.0, ssi_trim=0.0, ranking_weight=1.0)
        reversed_map = self.target.max() + self.target.min() - self.target
        torch.manual_seed(1)
        correct = adaptation_loss(self.target, self.target, self.valid, recipe).total
        torch.manual_seed(1)
        wrong = adaptation_loss(reversed_map, self.target, self.valid, recipe).total
        self.assertLess(float(correct), float(wrong))

    def test_depth_space_is_finite_and_differentiable(self) -> None:
        recipe = DepthRecipe(space="depth", ranking_pairs=64)
        prediction = torch.nn.Parameter(self.target.clone())
        loss = adaptation_loss(F.softplus(prediction), self.target, self.valid, recipe).total
        loss.backward()
        assert prediction.grad is not None
        self.assertTrue(bool(torch.isfinite(prediction.grad).all()))
        self.assertGreater(float(loss.detach()), 0.0)

    def test_trimming_improves_a_contaminated_scale_estimate(self) -> None:
        heavy = (2.0 * self.target).clone()
        heavy.view(-1)[: heavy.numel() // 10] = 0.0
        _, plain_kept, plain = align_positive_scale(heavy, self.target, self.valid, trim=0.0)
        _, trimmed_kept, trimmed = align_positive_scale(heavy, self.target, self.valid, trim=0.2)
        self.assertEqual(int(plain_kept.sum()), self.valid.numel())
        self.assertLess(int(trimmed_kept.sum()), self.valid.numel())
        self.assertLess(abs(trimmed["scale"] - 2.0), abs(plain["scale"] - 2.0))

    def test_native_term_is_accepted(self) -> None:
        recipe = DepthRecipe(stride_weight=0.25, ranking_pairs=64)
        native = (2.0 * self.target + 0.1).unsqueeze(0)
        upsampled = F.interpolate(native.unsqueeze(1), size=(40, 50), mode="bilinear", align_corners=False)[:, 0]
        result = adaptation_loss(
            upsampled,
            F.interpolate(self.target[None, None], size=(40, 50), mode="bilinear", align_corners=False)[0, 0],
            torch.ones((40, 50), dtype=torch.bool),
            recipe,
            native=native,
        )
        self.assertEqual(result.supervised, 1)
        self.assertTrue(bool(torch.isfinite(result.total)))
        self.assertIn("native", result.parts)
