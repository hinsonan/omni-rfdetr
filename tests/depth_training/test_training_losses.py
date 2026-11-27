"""Loss invariants, masking, trimming, ordinal ordering and representation."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from factories import pattern
from torch.nn import functional as F  # noqa: N812

from omni.depth.training.losses import adaptation_loss, align_positive_scale
from omni.depth.training.recipe import DepthRecipe


class LossTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.target = pattern()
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
        from omni.depth.training.losses import _align, _alignment_penalty

        noise = torch.linspace(-0.05, 0.05, self.target.numel()).reshape_as(self.target)
        prediction = (self.target.max() + self.target.min() - self.target + noise).requires_grad_()
        _, _, stats = _align(prediction, self.target, self.valid, 0.0, 16)
        penalty = _alignment_penalty(stats, prediction, self.target, self.valid)
        self.assertGreater(float(penalty.detach()), 0.0)
        gradient = torch.autograd.grad(penalty, prediction)[0]
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().sum()), 0.0)
        after = prediction.detach() - 0.01 * gradient
        _, _, next_stats = _align(after, self.target, self.valid, 0.0, 16)
        self.assertGreater(float(next_stats["covariance"]), float(stats["covariance"].detach()))

        # Well-correlated predictions (r = +1) receive zero alignment penalty.
        good = (2.0 * self.target + 0.1).requires_grad_()
        _, _, good_stats = _align(good, self.target, self.valid, 0.0, 16)
        good_penalty = _alignment_penalty(good_stats, good, self.target, self.valid)
        self.assertEqual(float(good_penalty.detach()), 0.0)

    def test_median_mad_normalizes_target_scales_and_ranking_is_scale_invariant(self) -> None:
        recipe = DepthRecipe(ssi_trim=0.2, order_penalty=0.0, ranking_pairs=64, ranking_weight=1.0)
        prediction = (self.target + 0.1 * torch.sin(self.target * 3.0)).requires_grad_()
        torch.manual_seed(3)
        small = adaptation_loss(prediction, self.target, self.valid, recipe)
        torch.manual_seed(3)
        large = adaptation_loss(prediction, 100.0 * self.target + 5.0, self.valid, recipe)
        torch.testing.assert_close(small.total, large.total, rtol=1e-4, atol=1e-5)

        # Scaling prediction up cannot drive ranking loss toward zero.
        rank_recipe = DepthRecipe(
            gradient_weight=0.0, order_penalty=0.0, ssi_trim=0.0, ranking_weight=1.0, ranking_pairs=64
        )
        torch.manual_seed(5)
        rank_base = adaptation_loss(prediction.detach(), self.target, self.valid, rank_recipe).parts["ranking"]
        torch.manual_seed(5)
        rank_scaled = adaptation_loss(
            100.0 * prediction.detach(), self.target, self.valid, rank_recipe
        ).parts["ranking"]
        self.assertAlmostEqual(rank_base, rank_scaled, places=4)

    def test_ssi_trim_applies_only_to_ssi_and_gradient_uses_strided_pyramid(self) -> None:
        from omni.depth.training.losses import _multiscale_gradient

        noisy = self.target.clone()
        noisy[0, :8] += 5.0
        untrimmed = DepthRecipe(ssi_trim=0.0, ranking_weight=0.0, order_penalty=0.0)
        trimmed = DepthRecipe(ssi_trim=0.2, ranking_weight=0.0, order_penalty=0.0)
        res_untrimmed = adaptation_loss(noisy, self.target, self.valid, untrimmed)
        res_trimmed = adaptation_loss(noisy, self.target, self.valid, trimmed)
        self.assertLess(res_trimmed.parts["ssi"], res_untrimmed.parts["ssi"])
        self.assertAlmostEqual(res_trimmed.parts["gradient"], res_untrimmed.parts["gradient"], places=6)

        # Sparse invalid pixels at odd coordinates do not erode strided [::2, ::2] scales.
        valid = torch.ones((16, 16), dtype=torch.bool)
        valid[1::2, 1::2] = False
        grad_term = _multiscale_gradient(noisy, self.target, valid, 4)
        self.assertGreater(float(grad_term), 0.0)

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

    def test_depth_space_below_floor_has_corrective_gradient(self) -> None:
        recipe = DepthRecipe(space="depth", ranking_pairs=16)
        for value in (-1.0, 0.5e-6):
            with self.subTest(value=value):
                prediction = torch.full_like(self.target, value, requires_grad=True)
                result = adaptation_loss(prediction, self.target, self.valid, recipe)
                gradient = torch.autograd.grad(result.total, prediction)[0]
                self.assertTrue(bool(torch.isfinite(gradient).all()))
                self.assertTrue(bool((gradient < 0).all()))

    def test_trimming_improves_a_contaminated_scale_estimate(self) -> None:
        heavy = (2.0 * self.target).clone()
        heavy.view(-1)[: heavy.numel() // 10] = 0.0
        _, plain_kept, plain = align_positive_scale(heavy, self.target, self.valid, trim=0.0)
        _, trimmed_kept, trimmed = align_positive_scale(heavy, self.target, self.valid, trim=0.2)
        self.assertEqual(int(plain_kept.sum()), self.valid.numel())
        self.assertLess(int(trimmed_kept.sum()), self.valid.numel())
        self.assertLess(abs(trimmed["scale"] - 2.0), abs(plain["scale"] - 2.0))

    def test_trimming_keeps_exact_count_with_deterministic_ties(self) -> None:
        prediction = torch.ones((10, 10))
        target = torch.cat((torch.ones(60), torch.full((40,), 2.0))).reshape(10, 10)
        valid = torch.ones_like(target, dtype=torch.bool)
        _, kept, _ = align_positive_scale(prediction, target, valid, trim=0.2)
        expected = torch.arange(100).reshape(10, 10) < 80
        self.assertTrue(torch.equal(kept, expected))

        # Ties at the cutoff must not bypass trimming at the minimum pixel floor.
        valid.view(-1)[20:] = False
        _, kept, _ = align_positive_scale(prediction, target, valid, trim=0.2)
        self.assertTrue(torch.equal(kept, torch.arange(100).reshape(10, 10) < 16))

    def test_local_pairs_reject_out_of_bounds_without_changing_draws(self) -> None:
        from omni.depth.training.losses import _local_pairs

        valid = torch.ones((4, 4), dtype=torch.bool)
        index = valid.nonzero(as_tuple=False)
        generator = torch.Generator().manual_seed(7)
        first, second = _local_pairs(index, valid.float(), len(index), 200, generator)
        next_draw = torch.rand((), generator=generator)

        reference = torch.Generator().manual_seed(7)
        bases = torch.randint(0, len(index), (200,), generator=reference)
        choices = torch.randint(0, 8, (200,), generator=reference)
        offsets = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]])
        candidates = index[bases] + offsets[choices]
        in_bounds = ((candidates >= 0) & (candidates < 4)).all(dim=1)
        self.assertTrue(torch.equal(first, bases[in_bounds]))
        self.assertTrue(torch.equal(index[second], candidates[in_bounds]))
        torch.testing.assert_close(next_draw, torch.rand((), generator=reference))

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

    def test_native_downsample_requires_full_coverage_and_preserves_bilinear_values(self) -> None:
        from omni.depth.training.losses import _downsample

        target = torch.arange(1, 257, dtype=torch.float32).reshape(16, 16)
        valid = torch.ones_like(target, dtype=torch.bool)
        expected = F.interpolate(target[None, None], size=(4, 4), mode="bilinear", align_corners=False)[0, 0]
        pooled, mask = _downsample(target, valid, (4, 4))
        torch.testing.assert_close(pooled, expected)
        self.assertTrue(bool(mask.all()))

        # This hole is outside the bilinear sampling footprint but inside the cell.
        valid[0, 0] = False
        target[0, 0] = 0
        pooled, mask = _downsample(target, valid, (4, 4))
        self.assertFalse(bool(mask[0, 0]))
        self.assertEqual(int(mask.sum()), 15)
        torch.testing.assert_close(pooled[mask], expected[mask])

    def test_native_downsample_rejects_one_invalid_pixel_in_large_cell(self) -> None:
        from omni.depth.training.losses import _downsample

        target = torch.ones((128, 128))
        valid = torch.ones_like(target, dtype=torch.bool)
        valid[0, 0] = False
        # An approximate mean-coverage threshold would incorrectly accept this cell.
        coverage = F.interpolate(valid.float()[None, None], size=(1, 1), mode="area")
        self.assertGreater(float(coverage.item()), 0.999)
        pooled, mask = _downsample(target, valid, (1, 1))
        self.assertFalse(bool(mask.item()))
        self.assertEqual(float(pooled.item()), 0.0)

    def test_native_downsample_sanitizes_invalid_nan_before_interpolation(self) -> None:
        from omni.depth.training.losses import _downsample

        target = torch.arange(1, 257, dtype=torch.float32).reshape(16, 16)
        valid = torch.ones_like(target, dtype=torch.bool)
        valid[1, 1] = False
        target[1, 1] = float("nan")
        expected_target = torch.where(valid, target, torch.zeros_like(target))
        expected, expected_mask = _downsample(expected_target, valid, (4, 4))
        with patch.object(F, "interpolate", wraps=F.interpolate) as interpolate:
            pooled, mask = _downsample(target, valid, (4, 4))
        # Both the validity weights and the source sent to interpolation are finite.
        self.assertTrue(all(bool(torch.isfinite(call.args[0]).all()) for call in interpolate.call_args_list))
        self.assertTrue(torch.equal(mask, expected_mask))
        torch.testing.assert_close(pooled, expected)

    def test_native_resize_rejects_small_bilinear_invalid_contributions(self) -> None:
        from omni.depth.training.losses import _downsample

        valid = torch.tensor([[True, False], [True, True]])
        target = torch.ones((2, 2))
        weights = F.interpolate(valid.float()[None, None], size=(2, 2000), mode="bilinear", align_corners=False)
        self.assertGreater(float(weights[0, 0, 0, 500]), 0.999)
        self.assertLess(float(weights[0, 0, 0, 500]), 1.0)
        _, mask = _downsample(target, valid, (2, 2000))
        self.assertFalse(bool(mask[0, 500]))
