"""Loss invariants, masking, trimming, ordinal ordering and representation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from factories import pattern
from torch.nn import functional as F  # noqa: N812

from omni.depth.training import dataset as dataset_module
from omni.depth.training.geometry import masked_resize
from omni.depth.training.losses import (
    _align,
    _alignment_penalty,
    _downsample,
    _erode_mask,
    _local_pairs,
    _multiscale_gradient,
    _pool_level,
    adaptation_loss,
    align_positive_scale,
)
from omni.depth.training.recipe import DepthRecipe

NO_ORDER = {"ranking_weight": 0.0, "order_penalty": 0.0}


@pytest.fixture
def target() -> torch.Tensor:
    """A seeded monotonic ramp that every loss test measures against."""
    torch.manual_seed(0)
    return pattern()


@pytest.fixture
def valid(target: torch.Tensor) -> torch.Tensor:
    """Every pixel valid."""
    return torch.ones_like(target, dtype=torch.bool)


def test_positive_affine_invariance_and_exact_fit(target, valid) -> None:
    recipe = DepthRecipe(**NO_ORDER)
    prediction = 2.5 * target + 0.4
    first = adaptation_loss(prediction, target, valid, recipe).total
    second = adaptation_loss(7.0 * prediction + 3.0, target, valid, recipe).total
    torch.testing.assert_close(first, second, rtol=1e-5, atol=1e-6)
    assert float(first) < 1e-4
    assert "ssi" in adaptation_loss(prediction, target, valid, recipe).parts


def test_constant_and_reversed_maps_are_penalized(target, valid) -> None:
    recipe = DepthRecipe()
    reference = adaptation_loss(2.0 * target + 0.1, target, valid, recipe).total
    constant = adaptation_loss(torch.ones_like(target), target, valid, recipe).total
    reversed_map = target.max() + target.min() - target
    reversed_loss = adaptation_loss(reversed_map, target, valid, recipe).total
    assert float(constant) > float(reference)
    assert float(reversed_loss) > float(reference)


def test_order_guard_has_gradient_for_reversed_prediction(target, valid) -> None:
    noise = torch.linspace(-0.05, 0.05, target.numel()).reshape_as(target)
    prediction = (target.max() + target.min() - target + noise).requires_grad_()
    _, _, stats = _align(prediction, target, valid, 0.0, 16)
    penalty = _alignment_penalty(stats, prediction, target, valid)
    assert float(penalty.detach()) > 0.0
    gradient = torch.autograd.grad(penalty, prediction)[0]
    assert bool(torch.isfinite(gradient).all())
    assert float(gradient.abs().sum()) > 0.0
    _, _, next_stats = _align(prediction.detach() - 0.01 * gradient, target, valid, 0.0, 16)
    assert float(next_stats["covariance"]) > float(stats["covariance"].detach())

    # Well-correlated predictions (r = +1) receive zero alignment penalty.
    good = (2.0 * target + 0.1).requires_grad_()
    _, _, good_stats = _align(good, target, valid, 0.0, 16)
    assert float(_alignment_penalty(good_stats, good, target, valid).detach()) == 0.0


def test_median_mad_normalizes_target_scales_and_ranking_is_scale_invariant(target, valid) -> None:
    recipe = DepthRecipe(ssi_trim=0.2, order_penalty=0.0, ranking_pairs=64, ranking_weight=1.0)
    prediction = (target + 0.1 * torch.sin(target * 3.0)).requires_grad_()
    torch.manual_seed(3)
    small = adaptation_loss(prediction, target, valid, recipe)
    torch.manual_seed(3)
    large = adaptation_loss(prediction, 100.0 * target + 5.0, valid, recipe)
    torch.testing.assert_close(small.total, large.total, rtol=1e-4, atol=1e-5)

    # Scaling prediction up cannot drive ranking loss toward zero.
    rank = DepthRecipe(gradient_weight=0.0, order_penalty=0.0, ssi_trim=0.0, ranking_weight=1.0, ranking_pairs=64)
    torch.manual_seed(5)
    rank_base = adaptation_loss(prediction.detach(), target, valid, rank).parts["ranking"]
    torch.manual_seed(5)
    rank_scaled = adaptation_loss(100.0 * prediction.detach(), target, valid, rank).parts["ranking"]
    assert rank_base == pytest.approx(rank_scaled, rel=0, abs=5e-5)


def test_ssi_trim_applies_only_to_ssi_and_gradient_uses_strided_pyramid(target, valid) -> None:
    noisy = target.clone()
    noisy[0, :8] += 5.0
    untrimmed = adaptation_loss(noisy, target, valid, DepthRecipe(ssi_trim=0.0, **NO_ORDER))
    trimmed = adaptation_loss(noisy, target, valid, DepthRecipe(ssi_trim=0.2, **NO_ORDER))
    assert trimmed.parts["ssi"] < untrimmed.parts["ssi"]
    assert trimmed.parts["gradient"] == pytest.approx(untrimmed.parts["gradient"], rel=0, abs=5e-7)

    # Sparse invalid pixels at odd coordinates do not erode strided [::2, ::2] scales.
    sparse = torch.ones((16, 16), dtype=torch.bool)
    sparse[1::2, 1::2] = False
    assert float(_multiscale_gradient(noisy, target, sparse, 4)) > 0.0


def test_images_below_the_pixel_floor_are_skipped(target, valid) -> None:
    valid = valid.clone()
    valid.view(-1)[15:] = False
    result = adaptation_loss(2.0 * target, target, valid, DepthRecipe())
    assert (result.supervised, result.skipped, float(result.total)) == (0, 1, 0.0)


def test_batch_mean_matches_weighted_single_images(target) -> None:
    recipe = DepthRecipe(ranking_weight=0.0)
    batch = torch.stack([2.0 * target, 2.0 * target + 0.5, 2.0 * target - 0.2])
    masks = torch.ones_like(batch, dtype=torch.bool)
    masks[2].view(-1)[:8] = False
    whole = adaptation_loss(batch, target.repeat(3, 1, 1), masks, recipe)
    singles = [adaptation_loss(batch[index], target, masks[index], recipe) for index in range(3)]
    expected = sum(s.total * s.supervised for s in singles) / sum(s.supervised for s in singles)
    torch.testing.assert_close(whole.total, expected, rtol=1e-5, atol=1e-6)
    assert whole.supervised == 3


def test_ordinal_term_prefers_true_order(target, valid) -> None:
    recipe = DepthRecipe(gradient_weight=0.0, order_penalty=0.0, ssi_trim=0.0, ranking_weight=1.0)
    reversed_map = target.max() + target.min() - target
    torch.manual_seed(1)
    correct = adaptation_loss(target, target, valid, recipe).total
    torch.manual_seed(1)
    wrong = adaptation_loss(reversed_map, target, valid, recipe).total
    assert float(correct) < float(wrong)


def test_depth_space_is_finite_and_differentiable(target, valid) -> None:
    prediction = torch.nn.Parameter(target.clone())
    loss = adaptation_loss(F.softplus(prediction), target, valid, DepthRecipe(space="depth", ranking_pairs=64)).total
    loss.backward()
    assert prediction.grad is not None
    assert bool(torch.isfinite(prediction.grad).all())
    assert float(loss.detach()) > 0.0


@pytest.mark.parametrize("value", [-1.0, 0.5e-6])
def test_depth_space_below_floor_has_corrective_gradient(target, valid, value: float) -> None:
    prediction = torch.full_like(target, value, requires_grad=True)
    result = adaptation_loss(prediction, target, valid, DepthRecipe(space="depth", ranking_pairs=16))
    gradient = torch.autograd.grad(result.total, prediction)[0]
    assert bool(torch.isfinite(gradient).all())
    assert bool((gradient < 0).all())


def test_trimming_improves_a_contaminated_scale_estimate(target, valid) -> None:
    heavy = (2.0 * target).clone()
    heavy.view(-1)[: heavy.numel() // 10] = 0.0
    _, plain_kept, plain = align_positive_scale(heavy, target, valid, trim=0.0)
    _, trimmed_kept, trimmed = align_positive_scale(heavy, target, valid, trim=0.2)
    assert int(plain_kept.sum()) == valid.numel()
    assert int(trimmed_kept.sum()) < valid.numel()
    assert abs(trimmed["scale"] - 2.0) < abs(plain["scale"] - 2.0)


def test_trimming_keeps_exact_count_with_deterministic_ties() -> None:
    prediction = torch.ones((10, 10))
    target = torch.cat((torch.ones(60), torch.full((40,), 2.0))).reshape(10, 10)
    valid = torch.ones_like(target, dtype=torch.bool)
    _, kept, _ = align_positive_scale(prediction, target, valid, trim=0.2)
    assert torch.equal(kept, torch.arange(100).reshape(10, 10) < 80)

    # Ties at the cutoff must not bypass trimming at the minimum pixel floor.
    valid.view(-1)[20:] = False
    _, kept, _ = align_positive_scale(prediction, target, valid, trim=0.2)
    assert torch.equal(kept, torch.arange(100).reshape(10, 10) < 16)


def test_local_pairs_reject_out_of_bounds_without_changing_draws() -> None:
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
    assert torch.equal(first, bases[in_bounds])
    assert torch.equal(index[second], candidates[in_bounds])
    torch.testing.assert_close(next_draw, torch.rand((), generator=reference))


def test_native_term_is_accepted(target) -> None:
    native = (2.0 * target + 0.1).unsqueeze(0)
    upsampled = F.interpolate(native.unsqueeze(1), size=(40, 50), mode="bilinear", align_corners=False)[:, 0]
    reference = F.interpolate(target[None, None], size=(40, 50), mode="bilinear", align_corners=False)[0, 0]
    result = adaptation_loss(
        upsampled, reference, torch.ones((40, 50), dtype=torch.bool),
        DepthRecipe(stride_weight=0.25, ranking_pairs=64), native=native,
    )
    assert result.supervised == 1
    assert bool(torch.isfinite(result.total))
    assert "native" in result.parts


def test_native_downsample_requires_full_coverage_and_preserves_bilinear_values() -> None:
    target = torch.arange(1, 257, dtype=torch.float32).reshape(16, 16)
    valid = torch.ones_like(target, dtype=torch.bool)
    expected = F.interpolate(target[None, None], size=(4, 4), mode="bilinear", align_corners=False)[0, 0]
    pooled, mask = _downsample(target, valid, (4, 4))
    torch.testing.assert_close(pooled, expected)
    assert bool(mask.all())

    # This hole is outside the bilinear sampling footprint but inside the cell.
    valid[0, 0] = False
    target[0, 0] = 0
    pooled, mask = _downsample(target, valid, (4, 4))
    assert not bool(mask[0, 0])
    assert int(mask.sum()) == 15
    torch.testing.assert_close(pooled[mask], expected[mask])


def test_native_downsample_rejects_one_invalid_pixel_in_large_cell() -> None:
    target = torch.ones((128, 128))
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[0, 0] = False
    # An approximate mean-coverage threshold would incorrectly accept this cell.
    assert float(F.interpolate(valid.float()[None, None], size=(1, 1), mode="area").item()) > 0.999
    pooled, mask = _downsample(target, valid, (1, 1))
    assert not bool(mask.item())
    assert float(pooled.item()) == 0.0


def test_native_downsample_sanitizes_invalid_nan_before_interpolation() -> None:
    target = torch.arange(1, 257, dtype=torch.float32).reshape(16, 16)
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[1, 1] = False
    target[1, 1] = float("nan")
    expected, expected_mask = _downsample(torch.where(valid, target, torch.zeros_like(target)), valid, (4, 4))
    with patch.object(F, "interpolate", wraps=F.interpolate) as interpolate:
        pooled, mask = _downsample(target, valid, (4, 4))
    # Both the validity weights and the source sent to interpolation are finite.
    assert all(bool(torch.isfinite(call.args[0]).all()) for call in interpolate.call_args_list)
    assert torch.equal(mask, expected_mask)
    torch.testing.assert_close(pooled, expected)


def test_native_resize_rejects_small_bilinear_invalid_contributions() -> None:
    valid = torch.tensor([[True, False], [True, True]])
    weights = F.interpolate(valid.float()[None, None], size=(2, 2000), mode="bilinear", align_corners=False)
    assert 0.999 < float(weights[0, 0, 0, 500]) < 1.0
    _, mask = _downsample(torch.ones((2, 2)), valid, (2, 2000))
    assert not bool(mask[0, 500])


def test_pool_level_averages_checkerboard_instead_of_aliasing() -> None:
    checker = torch.tensor([[0.0, 1.0] * 4 if row % 2 == 0 else [1.0, 0.0] * 4 for row in range(8)])
    pooled, _, pooled_valid = _pool_level(checker, checker, torch.ones(8, 8, dtype=torch.bool))
    assert tuple(pooled.shape) == (4, 4)
    torch.testing.assert_close(pooled, torch.full((4, 4), 0.5))
    assert bool(pooled_valid.all())


def test_single_invalid_pixel_invalidates_its_pooled_cell() -> None:
    values = torch.rand(8, 8)
    valid = torch.ones(8, 8, dtype=torch.bool)
    valid[3, 2] = False
    _, _, pooled_valid = _pool_level(values, values, valid)
    assert not bool(pooled_valid[1, 1])
    assert int(pooled_valid.sum()) == 15


def test_multiscale_gradient_is_finite_on_odd_sizes() -> None:
    value = _multiscale_gradient(torch.rand(9, 11), torch.rand(9, 11), torch.ones(9, 11, dtype=torch.bool), 4)
    assert bool(torch.isfinite(value))


def test_negative_weight_scales_total_but_not_raw_term(target, valid) -> None:
    prediction = 2.0 * target - 1.0
    base = DepthRecipe(**NO_ORDER)
    full = adaptation_loss(prediction, target, valid, base.replace(negative_weight=1.0))
    half = adaptation_loss(prediction, target, valid, base.replace(negative_weight=0.5))
    assert full.parts["negative"] > 0.0
    assert full.parts["negative"] == pytest.approx(half.parts["negative"], rel=0, abs=5e-7)
    assert float(full.total) - float(half.total) == pytest.approx(0.5 * full.parts["negative"], rel=0, abs=5e-6)


def test_zero_negative_weight_removes_negative_from_total(target, valid) -> None:
    prediction = 2.0 * target - 1.0 + 0.1 * torch.sin(target * 2.0)
    recipe = DepthRecipe(**NO_ORDER).replace(negative_weight=0.0)
    zero = adaptation_loss(prediction, target, valid, recipe)
    expected = (
        zero.parts["ssi"]
        + recipe.local_ssi_weight * zero.parts["local_ssi"]
        + recipe.gradient_weight * zero.parts["gradient"]
    )
    assert float(zero.total) == pytest.approx(expected, rel=0, abs=5e-6)


@pytest.fixture
def block_valid() -> torch.Tensor:
    """A 16x16 mask valid only in a 5x5 interior block."""
    valid = torch.zeros(16, 16, dtype=torch.bool)
    valid[5:10, 5:10] = True
    return valid


def test_erode_mask_shrinks_around_invalid_boundary(block_valid) -> None:
    eroded = _erode_mask(block_valid, 1)
    assert int(block_valid.sum()) == 25
    assert int(eroded.sum()) == 9
    assert bool(eroded[6, 6])
    assert not bool(eroded[5, 5])
    assert torch.equal(_erode_mask(block_valid, 0), block_valid)


def test_erosion_below_min_valid_pixels_skips_image(block_valid) -> None:
    prediction = 2.0 * pattern(16, 16) + 0.1
    kept = adaptation_loss(prediction, pattern(16, 16), block_valid, DepthRecipe(**NO_ORDER, mask_erode_px=0))
    assert kept.supervised == 1
    skipped = adaptation_loss(prediction, pattern(16, 16), block_valid, DepthRecipe(**NO_ORDER, mask_erode_px=1))
    assert (skipped.supervised, skipped.skipped) == (0, 1)


def test_depth_target_uses_masked_resize_not_nearest(tmp_path: Path) -> None:
    inverse = torch.linspace(0.5, 2.0, 64).reshape(8, 8)
    valid = torch.ones(8, 8, dtype=torch.bool)
    path = tmp_path / "depth.npz"
    np.savez(
        path, inverse_depth=inverse.numpy().astype(np.float32), valid_mask=valid.numpy(), original_wh=np.array([8, 8])
    )
    depth = {
        "asset": {"path": "depth.npz"}, "label_hw": [8, 8], "kind": "pseudo",
        "supervision": "dense", "valid_fraction": 1.0,
    }
    dataset = object.__new__(dataset_module.OmniDataset)
    dataset.root = tmp_path
    dataset.collection = "col"
    with patch.object(dataset_module, "dataset_asset_path", return_value=path):
        out = dataset._depth_target({"targets": {"depth": depth}}, 8, 8, (4, 4), False, None)
    expected, expected_valid = masked_resize(inverse, valid, (4, 4))
    torch.testing.assert_close(out["inverse_depth"], expected)
    assert torch.equal(out["valid_mask"], expected_valid)
    assert not torch.allclose(out["inverse_depth"], inverse[::2, ::2])
