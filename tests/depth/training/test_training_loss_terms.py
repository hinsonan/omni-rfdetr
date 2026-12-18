"""Local SSI, gradient modes, ranking mixture and sky loss term contracts."""

from __future__ import annotations

import math

import pytest
import torch
from factories import pattern
from torch.nn import functional as F  # noqa: N812

from omni.depth.training.losses import (
    _gradient_l1,
    _gradient_residual,
    _local_pairs,
    _local_ssi,
    _normalize_median_mad,
    _patch_grid,
    _split_pair_counts,
    adaptation_loss,
)
from omni.depth.training.recipe import DepthRecipe


@pytest.fixture
def target() -> torch.Tensor:
    """A seeded monotonic ramp that every loss test measures against."""
    return pattern(32, 32)


@pytest.fixture
def valid(target: torch.Tensor) -> torch.Tensor:
    """Every pixel valid."""
    return torch.ones_like(target, dtype=torch.bool)


def test_local_ssi_is_zero_on_exact_fit_and_penalizes_local_shape(target, valid) -> None:
    recipe = DepthRecipe(ranking_weight=0.0, order_penalty=0.0)
    exact = adaptation_loss(target, target, valid, recipe)
    assert exact.parts["local_ssi"] == pytest.approx(0.0, abs=1e-6)
    assert "local_ssi" in exact.parts

    distorted = target.clone()
    distorted[8:15, 9:16] = distorted[8:15, 9:16].flip(1)
    broken = adaptation_loss(distorted, target, valid, recipe)
    assert broken.parts["local_ssi"] > 0.0
    assert math.isfinite(broken.parts["local_ssi"])


def test_local_ssi_is_invariant_to_per_patch_affine_transforms(target, valid) -> None:
    prediction = target.clone()
    rows, columns = _patch_grid(*target.shape, DepthRecipe().local_ssi_patches)
    height, width = target.shape
    for row in range(rows):
        r0, r1 = row * height // rows, (row + 1) * height // rows
        for column in range(columns):
            c0, c1 = column * width // columns, (column + 1) * width // columns
            prediction[r0:r1, c0:c1] = 2.5 * prediction[r0:r1, c0:c1] + 0.3 * (row + column + 1)
    pred_norm = _normalize_median_mad(prediction, valid)
    target_norm = _normalize_median_mad(target, valid)
    local = _local_ssi(pred_norm, target_norm, valid, DepthRecipe())
    assert float(local) == pytest.approx(0.0, abs=1e-5)
    assert bool(torch.isfinite(local))


def test_local_ssi_handles_low_coverage_and_constant_patches(target, valid) -> None:
    sparse = torch.zeros_like(valid)
    sparse[:5, :5] = True
    result = adaptation_loss(target + 0.5 * torch.sin(target * 5.0), target, sparse, DepthRecipe(ranking_weight=0.0))
    assert result.parts["local_ssi"] == pytest.approx(0.0, abs=1e-7)

    constant = torch.ones_like(target)
    flat = adaptation_loss(constant, constant, valid, DepthRecipe(ranking_weight=0.0))
    assert flat.parts["local_ssi"] == pytest.approx(0.0, abs=1e-7)
    assert math.isfinite(flat.parts["local_ssi"])

    mismatch = adaptation_loss(constant, target, valid, DepthRecipe(ranking_weight=0.0))
    assert mismatch.parts["local_ssi"] > 0.0
    assert math.isfinite(mismatch.parts["local_ssi"])


def test_total_weight_includes_local_ssi(target, valid) -> None:
    prediction = 2.0 * target + 0.2 * torch.sin(target * 4.0)
    base = DepthRecipe(ranking_weight=0.0, order_penalty=0.0, gradient_weight=0.0, negative_weight=0.0)
    none = adaptation_loss(prediction, target, valid, base.replace(local_ssi_weight=0.0))
    local = adaptation_loss(prediction, target, valid, base.replace(local_ssi_weight=1.0))
    assert local.parts["local_ssi"] > 0.0
    assert local.parts["local_ssi"] == pytest.approx(none.parts["local_ssi"], rel=0, abs=1e-7)
    assert float(local.total) - float(none.total) == pytest.approx(local.parts["local_ssi"], rel=0, abs=1e-6)


@pytest.mark.parametrize(
    "mixture",
    [
        {},
        {"ranking_local_fraction": 1.0, "ranking_global_fraction": 0.0, "ranking_hard_fraction": 0.0},
        {"ranking_local_fraction": 0.0, "ranking_global_fraction": 1.0, "ranking_hard_fraction": 0.0},
        {"ranking_local_fraction": 0.0, "ranking_global_fraction": 0.0, "ranking_hard_fraction": 1.0},
        {"ranking_local_fraction": 0.0, "ranking_global_fraction": 0.0, "ranking_hard_fraction": 0.0},
    ],
)
def test_ranking_mixture_prefers_true_order(target, valid, mixture) -> None:
    recipe = DepthRecipe(
        gradient_weight=0.0,
        local_ssi_weight=0.0,
        order_penalty=0.0,
        ssi_trim=0.0,
        ranking_weight=1.0,
        ranking_pairs=256,
    ).replace(**mixture)
    reversed_map = target.max() + target.min() - target
    torch.manual_seed(11)
    correct = adaptation_loss(target, target, valid, recipe).parts["ranking"]
    torch.manual_seed(11)
    wrong = adaptation_loss(reversed_map, target, valid, recipe).parts["ranking"]
    assert math.isfinite(correct) and math.isfinite(wrong)
    assert correct < wrong


def test_ranking_rejects_near_ties_and_margin_raises_exact_order_loss(target, valid) -> None:
    recipe = DepthRecipe(
        gradient_weight=0.0,
        local_ssi_weight=0.0,
        order_penalty=0.0,
        ssi_trim=0.0,
        ranking_weight=1.0,
        ranking_pairs=128,
    )
    constant = torch.full_like(target, 0.7)
    flat = adaptation_loss(target, constant, valid, recipe).parts["ranking"]
    assert flat == pytest.approx(0.0, abs=1e-7)

    no_margin = adaptation_loss(target, target, valid, recipe.replace(ranking_margin=0.0)).parts["ranking"]
    margined = adaptation_loss(target, target, valid, recipe.replace(ranking_margin=0.5)).parts["ranking"]
    assert margined > no_margin > 0.0


def test_ranking_pair_allocation_and_local_radius(target, valid) -> None:
    counts = _split_pair_counts(10, (0.35, 0.5, 0.15, 0.0))
    assert sum(counts) == 10
    assert all(count >= 0 for count in counts)
    assert _split_pair_counts(0, (0.35, 0.5, 0.15, 0.0)) == (0, 0, 0, 0)

    recipe = DepthRecipe(
        gradient_weight=0.0,
        local_ssi_weight=0.0,
        order_penalty=0.0,
        ranking_weight=1.0,
        ranking_pairs=128,
        ranking_local_fraction=1.0,
        ranking_global_fraction=0.0,
        ranking_hard_fraction=0.0,
        ranking_local_radius=4,
    )
    torch.manual_seed(4)
    result = adaptation_loss(target, target, valid, recipe)
    assert math.isfinite(result.parts["ranking"])
    assert result.parts["ranking"] > 0.0

    index = valid.nonzero(as_tuple=False)
    generator = torch.Generator().manual_seed(9)
    left, right = _local_pairs(index, target, len(index), 200, generator, radius=4)
    offsets = index[left] - index[right]
    assert bool((offsets != 0).any(dim=1).all())
    assert int(offsets.abs().max()) <= 4


def test_gradient_modes_are_finite_differentiable_and_defined(target, valid) -> None:
    for loss_kind in ("l1", "huber", "charbonnier"):
        prediction = (target + 0.2 * torch.sin(target * 7.0)).clone().requires_grad_()
        recipe = DepthRecipe(
            local_ssi_weight=0.0,
            ranking_weight=0.0,
            order_penalty=0.0,
            negative_weight=0.0,
            gradient_scales=3,
            gradient_loss=loss_kind,
            gradient_trim=0.1,
        )
        result = adaptation_loss(prediction, target, valid, recipe)
        gradient = torch.autograd.grad(result.total, prediction)[0]
        assert math.isfinite(result.parts["gradient"])
        assert result.parts["gradient"] > 0.0
        assert bool(torch.isfinite(gradient).all())
        assert float(gradient.abs().sum()) > 0.0

    residuals = torch.tensor([-0.05, 0.2])
    huber = _gradient_residual(residuals, "huber", 0.1)
    torch.testing.assert_close(huber, torch.tensor([0.5 * 0.05**2 / 0.1, 0.2 - 0.05]))
    charbonnier = _gradient_residual(residuals, "charbonnier", 0.1)
    expected = torch.sqrt(residuals.square() + 1e-6) - 1e-3
    torch.testing.assert_close(charbonnier, expected)


def test_gradient_trim_drops_outlier_residuals(target, valid) -> None:
    prediction = target.clone()
    prediction[16, :] += 5.0
    untrimmed = _gradient_l1(prediction, target, valid, loss_kind="l1", trim=0.0)
    trimmed = _gradient_l1(prediction, target, valid, loss_kind="l1", trim=0.2)
    assert untrimmed is not None and trimmed is not None
    assert float(trimmed) < float(untrimmed)


def test_sky_term_is_finite_differentiable_and_preserves_global_terms(target) -> None:
    sky = torch.zeros_like(target, dtype=torch.bool)
    sky[:8, :] = True
    valid = ~sky
    prediction = target.clone().requires_grad_()
    base = DepthRecipe(ranking_weight=0.5, ranking_pairs=64, order_penalty=0.0)
    torch.manual_seed(21)
    without = adaptation_loss(prediction, target, valid, base.replace(sky_weight=0.0), sky=sky)
    torch.manual_seed(21)
    with_sky = adaptation_loss(prediction, target, valid, base.replace(sky_weight=1.0), sky=sky)
    assert "sky" not in without.parts
    assert "sky" in with_sky.parts
    for key in ("ssi", "local_ssi", "gradient", "negative", "ranking"):
        assert with_sky.parts[key] == pytest.approx(without.parts[key], rel=0, abs=1e-6)
    assert with_sky.parts["sky"] > 0.0
    gradient = torch.autograd.grad(with_sky.total, prediction)[0]
    assert bool(torch.isfinite(gradient).all())
    assert float(gradient[sky].abs().sum()) > 0.0


def test_sky_mask_shapes_and_float_masks(target, valid) -> None:
    with pytest.raises(ValueError):
        adaptation_loss(target, target, valid, DepthRecipe(sky_weight=1.0), sky=torch.zeros(4, 4, dtype=torch.bool))
    flat_sky = torch.zeros_like(target)
    result = adaptation_loss(target, target, valid, DepthRecipe(sky_weight=1.0), sky=flat_sky)
    assert result.parts["sky"] == pytest.approx(0.0, abs=1e-7)


def test_native_term_includes_local_ssi(target, valid) -> None:
    native_target = F.interpolate(target[None, None], size=(16, 16), mode="bilinear", align_corners=False)[0, 0]
    native_pred = native_target.clone()
    native_pred[3:9, 4:10] = native_pred[3:9, 4:10].flip(1)
    upsampled = F.interpolate(native_pred[None, None], size=target.shape, mode="bilinear", align_corners=False)[0, 0]
    base = DepthRecipe(gradient_weight=0.0, negative_weight=0.0, ranking_weight=0.0, order_penalty=0.0)
    without = adaptation_loss(upsampled, target, valid, base.replace(local_ssi_weight=0.0), native=native_pred)
    with_local = adaptation_loss(upsampled, target, valid, base.replace(local_ssi_weight=1.0), native=native_pred)
    assert with_local.parts["local_ssi"] > 0.0
    assert with_local.parts["native"] > without.parts["native"]


def test_all_zero_weights_leave_ssi_and_full_total_formula(target, valid) -> None:
    prediction = 2.0 * target + 0.2 * torch.sin(target * 3.0)
    zero = DepthRecipe(
        local_ssi_weight=0.0,
        gradient_weight=0.0,
        negative_weight=0.0,
        ranking_weight=0.0,
        order_penalty=0.0,
    )
    result = adaptation_loss(prediction, target, valid, zero)
    assert float(result.total) == pytest.approx(result.parts["ssi"], rel=0, abs=1e-6)
    assert {"ssi", "local_ssi", "gradient", "negative", "penalty", "ranking"}.issubset(result.parts)

    sky = torch.zeros_like(valid)
    sky[:6, :] = True
    recipe = DepthRecipe(ranking_pairs=64, order_penalty=0.3, sky_weight=1.0)
    full = adaptation_loss(prediction, target, valid, recipe, sky=sky)
    parts = full.parts
    expected = (
        parts["ssi"]
        + recipe.local_ssi_weight * parts["local_ssi"]
        + recipe.gradient_weight * parts["gradient"]
        + recipe.negative_weight * parts["negative"]
        + recipe.order_penalty * parts["penalty"]
        + recipe.ranking_weight * parts["ranking"]
        + recipe.sky_weight * parts["sky"]
    )
    assert float(full.total) == pytest.approx(expected, rel=0, abs=1e-5)
