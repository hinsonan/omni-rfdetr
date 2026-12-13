"""Pseudo-label diagnostics regression tests."""

from __future__ import annotations

import numpy as np
import pytest

from omni.depth.core.diagnostics import DiagnosticSample, image_diagnostics
from omni.depth.core.metrics import MIN_VALID_PIXELS


@pytest.fixture
def scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A prediction, target and mask on a smooth 32x32 inverse-depth ramp."""
    depth = np.linspace(1.0, 10.0, 32 * 32, dtype=np.float64).reshape(32, 32)
    target = 1.0 / depth
    mask = np.ones_like(depth, dtype=bool)
    prediction = target + 0.2 + 0.01 * np.sin(depth)
    return prediction, target, mask


def test_near_zero_aligned_inverse_values_have_bounded_abs_rel(scene) -> None:
    prediction, target, mask = scene
    prediction = prediction.copy()
    prediction[0, :3] = [0.0, 1e-12, 1e-8]

    metrics = image_diagnostics(DiagnosticSample(prediction, target, mask))

    assert metrics is not None
    assert np.isfinite(metrics["abs_rel"])
    assert metrics["abs_rel"] < 10.0


def test_metrics_are_invariant_to_target_inverse_scale(scene) -> None:
    prediction, target, mask = scene
    first = image_diagnostics(DiagnosticSample(prediction, target, mask))
    scaled = image_diagnostics(DiagnosticSample(prediction, 10.0 * target, mask))

    assert first is not None
    assert scaled is not None
    assert first["abs_rel"] == pytest.approx(scaled["abs_rel"], rel=0, abs=5e-13)
    assert first["delta1"] == pytest.approx(scaled["delta1"], rel=0, abs=5e-13)


def test_degenerate_and_too_small_masks_return_none(scene) -> None:
    prediction, target, mask = scene
    too_small = np.zeros_like(mask)
    too_small.flat[: MIN_VALID_PIXELS - 1] = True
    assert image_diagnostics(DiagnosticSample(prediction, target, too_small)) is None

    constant = np.ones_like(prediction)
    assert image_diagnostics(DiagnosticSample(constant, target, mask)) is None
