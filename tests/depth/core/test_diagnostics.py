"""Pseudo-label diagnostics regression tests."""

from __future__ import annotations

import unittest

import numpy as np

from omni.depth.core.diagnostics import DiagnosticSample, image_diagnostics
from omni.depth.core.metrics import MIN_VALID_PIXELS


class ImageDiagnosticsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.depth = np.linspace(1.0, 10.0, 32 * 32, dtype=np.float64).reshape(32, 32)
        self.target = 1.0 / self.depth
        self.mask = np.ones_like(self.depth, dtype=bool)
        self.prediction = self.target + 0.2 + 0.01 * np.sin(self.depth)

    def test_near_zero_aligned_inverse_values_have_bounded_abs_rel(self) -> None:
        prediction = self.prediction.copy()
        prediction[0, :3] = [0.0, 1e-12, 1e-8]

        metrics = image_diagnostics(DiagnosticSample(prediction, self.target, self.mask))

        self.assertIsNotNone(metrics)
        assert metrics is not None
        self.assertTrue(np.isfinite(metrics["abs_rel"]))
        self.assertLess(metrics["abs_rel"], 10.0)

    def test_metrics_are_invariant_to_target_inverse_scale(self) -> None:
        first = image_diagnostics(DiagnosticSample(self.prediction, self.target, self.mask))
        scaled = image_diagnostics(DiagnosticSample(self.prediction, 10.0 * self.target, self.mask))

        self.assertIsNotNone(first)
        self.assertIsNotNone(scaled)
        assert first is not None and scaled is not None
        self.assertAlmostEqual(first["abs_rel"], scaled["abs_rel"], places=12)
        self.assertAlmostEqual(first["delta1"], scaled["delta1"], places=12)

    def test_degenerate_and_too_small_masks_return_none(self) -> None:
        too_small = np.zeros_like(self.mask)
        too_small.flat[: MIN_VALID_PIXELS - 1] = True
        self.assertIsNone(image_diagnostics(DiagnosticSample(self.prediction, self.target, too_small)))

        constant = np.ones_like(self.prediction)
        self.assertIsNone(image_diagnostics(DiagnosticSample(constant, self.target, self.mask)))


if __name__ == "__main__":
    unittest.main()
