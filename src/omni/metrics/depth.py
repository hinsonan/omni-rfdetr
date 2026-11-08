"""Depth diagnostics as a torchmetrics ``Metric``; per-image scoring is shared with the core."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torchmetrics import Metric

from omni.depth.core.diagnostics import DiagnosticSample, image_diagnostics

DEPTH_KEYS = ("abs_rel", "delta1", "delta2", "delta3", "log10", "rmse", "rmse_log", "sq_rel")


class DepthDiagnostics(Metric):
    """Mean evaluator-style depth metrics over validation images, with failure counts."""

    is_differentiable = False
    higher_is_better = None
    full_state_update = False
    totals: torch.Tensor
    counted: torch.Tensor
    failures: torch.Tensor

    def __init__(self, **kwargs: object) -> None:
        """Create empty accumulators: per-metric sums, scored-image count and failure count."""
        super().__init__(**kwargs)
        self.add_state("totals", torch.zeros(len(DEPTH_KEYS), dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("counted", torch.zeros((), dtype=torch.float64), dist_reduce_fx="sum")
        self.add_state("failures", torch.zeros((), dtype=torch.float64), dist_reduce_fx="sum")

    def update(self, sample: DiagnosticSample) -> None:
        """Score one validation image and add it to the running sums.

        Args:
            sample: Prediction, teacher inverse-depth target and validity mask.
        """
        metrics = image_diagnostics(sample)
        if metrics is None:
            self.failures += 1
            return
        self.totals += torch.tensor([metrics[key] for key in DEPTH_KEYS], dtype=torch.float64)
        self.counted += 1

    def compute(self) -> dict[str, torch.Tensor]:
        """Means over scored images, plus the scored and failed counts.

        Returns:
            Tensors keyed by metric name, ``images`` and ``failures``.
        """
        if float(self.counted) == 0.0:
            return {"images": self.counted.clone(), "failures": self.failures.clone()}
        result: dict[str, torch.Tensor] = {
            key: self.totals[index] / self.counted for index, key in enumerate(DEPTH_KEYS)
        }
        result["images"] = self.counted.clone()
        result["failures"] = self.failures.clone()
        return result


def depth_diagnostics(samples: Sequence[DiagnosticSample]) -> dict[str, float]:
    """Score a validation split with ``DepthDiagnostics``.

    Args:
        samples: Validation prediction, target and mask triples.

    Returns:
        The same keys and values as ``pseudo_label_diagnostics``; empty without samples.
    """
    if not samples:
        return {}
    metric = DepthDiagnostics()
    for sample in samples:
        metric.update(sample)
    return {key: float(value) for key, value in metric.compute().items()}
