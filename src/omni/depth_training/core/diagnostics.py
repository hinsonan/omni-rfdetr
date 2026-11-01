"""Pseudo-label diagnostics on collection validation, using evaluator-style alignment.

Values compare a prediction with the teacher label, not with benchmark ground
truth. They are reported for monitoring only and never select a checkpoint.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from omni.depth_training.core.metrics import MIN_VALID_PIXELS, EvaluationError, aligned_metrics


@dataclass(frozen=True)
class DiagnosticSample:
    """One validation prediction/target/mask triple for pseudo-label diagnostics."""

    prediction: NDArray[np.float64]
    target: NDArray[np.float64]
    valid: NDArray[np.bool_]


def pseudo_label_diagnostics(samples: Sequence[DiagnosticSample]) -> dict[str, float]:
    if not samples:
        return {}

    totals: dict[str, float] = {}
    counted = 0
    failures = 0
    for sample in samples:
        inverse = np.asarray(sample.prediction, dtype=np.float64)
        # ``sample.target`` stores inverse depth; ``aligned_metrics`` expects metric
        # depth, so invert it here and let the metric routine invert it back.
        target_inverse = np.asarray(sample.target, dtype=np.float64)
        mask = np.asarray(sample.valid, dtype=bool) & np.isfinite(target_inverse) & (target_inverse > 0)
        if int(mask.sum()) < MIN_VALID_PIXELS:
            failures += 1
            continue
        pseudo_depth = 1.0 / np.clip(target_inverse, 1e-6, None)
        try:
            metrics, _, _ = aligned_metrics(inverse, pseudo_depth, mask, (1e-4, 1e6))
        except EvaluationError:
            failures += 1
            continue
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
        counted += 1
    if counted == 0:
        return {"images": 0.0, "failures": float(failures)}
    return {
        "images": float(counted),
        "failures": float(failures),
        **{key: value / counted for key, value in totals.items()},
    }
