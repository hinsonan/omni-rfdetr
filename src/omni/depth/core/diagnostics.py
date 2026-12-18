"""Pseudo-label diagnostics on collection validation, using evaluator-style alignment.

Values compare a prediction with the teacher label, not with benchmark ground
truth. They monitor teacher agreement and may select a checkpoint on validation data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from omni.depth.core.metrics import MIN_VALID_PIXELS, EvaluationError, aligned_metrics

#: Dense evaluator-style metrics reported for every scored validation image.
DENSE_KEYS = ("abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "delta1", "delta2", "delta3")


@dataclass(frozen=True)
class DiagnosticSample:
    """One validation prediction/target/mask triple for pseudo-label diagnostics."""

    prediction: NDArray[np.float64]
    target: NDArray[np.float64]
    valid: NDArray[np.bool_]


def dense_diagnostics(sample: DiagnosticSample) -> tuple[dict[str, float] | None, str | None]:
    """Evaluator-style metrics and an explicit failure reason for one image.

    Args:
        sample: Prediction, teacher inverse-depth target and validity mask.

    Returns:
        ``(metrics, None)`` when scored, else ``(None, reason)`` naming why the
        image could not be scored; failures are never silently averaged away.
    """
    inverse = np.asarray(sample.prediction, dtype=np.float64)
    # ``sample.target`` stores inverse depth; ``aligned_metrics`` expects metric
    # depth, so invert it here and let the metric routine invert it back.
    target_inverse = np.asarray(sample.target, dtype=np.float64)
    mask = np.asarray(sample.valid, dtype=bool) & np.isfinite(target_inverse) & (target_inverse > 0)
    if int(mask.sum()) < MIN_VALID_PIXELS:
        return None, "insufficient_valid_pixels"
    pseudo_depth = 1.0 / np.clip(target_inverse, 1e-6, None)
    valid_depth = pseudo_depth[mask]
    valid_min = float(valid_depth.min())
    valid_max = float(valid_depth.max())
    median_depth = float(np.median(valid_depth))

    # Keep the lower bound below every teacher depth, including values near the
    # absolute floor, while retaining a positive range for aligned_metrics.
    low = max(valid_min * 0.5, 1e-6)
    if low >= valid_min:
        low = valid_min * 0.5
    if low <= 0.0:
        return None, "invalid_depth_range"

    high = min(valid_max * 1.5, median_depth * 50.0)
    if high <= valid_min or float(np.mean(valid_depth > high)) > 0.05:
        high = valid_max * 1.5
    try:
        metrics, _, _ = aligned_metrics(inverse, pseudo_depth, mask, (low, high))
    except EvaluationError as error:
        return None, error.code
    return {key: float(value) for key, value in metrics.items()}, None


def image_diagnostics(sample: DiagnosticSample) -> dict[str, float] | None:
    """Evaluator-style metrics for one validation image, or ``None`` when it cannot be scored.

    Args:
        sample: Prediction, teacher inverse-depth target and validity mask.

    Returns:
        Per-image metric values, or ``None`` when the mask is too small or the fit fails.
    """
    metrics, _ = dense_diagnostics(sample)
    return metrics


def pseudo_label_diagnostics(samples: Sequence[DiagnosticSample]) -> dict[str, float]:
    """Mean per-image diagnostics over the scored images, with a failure count.

    Args:
        samples: Validation prediction, target and mask triples.

    Returns:
        ``images`` and ``failures`` counts plus the mean of every metric; empty without samples.
    """
    if not samples:
        return {}

    totals: dict[str, float] = {}
    counted = 0
    failures = 0
    for sample in samples:
        metrics = image_diagnostics(sample)
        if metrics is None:
            failures += 1
            continue
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
        counted += 1
    return mean_diagnostics(totals, counted, failures)


def mean_diagnostics(totals: Mapping[str, float], counted: float, failures: float) -> dict[str, float]:
    """Turn per-metric sums over scored images into means with the image counts.

    Args:
        totals: Sum of each metric over the scored images.
        counted: Number of scored images.
        failures: Number of images that could not be scored.

    Returns:
        ``images`` and ``failures`` plus each metric's mean; only the two counts when nothing was scored.
    """
    if counted == 0:
        return {"images": 0.0, "failures": float(failures)}
    return {
        "images": float(counted),
        "failures": float(failures),
        **{key: value / counted for key, value in totals.items()},
    }
