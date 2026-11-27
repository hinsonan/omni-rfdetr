"""Versioned relative-depth benchmark math, independent of models and torch.

Dense scores are per-image affine-inverse-depth aligned, NOT metric-depth scores.
Only ground-truth validity/range/crop determines support; model masks are forbidden.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

PROTOCOL_VERSION = "omni-relative-depth-v4"
#: Fewer GT-valid pixels than this cannot support a stable affine fit.
MIN_VALID_PIXELS = 16
#: Refits allowed while dropping residuals beyond 2.5 MAD from the residual median.
ROBUST_REFITS = 3
DEPTH_RANGES_M = {"nyuv2": (0.001, 10.0), "kitti": (0.001, 80.0), "diode": (0.001, 150.0)}
DA2K_REFERENCE = (
    "https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/DA-2K.md"
)


class EvaluationError(ValueError):
    """An explicit per-image failure, never an invitation to mask bad predictions."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def protocol(kitti_crop: str = "garg", nyuv2_crop: str = "standard", kitti_split: str = "eigen") -> dict[str, Any]:
    """Return every numerical/crop/aggregation convention saved with a run."""
    if (
        kitti_crop not in {"garg", "eigen", "none"}
        or nyuv2_crop not in {"standard", "none"}
        or kitti_split not in {"eigen", "eigen_benchmark"}
    ):
        raise ValueError("Unsupported benchmark crop.")
    return {
        "version": f"{PROTOCOL_VERSION}-improved-kitti" if kitti_split == "eigen_benchmark" else PROTOCOL_VERSION,
        "claim": "relative depth; ground-truth-assisted per-image alignment, not metric depth",
        "alignment": (
            "float64 centered OLS, then up to "
            f"{ROBUST_REFITS} refits dropping pixels beyond 2.5 mean absolute "
            "deviations from the residual median: scale*prediction_inverse+shift fits 1/ground_truth; "
            "scale must be >0"
        ),
        "degeneracy": f"std(prediction) <= 1e-8*max(abs(prediction)) fails; minimum {MIN_VALID_PIXELS} GT-valid pixels",
        "prediction": "finite nonnegative dense inverse depth, larger=nearer; no model-specific validity masks",
        "resize": "inverse depth to native RGB/GT size; torch bilinear align_corners=False; no TTA",
        "clipping": "aligned inverse clipped to [1/max_depth,1/min_depth] before reciprocal; GT range is exclusive",
        "aggregation": "dense: arithmetic mean of per-image metrics; DA2K: total correct/total pairs",
        "failure_policy": "nonzero exit on any failure; primary metrics null unless every selected image succeeds",
        "ranges_m": DEPTH_RANGES_M,
        "kitti": {
            "crop": kitti_crop,
            "split": kitti_split,
            "target": (
                "Eigen-652 official accumulated-LiDAR camera-z PNG/256, NOT original raw forward-x"
                if kitti_split == "eigen_benchmark"
                else "original Eigen-697 raw LiDAR forward-x, NOT 652 improved GT"
            ),
            "garg_fraction_yxyx": [0.40810811, 0.99189189, 0.03594771, 0.96405229],
            "eigen_fraction_yxyx": [0.3324324, 0.91351351, 0.0359477, 0.96405229],
            "rounding": "floor each fractional bound, half-open slices",
        },
        "nyuv2": {
            "crop": nyuv2_crop,
            "standard_yxyx": [45, 471, 41, 601],
            "native_hw": [480, 640],
            "target": "inpainted RGB-aligned depths, meters",
        },
        "diode": {
            "crop": "none",
            "validity": "native depth_mask >0, finite GT, depth range; no depth convention conversion",
        },
        "da2k": {
            "coordinates": "zero-based [row,column] integer native-image indices",
            "ordering": "strict inverse[closer] > inverse[farther]; exact ties count as incorrect",
            "alignment": "none",
            "reference": DA2K_REFERENCE,
        },
        "comparability": "Omni protocol; do not compare with literature using different alignment/crops/GT/subsets",
    }


def native_mask(
    dataset: str,
    depth: Any,
    source_mask: Any,
    *,
    kitti_crop: str = "garg",
    nyuv2_crop: str = "standard",
) -> NDArray[np.bool_]:
    """Construct the evaluation support using ground truth alone."""
    protocol(kitti_crop, nyuv2_crop)
    gt = np.asarray(depth)
    source = np.asarray(source_mask)
    if gt.ndim != 2 or source.shape != gt.shape or dataset not in DEPTH_RANGES_M:
        raise EvaluationError("invalid_ground_truth", "Expected matching native 2D depth/mask and a dense benchmark.")
    low, high = DEPTH_RANGES_M[dataset]
    mask = np.isfinite(gt) & np.isfinite(source) & (source > 0) & (gt > low) & (gt < high)
    crop = np.ones(gt.shape, dtype=bool)
    if dataset == "nyuv2" and nyuv2_crop == "standard":
        if gt.shape != (480, 640):
            raise EvaluationError("invalid_geometry", "NYUv2 standard crop requires native 480x640 targets.")
        crop[:] = False
        crop[45:471, 41:601] = True
    elif dataset == "kitti" and kitti_crop != "none":
        fractions = (
            [0.40810811, 0.99189189, 0.03594771, 0.96405229]
            if kitti_crop == "garg"
            else [0.3324324, 0.91351351, 0.0359477, 0.96405229]
        )
        bounds = np.floor(np.array(fractions) * np.array([gt.shape[0]] * 2 + [gt.shape[1]] * 2)).astype(int)
        crop[:] = False
        crop[bounds[0] : bounds[1], bounds[2] : bounds[3]] = True
    return np.asarray(mask & crop, dtype=bool)


def validate_inverse(prediction: Any, shape: tuple[int, int]) -> NDArray[np.float64]:
    inverse = np.asarray(prediction, dtype=np.float64)
    if inverse.shape != shape:
        raise EvaluationError(
            "invalid_prediction_shape", f"Expected native inverse-depth shape {shape}, got {inverse.shape}."
        )
    if not np.isfinite(inverse).all():
        raise EvaluationError("nonfinite_prediction", "Prediction contains NaN/Inf; no pixels may be silently dropped.")
    if (inverse < 0).any():
        raise EvaluationError("negative_prediction", "Expected nonnegative inverse depth, larger=nearer.")
    return inverse


def aligned_metrics(
    prediction: Any,
    depth: Any,
    mask: Any,
    depth_range: tuple[float, float],
) -> tuple[dict[str, float], dict[str, Any], NDArray[np.float64]]:
    """Fit affine inverse depth, return image metrics, diagnostics and aligned depth.

    Centering avoids normal-equation cancellation. Negative fits and constant maps
    fail explicitly rather than reversing depth ordering or producing zero loss.
    """
    gt, inverse, support, target = _validated_alignment_inputs(prediction, depth, mask)
    scale, shift, low, high = _affine_fit(inverse, target, support, depth_range)
    aligned_inverse = scale * inverse + shift
    if not np.isfinite(aligned_inverse).all():
        raise EvaluationError("nonfinite_alignment", "Alignment overflowed.")
    aligned_depth = 1.0 / np.clip(aligned_inverse, 1.0 / high, 1.0 / low)
    diagnostics = {
        "scale": scale,
        "shift": shift,
        "valid_pixels": int(support.sum()),
        "clipped_fraction": float(
            np.mean((aligned_inverse[support] < 1.0 / high) | (aligned_inverse[support] > 1.0 / low))
        ),
    }
    return _dense_metrics(aligned_depth[support], target), diagnostics, aligned_depth


def _validated_alignment_inputs(
    prediction: Any, depth: Any, mask: Any
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]:
    """Validate the alignment inputs and extract the supported ground-truth values.

    Args:
        prediction: Dense inverse depth, larger=nearer.
        depth: Metric ground-truth depth in meters, shape (H, W).
        mask: Boolean evaluation support built from ground truth alone.

    Returns:
        The ground truth, the inverse-depth prediction, the support mask and the
        ground-truth values under that mask, all in float64.

    Raises:
        EvaluationError: If a shape, dtype, pixel count or ground-truth value is unusable.
    """
    gt = np.asarray(depth, dtype=np.float64)
    if gt.ndim != 2:
        raise EvaluationError("invalid_ground_truth", "Ground truth must be 2D.")
    inverse = validate_inverse(prediction, gt.shape)
    support = np.asarray(mask)
    if support.dtype != bool or support.shape != gt.shape:
        raise EvaluationError("invalid_ground_truth", "Evaluation mask must be a matching boolean array.")
    if int(support.sum()) < MIN_VALID_PIXELS:
        raise EvaluationError(
            "insufficient_valid_pixels",
            f"At least {MIN_VALID_PIXELS} GT-valid pixels are required for alignment.",
        )
    target = gt[support]
    if not np.isfinite(target).all() or (target <= 0).any():
        raise EvaluationError("invalid_ground_truth", "Selected ground-truth depths must be finite and positive.")
    return gt, inverse, support, target


def _affine_fit(
    inverse: NDArray[np.float64],
    target: NDArray[np.float64],
    support: NDArray[np.bool_],
    depth_range: tuple[float, float],
) -> tuple[float, float, float, float]:
    """Fit ``scale*inverse+shift`` to ``1/ground_truth`` with a positive scale.

    The fit is centered OLS in float64 so the normal equations stay well
    conditioned; constant predictions fail instead of yielding a zero residual.
    Benchmark ground truth is noisy in exactly the places that matter (mirrors,
    thin structures), so the fit is then re-thresholded: pixels further than one
    mean absolute deviation from the residual median are dropped and the fit is
    repeated, which keeps a handful of bad annotations from flipping the scale.

    Args:
        inverse: Dense predicted inverse depth, larger=nearer.
        target: Ground-truth metric depths in meters under the support mask.
        support: Boolean evaluation support.
        depth_range: Inclusive metric bounds, ``(min_meters, max_meters)``.

    Returns:
        The positive ``scale``, the ``shift``, and the validated ``low`` and ``high``
        bounds of ``depth_range``.

    Raises:
        EvaluationError: If the prediction is degenerate or the scale is nonpositive.
        ValueError: If ``depth_range`` is not finite, positive and increasing.
    """
    x, y = inverse[support], 1.0 / target
    threshold = 1e-8 * max(float(np.max(np.abs(x))), np.finfo(np.float64).tiny)
    variance = float(np.mean((x - x.mean()) ** 2))
    if variance <= threshold**2:
        raise EvaluationError("degenerate_alignment", "Prediction is constant/nearly constant on GT support.")
    scale, shift = _robust_affine(x, y)
    if not np.isfinite([scale, shift]).all() or scale <= 0:
        raise EvaluationError("nonpositive_alignment", "Affine inverse-depth fit has nonpositive scale.")
    low, high = depth_range
    if not 0 < low < high < float("inf"):
        raise ValueError("Depth range must be finite, positive and increasing.")
    return scale, shift, low, high


def _robust_affine(x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[float, float]:
    """Refit on the pixels within 2.5 MAD of the residual median.

    Re-thresholding is deterministic, unlike randomized RANSAC, so a benchmark
    score stays reproducible from its seedless inputs. The first fit uses every
    supported pixel; each refit keeps the pixels whose residual is within 2.5 mean
    absolute deviations of the residual median, and stops early when the fit is
    exact, the inlier set gets too small, or a refit stops being finite or positive.

    Args:
        x: Predicted inverse depth under the support mask.
        y: ``1/ground_truth`` for the same pixels.

    Returns:
        The ``(scale, shift)`` of the last fit that had enough inliers.
    """
    scale, shift = _ols(x, y)
    for _ in range(ROBUST_REFITS):
        residual = y - (scale * x + shift)
        center = float(np.median(residual))
        spread = float(np.mean(np.abs(residual - center)))
        if spread == 0.0:
            break
        keep = np.abs(residual - center) <= 2.5 * spread
        if int(keep.sum()) < MIN_VALID_PIXELS:
            break
        refit = _ols(x[keep], y[keep])
        if not np.isfinite(refit).all() or refit[0] <= 0:
            break
        scale, shift = refit
    return scale, shift


def _ols(x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[float, float]:
    """Fit ``y ~ scale*x + shift`` by centered least squares in float64.

    Args:
        x: Independent values; a constant ``x`` yields ``NaN`` instead of dividing by zero.
        y: Dependent values aligned with ``x``.

    Returns:
        The ``(scale, shift)`` pair, which may be ``NaN`` when ``x`` is constant;
        the caller validates it before use.
    """
    center_x, center_y = float(x.mean()), float(y.mean())
    centered_x = x - center_x
    variance = float(np.mean(centered_x**2))
    if variance <= 0:
        return float("nan"), float("nan")
    scale = float(np.mean(centered_x * (y - center_y)) / variance)
    return scale, center_y - scale * center_x


def _dense_metrics(predicted: NDArray[np.float64], target: NDArray[np.float64]) -> dict[str, float]:
    """Score aligned metric depths on the support pixels.

    Args:
        predicted: Aligned depth in meters, one value per support pixel.
        target: Ground-truth depth in meters for the same pixels.

    Returns:
        ``abs_rel``, ``sq_rel``, ``rmse``, ``rmse_log``, ``log10`` and the three
        ``delta`` accuracies, all as floats.
    """
    difference = predicted - target
    ratio = np.maximum(predicted / target, target / predicted)
    return {
        "abs_rel": float(np.mean(np.abs(difference) / target)),
        "sq_rel": float(np.mean(difference**2 / target)),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "rmse_log": float(np.sqrt(np.mean((np.log(predicted) - np.log(target)) ** 2))),
        "log10": float(np.mean(np.abs(np.log10(predicted) - np.log10(target)))),
        **{f"delta{power}": float(np.mean(ratio < 1.25**power)) for power in (1, 2, 3)},
    }


def pairwise_metrics(prediction: Any, pairs: list[dict[str, Any]], shape: tuple[int, int]) -> dict[str, Any]:
    """DA-2K annotations use [row,column], not [x,y]. Ties are incorrect."""
    inverse = validate_inverse(prediction, shape)
    if not pairs:
        raise EvaluationError("invalid_pairs", "No DA-2K pairs for image.")
    correct, ties = 0, 0
    details = []
    for pair in pairs:
        values = []
        for field in ("point1", "point2"):
            point = pair[field]
            if len(point) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in point):
                raise EvaluationError("invalid_pairs", "DA-2K point must be integer [row,column].")
            row, column = point
            if not (0 <= row < shape[0] and 0 <= column < shape[1]):
                raise EvaluationError("invalid_pairs", "DA-2K point outside native image.")
            values.append(float(inverse[row, column]))
        closer = pair["closer_point"]
        if closer not in {"point1", "point2"}:
            raise EvaluationError("invalid_pairs", "Unknown closer_point.")
        tied = values[0] == values[1]
        passed = values[0] > values[1] if closer == "point1" else values[1] > values[0]
        correct += int(passed)
        ties += int(tied)
        details.append({**pair, "inverse_values": values, "correct": passed, "tie": tied})
    return {
        "correct_pairs": correct,
        "pairs": len(pairs),
        "ties": ties,
        "pair_accuracy": correct / len(pairs),
        "pair_details": details,
    }
