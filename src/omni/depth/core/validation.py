"""Per-image validation metrics: dense teacher agreement, ordinal pairs and aggregation.

Dense metrics compare a prediction with the teacher inverse-depth label after an
evaluator-style positive-scale affine fit. Ordinal pair accuracy compares the
raw predictions against teacher depth orderings on deterministic sampled pairs,
without any affine alignment. Everything here is pure NumPy so validation scoring
can run in a CPU worker pool.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from omni.depth.core.diagnostics import DENSE_KEYS
from omni.depth.core.metrics import MIN_VALID_PIXELS, ROBUST_REFITS

ORDINAL_ACCURACY_KEYS = ("global_pair_accuracy", "local_pair_accuracy", "combined_pair_accuracy")
ORDINAL_COUNT_KEYS = (
    "global_pairs",
    "global_correct",
    "global_rejected_near_ties",
    "local_pairs",
    "local_correct",
    "local_rejected_near_ties",
    "combined_pairs",
    "combined_correct",
)
GLOBAL_BINS = 16
GLOBAL_MIN_BIN_GAP = 4


def sample_seed(sample_id: str | None, index: int, seed: int) -> int:
    """Derive a stable, order-independent RNG seed for one validation sample.

    Args:
        sample_id: Sample identity from the dataset, or ``None`` to use ``index``.
        index: Zero-based sample position used when no identity is available.
        seed: Recipe seed mixed into the derivation.

    Returns:
        An unsigned 64-bit integer seed that is stable across processes.
    """
    identity = sample_id if sample_id is not None and sample_id != "" else str(index)
    digest = hashlib.sha256(f"{seed}:{identity}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def inverse_dense_metrics(prediction: Any, target: Any, valid: Any) -> tuple[dict[str, float] | None, str | None]:
    """Score aligned inverse-depth agreement on teacher validity support.

    Unlike the held-out benchmark evaluator, validation diagnostics stay in
    inverse-depth units: the prediction is fit to the teacher inverse-depth label
    with a robust positive-scale affine alignment (centered float64 OLS plus up to
    ``ROBUST_REFITS`` 2.5-MAD refits), then ``abs_rel``/``sq_rel``/``rmse``/
    ``rmse_log``/``log10`` and ``delta1/2/3`` are computed on aligned inverse depth
    directly with no depth-range clipping.

    Args:
        prediction: Predicted inverse-depth map on the teacher label grid.
        target: Teacher inverse-depth label map.
        valid: Boolean validity mask.

    Returns:
        ``(metrics, None)`` when scored, else ``(None, reason)`` naming the
        explicit failure; failures are never averaged into dense means.
    """
    predicted = np.asarray(prediction, dtype=np.float64)
    inverse = np.asarray(target, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if predicted.ndim != 2 or inverse.ndim != 2 or predicted.shape != inverse.shape or mask.shape != inverse.shape:
        return None, "invalid_shape"
    mask = mask & np.isfinite(inverse) & (inverse > 0)
    if int(mask.sum()) < MIN_VALID_PIXELS:
        return None, "insufficient_valid_pixels"
    x = predicted[mask]
    y = inverse[mask]
    if not np.isfinite(x).all():
        return None, "nonfinite_prediction"
    threshold = 1e-8 * max(float(np.max(np.abs(x))), np.finfo(np.float64).tiny)
    variance = float(np.mean((x - x.mean()) ** 2))
    if variance <= threshold**2:
        return None, "degenerate_alignment"
    scale, shift = _robust_inverse_affine(x, y)
    if not np.isfinite([scale, shift]).all() or scale <= 0:
        return None, "nonpositive_alignment"
    aligned = scale * x + shift
    if not np.isfinite(aligned).all():
        return None, "nonfinite_alignment"
    if np.any(aligned <= 0.0):
        return None, "nonpositive_aligned_depth"
    difference = aligned - y
    sq_difference = difference**2
    ratio_ab = aligned / y
    ratio = np.maximum(ratio_ab, y / aligned)
    log_ratio = np.log(ratio_ab)
    return {
        "abs_rel": float(np.mean(np.abs(difference) / y)),
        "sq_rel": float(np.mean(sq_difference / y)),
        "rmse": float(np.sqrt(np.mean(sq_difference))),
        "rmse_log": float(np.sqrt(np.mean(log_ratio**2))),
        "log10": float(np.mean(np.abs(log_ratio)) / np.log(10.0)),
        "delta1": float(np.mean(ratio < 1.25)),
        "delta2": float(np.mean(ratio < 1.25**2)),
        "delta3": float(np.mean(ratio < 1.25**3)),
    }, None


def _robust_inverse_affine(x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[float, float]:
    """Fit ``y ~ scale*x + shift`` with the evaluator's robust positive-scale refits.

    Args:
        x: Predicted inverse depth on valid pixels.
        y: Teacher inverse depth on valid pixels.

    Returns:
        ``(scale, shift)`` from the last fit that stayed finite and positive.
    """
    scale, shift = _inverse_ols(x, y)
    for _ in range(ROBUST_REFITS):
        residual = y - (scale * x + shift)
        center = float(np.median(residual))
        spread = float(np.mean(np.abs(residual - center)))
        if spread == 0.0:
            break
        keep = np.abs(residual - center) <= 2.5 * spread
        if int(keep.sum()) < MIN_VALID_PIXELS:
            break
        refit = _inverse_ols(x[keep], y[keep])
        if not np.isfinite(refit).all() or refit[0] <= 0:
            break
        scale, shift = refit
    return scale, shift


def _inverse_ols(x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[float, float]:
    """Fit centered least squares ``y ~ scale*x + shift`` in float64.

    Args:
        x: Independent values.
        y: Dependent values.

    Returns:
        ``(scale, shift)``; both are ``NaN`` for constant ``x``.
    """
    center_x, center_y = float(x.mean()), float(y.mean())
    centered_x = x - center_x
    variance = float(np.mean(centered_x**2))
    if variance <= 0.0:
        return float("nan"), float("nan")
    scale = float(np.mean(centered_x * (y - center_y)) / variance)
    return scale, center_y - scale * center_x


def ordinal_pair_metrics(
    prediction: Any,
    target: Any,
    valid: Any,
    *,
    global_pairs: int,
    local_pairs: int,
    local_radius: int,
    global_gap_factor: float,
    local_gap_factor: float,
    seed: int,
) -> dict[str, Any]:
    """Compute deterministic global/local ordinal pair accuracy for one image.

    Global pairs are sampled across teacher inverse-depth quantile bins and
    require at least four bins of separation when available; local pairs are
    sampled inside ``max(|dr|, |dc|) <= local_radius``. Near-tie proposals and
    pairs without enough teacher depth gap are rejected and counted.

    Args:
        prediction: Second-difference prediction map on the label grid.
        target: Teacher inverse-depth label map.
        valid: Boolean pixel validity mask.
        global_pairs: Requested global pair count.
        local_pairs: Requested local pair count.
        local_radius: Maximum coordinate offset for a local pair.
        global_gap_factor: Minimum global teacher gap as a fraction of label std.
        local_gap_factor: Minimum local teacher gap as a fraction of label std.
        seed: Deterministic sampler seed.

    Returns:
        Pair counts, correct counts, accuracies and rejection counts, with
        ``status`` ``"ok"`` or ``"failed"`` and an explicit failure ``reason``.
    """
    predicted = np.asarray(prediction, dtype=np.float64)
    inverse = np.asarray(target, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(inverse) & (inverse > 0)
    if predicted.ndim != 2 or inverse.ndim != 2 or predicted.shape != inverse.shape or mask.shape != inverse.shape:
        return _failed_ordinal("invalid_shape")
    if int(mask.sum()) < 2:
        return _failed_ordinal("insufficient_valid_pixels")
    values = inverse[mask]
    spread = float(np.std(values))
    if not np.isfinite(spread) or spread <= 0.0:
        return _failed_ordinal("degenerate_teacher_std")
    if global_pairs <= 0 and local_pairs <= 0:
        return _failed_ordinal("no_pairs_requested")

    flat_indices = np.flatnonzero(mask)
    flat_values = inverse.ravel()[flat_indices]
    prediction_flat = predicted.ravel()
    inverse_flat = inverse.ravel()
    bins = _quantile_bins(flat_values)
    min_bin_gap = GLOBAL_MIN_BIN_GAP if int(bins.max() - bins.min()) >= GLOBAL_MIN_BIN_GAP else 0
    global_anchor, global_target, global_near = _sample_global_pairs(
        flat_values,
        flat_indices,
        bins,
        requested=global_pairs,
        min_bin_gap=min_bin_gap,
        gap_threshold=float(global_gap_factor) * spread,
        seed=seed,
    )
    local_anchor, local_target, local_near = _sample_local_pairs(
        flat_indices,
        mask,
        inverse_flat,
        requested=local_pairs,
        radius=local_radius,
        gap_threshold=float(local_gap_factor) * spread,
        seed=(seed + 1) % (2**64),
    )
    global_correct = _pair_correct(prediction_flat, inverse_flat, global_anchor, global_target)
    local_correct = _pair_correct(prediction_flat, inverse_flat, local_anchor, local_target)
    global_count = int(global_anchor.size)
    local_count = int(local_anchor.size)
    combined_count = global_count + local_count
    combined_correct = global_correct + local_correct
    return {
        "status": "ok" if combined_count > 0 else "failed",
        "reason": None if combined_count > 0 else "no_valid_pairs",
        "global_pairs": global_count,
        "global_correct": global_correct,
        "global_pair_accuracy": global_correct / global_count if global_count else None,
        "global_rejected_near_ties": global_near,
        "local_pairs": local_count,
        "local_correct": local_correct,
        "local_pair_accuracy": local_correct / local_count if local_count else None,
        "local_rejected_near_ties": local_near,
        "combined_pairs": combined_count,
        "combined_correct": combined_correct,
        "combined_pair_accuracy": combined_correct / combined_count if combined_count else None,
    }


def validation_record(
    sample_id: str,
    source: str,
    *,
    valid_pixels: int,
    valid_fraction: float,
    status: str,
    reason: str | None,
) -> dict[str, Any]:
    """Create the empty per-image record shape for a skipped or failed image.

    Args:
        sample_id: Validation sample identity.
        source: Source tag used for per-source aggregation.
        valid_pixels: Number of usable label pixels.
        valid_fraction: Fraction of the label grid that is usable.
        status: ``"ok"``, ``"skipped"`` or ``"failed"``.
        reason: Explicit failure or skip reason, or ``None``.

    Returns:
        A JSON-safe per-image validation record.
    """
    return {
        "sample_id": str(sample_id),
        "source": str(source),
        "status": str(status),
        "reason": reason,
        "valid_pixels": int(valid_pixels),
        "valid_fraction": float(valid_fraction),
        "dense": {},
        "ordinal": {},
    }


def score_validation_image(
    prediction: Any,
    target: Any,
    valid: Any,
    *,
    sample_id: str,
    source: str,
    seed: int,
    global_pairs: int,
    local_pairs: int,
    local_radius: int,
    global_gap_factor: float,
    local_gap_factor: float,
) -> dict[str, Any]:
    """Score one validation image with dense alignment and ordinal pair metrics.

    Args:
        prediction: Prediction upsampled to the teacher label grid.
        target: Teacher inverse-depth label map.
        valid: Boolean validity mask on the label grid.
        sample_id: Validation sample identity.
        source: Source tag for aggregation.
        seed: Deterministic pair-sampler seed.
        global_pairs: Requested global pair count.
        local_pairs: Requested local pair count.
        local_radius: Maximum local pair offset.
        global_gap_factor: Minimum global gap as a fraction of label std.
        local_gap_factor: Minimum local gap as a fraction of label std.

    Returns:
        A JSON-safe per-image record with dense metrics, ordinal pair metrics,
        validity counts and an explicit status/reason.
    """
    target_array = np.asarray(target, dtype=np.float64)
    valid_array = np.asarray(valid, dtype=bool)
    pixel_mask = valid_array & np.isfinite(target_array) & (target_array > 0)
    total = int(target_array.size) if target_array.ndim > 0 else 0
    valid_pixels = int(pixel_mask.sum())
    record = validation_record(
        sample_id,
        source,
        valid_pixels=valid_pixels,
        valid_fraction=valid_pixels / total if total else 0.0,
        status="ok",
        reason=None,
    )
    dense, dense_reason = inverse_dense_metrics(prediction, target_array, valid_array)
    if dense is None:
        record["status"] = "failed"
        record["reason"] = dense_reason or "alignment_failed"
        return record
    ordinal = ordinal_pair_metrics(
        prediction,
        target_array,
        valid_array,
        global_pairs=global_pairs,
        local_pairs=local_pairs,
        local_radius=local_radius,
        global_gap_factor=global_gap_factor,
        local_gap_factor=local_gap_factor,
        seed=seed,
    )
    if ordinal["status"] != "ok":
        record["status"] = "failed"
        record["reason"] = ordinal["reason"] or "ordinal_failed"
        return record
    record["dense"] = dense
    record["ordinal"] = ordinal
    return record


def summarize_validation_records(
    records: Sequence[Mapping[str, Any]], *, macro_min_images: int
) -> dict[str, Any]:
    """Aggregate per-image records into aggregate, per-source and macro summaries.

    Dense metrics are averaged over images with dense scores; ordinal accuracies
    are averaged over images with pair scores and counts are summed. Per-source
    means are unweighted averages across images; source-macro means average the
    per-source means of sources with at least ``macro_min_images`` dense-scored
    images and flag smaller sources as excluded.

    Args:
        records: Per-image validation records.
        macro_min_images: Minimum dense-scored images for macro inclusion.

    Returns:
        JSON-safe nested summary with aggregate, ordinal, macro and per-source blocks.
    """
    rows = list(records)
    dense = _dense_aggregate(rows)
    ordinal = _ordinal_aggregate(rows)
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for record in rows:
        grouped.setdefault(str(record.get("source", "root")), []).append(record)
    sources: dict[str, dict[str, Any]] = {}
    included: list[str] = []
    excluded: list[str] = []
    for source in sorted(grouped):
        group = grouped[source]
        source_dense = _dense_aggregate(group)
        source_ordinal = _ordinal_aggregate(group)
        images = int(source_dense["images"])
        include = images >= macro_min_images
        (included if include else excluded).append(source)
        sources[source] = {
            "visited": len(group),
            "images": images,
            "failures": sum(1 for record in group if record.get("status") == "failed"),
            "skipped": sum(1 for record in group if record.get("status") == "skipped"),
            "dense": {key: source_dense[key] for key in DENSE_KEYS},
            "ordinal": source_ordinal,
            "included_in_macro": include,
        }
    macro = _macro_average(sources, included)
    return {
        "visited": len(rows),
        "images": int(dense["images"]),
        "dense_images": int(dense["images"]),
        "failures": sum(1 for record in rows if record.get("status") == "failed"),
        "skipped": sum(1 for record in rows if record.get("status") == "skipped"),
        "dense": {key: dense[key] for key in DENSE_KEYS},
        "ordinal": ordinal,
        "macro": macro,
        "macro_sources": included,
        "excluded_sources": excluded,
        "sources": sources,
    }


def flatten_validation_diagnostics(summary: Mapping[str, Any]) -> dict[str, float]:
    """Flatten a validation summary into the finite numeric history diagnostics mapping.

    Args:
        summary: Summary returned by ``summarize_validation_records``.

    Returns:
        Flat diagnostic keys with only finite numeric values; missing metrics are
        omitted rather than written as NaN.
    """
    flat: dict[str, Any] = {
        "images": float(summary.get("images", 0.0)),
        "failures": float(summary.get("failures", 0.0)),
        "skipped": float(summary.get("skipped", 0.0)),
        "visited": float(summary.get("visited", 0.0)),
    }
    dense_raw = summary.get("dense")
    dense: Mapping[str, Any] = dense_raw if isinstance(dense_raw, Mapping) else {}
    for key in DENSE_KEYS:
        _copy_finite(flat, key, dense.get(key))
    macro_raw = summary.get("macro")
    macro: Mapping[str, Any] = macro_raw if isinstance(macro_raw, Mapping) else {}
    for key in DENSE_KEYS:
        _copy_finite(flat, f"{key}_macro", macro.get(key))
    ordinal_raw = summary.get("ordinal")
    ordinal: Mapping[str, Any] = ordinal_raw if isinstance(ordinal_raw, Mapping) else {}
    for key in ORDINAL_COUNT_KEYS:
        number = _metric_number(ordinal.get(key))
        if number is not None:
            flat[f"ordinal_{key}"] = number
    for key in ORDINAL_ACCURACY_KEYS:
        _copy_finite(flat, f"ordinal_{key}", ordinal.get(key))
        _copy_finite(flat, f"ordinal_{key}_macro", macro.get(key))
    ordinal_images = _metric_number(ordinal.get("images"))
    if ordinal_images is not None:
        flat["ordinal_images"] = ordinal_images
    result: dict[str, float] = {}
    for key, value in flat.items():
        number = _metric_number(value)
        if number is not None:
            result[key] = number
    return result


def _failed_ordinal(reason: str) -> dict[str, Any]:
    """Build a zero-count failed ordinal result with an explicit reason.

    Args:
        reason: Failure reason code.

    Returns:
        Ordinal result dictionary with zero counts and ``None`` accuracies.
    """
    return {
        "status": "failed",
        "reason": reason,
        "global_pairs": 0,
        "global_correct": 0,
        "global_pair_accuracy": None,
        "global_rejected_near_ties": 0,
        "local_pairs": 0,
        "local_correct": 0,
        "local_pair_accuracy": None,
        "local_rejected_near_ties": 0,
        "combined_pairs": 0,
        "combined_correct": 0,
        "combined_pair_accuracy": None,
    }


def _quantile_bins(values: NDArray[np.float64]) -> NDArray[np.int64]:
    """Assign each teacher value to one of 16 quantile bins.

    Args:
        values: Valid teacher inverse-depth values.

    Returns:
        Integer bin indices in ``[0, 15]``.
    """
    edges = np.quantile(values, np.linspace(0.0, 1.0, GLOBAL_BINS + 1)[1:-1])
    return np.searchsorted(edges, values, side="right").astype(np.int64)


def _sample_global_pairs(
    flat_values: NDArray[np.float64],
    flat_indices: NDArray[np.int64],
    bins: NDArray[np.int64],
    *,
    requested: int,
    min_bin_gap: int,
    gap_threshold: float,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], int]:
    """Sample deterministic global pairs with bin separation and teacher gap.

    Args:
        flat_values: Teacher values for valid pixels, row-major order.
        flat_indices: Flat square-mask indices of valid pixels.
        bins: Quantile bin index per valid pixel.
        requested: Number of pairs to accept.
        min_bin_gap: Minimum absolute bin-index separation.
        gap_threshold: Minimum absolute teacher gap.
        seed: Deterministic RNG seed.

    Returns:
        Anchor and target flat indices plus rejected near-tie count.
    """
    count = int(flat_indices.size)
    if requested <= 0 or count < 2:
        return _empty_indices(), _empty_indices(), 0
    rng = np.random.default_rng(seed)
    attempts = max(requested * 50, 4096)
    anchors: list[NDArray[np.int64]] = []
    targets: list[NDArray[np.int64]] = []
    near_ties = 0
    done = 0
    proposed = 0
    while done < requested and proposed < attempts:
        batch = min(2048, attempts - proposed)
        first = rng.integers(0, count, size=batch)
        second = rng.integers(0, count, size=batch)
        proposed += batch
        spatial = first != second
        if min_bin_gap > 0:
            spatial = spatial & (np.abs(bins[first] - bins[second]) >= min_bin_gap)
        gaps = np.abs(flat_values[first] - flat_values[second])
        accepted = spatial & (gaps > gap_threshold)
        near_ties += int(np.count_nonzero(spatial & ~(gaps > gap_threshold)))
        picks = np.flatnonzero(accepted)
        if picks.size:
            take = picks[: requested - done]
            anchors.append(flat_indices[first[take]])
            targets.append(flat_indices[second[take]])
            done += int(take.size)
    return _concat_indices(anchors), _concat_indices(targets), near_ties


def _sample_local_pairs(
    flat_indices: NDArray[np.int64],
    mask: NDArray[np.bool_],
    inverse_flat: NDArray[np.float64],
    *,
    requested: int,
    radius: int,
    gap_threshold: float,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], int]:
    """Sample deterministic nearby pairs inside the local offset radius.

    Args:
        flat_indices: Flat square-mask indices of valid pixels.
        mask: Boolean validity mask on the label grid.
        inverse_flat: Flattened teacher inverse-depth labels.
        requested: Number of pairs to accept.
        radius: Maximum ``max(|dr|, |dc|)`` offset.
        gap_threshold: Minimum absolute teacher gap.
        seed: Deterministic RNG seed.

    Returns:
        Anchor and target flat indices plus rejected near-tie count.
    """
    count = int(flat_indices.size)
    if requested <= 0 or count < 2 or radius < 1:
        return _empty_indices(), _empty_indices(), 0
    height, width = mask.shape
    mask_flat = mask.ravel()
    rng = np.random.default_rng(seed)
    attempts = max(requested * 50, 4096)
    anchors: list[NDArray[np.int64]] = []
    targets: list[NDArray[np.int64]] = []
    near_ties = 0
    done = 0
    proposed = 0
    while done < requested and proposed < attempts:
        batch = min(2048, attempts - proposed)
        anchor_choice = rng.integers(0, count, size=batch)
        dr = rng.integers(-radius, radius + 1, size=batch)
        dc = rng.integers(-radius, radius + 1, size=batch)
        proposed += batch
        anchor_flat = flat_indices[anchor_choice]
        anchor_row, anchor_col = np.divmod(anchor_flat, width)
        row_target = anchor_row + dr
        col_target = anchor_col + dc
        in_bounds = (row_target >= 0) & (row_target < height) & (col_target >= 0) & (col_target < width)
        spatial = in_bounds & ((dr != 0) | (dc != 0))
        safe_row = np.where(in_bounds, row_target, 0)
        safe_col = np.where(in_bounds, col_target, 0)
        target_flat = safe_row * width + safe_col
        spatial = spatial & mask_flat[target_flat]
        gaps = np.abs(inverse_flat[anchor_flat] - inverse_flat[target_flat])
        accepted = spatial & (gaps > gap_threshold)
        near_ties += int(np.count_nonzero(spatial & ~(gaps > gap_threshold)))
        picks = np.flatnonzero(accepted)
        if picks.size:
            take = picks[: requested - done]
            anchors.append(anchor_flat[take])
            targets.append(target_flat[take])
            done += int(take.size)
    return _concat_indices(anchors), _concat_indices(targets), near_ties


def _pair_correct(
    prediction_flat: NDArray[np.float64],
    inverse_flat: NDArray[np.float64],
    anchors: NDArray[np.int64],
    targets: NDArray[np.int64],
) -> int:
    """Count prediction orderings that agree strictly with the teacher ordering.

    Args:
        prediction_flat: Flattened prediction values.
        inverse_flat: Flattened teacher inverse-depth labels.
        anchors: Flat anchor indices.
        targets: Flat target indices.

    Returns:
        Number of correctly ordered pairs; prediction ties count as wrong.
    """
    if anchors.size == 0:
        return 0
    teacher_anchor_closer = inverse_flat[anchors] > inverse_flat[targets]
    prediction_anchor_closer = prediction_flat[anchors] > prediction_flat[targets]
    prediction_target_closer = prediction_flat[anchors] < prediction_flat[targets]
    correct = (teacher_anchor_closer & prediction_anchor_closer) | (
        ~teacher_anchor_closer & prediction_target_closer
    )
    return int(np.count_nonzero(correct))


def _empty_indices() -> NDArray[np.int64]:
    """Return an empty int64 index array."""
    return np.empty(0, dtype=np.int64)


def _concat_indices(parts: Sequence[NDArray[np.int64]]) -> NDArray[np.int64]:
    """Concatenate sampled index arrays.

    Args:
        parts: Per-batch index arrays.

    Returns:
        One int64 array, or an empty array when no pairs were accepted.
    """
    return np.concatenate(parts) if parts else _empty_indices()


def _dense_aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Average dense metrics over records that carry dense scores.

    Args:
        records: Validation records.

    Returns:
        ``images`` count plus the mean of each dense metric, ``None`` when no
        record carries a finite value for a metric.
    """
    counts: dict[str, int] = {key: 0 for key in DENSE_KEYS}
    totals: dict[str, float] = {key: 0.0 for key in DENSE_KEYS}
    images = 0
    for record in records:
        if record.get("status") != "ok":
            continue
        dense = record.get("dense")
        if not isinstance(dense, Mapping) or not dense:
            continue
        images += 1
        for key in DENSE_KEYS:
            number = _metric_number(dense.get(key))
            if number is not None:
                counts[key] += 1
                totals[key] += number
    result: dict[str, Any] = {"images": images}
    for key in DENSE_KEYS:
        result[key] = totals[key] / counts[key] if counts[key] else None
    return result


def _ordinal_aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Sum ordinal counts and average per-image ordinal accuracies.

    Args:
        records: Validation records.

    Returns:
        Count totals, per-image accuracy means and scored-image counts.
    """
    totals = {key: 0 for key in ORDINAL_COUNT_KEYS}
    acc_totals = {key: 0.0 for key in ORDINAL_ACCURACY_KEYS}
    acc_counts = {key: 0 for key in ORDINAL_ACCURACY_KEYS}
    images = 0
    for record in records:
        ordinal = record.get("ordinal")
        if not isinstance(ordinal, Mapping) or not ordinal:
            continue
        for key in ORDINAL_COUNT_KEYS:
            number = _metric_number(ordinal.get(key))
            if number is not None:
                totals[key] += int(number)
        for key in ORDINAL_ACCURACY_KEYS:
            number = _metric_number(ordinal.get(key))
            if number is not None:
                acc_totals[key] += number
                acc_counts[key] += 1
        if _finite_number(ordinal.get("combined_pair_accuracy")):
            images += 1
    result: dict[str, Any] = {key: totals[key] for key in ORDINAL_COUNT_KEYS}
    result["images"] = images
    for key in ORDINAL_ACCURACY_KEYS:
        result[key] = acc_totals[key] / acc_counts[key] if acc_counts[key] else None
    return result


def _macro_average(sources: Mapping[str, Mapping[str, Any]], included: Sequence[str]) -> dict[str, Any]:
    """Average per-source means across the included macro sources.

    Args:
        sources: Per-source summary blocks.
        included: Source names included in the macro average.

    Returns:
        Macro dense means and macro ordinal accuracy means; ``None`` when no
        included source provides a finite value for a metric.
    """
    result: dict[str, Any] = {}
    for key in DENSE_KEYS:
        values = [
            float(sources[source]["dense"][key])
            for source in included
            if _finite_number(sources[source]["dense"].get(key))
        ]
        result[key] = sum(values) / len(values) if values else None
    for key in ORDINAL_ACCURACY_KEYS:
        values = [
            float(sources[source]["ordinal"][key])
            for source in included
            if _finite_number(sources[source]["ordinal"].get(key))
        ]
        result[key] = sum(values) / len(values) if values else None
    return result


def _metric_number(value: Any) -> float | None:
    """Convert a finite numeric metric value to float, or return ``None``.

    Args:
        value: Candidate metric value.

    Returns:
        The finite float, or ``None`` for bools, non-numeric and non-finite values.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    number = float(value)
    return number if bool(np.isfinite(number)) else None


def _finite_number(value: Any) -> bool:
    """Return whether a value is a finite real number, excluding booleans.

    Args:
        value: Candidate metric value.

    Returns:
        ``True`` for finite ints and floats other than bools.
    """
    return _metric_number(value) is not None


def _copy_finite(target: dict[str, Any], key: str, value: Any) -> None:
    """Copy a finite numeric value into a mapping.

    Args:
        target: Mapping updated in place.
        key: Destination key.
        value: Candidate value.
    """
    number = _metric_number(value)
    if number is not None:
        target[key] = number
