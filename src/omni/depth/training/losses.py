"""Depth adaptation losses aligned with Omni's positive-scale evaluator.

The primary term is a trimmed scale-shift-invariant L1 objective, plus deterministic
local-patch SSI, multi-scale gradient matching inspired by MiDaS / Depth Anything V2
and an optional far-sky term. A sampled ordinal term uses a mixture of global
quantile-stratified, local-radius, hard and uniform pairs over teacher pseudo-labels
only; DA-2K annotations are held out and never enter this loss.

Every image is treated as one unit inside a batch, and images with fewer than
``min_valid_pixels`` valid pixels are skipped explicitly. The positive-scale
constraint mirrors evaluation: a reversed affine fit is penalized instead of
being silently accepted. When a sky mask is supplied, global median/MAD statistics
are computed on non-sky valid pixels so sky supervision never enters normalization.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from omni.depth.training.recipe import DepthRecipe

EPS = 1e-6
ALIGNMENT_FLOOR = 1e-4
CHARBONNIER_EPS = 1e-3
RANKING_BINS = 16
RANKING_NEAR_TIE = 1e-3
SKY_QUANTILE = 0.05


@dataclass(frozen=True)
class ImageTerms:
    """Per-image total loss and detached component values."""

    total: Tensor
    parts: dict[str, float]


@dataclass(frozen=True)
class LossResult:
    """Mean loss over supervised images; ``total`` is attached to ``prediction``."""

    total: Tensor
    supervised: int
    skipped: int
    parts: dict[str, float]


def adaptation_loss(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    recipe: DepthRecipe,
    *,
    native: Tensor | None = None,
    generator: torch.Generator | None = None,
    sky: Tensor | None = None,
) -> LossResult:
    """Supervise upsampled maps and, when given, a lighter native-grid prediction.

    ``prediction``/``target`` are ``[B,H,W]`` (``[B,1,H,W]`` and ``[H,W]`` are also
    accepted). ``valid`` is boolean. ``native`` is the head's native-resolution
    prediction when it differs from the upsampled map; its target is bilinearly
    downsampled and only cells with fully valid area coverage are supervised.
    ``sky`` is an optional boolean/float mask (nonzero marks sky) used only for the
    far-sky term when ``recipe.sky_weight > 0``; global median/MAD statistics always
    exclude sky pixels from ``valid`` when the mask is supplied.

    The total is ``ssi + local_ssi_weight*local_ssi + gradient_weight*gradient +
    negative_weight*negative + order_penalty*penalty + ranking_weight*ranking +
    sky_weight*sky`` plus ``stride_weight*native_terms.total``. The native term uses
    the same per-image terms as the upsampled map (including ``local_ssi`` and
    ``sky``) but excludes ranking and penalty.
    """
    prediction, target, valid, native, sky = _prepare_inputs(prediction, target, valid, native, sky)
    totals: list[Tensor] = []
    parts: dict[str, list[float]] = {}
    skipped = 0
    for index in range(prediction.shape[0]):
        image_loss = _image_loss(
            prediction[index],
            target[index],
            valid[index],
            recipe,
            native,
            index,
            generator,
            sky=sky[index] if sky is not None else None,
        )
        if image_loss is None:
            skipped += 1
            continue
        total, image_parts = image_loss
        totals.append(total)
        for key, value in image_parts.items():
            parts.setdefault(key, []).append(value)
    return _aggregate(totals, parts, skipped, prediction)


def _prepare_inputs(
    prediction: Tensor, target: Tensor, valid: Tensor, native: Tensor | None, sky: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
    """Coerce maps to ``[B,H,W]``, normalise the masks and check shapes agree.

    Args:
        prediction: Predicted map as ``[H,W]``, ``[B,H,W]`` or ``[B,1,H,W]``.
        target: Target map in the same layout as ``prediction``.
        valid: Boolean mask of supervised pixels; ``[H,W]`` is treated as one image.
        native: Optional native-resolution prediction batch, only reshaped here.
        sky: Optional boolean/float sky mask in any accepted map layout.

    Returns:
        ``prediction`` and ``target`` as ``[B,H,W]``.
        ``valid`` as a boolean ``[B,H,W]`` mask.
        ``native`` as ``[B,h,w]``, or ``None`` when it was not given.
        ``sky`` as a boolean ``[B,H,W]`` mask, or ``None`` when it was not given.

    Raises:
        ValueError: If the shapes disagree or the native batch size differs.
    """
    prediction = _maps(prediction)
    target = _maps(target)
    valid = valid.bool()
    if valid.ndim == 2:
        valid = valid.unsqueeze(0)
    if prediction.shape != target.shape or valid.shape != target.shape:
        raise ValueError("Prediction, target and mask must share [B,H,W] shape.")
    sky_mask = None
    if sky is not None:
        sky_mask = _maps(sky).bool()
        if sky_mask.shape != target.shape:
            raise ValueError("Sky mask must share the [B,H,W] shape of target.")
    if native is not None:
        native = _maps(native)
        if native.shape[0] != prediction.shape[0]:
            raise ValueError("Native prediction batch does not match the upsampled batch.")
    return prediction, target, valid, native, sky_mask


def _aggregate(totals: list[Tensor], parts: dict[str, list[float]], skipped: int, prediction: Tensor) -> LossResult:
    """Average per-image totals and component values into one batch result.

    Args:
        totals: Per-image total losses.
        parts: Per-image detached component values, keyed by term name.
        skipped: Images dropped for having too few valid pixels.
        prediction: Batch prediction, used only to attach a zero loss when nothing was supervised.

    Returns:
        Mean loss over the supervised images; ``total`` stays attached to ``prediction``.
    """
    if not totals:
        zero = prediction.float().sum() * 0
        return LossResult(zero, 0, skipped, {})
    stacked = torch.stack(totals)
    return LossResult(
        stacked.mean(),
        len(totals),
        skipped,
        {key: float(sum(values) / len(values)) for key, values in parts.items()},
    )


def _image_loss(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    recipe: DepthRecipe,
    native: Tensor | None,
    index: int,
    generator: torch.Generator | None,
    *,
    sky: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]] | None:
    """Combine one image's terms with the optional native-grid stride term.

    Args:
        prediction: Upsampled ``[H,W]`` prediction for this image.
        target: ``[H,W]`` target in inverse depth.
        valid: Boolean mask of supervised pixels.
        recipe: Loss weights, trimming and pixel floor.
        native: Full native-grid batch; only ``native[index]`` is used.
        index: Batch position of this image inside ``native``.
        generator: Random source for the sampled ordinal term.
        sky: Optional boolean sky mask for this image.

    Returns:
        The attached total and detached component values, or ``None`` when the image has fewer than
        ``recipe.min_valid_pixels`` valid pixels.
    """
    terms = _image_terms(prediction, target, valid, recipe, generator, sky=sky)
    if terms is None:
        return None
    total = terms.total
    parts = dict(terms.parts)
    if native is not None and native.shape[-2:] != prediction.shape[-2:]:
        size = (int(native.shape[-2]), int(native.shape[-1]))
        native_target, native_valid = _downsample(target, valid, size)
        native_sky = _downsample_sky(sky, size)
        native_terms = _image_terms(
            native[index],
            native_target,
            native_valid,
            recipe,
            generator,
            include_ranking=False,
            include_penalty=False,
            sky=native_sky,
        )
        if native_terms is not None:
            total = total + recipe.stride_weight * native_terms.total
            parts["native"] = float(native_terms.total.detach())
    return total, parts


def align_positive_scale(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    *,
    trim: float = 0.0,
    min_pixels: int = 16,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """Fit ``scale*prediction+shift`` to ``target`` with ``scale > 0``.

    The fit is detached, so it can be used for diagnostics without creating a
    gradient path. ``trim`` drops the largest residuals once and refits.
    """
    prediction = prediction.float()
    target = target.float()
    valid = valid.bool()
    if int(valid.sum()) < min_pixels:
        raise ValueError(f"At least {min_pixels} valid pixels are required for alignment.")
    aligned, kept, stats = _align(prediction, target, valid, trim, min_pixels)
    return aligned, kept, {key: float(value.detach()) for key, value in stats.items()}


def _image_terms(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    recipe: DepthRecipe,
    generator: torch.Generator | None,
    *,
    include_ranking: bool = True,
    include_penalty: bool = True,
    sky: Tensor | None = None,
) -> ImageTerms | None:
    """Score one image with global/local SSI, gradients, ranking, penalty and sky terms.

    Global median/MAD normalization uses ``valid & ~sky`` whenever ``sky`` is supplied,
    while SSI, local SSI, gradient, ranking and negative terms still evaluate on
    ``valid`` (real cached labels already exclude sky). The optional sky term compares
    the globally normalized prediction on sky pixels against a normalized far target.

    Args:
        prediction: ``[H,W]`` prediction in inverse-depth units.
        target: ``[H,W]`` target in inverse-depth units.
        valid: Boolean mask of supervised pixels.
        recipe: Term weights, trimming, temperature and pixel floor.
        generator: Random source for the sampled ordinal term.
        include_ranking: Whether to add the sampled ordinal term.
        include_penalty: Whether to add the positive-scale barrier.
        sky: Optional boolean mask of sky pixels.

    Returns:
        The attached total plus detached component values, or ``None`` when the image has fewer than
        ``recipe.min_valid_pixels`` valid (and non-sky) pixels.
    """
    raw_target = target.float()
    if recipe.mask_erode_px > 0:
        valid = _erode_mask(valid, recipe.mask_erode_px)
    if int(valid.sum()) < recipe.min_valid_pixels:
        return None
    norm_valid = valid & ~sky if sky is not None else valid
    if int(norm_valid.sum()) < recipe.min_valid_pixels:
        return None
    inverse_prediction = prediction.float()
    prediction_space, target_space = _space(inverse_prediction, raw_target, recipe.space)
    pred_norm = _normalize_median_mad(prediction_space, norm_valid)
    target_shift, target_scale = _median_mad(target_space, norm_valid)
    target_norm = (target_space - target_shift) / target_scale
    ssi = _trimmed_l1(pred_norm, target_norm, valid, recipe.ssi_trim, recipe.min_valid_pixels)
    local_ssi = _local_ssi(pred_norm, target_norm, valid, recipe, spread_mask=norm_valid)
    gradient = _multiscale_gradient(
        pred_norm,
        target_norm,
        valid,
        recipe.gradient_scales,
        loss_kind=recipe.gradient_loss,
        huber_delta=recipe.gradient_huber_delta,
        trim=recipe.gradient_trim,
        min_pixels=recipe.min_valid_pixels,
    )
    negative = (
        F.relu(-prediction_space)[valid].mean()
        if recipe.space == "inverse"
        else F.relu(EPS - inverse_prediction)[valid].mean()
    )
    terms: dict[str, Tensor] = {"ssi": ssi, "local_ssi": local_ssi, "gradient": gradient, "negative": negative}
    total = (
        ssi
        + recipe.local_ssi_weight * local_ssi
        + recipe.gradient_weight * gradient
        + recipe.negative_weight * negative
    )
    if include_penalty:
        _, variance, covariance, _, _ = _ols(prediction_space, target_space, valid)
        penalty = _alignment_penalty(
            {"variance": variance, "covariance": covariance}, prediction_space, target_space, valid
        )
        terms["penalty"] = penalty
        total = total + recipe.order_penalty * penalty
    if include_ranking:
        ranking = _ranking(pred_norm, target_norm, valid, recipe, generator)
        terms["ranking"] = ranking
        total = total + recipe.ranking_weight * ranking
    if sky is not None and recipe.sky_weight > 0:
        sky_term = _sky_loss(pred_norm, raw_target, target_shift, target_scale, sky, norm_valid, recipe)
        terms["sky"] = sky_term
        total = total + recipe.sky_weight * sky_term
    return ImageTerms(total, {key: float(value.detach()) for key, value in terms.items()})


def _erode_mask(valid: Tensor, radius: int) -> Tensor:
    """Shrink a validity mask by ``radius`` pixels away from every invalid pixel.

    Args:
        valid: Boolean ``[H,W]`` validity mask.
        radius: Erosion radius in pixels; a ``(2r+1)`` square structuring element.

    Returns:
        Boolean mask that is ``False`` within ``radius`` pixels of any invalid pixel.
    """
    invalid = (~valid).float()[None, None]
    grown = F.max_pool2d(invalid, kernel_size=2 * radius + 1, stride=1, padding=radius)[0, 0]
    return ~grown.bool()


def _median_mad(values: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Compute masked median and floored mean absolute deviation.

    Args:
        values: ``[H,W]`` map.
        mask: Boolean valid pixels over which the statistics are computed.

    Returns:
        Shift (median) and spread (mean absolute deviation clamped to at least ``1e-2``).
    """
    masked = values[mask]
    shift = masked.median()
    # Floor the spread so a near-flat map cannot amplify its residual by orders
    # of magnitude; near-constant labels are explicitly possible.
    scale = (masked - shift).abs().mean().clamp_min(1e-2)
    return shift, scale


def _normalize_median_mad(values: Tensor, mask: Tensor) -> Tensor:
    """Normalize a map to zero median and unit mean absolute deviation on valid pixels.

    Args:
        values: ``[H,W]`` map to normalize.
        mask: Boolean valid pixels over which the median and MAD are computed.

    Returns:
        Differentiable affine-normalized ``[H,W]`` map.
    """
    shift, scale = _median_mad(values, mask)
    return (values - shift) / scale


def _trimmed_l1(
    pred_norm: Tensor,
    target_norm: Tensor,
    valid: Tensor,
    trim: float,
    min_pixels: int,
) -> Tensor:
    """Compute mean L1 residual over valid pixels, optionally dropping the largest fraction.

    Args:
        pred_norm: Median-MAD normalized ``[H,W]`` prediction.
        target_norm: Median-MAD normalized ``[H,W]`` target.
        valid: Boolean valid pixel mask.
        trim: Fraction of largest residuals to drop; ``0`` keeps every valid pixel.
        min_pixels: Fewest valid pixels that must remain after trimming.

    Returns:
        Scalar mean trimmed L1 residual attached to ``pred_norm``.
    """
    residual = (pred_norm - target_norm).abs()[valid]
    return _trimmed_residual_mean(residual, trim, min_pixels)


def _trimmed_residual_mean(residual: Tensor, trim: float, min_pixels: int) -> Tensor:
    """Average residuals, optionally dropping the largest fraction while keeping ``min_pixels``.

    Args:
        residual: One-dimensional nonnegative residual values.
        trim: Fraction of largest residuals to drop; ``0`` keeps every value.
        min_pixels: Fewest values that must remain after trimming.

    Returns:
        Scalar mean of the kept residual values.
    """
    if trim > 0:
        drop = int(residual.numel() * trim)
        keep_count = residual.numel() - drop
        if drop > 0 and keep_count >= min_pixels:
            return torch.topk(residual, keep_count, largest=False).values.mean()
    return residual.mean()


def _patch_grid(height: int, width: int, patches: int) -> tuple[int, int]:
    """Choose a near-square deterministic patch grid with about ``patches`` tiles.

    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        patches: Target tile count.

    Returns:
        Positive ``(rows, columns)`` grid dimensions bounded by image height and width.
    """
    aspect = width / max(height, 1)
    columns = max(1, int(round((patches * aspect) ** 0.5)))
    rows = max(1, int(round(patches / columns)))
    return min(rows, height), min(columns, width)


def _local_ssi(
    pred_norm: Tensor, target_norm: Tensor, valid: Tensor, recipe: DepthRecipe, *, spread_mask: Tensor | None = None
) -> Tensor:
    """Compute deterministic per-patch scale-shift-invariant L1 on normalized maps.

    The image is split into a deterministic grid of about ``local_ssi_patches`` tiles.
    A tile is kept when its valid coverage is at least ``local_ssi_min_coverage`` and
    its target MAD reaches ``max(local_ssi_spread_floor * global_mad, EPS)``. Both maps
    are then median-MAD normalized inside the tile (prediction scale clamped to that
    floor) and compared with plain L1 over valid pixels, without local trimming.

    Args:
        pred_norm: Globally median-MAD normalized ``[H,W]`` prediction.
        target_norm: Globally median-MAD normalized ``[H,W]`` target.
        valid: Boolean valid pixel mask.
        recipe: Supplies patch count, coverage and spread floor.
        spread_mask: Mask supplying the global spread reference; defaults to ``valid``.

    Returns:
        Mean local-patch L1 over kept tiles, or zero when no tile qualifies.
    """
    reference_mask = valid if spread_mask is None else spread_mask
    masked = target_norm[reference_mask]
    global_mad = (
        (masked - masked.median()).abs().mean().detach() if masked.numel() else pred_norm.new_tensor(EPS)
    )
    floor = torch.clamp(recipe.local_ssi_spread_floor * global_mad, min=EPS)
    height, width = target_norm.shape
    rows, columns = _patch_grid(height, width, recipe.local_ssi_patches)
    total = pred_norm.new_zeros(())
    used = 0
    for row in range(rows):
        r0 = row * height // rows
        r1 = (row + 1) * height // rows
        if r1 <= r0:
            continue
        for column in range(columns):
            c0 = column * width // columns
            c1 = (column + 1) * width // columns
            if c1 <= c0:
                continue
            tile_valid = valid[r0:r1, c0:c1]
            count = int(tile_valid.sum())
            area = (r1 - r0) * (c1 - c0)
            if count < 2 or count / area < recipe.local_ssi_min_coverage:
                continue
            pred_tile = pred_norm[r0:r1, c0:c1]
            target_tile = target_norm[r0:r1, c0:c1]
            target_values = target_tile[tile_valid]
            target_shift = target_values.median()
            target_mad = (target_values - target_shift).abs().mean()
            if float(target_mad.detach()) < float(floor):
                continue
            pred_values = pred_tile[tile_valid]
            pred_shift = pred_values.median()
            pred_scale = (pred_values - pred_shift).abs().mean().clamp_min(floor)
            target_scale = target_mad.clamp_min(floor)
            pred_local = (pred_tile - pred_shift) / pred_scale
            target_local = (target_tile - target_shift) / target_scale
            total = total + (pred_local - target_local).abs()[tile_valid].mean()
            used += 1
    if used == 0:
        return pred_norm.new_zeros(())
    return total / used


def _space(prediction: Tensor, target: Tensor, space: str) -> tuple[Tensor, Tensor]:
    """Convert both maps consistently; the depth branch uses a positive floor.

    Args:
        prediction: Predicted inverse depth (1/metric depth, larger = nearer).
        target: Reference inverse depth, converted the same way as the prediction.
        space: Alignment space; ``"inverse"`` keeps the maps, ``"depth"`` converts both to metric meters.

    Returns:
        A tuple of:
            prediction: Prediction in the requested space.
            target: Reference in the requested space.

    Raises:
        ValueError: If ``space`` is neither ``"inverse"`` nor ``"depth"``.
    """
    if space == "inverse":
        return prediction, target
    if space != "depth":
        raise ValueError("space must be 'inverse' or 'depth'.")
    return 1.0 / prediction.clamp_min(EPS), 1.0 / target.clamp_min(EPS)


def _maps(value: Tensor) -> Tensor:
    """View a map as ``[B,H,W]``, accepting ``[H,W]``, ``[B,H,W]`` or ``[B,1,H,W]``.

    Args:
        value: Map to reshape.

    Returns:
        The map with a leading batch dimension and no channel axis.

    Raises:
        ValueError: If the rank or channel count is unsupported.
    """
    if value.ndim == 2:
        return value.unsqueeze(0)
    if value.ndim == 4 and value.shape[1] == 1:
        return value[:, 0]
    if value.ndim == 3:
        return value
    raise ValueError(f"Expected [H,W], [B,H,W] or [B,1,H,W], got {tuple(value.shape)}.")


def _align(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    trim: float,
    min_pixels: int,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Positive-scale centered OLS, optionally refit after dropping large residuals.

    The fit is refit once on the trimmed pixels, so the returned scale is not the raw OLS slope.
    Ties at the cutoff are retained in row-major order until the exact count is reached.

    Args:
        prediction: Prediction in the target's space, shaped ``[B,H,W]``.
        target: Reference values on the same grid.
        valid: Boolean pixels allowed into the fit.
        trim: Fraction of the largest residuals to drop; ``0`` disables trimming.
        min_pixels: Fewest pixels the fit and the trimmed mask must keep.

    Returns:
        A tuple of:
            aligned: Prediction after the affine fit, with the fitted scale and shift detached.
            kept: Boolean pixels surviving the trim; equal to ``valid`` when nothing is dropped.
            stats: ``scale`` (detached) plus the ``variance`` and ``covariance`` of the fit.
    """
    raw_scale, variance, covariance, mean_x, mean_y = _ols(prediction, target, valid)
    scale = raw_scale.clamp_min(ALIGNMENT_FLOOR)
    aligned = scale.detach() * prediction + (mean_y - scale * mean_x).detach()
    kept = valid
    if trim > 0:
        residual = (aligned - target).abs()
        values = residual[valid]
        drop = int(values.numel() * trim)
        if drop > 0 and values.numel() - drop >= min_pixels:
            threshold = torch.topk(values, drop, largest=True).values.min()
            below = valid & (residual < threshold)
            ties = valid & (residual == threshold)
            remaining = values.numel() - drop - int(below.sum())
            tie_order = ties.reshape(-1).cumsum(0).reshape_as(ties)
            kept = (below | (ties & (tie_order <= remaining))).detach()
            raw_scale, variance, covariance, mean_x, mean_y = _ols(prediction, target, kept)
            scale = raw_scale.clamp_min(ALIGNMENT_FLOOR)
            aligned = scale.detach() * prediction + (mean_y - scale * mean_x).detach()
    return (
        aligned,
        kept,
        {
            "scale": scale.detach(),
            "variance": variance,
            "covariance": covariance,
        },
    )


def _ols(prediction: Tensor, target: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Fit centered ordinary least squares on masked pixels only.

    Args:
        prediction: Prediction values, already in the target's space.
        target: Reference values.
        mask: Boolean pixels included in the fit.

    Returns:
        Unclamped slope ``covariance/variance``.
        Prediction variance.
        Prediction/target covariance.
        Masked prediction mean.
        Masked target mean.
    """
    x = prediction[mask]
    y = target[mask]
    mean_x, mean_y = x.mean(), y.mean()
    difference_x, difference_y = x - mean_x, y - mean_y
    variance = (difference_x * difference_x).mean()
    covariance = (difference_x * difference_y).mean()
    scale = covariance / variance.clamp_min(1e-8)
    return scale, variance, covariance, mean_x, mean_y


def _alignment_penalty(
    stats: dict[str, Tensor],
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
) -> Tensor:
    """One-sided correlation hinge and variance floor matching evaluator failure modes.

    Args:
        stats: Fit diagnostics carrying ``covariance`` and ``variance``.
        prediction: Unused; accepted so the signature matches the other loss terms.
        target: Reference values on the same grid, in the target's space.
        valid: Boolean pixels used for the reference standard deviation.

    Returns:
        A non-negative scalar: zero when correlation is at least ``0.1`` and variance
        exceeds ``1e-6``, otherwise a hinge on low/negative correlation plus a variance ramp.
    """
    target_std = target[valid].std(unbiased=False).detach().clamp_min(EPS)
    corr = stats["covariance"] / (stats["variance"].sqrt().clamp_min(EPS) * target_std)
    order = F.relu(0.1 - corr)
    degeneracy = F.relu(1e-6 - stats["variance"]) / 1e-6
    return order + degeneracy


def _multiscale_gradient(
    aligned: Tensor,
    target: Tensor,
    mask: Tensor,
    scales: int,
    *,
    loss_kind: str = "l1",
    huber_delta: float = 0.1,
    trim: float = 0.0,
    min_pixels: int = 16,
) -> Tensor:
    """Average a multi-scale gradient loss over a 2x pyramid, stopping below side 4.

    Args:
        aligned: Median-MAD normalized prediction.
        target: Median-MAD normalized reference map.
        mask: Boolean pixels valid at full resolution.
        scales: Maximum pyramid levels, including the full-resolution one.
        loss_kind: ``"l1"``, ``"huber"`` or ``"charbonnier"`` residual penalty.
        huber_delta: Quadratic-to-linear transition for ``"huber"``.
        trim: Fraction of largest gap residuals to drop per axis and pyramid level.
        min_pixels: Fewest adjacent valid pairs required per axis and axis values kept on trim.

    Returns:
        Mean over the scales that produced a term; zero when none did.
    """
    total = aligned.new_zeros(())
    used = 0
    prediction, reference, valid = aligned, target, mask
    for _ in range(scales):
        term = _gradient_l1(
            prediction,
            reference,
            valid,
            loss_kind=loss_kind,
            huber_delta=huber_delta,
            trim=trim,
            min_pixels=min_pixels,
        )
        if term is not None:
            total = total + term
            used += 1
        if min(prediction.shape) < 4:
            break
        prediction, reference, valid = _pool_level(prediction, reference, valid)
    return total / max(used, 1)


def _pool_level(prediction: Tensor, reference: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Halve one pyramid level with 2x2 averaging, keeping cells whose four pixels are all valid.

    Args:
        prediction: ``[H,W]`` prediction at the current level.
        reference: ``[H,W]`` reference at the current level.
        mask: Boolean valid pixels at the current level.

    Returns:
        Pooled prediction, pooled reference and the boolean mask of fully valid pooled cells.
    """
    pooled_prediction = F.avg_pool2d(prediction[None, None], kernel_size=2, stride=2)[0, 0]
    pooled_reference = F.avg_pool2d(reference[None, None], kernel_size=2, stride=2)[0, 0]
    pooled_valid = F.avg_pool2d(mask.float()[None, None], kernel_size=2, stride=2)[0, 0] == 1.0
    return pooled_prediction, pooled_reference, pooled_valid


def _gradient_l1(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    loss_kind: str = "l1",
    huber_delta: float = 0.1,
    trim: float = 0.0,
    min_pixels: int = 16,
) -> Tensor | None:
    """Compare horizontal and vertical finite differences on adjacent valid pixels.

    Trimming, when enabled, drops the largest fraction of each axis's gap residuals
    independently at the current pyramid level before averaging.

    Args:
        prediction: ``[H,W]`` prediction.
        target: ``[H,W]`` reference.
        mask: Boolean valid pixels.
        loss_kind: ``"l1"``, ``"huber"`` or ``"charbonnier"`` residual penalty.
        huber_delta: Quadratic-to-linear transition for ``"huber"``.
        trim: Fraction of largest residuals to drop per axis.
        min_pixels: Fewest adjacent valid pairs required per axis and values kept on trim.

    Returns:
        Mean over the axes with at least ``min_pixels`` valid pairs, or ``None`` when neither does.
    """
    terms = []
    if prediction.shape[1] >= 2:
        horizontal = mask[:, 1:] & mask[:, :-1]
        if int(horizontal.sum()) >= min_pixels:
            difference = (prediction[:, 1:] - prediction[:, :-1]) - (target[:, 1:] - target[:, :-1])
            residual = _gradient_residual(difference, loss_kind, huber_delta)
            terms.append(_trimmed_residual_mean(residual[horizontal], trim, min_pixels))
    if prediction.shape[0] >= 2:
        vertical = mask[1:, :] & mask[:-1, :]
        if int(vertical.sum()) >= min_pixels:
            difference = (prediction[1:, :] - prediction[:-1, :]) - (target[1:, :] - target[:-1, :])
            residual = _gradient_residual(difference, loss_kind, huber_delta)
            terms.append(_trimmed_residual_mean(residual[vertical], trim, min_pixels))
    if not terms:
        return None
    return torch.stack(terms).mean()


def _gradient_residual(difference: Tensor, loss_kind: str, huber_delta: float) -> Tensor:
    """Apply the selected pixelwise gradient penalty to finite-difference errors.

    Huber uses ``0.5*x^2/delta`` for ``|x| <= delta`` and ``|x| - 0.5*delta`` outside;
    Charbonnier uses ``sqrt(x^2 + eps^2) - eps`` with ``eps = 1e-3``.

    Args:
        difference: Prediction-minus-target finite differences.
        loss_kind: ``"l1"``, ``"huber"`` or ``"charbonnier"``.
        huber_delta: Positive Huber transition point.

    Returns:
        Nonnegative residual tensor with the same shape.

    Raises:
        ValueError: If ``loss_kind`` is not one of the supported names.
    """
    if loss_kind == "l1":
        return difference.abs()
    absolute = difference.abs()
    if loss_kind == "huber":
        delta = huber_delta
        return torch.where(absolute < delta, 0.5 * difference.square() / delta, absolute - 0.5 * delta)
    if loss_kind == "charbonnier":
        return torch.sqrt(difference.square() + CHARBONNIER_EPS * CHARBONNIER_EPS) - CHARBONNIER_EPS
    raise ValueError("gradient_loss must be 'l1', 'huber' or 'charbonnier'.")


def _ranking(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    recipe: DepthRecipe,
    generator: torch.Generator | None,
) -> Tensor:
    """Scale-normalized sampled ordering over pseudo-label pixels, not DA-2K pairs.

    The pair budget ``min(ranking_pairs, count*(count-1)//2)`` is split by the
    configured local, global, hard and uniform-remainder fractions. Global pairs
    cross teacher quantile bins separated by ``ranking_global_min_bin_gap``; local
    pairs stay within the Chebyshev radius; hard pairs select the worst detached
    predicted orderings from a gap-qualified random pool; the remainder is uniform.
    Every kept pair must clear its category's target-gap factor and the near-tie
    floor of ``1e-3`` of the normalized target standard deviation.

    Args:
        prediction: Median-MAD normalized ``[H,W]`` prediction.
        target: Median-MAD normalized teacher pseudo-labels; their sign defines each pair's order.
        valid: Boolean pixels eligible to be paired.
        recipe: Supplies pair budget, mixture fractions, gaps, margin, temperature and radius.
        generator: Random source for pair sampling; ``None`` uses the global RNG.

    Returns:
        Mean ``softplus((margin - sign*prediction_gap)/(temperature*target_scale))`` over
        surviving pairs, or zero when fewer than two pixels are valid or no pair survives.
    """
    index = valid.nonzero(as_tuple=False)
    count = index.shape[0]
    if count < 2:
        return prediction.new_zeros(())
    target_scale = target[valid].std(unbiased=False).detach().clamp_min(EPS)
    target_values = target[index[:, 0], index[:, 1]]
    prediction_values = prediction[index[:, 0], index[:, 1]]
    pair_count = min(recipe.ranking_pairs, count * (count - 1) // 2)
    remainder = max(
        0.0,
        1.0 - recipe.ranking_local_fraction - recipe.ranking_global_fraction - recipe.ranking_hard_fraction,
    )
    fractions = (
        recipe.ranking_local_fraction,
        recipe.ranking_global_fraction,
        recipe.ranking_hard_fraction,
        remainder,
    )
    local_count, global_count, hard_count, uniform_count = _split_pair_counts(pair_count, fractions)
    left: list[Tensor] = []
    right: list[Tensor] = []
    if global_count:
        left_g, right_g = _global_pairs(
            index,
            target_values,
            count,
            global_count * 4,
            recipe.ranking_global_min_bin_gap,
            recipe.ranking_global_gap_factor,
            target_scale,
            generator,
        )
        left.append(left_g[:global_count])
        right.append(right_g[:global_count])
    if local_count:
        left_l, right_l = _local_pairs(
            index, prediction, count, local_count * 2, generator, recipe.ranking_local_radius
        )
        left_l, right_l = _filter_ranked_pairs(
            left_l, right_l, target_values, recipe.ranking_local_gap_factor, target_scale
        )
        left.append(left_l[:local_count])
        right.append(right_l[:local_count])
    if hard_count:
        left_h, right_h = _hard_pairs(
            index,
            prediction_values,
            target_values,
            count,
            hard_count,
            target_scale,
            generator,
        )
        left.append(left_h)
        right.append(right_h)
    if uniform_count:
        left_u, right_u = _uniform_pairs(index, count, uniform_count * 2, generator)
        left_u, right_u = _filter_ranked_pairs(left_u, right_u, target_values, RANKING_NEAR_TIE, target_scale)
        left.append(left_u[:uniform_count])
        right.append(right_u[:uniform_count])
    if not left:
        return prediction.new_zeros(())
    left_index = torch.cat(left)
    right_index = torch.cat(right)
    if left_index.numel() == 0:
        return prediction.new_zeros(())
    prediction_gap = prediction_values[left_index] - prediction_values[right_index]
    target_gap = target_values[left_index] - target_values[right_index]
    sign = torch.sign(target_gap)
    keep = (
        torch.isfinite(target_gap)
        & (sign != 0)
        & (target_gap.abs() > RANKING_NEAR_TIE * target_scale)
    )
    if not bool(keep.any()):
        return prediction.new_zeros(())
    logits = (
        recipe.ranking_margin - sign[keep] * prediction_gap[keep]
    ) / (recipe.ranking_temperature * target_scale)
    return F.softplus(logits).mean()


def _split_pair_counts(
    pair_count: int, fractions: tuple[float, float, float, float]
) -> tuple[int, int, int, int]:
    """Allocate a pair budget across fraction categories with largest-remainder rounding.

    Args:
        pair_count: Total pairs to allocate.
        fractions: Four nonnegative fractions whose sum is at most one plus rounding slack.

    Returns:
        Integer pair counts for the four categories summing to ``pair_count``.
    """
    raw = [pair_count * fraction for fraction in fractions]
    counts = [int(value) for value in raw]
    remaining = pair_count - sum(counts)
    if remaining > 0:
        order = sorted(range(len(raw)), key=lambda position: raw[position] - counts[position], reverse=True)
        for position in order[:remaining]:
            counts[position] += 1
    return counts[0], counts[1], counts[2], counts[3]


def _quantile_bins(values: Tensor, bins: int = RANKING_BINS) -> Tensor:
    """Assign values to equal-count quantile bins from stable sorted ranks.

    Args:
        values: One-dimensional values over valid pixels.
        bins: Number of quantile bins.

    Returns:
        Long bin indices in ``[0, bins)`` in the same order as ``values``; ties take
        arbitrary adjacent ranks but the target-gap filter rejects near ties anyway.
    """
    count = values.shape[0]
    order = torch.argsort(values.detach(), stable=True)
    ranks = torch.empty(count, dtype=torch.long, device=values.device)
    ranks[order] = torch.arange(count, device=values.device)
    return (ranks * bins) // max(count, 1)


def _filter_ranked_pairs(
    left: Tensor,
    right: Tensor,
    target_values: Tensor,
    gap_factor: float,
    target_scale: Tensor,
) -> tuple[Tensor, Tensor]:
    """Keep pairs whose finite teacher gap clears both its factor and the near-tie floor.

    Args:
        left: Positions into ``target_values`` for the first pixel of each pair.
        right: Positions into ``target_values`` for the second pixel of each pair.
        target_values: Target value per valid pixel.
        gap_factor: Minimum gap as a fraction of ``target_scale``.
        target_scale: Normalized target standard deviation, clamped positive.

    Returns:
        Filtered left and right pair position tensors.
    """
    if left.numel() == 0:
        return left, right
    gap = target_values[left] - target_values[right]
    threshold = max(gap_factor, RANKING_NEAR_TIE) * target_scale
    keep = torch.isfinite(gap) & (gap.abs() > threshold)
    return left[keep], right[keep]


def _global_pairs(
    index: Tensor,
    target_values: Tensor,
    count: int,
    pair_count: int,
    min_bin_gap: int,
    gap_factor: float,
    target_scale: Tensor,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    """Sample quantile-stratified pairs separated by at least ``min_bin_gap`` bins.

    Args:
        index: Valid pixel coordinates; used for device and uniform draw helpers.
        target_values: Target value per valid pixel.
        count: Number of valid pixels.
        pair_count: Uniform candidate pairs to draw before filtering.
        min_bin_gap: Minimum absolute difference between teacher quantile bins.
        gap_factor: Minimum target gap as a fraction of ``target_scale``.
        target_scale: Normalized target standard deviation, clamped positive.
        generator: Random source, shared with the rest of the loss.

    Returns:
        Filtered positions into ``target_values`` for the first and second pixels.
    """
    left, right = _uniform_pairs(index, count, pair_count, generator)
    bins = _quantile_bins(target_values)
    bin_gap = (bins[left] - bins[right]).abs()
    gap = target_values[left] - target_values[right]
    threshold = max(gap_factor, RANKING_NEAR_TIE) * target_scale
    keep = (bin_gap >= min_bin_gap) & torch.isfinite(gap) & (gap.abs() > threshold)
    return left[keep], right[keep]


def _hard_pairs(
    index: Tensor,
    prediction_values: Tensor,
    target_values: Tensor,
    count: int,
    pair_count: int,
    target_scale: Tensor,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    """Select the worst detached predicted orderings from a gap-qualified random pool.

    Selection uses only the signed predicted gap against the teacher sign; it is
    detached so gradients flow through the chosen pairs' gaps in the ranking loss.

    Args:
        index: Valid pixel coordinates; used for device and uniform draw helpers.
        prediction_values: Normalized prediction value per valid pixel.
        target_values: Target value per valid pixel.
        count: Number of valid pixels.
        pair_count: Maximum hard pairs to keep.
        target_scale: Normalized target standard deviation, clamped positive.
        generator: Random source, shared with the rest of the loss.

    Returns:
        Up to ``pair_count`` positions into ``target_values`` for the first and second pixels.
    """
    if pair_count <= 0:
        empty = index.new_zeros(0)
        return empty, empty
    left, right = _uniform_pairs(index, count, pair_count * 4, generator)
    gap = target_values[left] - target_values[right]
    qualified = torch.isfinite(gap) & (gap.abs() > RANKING_NEAR_TIE * target_scale)
    left, right, gap = left[qualified], right[qualified], gap[qualified]
    if left.numel() == 0:
        empty = index.new_zeros(0)
        return empty, empty
    score = (torch.sign(gap) * (prediction_values[left] - prediction_values[right])).detach()
    if left.numel() > pair_count:
        selected = torch.topk(score, pair_count, largest=False).indices
        left, right = left[selected], right[selected]
    return left, right


def _uniform_pairs(
    index: Tensor, count: int, pair_count: int, generator: torch.Generator | None
) -> tuple[Tensor, Tensor]:
    """Draw uniformly random index pairs that never pair a pixel with itself.

    Args:
        index: Valid pixel coordinates; only its device is used.
        count: Number of valid pixels.
        pair_count: Pairs to draw.
        generator: Random source, shared with the rest of the loss.

    Returns:
        Positions into ``index`` for the first pixel of each pair.
        Positions into ``index`` for the second pixel of each pair.
    """
    device = index.device
    first = torch.randint(0, count, (pair_count,), device=device, generator=generator)
    second = torch.randint(0, count - 1, (pair_count,), device=device, generator=generator)
    second = second + (second >= first)
    return first, second


def _local_pairs(
    index: Tensor,
    prediction: Tensor,
    count: int,
    pair_count: int,
    generator: torch.Generator | None,
    radius: int = 1,
) -> tuple[Tensor, Tensor]:
    """Draw pairs anchored on valid pixels and one neighbour within Chebyshev ``radius``.

    Args:
        index: Valid pixel coordinates as ``[count,2]`` row/column positions.
        prediction: ``[H,W]`` map, used only for its height and width.
        count: Number of valid pixels.
        pair_count: Anchors to draw; fewer pairs survive when a neighbour is invalid.
        generator: Random source, shared with the rest of the loss.
        radius: Maximum absolute row/column offset; ``1`` preserves the 8-neighbour draw order.

    Returns:
        Positions into ``index`` for each anchor.
        Positions into ``index`` for each neighbouring valid pixel.
    """
    device = index.device
    base = torch.randint(0, count, (pair_count,), device=device, generator=generator)
    offsets = _neighbour_offsets(max(radius, 1), device)
    choice = torch.randint(0, offsets.shape[0], (pair_count,), device=device, generator=generator)
    candidate = index[base] + offsets[choice]
    height, width = prediction.shape
    in_bounds = (candidate[:, 0] >= 0) & (candidate[:, 0] < height) & (candidate[:, 1] >= 0) & (candidate[:, 1] < width)
    rows = candidate[:, 0].clamp(0, height - 1)
    columns = candidate[:, 1].clamp(0, width - 1)
    lookup = torch.full((height * width,), -1, dtype=torch.long, device=device)
    lookup[index[:, 0] * width + index[:, 1]] = torch.arange(count, device=device)
    neighbours = lookup[rows * width + columns]
    keep = in_bounds & (neighbours >= 0)
    return base[keep], neighbours[keep]


_OFFSET_CACHE: dict[tuple[int, torch.device], Tensor] = {}


def _neighbour_offsets(radius: int, device: torch.device) -> Tensor:
    """Enumerate nonzero square-neighbour offsets up to ``radius`` in a stable order.

    Args:
        radius: Positive Chebyshev radius.
        device: Device for the offset tensor.

    Returns:
        Long ``[N,2]`` tensor of row/column offsets; radius one keeps the legacy 8-neighbour order.
    """
    key = (radius, device)
    cached = _OFFSET_CACHE.get(key)
    if cached is not None:
        return cached
    if radius == 1:
        tensor = torch.tensor(
            [[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]],
            dtype=torch.long,
            device=device,
        )
    else:
        offsets = [
            [row, column]
            for row in range(-radius, radius + 1)
            for column in range(-radius, radius + 1)
            if row != 0 or column != 0
        ]
        tensor = torch.tensor(offsets, dtype=torch.long, device=device)
    _OFFSET_CACHE[key] = tensor
    return tensor


def _sky_target(target: Tensor, valid: Tensor, recipe: DepthRecipe) -> Tensor:
    """Map a smooth far-sky inverse-depth reference into the configured loss space.

    The reference is the low ``SKY_QUANTILE`` of valid inverse-depth targets scaled by
    ``recipe.sky_relative_depth``, clamped positive, then converted like other targets.

    Args:
        target: Raw ``[H,W]`` inverse-depth target before space conversion.
        valid: Boolean non-sky valid pixels supplying the far quantile.
        recipe: Supplies ``sky_relative_depth`` and the alignment ``space``.

    Returns:
        Scalar sky target value in ``recipe.space`` units.
    """
    far = torch.quantile(target[valid].detach(), SKY_QUANTILE).clamp_min(EPS)
    inverse = far * recipe.sky_relative_depth
    if recipe.space == "depth":
        return 1.0 / inverse.clamp_min(EPS)
    return inverse


def _sky_loss(
    pred_norm: Tensor,
    raw_target: Tensor,
    target_shift: Tensor,
    target_scale: Tensor,
    sky: Tensor,
    valid: Tensor,
    recipe: DepthRecipe,
) -> Tensor:
    """Supervise sky pixels against a far target in the same normalized space as global SSI.

    Args:
        pred_norm: Globally median-MAD normalized ``[H,W]`` prediction.
        raw_target: Raw ``[H,W]`` inverse-depth target.
        target_shift: Global target median computed on non-sky valid pixels.
        target_scale: Global target MAD computed on non-sky valid pixels.
        sky: Boolean sky mask.
        valid: Boolean non-sky valid mask.
        recipe: Supplies sky-relative depth and space.

    Returns:
        Smooth-L1 loss between normalized prediction and normalized sky target on sky
        pixels, or zero when the sky mask is empty.
    """
    values = pred_norm[sky]
    if values.numel() == 0:
        return pred_norm.new_zeros(())
    sky_value = _sky_target(raw_target, valid, recipe)
    normalized = (sky_value - target_shift.detach()) / target_scale.detach()
    reference = torch.broadcast_to(normalized.to(values), tuple(values.shape))
    return F.smooth_l1_loss(values, reference, reduction="mean")


def _downsample_sky(sky: Tensor | None, size: tuple[int, int]) -> Tensor | None:
    """Pool a sky mask to a coarser grid, keeping cells mostly covered by sky.

    Args:
        sky: Optional boolean ``[H,W]`` sky mask.
        size: Output ``(height, width)``.

    Returns:
        Boolean pooled sky mask, or ``None`` when ``sky`` was ``None``.
    """
    if sky is None:
        return None
    pooled = F.interpolate(sky.float()[None, None], size=size, mode="area")[0, 0]
    return pooled > 0.5


def _downsample(target: Tensor, valid: Tensor, size: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """Bilinear inverse-depth resize; supervise only cells covered entirely by valid pixels.

    Args:
        target: Inverse-depth map, shaped ``[H,W]``; invalid entries are zeroed before pooling.
        valid: Boolean pixels of the source map.
        size: Output ``(height, width)``.

    Returns:
        A tuple of:
            target: Resized inverse depth, zero where the mask is False.
            valid: Boolean cells with complete area coverage and a finite positive interpolated value.
    """
    invalid_source = (~valid).float()[None, None]
    invalid = F.adaptive_max_pool2d(invalid_source, output_size=size)[0, 0]
    sampled_invalid = F.interpolate(invalid_source, size=size, mode="bilinear", align_corners=False)[0, 0]
    weights = F.interpolate(valid.float()[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
    masked_target = torch.where(valid, target, torch.zeros_like(target))
    pooled = F.interpolate(masked_target[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
    inverse = pooled / weights.clamp_min(EPS)
    mask = (invalid == 0) & (sampled_invalid == 0) & torch.isfinite(inverse) & (inverse > 0)
    return torch.where(mask, inverse, torch.zeros_like(inverse)), mask
