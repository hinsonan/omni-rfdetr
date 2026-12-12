"""Depth adaptation losses aligned with Omni's positive-scale evaluator.

The primary term is a trimmed scale-shift-invariant L1 objective, plus multi-scale
gradient matching inspired by MiDaS / Depth Anything V2. A sampled ordinal term
uses teacher pseudo-labels only; DA-2K annotations are held out and never enter
this loss.

Every image is treated as one unit inside a batch, and images with fewer than
``min_valid_pixels`` valid pixels are skipped explicitly. The positive-scale
constraint mirrors evaluation: a reversed affine fit is penalized instead of
being silently accepted.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from omni.depth.training.recipe import DepthRecipe

EPS = 1e-6
ALIGNMENT_FLOOR = 1e-4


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
) -> LossResult:
    """Supervise upsampled maps and, when given, a lighter native-grid prediction.

    ``prediction``/``target`` are ``[B,H,W]`` (``[B,1,H,W]`` and ``[H,W]`` are also
    accepted). ``valid`` is boolean. ``native`` is the head's native-resolution
    prediction when it differs from the upsampled map; its target is bilinearly
    downsampled and only cells with fully valid area coverage are supervised.
    """
    prediction, target, valid, native = _prepare_inputs(prediction, target, valid, native)
    totals: list[Tensor] = []
    parts: dict[str, list[float]] = {}
    skipped = 0
    for index in range(prediction.shape[0]):
        image_loss = _image_loss(prediction[index], target[index], valid[index], recipe, native, index, generator)
        if image_loss is None:
            skipped += 1
            continue
        total, image_parts = image_loss
        totals.append(total)
        for key, value in image_parts.items():
            parts.setdefault(key, []).append(value)
    return _aggregate(totals, parts, skipped, prediction)


def _prepare_inputs(
    prediction: Tensor, target: Tensor, valid: Tensor, native: Tensor | None
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Coerce maps to ``[B,H,W]``, normalise the mask and check shapes agree.

    Args:
        prediction: Predicted map as ``[H,W]``, ``[B,H,W]`` or ``[B,1,H,W]``.
        target: Target map in the same layout as ``prediction``.
        valid: Boolean mask of supervised pixels; ``[H,W]`` is treated as one image.
        native: Optional native-resolution prediction batch, only reshaped here.

    Returns:
        ``prediction`` and ``target`` as ``[B,H,W]``.
        ``valid`` as a boolean ``[B,H,W]`` mask.
        ``native`` as ``[B,h,w]``, or ``None`` when it was not given.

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
    if native is not None:
        native = _maps(native)
        if native.shape[0] != prediction.shape[0]:
            raise ValueError("Native prediction batch does not match the upsampled batch.")
    return prediction, target, valid, native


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

    Returns:
        The attached total and detached component values, or ``None`` when the image has fewer than
        ``recipe.min_valid_pixels`` valid pixels.
    """
    terms = _image_terms(prediction, target, valid, recipe, generator)
    if terms is None:
        return None
    total = terms.total
    parts = dict(terms.parts)
    if native is not None and native.shape[-2:] != prediction.shape[-2:]:
        native_target, native_valid = _downsample(target, valid, (int(native.shape[-2]), int(native.shape[-1])))
        native_terms = _image_terms(
            native[index],
            native_target,
            native_valid,
            recipe,
            generator,
            include_ranking=False,
            include_penalty=False,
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
) -> ImageTerms | None:
    """Score one image with median-MAD SSI, multi-scale gradient and optional extra terms.

    Args:
        prediction: ``[H,W]`` prediction in ``recipe.space`` units.
        target: ``[H,W]`` target in the same space.
        valid: Boolean mask of supervised pixels.
        recipe: Term weights, trimming, temperature and pixel floor.
        generator: Random source for the sampled ordinal term.
        include_ranking: Whether to add the sampled ordinal term.
        include_penalty: Whether to add the positive-scale barrier.

    Returns:
        The attached total plus detached component values, or ``None`` when the image has fewer than
        ``recipe.min_valid_pixels`` valid pixels.
    """
    if recipe.mask_erode_px > 0:
        valid = _erode_mask(valid, recipe.mask_erode_px)
    if int(valid.sum()) < recipe.min_valid_pixels:
        return None
    inverse_prediction = prediction.float()
    prediction, target = _space(inverse_prediction, target.float(), recipe.space)
    pred_norm = _normalize_median_mad(prediction, valid)
    target_norm = _normalize_median_mad(target, valid)
    ssi = _trimmed_l1(pred_norm, target_norm, valid, recipe.ssi_trim, recipe.min_valid_pixels)
    gradient = _multiscale_gradient(pred_norm, target_norm, valid, recipe.gradient_scales)
    negative = (
        F.relu(-prediction)[valid].mean()
        if recipe.space == "inverse"
        else F.relu(EPS - inverse_prediction)[valid].mean()
    )
    terms: dict[str, Tensor] = {"ssi": ssi, "gradient": gradient, "negative": negative}
    total = ssi + recipe.gradient_weight * gradient + recipe.negative_weight * negative
    if include_penalty:
        _, variance, covariance, _, _ = _ols(prediction, target, valid)
        penalty = _alignment_penalty({"variance": variance, "covariance": covariance}, prediction, target, valid)
        terms["penalty"] = penalty
        total = total + recipe.order_penalty * penalty
    if include_ranking:
        ranking = _ranking(pred_norm, target_norm, valid, recipe, generator)
        terms["ranking"] = ranking
        total = total + recipe.ranking_weight * ranking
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


def _normalize_median_mad(values: Tensor, mask: Tensor) -> Tensor:
    """Normalize a map to zero median and unit mean absolute deviation on valid pixels.

    Args:
        values: ``[H,W]`` map to normalize.
        mask: Boolean valid pixels over which the median and MAD are computed.

    Returns:
        Differentiable affine-normalized ``[H,W]`` map.
    """
    masked = values[mask]
    shift = masked.median()
    # Floor the spread so a near-flat map cannot amplify its residual by orders
    # of magnitude; near-constant labels are explicitly possible.
    scale = (masked - shift).abs().mean().clamp_min(1e-2)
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
    if trim > 0:
        drop = int(residual.numel() * trim)
        keep_count = residual.numel() - drop
        if drop > 0 and keep_count >= min_pixels:
            return torch.topk(residual, keep_count, largest=False).values.mean()
    return residual.mean()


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


def _multiscale_gradient(aligned: Tensor, target: Tensor, mask: Tensor, scales: int) -> Tensor:
    """Average gradient L1 over a 2x pyramid, stopping once a side drops below 4.

    Args:
        aligned: Median-MAD normalized prediction.
        target: Median-MAD normalized reference map.
        mask: Boolean pixels valid at full resolution.
        scales: Maximum pyramid levels, including the full-resolution one.

    Returns:
        Mean over the scales that produced a term; zero when none did.
    """
    total = aligned.new_zeros(())
    used = 0
    prediction, reference, valid = aligned, target, mask
    for _ in range(scales):
        term = _gradient_l1(prediction, reference, valid)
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


def _gradient_l1(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor | None:
    """Compare horizontal and vertical finite differences on adjacent valid pixels.

    Args:
        prediction: ``[H,W]`` prediction.
        target: ``[H,W]`` reference.
        mask: Boolean valid pixels.

    Returns:
        Mean over the axes with at least 16 valid pairs, or ``None`` when neither has enough.
    """
    terms = []
    if prediction.shape[1] >= 2:
        horizontal = mask[:, 1:] & mask[:, :-1]
        if int(horizontal.sum()) >= 16:
            difference = (prediction[:, 1:] - prediction[:, :-1]) - (target[:, 1:] - target[:, :-1])
            terms.append(difference.abs()[horizontal].mean())
    if prediction.shape[0] >= 2:
        vertical = mask[1:, :] & mask[:-1, :]
        if int(vertical.sum()) >= 16:
            difference = (prediction[1:, :] - prediction[:-1, :]) - (target[1:, :] - target[:-1, :])
            terms.append(difference.abs()[vertical].mean())
    if not terms:
        return None
    return torch.stack(terms).mean()


def _ranking(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    recipe: DepthRecipe,
    generator: torch.Generator | None,
) -> Tensor:
    """Scale-normalized sampled ordering over pseudo-label pixels, not DA-2K pairs.

    Args:
        prediction: Median-MAD normalized ``[H,W]`` prediction.
        target: Median-MAD normalized teacher pseudo-labels; their sign defines each pair's order.
        valid: Boolean pixels eligible to be paired.
        recipe: Supplies the pair budget, the local-pair fraction and the temperature.
        generator: Random source for pair sampling; ``None`` uses the global RNG.

    Returns:
        Scalar softplus ranking loss, averaged over pairs whose target gap exceeds 1e-3 of the
        normalized target standard deviation; zero when fewer than two pixels are valid or no pair survives.
    """
    index = valid.nonzero(as_tuple=False)
    count = index.shape[0]
    if count < 2:
        return prediction.new_zeros(())
    pair_count = min(recipe.ranking_pairs, count * (count - 1) // 2)
    local_count = int(round(pair_count * recipe.ranking_local_fraction))
    uniform_count = pair_count - local_count
    left: list[Tensor] = []
    right: list[Tensor] = []
    if uniform_count:
        left_u, right_u = _uniform_pairs(index, count, uniform_count, generator)
        left.append(left_u)
        right.append(right_u)
    if local_count:
        left_l, right_l = _local_pairs(index, prediction, count, local_count, generator)
        left.append(left_l)
        right.append(right_l)
    if not left:
        return prediction.new_zeros(())
    left_index = torch.cat(left)
    right_index = torch.cat(right)
    if left_index.numel() == 0:
        return prediction.new_zeros(())
    left_points = index[left_index]
    right_points = index[right_index]
    prediction_gap = (
        prediction[left_points[:, 0], left_points[:, 1]] - prediction[right_points[:, 0], right_points[:, 1]]
    )
    target_gap = target[left_points[:, 0], left_points[:, 1]] - target[right_points[:, 0], right_points[:, 1]]
    target_scale = target[valid].std(unbiased=False).detach().clamp_min(EPS)
    sign = torch.sign(target_gap)
    keep = (sign != 0) & (target_gap.abs() > 1e-3 * target_scale)
    if not bool(keep.any()):
        return prediction.new_zeros(())
    return F.softplus(-sign[keep] * prediction_gap[keep] / (recipe.ranking_temperature * target_scale)).mean()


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
    first = torch.randint(0, count, (pair_count * 2,), device=device, generator=generator)
    second = torch.randint(0, count - 1, (pair_count * 2,), device=device, generator=generator)
    second = second + (second >= first)
    return first[0::2], second[0::2]


def _local_pairs(
    index: Tensor,
    prediction: Tensor,
    count: int,
    pair_count: int,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor]:
    """Draw pairs anchored on valid pixels and one of their 8 neighbours.

    Args:
        index: Valid pixel coordinates as ``[count,2]`` row/column positions.
        prediction: ``[H,W]`` map, used only for its height and width.
        count: Number of valid pixels.
        pair_count: Anchors to draw; fewer pairs survive when a neighbour is invalid.
        generator: Random source, shared with the rest of the loss.

    Returns:
        Positions into ``index`` for each anchor.
        Positions into ``index`` for each neighbouring valid pixel.
    """
    device = index.device
    base = torch.randint(0, count, (pair_count,), device=device, generator=generator)
    offsets = torch.tensor(
        [[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]],
        device=device,
    )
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
