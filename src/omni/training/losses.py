"""DA-style depth losses aligned with Omni's positive-scale evaluator.

The primary term is trimmed scale-shift invariant L1 on inverse depth, plus
multi-scale gradient matching (MiDaS / Depth Anything V2). A scale-normalized
ordinal term samples the teacher pseudo-labels; it is an Omni extension, not
DA-2K pair supervision. Negative alignment scale is not a free lunch: evaluation
rejects it, so the residual is fit with a positive scale and a penalty. Constant
maps get a covariance push toward the target's shape.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from omni.training.recipe import DepthRecipe


@dataclass(frozen=True)
class LossResult:
    """Mean loss over supervised images. ``total`` is connected to ``prediction``."""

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
    ranking_generator: torch.Generator | None = None,
) -> LossResult:
    """Supervise an upsampled inverse-depth map, plus a lighter native-grid term.

    ``prediction`` and ``target`` are ``[B,H,W]``. ``valid`` is boolean. ``native``
    is the stride-4 head output when it differs from ``prediction``. Images with
    fewer than ``min_valid_pixels`` are skipped, matching the evaluator's floor.
    """
    prediction = _maps(prediction)
    target = _maps(target)
    valid = valid.bool()
    if valid.ndim == 2:
        valid = valid.unsqueeze(0)
    if native is not None:
        native = _maps(native)
    if prediction.shape != target.shape or valid.shape != target.shape:
        raise ValueError("Prediction, target and mask must share [B,H,W] shape.")
    if native is not None and native.shape[0] != prediction.shape[0]:
        raise ValueError("Native prediction batch does not match the upsampled batch.")
    totals = []
    parts: dict[str, list[float]] = {}
    skipped = 0
    for index in range(prediction.shape[0]):
        image = _image_loss(
            prediction[index], target[index], valid[index], recipe, ranking_generator=ranking_generator
        )
        if image is None:
            skipped += 1
            continue
        if native is not None and native.shape[-2:] != prediction.shape[-2:]:
            native_target, native_valid = _downsample(target[index], valid[index], native.shape[-2:])
            extra = _image_loss(
                native[index], native_target, native_valid, recipe, ranking_generator=ranking_generator
            )
            if extra is not None:
                image = image + recipe.stride_weight * extra
        totals.append(image)
        parts.setdefault("total", []).append(float(image.detach()))
    if not totals:
        zero = prediction.float().sum() * 0
        return LossResult(zero, 0, skipped, {"total": 0.0})
    stacked = torch.stack(totals)
    return LossResult(stacked.mean(), len(totals), skipped, {"total": float(stacked.detach().mean())})


def _maps(value: Tensor) -> Tensor:
    if value.ndim == 2:
        return value.unsqueeze(0)
    if value.ndim == 4 and value.shape[1] == 1:
        return value[:, 0]
    if value.ndim == 3:
        return value
    raise ValueError(f"Expected [H,W], [B,H,W] or [B,1,H,W] inverse depth, got {tuple(value.shape)}.")


def _image_loss(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    recipe: DepthRecipe,
    *,
    ranking_generator: torch.Generator | None = None,
) -> Tensor | None:
    if int(valid.sum()) < recipe.min_valid_pixels:
        return None
    prediction = prediction.float()
    target = target.float()
    negative = F.relu(-prediction).mean()
    scale, var, cov, aligned, kept = _align(prediction, target, valid, recipe.ssi_trim, recipe.min_valid_pixels)
    residual = (aligned - target).abs()
    ssi = residual[kept].mean()
    gradient = _multiscale_gradient(aligned, target, valid, recipe.gradient_scales)
    ranking = _ranking(
        prediction,
        target,
        valid,
        recipe.ranking_pairs,
        recipe.ranking_temperature,
        ranking_generator,
    )
    target_std = target[valid].std().detach().clamp_min(1e-6)
    correlation = F.softplus(-cov / (target_std * (var.detach().sqrt() + 1e-3)))
    # tanh saturates a reversed fit so a huge negative scale cannot explode the step.
    order = F.relu(-torch.tanh(scale))
    degeneracy = F.relu(1e-6 - var) / 1e-6
    return (
        ssi
        + recipe.gradient_weight * gradient
        + recipe.ranking_weight * ranking
        + recipe.order_penalty * (order + degeneracy + correlation)
        + negative
    )


def _align(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    trim: float,
    min_pixels: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Positive-scale centered OLS, refit after dropping the largest residuals."""
    scale, var, cov, mean_x, mean_y = _ols(prediction, target, valid)
    positive = scale.clamp_min(1e-4)
    aligned = positive.detach() * prediction + (mean_y - positive * mean_x).detach()
    kept = valid
    if trim > 0:
        residual = (aligned - target).abs()
        values = residual[valid]
        drop = int(values.numel() * trim)
        if drop > 0 and values.numel() - drop >= min_pixels:
            threshold = values.topk(drop).values.min()
            candidate = valid & (residual < threshold)
            if int(candidate.sum()) >= min_pixels:
                kept = candidate.detach()
                scale, var, cov, mean_x, mean_y = _ols(prediction, target, kept)
                positive = scale.clamp_min(1e-4)
                aligned = positive.detach() * prediction + (mean_y - positive * mean_x).detach()
    return scale, var, cov, aligned, kept


def _ols(prediction: Tensor, target: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    x = prediction[mask]
    y = target[mask]
    mean_x, mean_y = x.mean(), y.mean()
    dx, dy = x - mean_x, y - mean_y
    var = (dx * dx).mean()
    cov = (dx * dy).mean()
    scale = cov / var.clamp_min(1e-8)
    return scale, var, cov, mean_x, mean_y


def _multiscale_gradient(aligned: Tensor, target: Tensor, valid: Tensor, scales: int) -> Tensor:
    total = aligned.new_zeros(())
    used = 0
    pred, tgt, mask = aligned, target, valid
    for _ in range(scales):
        term = _gradient_l1(pred, tgt, mask)
        if term is not None:
            total = total + term
            used += 1
        if min(pred.shape) < 4:
            break
        pred = F.avg_pool2d(pred[None, None], 2, 2)[0, 0]
        tgt = F.avg_pool2d(tgt[None, None], 2, 2)[0, 0]
        mask = F.avg_pool2d(mask.float()[None, None], 2, 2)[0, 0] > 0.999
    if used == 0:
        return aligned.new_zeros(())
    return total / used


def _gradient_l1(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor | None:
    terms = []
    if prediction.shape[1] >= 2:
        horizontal = mask[:, 1:] & mask[:, :-1]
        if int(horizontal.sum()) >= 16:
            diff = (prediction[:, 1:] - prediction[:, :-1]) - (target[:, 1:] - target[:, :-1])
            terms.append(diff.abs()[horizontal].mean())
    if prediction.shape[0] >= 2:
        vertical = mask[1:, :] & mask[:-1, :]
        if int(vertical.sum()) >= 16:
            diff = (prediction[1:, :] - prediction[:-1, :]) - (target[1:, :] - target[:-1, :])
            terms.append(diff.abs()[vertical].mean())
    if not terms:
        return None
    return torch.stack(terms).mean()


def _ranking(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    pairs: int,
    temperature: float,
    generator: torch.Generator | None,
) -> Tensor:
    """Scale-normalized sampled order; correct large separations approach zero, not -inf."""
    index = mask.nonzero(as_tuple=False)
    if index.shape[0] < 2:
        return prediction.new_zeros(())
    count = min(pairs, index.shape[0] * (index.shape[0] - 1))
    choice = torch.randint(0, index.shape[0], (count, 2), device=index.device, generator=generator)
    choice = choice[choice[:, 0] != choice[:, 1]]
    if choice.numel() == 0:
        return prediction.new_zeros(())
    left, right = index[choice[:, 0]], index[choice[:, 1]]
    pred_gap = prediction[left[:, 0], left[:, 1]] - prediction[right[:, 0], right[:, 1]]
    target_gap = target[left[:, 0], left[:, 1]] - target[right[:, 0], right[:, 1]]
    sign = torch.sign(target_gap)
    keep = sign != 0
    if not bool(keep.any()):
        return prediction.new_zeros(())
    target_scale = target[mask].std().detach().clamp_min(1e-6)
    return F.softplus(-sign[keep] * pred_gap[keep] / (temperature * target_scale)).mean()


def _downsample(target: Tensor, valid: Tensor, size: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """Match collection loading: bilinear area weights, keep only fully valid cells."""
    weights = F.interpolate(valid.float()[None, None], size, mode="bilinear", align_corners=False)[0, 0]
    pooled = F.interpolate((target * valid.float())[None, None], size, mode="bilinear", align_corners=False)[0, 0]
    inverse = pooled / weights.clamp_min(1e-6)
    mask = (weights > 0.999) & torch.isfinite(inverse) & (inverse > 0)
    return torch.where(mask, inverse, torch.zeros_like(inverse)), mask
