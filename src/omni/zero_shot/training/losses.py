"""Sigmoid focal alignment between adapted regions and frozen text vectors.

No softmax and no per-class bias: a bias would change cross-class ranking and
would have to be replicated at inference, while the learned scale alone does not.
Ignore targets (``-1``) contribute nothing and are excluded from both counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

__all__ = ["LossResult", "focal_alignment_loss", "prototype_alignment_loss"]

#: Probabilities are clamped away from 0 and 1 before taking powers.
_EPS = 1e-6


@dataclass(frozen=True)
class LossResult:
    """Focal loss value and the positive/negative target counts behind it."""

    loss: Tensor
    positives: int
    negatives: int


def focal_alignment_loss(
    logits: Tensor,
    target: Tensor,
    *,
    alpha: float = 0.25,
    gamma: float = 2.0,
    logit_bias: Tensor | float = 0.0,
    normalizer: float | None = None,
) -> LossResult:
    """Return sigmoid focal loss over query/class logits.

    Positives use ``alpha * (1-p)^gamma * -log(p)``; background entries use
    ``(1-alpha) * p^gamma * -log(1-p)``. The sum is divided by ``normalizer``
    when provided, otherwise ``max(1, positives)``, so images without a matched
    query avoid a gradient spike. All arithmetic is float32 and uses
    ``logsigmoid`` so large logits cannot overflow.

    Args:
        logits: Query/class scores of any shape ending in the class axis.
        target: Same shape as ``logits``; ``1`` positive, ``0`` background,
            ``-1`` ignore.
        alpha: Positive-class weight in ``[0, 1]``.
        gamma: Focusing exponent, nonnegative.
        logit_bias: Optional scalar bias added to ``logits`` before sigmoid.
        normalizer: Optional positive divisor replacing ``max(1, positives)``.

    Returns:
        The normalized loss plus the number of positive and background entries.

    Raises:
        ValueError: If shapes differ or ``alpha``/``gamma``/``normalizer`` are
            out of range.
    """
    if logits.shape != target.shape:
        raise ValueError("logits and target must have the same shape.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1].")
    if gamma < 0:
        raise ValueError("gamma must be nonnegative.")
    if normalizer is not None and (not math.isfinite(normalizer) or normalizer <= 0):
        raise ValueError("normalizer must be finite and positive.")
    bias = logit_bias.float() if isinstance(logit_bias, Tensor) else float(logit_bias)
    labels = target.float()
    positive = labels == 1.0
    negative = labels == 0.0
    active = positive | negative
    positives = int(positive.sum())
    negatives = int(negative.sum())
    denom = float(normalizer) if normalizer is not None else float(max(1, positives))
    if not (positives or negatives):
        zero = (logits.float() + bias).sum() * 0.0
        return LossResult(zero / denom, 0, 0)
    active_values = logits.float()[active] + bias
    active_pos = positive[active]
    log_p = F.logsigmoid(active_values)
    log_not_p = F.logsigmoid(-active_values)
    p = log_p.exp().clamp(min=_EPS, max=1.0 - _EPS)
    not_p = log_not_p.exp().clamp(min=_EPS, max=1.0 - _EPS)
    positive_loss = alpha * not_p.pow(gamma) * -log_p
    negative_loss = (1.0 - alpha) * p.pow(gamma) * -log_not_p
    total = torch.where(active_pos, positive_loss, negative_loss).sum()
    return LossResult(total / denom, positives, negatives)


def prototype_alignment_loss(*args: Any, **kwargs: Any) -> LossResult:
    """Raise until episodic prototype training is implemented.

    The signature is intentionally permissive so phase 10 can add arguments
    without changing the trainer's call site.

    Raises:
        NotImplementedError: Always; set ``proto_weight=0`` for text-only runs.
    """
    raise NotImplementedError("Episodic prototype alignment is not implemented; set proto_weight=0.")
