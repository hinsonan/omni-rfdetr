"""Sigmoid focal alignment: ordering, ignore masking and target counts."""

from __future__ import annotations

import pytest
import torch

from omni.zero_shot.training.losses import (
    focal_alignment_loss,
    prototype_alignment_loss,
)


def test_aligned_logits_score_lower_than_reversed() -> None:
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    aligned = torch.tensor([[5.0, -5.0], [-5.0, 5.0], [-5.0, -5.0]])
    assert float(focal_alignment_loss(aligned, target).loss) < float(focal_alignment_loss(-aligned, target).loss)


def test_loss_decreases_as_logits_grow_more_confident() -> None:
    target = torch.tensor([[1.0, 0.0]])
    weak = focal_alignment_loss(torch.tensor([[0.5, -0.5]]), target)
    strong = focal_alignment_loss(torch.tensor([[4.0, -4.0]]), target)
    assert float(strong.loss) < float(weak.loss)


def test_ignore_entries_contribute_nothing_and_counts_exclude_them() -> None:
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    first = focal_alignment_loss(torch.tensor([[5.0, -5.0], [-5.0, 5.0], [-5.0, -5.0]]), target)
    second = focal_alignment_loss(torch.tensor([[5.0, -5.0], [-5.0, 5.0], [50.0, 50.0]]), target)
    torch.testing.assert_close(first.loss, second.loss)
    assert first.positives == 2
    assert first.negatives == 2
    partial = focal_alignment_loss(torch.zeros(2, 3), torch.tensor([[1.0, 0.0, -1.0], [0.0, -1.0, -1.0]]))
    assert partial.positives == 1
    assert partial.negatives == 2


@pytest.mark.parametrize(
    ("logits", "target", "kwargs"),
    [
        (torch.zeros(2, 3), torch.zeros(2, 2), {}),
        (torch.zeros(1, 1), torch.zeros(1, 1), {"alpha": 1.5}),
        (torch.zeros(1, 1), torch.zeros(1, 1), {"gamma": -1.0}),
    ],
)
def test_rejects_mismatched_shapes_and_bad_parameters(logits: torch.Tensor, target: torch.Tensor, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        focal_alignment_loss(logits, target, **kwargs)


def test_prototype_stub_is_explicit() -> None:
    with pytest.raises(NotImplementedError):
        prototype_alignment_loss()


def test_logit_bias_shifts_logits_and_receives_gradient() -> None:
    logits = torch.zeros(2, 2)
    target = torch.zeros(2, 2)
    bias = torch.tensor(-4.6, requires_grad=True)
    unbiased = focal_alignment_loss(logits, target)
    biased = focal_alignment_loss(logits, target, logit_bias=bias)
    assert float(biased.loss.detach()) < float(unbiased.loss)
    biased.loss.backward()
    assert bias.grad is not None
    assert float(bias.grad) > 0.0


def test_normalizer_prevents_empty_positive_loss_spike() -> None:
    logits = torch.zeros(4, 2)
    target = torch.zeros(4, 2)
    unscaled = focal_alignment_loss(logits, target)
    normalized = focal_alignment_loss(logits, target, normalizer=10.0)
    torch.testing.assert_close(normalized.loss, unscaled.loss / 10.0)
    with pytest.raises(ValueError):
        focal_alignment_loss(logits, target, normalizer=0.0)
