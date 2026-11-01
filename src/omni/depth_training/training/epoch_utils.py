"""Small epoch helpers shared by training and validation passes."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn
from tqdm.auto import tqdm  # type: ignore[import-untyped]

from omni.depth_training.core.diagnostics import DiagnosticSample
from omni.depth_training.training.recipe import DepthRecipe


@dataclass(frozen=True)
class BatchPlan:
    """Deterministic epoch shape: samples, batches per epoch, optimizer steps total."""

    samples: int
    batches: int
    steps: int


@dataclass
class EpochSummary:
    """Per-image mean loss plus supervision counts for one epoch."""

    loss: float
    images: int
    skipped: int
    loss_parts: dict[str, float]
    samples: list[DiagnosticSample] = field(default_factory=list)


def plan_epoch(data: Any, recipe: DepthRecipe, epochs: int = 1) -> BatchPlan:
    """Count samples, batches and optimizer steps without touching the data."""
    samples = _data_length(data)
    if recipe.limit_samples is not None:
        samples = min(samples, recipe.limit_samples)
    batches = math.ceil(samples / recipe.batch_size)
    if recipe.limit_batches is not None:
        batches = min(batches, recipe.limit_batches)
    steps_per_epoch = math.ceil(max(batches, 1) / recipe.accumulation)
    return BatchPlan(samples=samples, batches=batches, steps=max(1, steps_per_epoch * max(epochs, 1)))


def _data_length(data: Any) -> int:
    return len(data)


def _progress(
    loader: Iterable[list[dict[str, Any]]], data: Any, recipe: DepthRecipe, epoch: int, *, train: bool
) -> Any:
    return tqdm(
        loader,
        total=plan_epoch(data, recipe).batches,
        desc=f"{'train' if train else 'validation'} {epoch + 1}/{recipe.epochs}",
        unit="batch",
        dynamic_ncols=True,
        leave=False,
    )


def _set_postfix(progress: Any, total_loss: float, total_images: int, skipped: int) -> None:
    progress.set_postfix(
        loss=f"{total_loss / total_images:.4f}" if total_images else "n/a",
        supervised=total_images,
        skipped=skipped,
        refresh=False,
    )


def _summarize(
    total_loss: float,
    total_images: int,
    skipped: int,
    part_totals: dict[str, float],
    samples: list[DiagnosticSample],
) -> EpochSummary:
    if total_images == 0:
        return EpochSummary(float("nan"), 0, skipped, {}, samples)
    return EpochSummary(
        total_loss / total_images,
        total_images,
        skipped,
        {key: value / total_images for key, value in part_totals.items()},
        samples,
    )


def _require_finite(value: Tensor, label: str) -> None:
    if not torch.isfinite(value):
        raise ValueError(f"Non-finite {label}; refusing to continue.")


def set_base_eval(model: nn.Module) -> None:
    """Keep the frozen base in eval mode (BatchNorm/dropout off) every epoch."""
    base = getattr(model, "base", None)
    if isinstance(base, nn.Module):
        base.eval()

