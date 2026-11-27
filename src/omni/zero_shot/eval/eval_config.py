"""Frozen configuration for zero-shot and few-shot detection evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class ZeroShotEvalConfig:
    """Fully resolved ``omni eval detect`` flags.

    Built once by the CLI so no evaluation module sees an ``argparse`` object.
    ``dataset``, ``checkpoint``, ``output`` and ``base_weights`` are absolute
    paths after ``omni.zero_shot.eval.eval._validated_config`` has resolved them.

    ``mode`` selects the protocol: ``zsd`` scores novel images with a novel text
    bank, ``fsod`` delegates to the few-shot evaluator, and ``standard`` scores
    base images with the base text bank. ``alpha`` blends text and visual scores
    only when both banks are supplied.
    """

    root: Path
    dataset: Path
    checkpoint: Path
    output: Path
    mode: str = "zsd"
    variant: str = "seg-nano"
    base_weights: Path | None = None
    device: str = "auto"
    precision: str = "auto"
    template: str | None = None
    generalized: bool = False
    base_bias: float = 0.0
    alpha: float = 0.5
    shots: tuple[int, ...] | None = None
    support_aggregate: str = "per_image"
    visual_space: Literal["siglip2", "raw"] = "siglip2"
    threshold: float = 0.001
    nms_iou: float = 0.5
    top_k: int = 100
    previews: int = 24
    limit_samples: int | None = None
    dry_run: bool = False
