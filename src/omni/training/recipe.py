"""Depth-adaptation recipe.

Defaults are the ``da-adapt`` loop: a frozen RF-DETR encoder, a transferred
Depth Anything V2 Small DPT, and DA3MONO-LARGE inverse-depth labels. The loss
matches MiDaS / Depth Anything (trimmed scale-shift invariant L1 plus
multi-scale gradient matching) and Omni's positive-scale affine evaluator.
A sampled teacher-label ordinal term is a noncanonical extension, not DA-2K
supervision. See ``docs/modules.md``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

NATIVE_RESOLUTION = {
    "seg-nano": 312,
    "seg-small": 384,
    "seg-medium": 432,
    "seg-large": 504,
    "seg-xlarge": 624,
    "seg-2xlarge": 768,
}


@dataclass
class DepthRecipe:
    """JSON-safe hyperparameters. Hardware choices (device, precision) stay outside."""

    name: str = "da-adapt"
    epochs: int = 20
    batch_size: int = 4
    accumulation: int = 4
    workers: int = 2
    lr: float = 1e-4
    lr_preserve: float = 5e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.05
    min_lr: float = 1e-6
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    seed: int = 42
    horizontal_flip: float = 0.5
    photometric: bool = True
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.02
    ssi_trim: float = 0.2
    gradient_weight: float = 0.5
    gradient_scales: int = 4
    ranking_weight: float = 0.1
    ranking_pairs: int = 2048
    ranking_temperature: float = 1.0
    stride_weight: float = 0.25
    order_penalty: float = 0.1
    adapt_only_epochs: int = 1
    patience: int = 5
    min_valid_pixels: int = 16
    limit_samples: int | None = None
    limit_batches: int | None = None

    def __post_init__(self) -> None:
        numeric = (
            self.lr,
            self.lr_preserve,
            self.weight_decay,
            self.warmup_fraction,
            self.min_lr,
            self.grad_clip,
            self.ema_decay,
            self.horizontal_flip,
            self.brightness,
            self.contrast,
            self.saturation,
            self.hue,
            self.ssi_trim,
            self.gradient_weight,
            self.ranking_weight,
            self.ranking_temperature,
            self.stride_weight,
            self.order_penalty,
        )
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("Recipe scalar values must be finite.")
        if self.epochs < 1 or self.batch_size < 1 or self.accumulation < 1 or self.workers < 0:
            raise ValueError("epochs, batch_size and accumulation must be positive; workers must be >= 0.")
        if not self.lr > 0 or not self.lr_preserve > 0 or not 0 <= self.min_lr < min(self.lr, self.lr_preserve):
            raise ValueError("Learning rates must be positive and min_lr must be below both peak rates.")
        if self.weight_decay < 0 or not self.grad_clip > 0:
            raise ValueError("weight_decay must be nonnegative and grad_clip positive.")
        if not 0 <= self.warmup_fraction <= 0.5 or not 0 <= self.ema_decay < 1:
            raise ValueError("warmup_fraction must be in [0, 0.5] and ema_decay in [0, 1).")
        if not 0 <= self.horizontal_flip <= 1:
            raise ValueError("horizontal_flip must be a probability in [0, 1].")
        spans = (self.brightness, self.contrast, self.saturation, self.hue)
        if any(not 0 <= value <= 1 for value in spans):
            raise ValueError("Photometric spans must be in [0, 1].")
        if not 0 <= self.ssi_trim < 0.9:
            raise ValueError("ssi_trim must be in [0, 0.9).")
        weights = (self.gradient_weight, self.ranking_weight, self.stride_weight, self.order_penalty)
        if any(value < 0 for value in weights) or self.gradient_scales < 1 or self.ranking_pairs < 1:
            raise ValueError("Loss weights must be nonnegative; gradient scales and ranking pairs must be positive.")
        if not self.ranking_temperature > 0 or self.adapt_only_epochs < 0 or self.patience < 1:
            raise ValueError("ranking_temperature and patience must be positive; adapt_only_epochs must be >= 0.")
        if self.min_valid_pixels < 16:
            raise ValueError("min_valid_pixels must be at least 16, matching the evaluator's alignment floor.")
        for name in ("limit_samples", "limit_batches"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be positive or omitted.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DepthRecipe:
        known = {item.name for item in fields(cls)}
        unknown = set(payload) - known
        if unknown:
            raise ValueError(f"Unknown recipe keys: {sorted(unknown)}.")
        values = asdict(cls())
        values.update(payload)
        return cls(**values)

    @classmethod
    def from_yaml(cls, path: str | Path) -> DepthRecipe:
        import yaml

        payload = yaml.safe_load(Path(path).read_text())
        if not isinstance(payload, dict):
            raise ValueError("Recipe YAML must be a mapping.")
        return cls.from_dict(payload)
