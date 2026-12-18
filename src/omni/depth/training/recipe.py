"""Validated hyperparameters for adapting the transferred depth decoder.

Defaults intentionally match the documented ``da-adapt`` recipe: frozen RF-DETR
encoder, transferred Depth Anything V2 Small DPT, and inverse-depth labels from
the pinned DA3MONO-LARGE teacher. Hardware (device, precision, variant) is not
part of the recipe because it never changes the numerical objective.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal, cast

from omni.core.runtime import NATIVE_RESOLUTION

__all__ = ["NATIVE_RESOLUTION", "DepthRecipe"]

SCHEMA = 1
SELECTION_METRICS = frozenset({"val_loss", "val_abs_rel", "val_delta1", "val_abs_rel_macro"})


@dataclass(frozen=True)
class DepthRecipe:
    """JSON/YAML-safe training configuration.

    ``space`` selects where the scale-shift-invariant objective is applied.
    ``inverse`` matches Omni's stored labels and evaluator; ``depth`` converts both
    maps with a positive floor before alignment. They are different objectives, not
    interchangeable normalizations.
    """

    # Identity and run length.
    name: str = "da-adapt"
    epochs: int = 20
    batch_size: int = 4
    accumulation: int = 4
    workers: int = 2
    # Optimizer: adapter rate, preserved-decoder rate, schedule and EMA.
    lr: float = 2e-4
    lr_preserve: float = 4e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.05
    min_lr: float = 1e-6
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    # Input augmentation; `photometric` jitters only when enabled.
    seed: int = 42
    horizontal_flip: float = 0.5
    # Production training is full-frame by default; cropping is retained only so
    # earlier recipes and crop-baseline experiments can be reproduced explicitly.
    crop_prob: float = 0.0
    crop_scale: tuple[float, float] = (0.5, 1.0)
    crop_ratio: tuple[float, float] = (0.75, 1.33)
    photometric: bool = True
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.02
    # Loss terms. `ssi_trim` drops the largest residuals on pixelwise SSI only.
    # `gradient_weight` follows the Depth Anything V2 ratio of 1:2 against SSI.
    space: Literal["inverse", "depth"] = "inverse"
    ssi_trim: float = 0.2
    local_ssi_weight: float = 0.5
    local_ssi_patches: int = 8
    local_ssi_min_coverage: float = 0.5
    local_ssi_spread_floor: float = 0.05
    gradient_weight: float = 2.0
    gradient_scales: int = 4
    gradient_loss: Literal["l1", "huber", "charbonnier"] = "l1"
    gradient_huber_delta: float = 0.1
    gradient_trim: float = 0.0
    ranking_weight: float = 0.5
    ranking_pairs: int = 4096
    ranking_temperature: float = 0.3
    ranking_margin: float = 0.05
    ranking_local_fraction: float = 0.35
    ranking_global_fraction: float = 0.5
    ranking_hard_fraction: float = 0.0
    ranking_global_min_bin_gap: int = 4
    ranking_global_gap_factor: float = 0.05
    ranking_local_gap_factor: float = 0.02
    ranking_local_radius: int = 4
    stride_weight: float = 0.25
    order_penalty: float = 0.1
    negative_weight: float = 1.0
    sky_weight: float = 0.0
    sky_relative_depth: float = 0.25
    mask_erode_px: int = 0
    min_source_valid_fraction: float = 0.0
    # Staging and bookkeeping. `adapt_only_epochs` trains adapter projections only.
    # `selection_metric` picks the best epoch; non-loss metrics need diagnostics.
    # `val_diagnostics` is None for full validation, 0 to disable, or a smoke-test cap.
    adapt_only_epochs: int = 0
    patience: int = 5
    min_valid_pixels: int = 16
    val_diagnostics: int | None = None
    validation_macro_min_images: int = 100
    ordinal_global_pairs: int = 512
    ordinal_local_pairs: int = 512
    ordinal_local_radius: int = 4
    ordinal_global_gap_factor: float = 0.05
    ordinal_local_gap_factor: float = 0.02
    selection_guard_tolerance: float = 0.002
    selection_metric: Literal["val_loss", "val_abs_rel", "val_delta1", "val_abs_rel_macro"] = "val_abs_rel_macro"
    limit_samples: int | None = None
    limit_batches: int | None = None

    def __post_init__(self) -> None:
        self._validate_scalars()
        self._validate_training()
        self._validate_loss()
        self._validate_limits()

    def _validate_scalars(self) -> None:
        """Reject non-finite scalars, an empty name and out-of-range probabilities or spans.

        Raises:
            ValueError: If a scalar is non-finite or outside its documented interval.
        """
        numeric = (
            self.lr,
            self.lr_preserve,
            self.weight_decay,
            self.warmup_fraction,
            self.min_lr,
            self.grad_clip,
            self.ema_decay,
            self.horizontal_flip,
            self.crop_prob,
            self.brightness,
            self.contrast,
            self.saturation,
            self.hue,
            self.ssi_trim,
            self.local_ssi_weight,
            self.local_ssi_min_coverage,
            self.local_ssi_spread_floor,
            self.gradient_weight,
            self.gradient_huber_delta,
            self.gradient_trim,
            self.ranking_weight,
            self.ranking_temperature,
            self.ranking_margin,
            self.ranking_global_fraction,
            self.ranking_local_fraction,
            self.ranking_hard_fraction,
            self.ranking_global_gap_factor,
            self.ranking_local_gap_factor,
            self.stride_weight,
            self.order_penalty,
            self.sky_weight,
            self.sky_relative_depth,
            self.min_source_valid_fraction,
            self.ordinal_global_gap_factor,
            self.ordinal_local_gap_factor,
            self.selection_guard_tolerance,
            self.negative_weight,
        )
        if any(isinstance(value, bool) for value in numeric):
            raise ValueError("Recipe scalar values must be numeric, not booleans.")
        if not isinstance(self.photometric, bool):
            raise ValueError("photometric must be a boolean.")
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("Recipe scalar values must be finite.")
        for name in ("epochs", "batch_size", "accumulation", "workers", "adapt_only_epochs", "patience"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
        if isinstance(self.selection_guard_tolerance, bool):
            raise ValueError("selection_guard_tolerance must be numeric, not a boolean.")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Recipe name must be a non-empty string.")
        if not 0 <= self.warmup_fraction <= 0.5 or not 0 <= self.ema_decay < 1:
            raise ValueError("warmup_fraction must be in [0, 0.5] and ema_decay in [0, 1).")
        if not 0 <= self.horizontal_flip <= 1 or not 0 <= self.crop_prob <= 1:
            raise ValueError("horizontal_flip and crop_prob must be probabilities in [0, 1].")
        if (
            len(self.crop_scale) != 2
            or not all(math.isfinite(v) for v in self.crop_scale)
            or not 0 < self.crop_scale[0] <= self.crop_scale[1] <= 1
        ):
            raise ValueError("crop_scale must be (min, max) with 0 < min <= max <= 1.")
        if (
            len(self.crop_ratio) != 2
            or not all(math.isfinite(v) for v in self.crop_ratio)
            or not 0 < self.crop_ratio[0] <= self.crop_ratio[1]
        ):
            raise ValueError("crop_ratio must be (min, max) with 0 < min <= max.")
        if any(not 0 <= value <= 1 for value in (self.brightness, self.contrast, self.saturation, self.hue)):
            raise ValueError("Photometric spans must be in [0, 1].")

    def _validate_training(self) -> None:
        """Check run length, learning rates, decay and staging bounds.

        Raises:
            ValueError: If a count is not positive, ``min_lr`` is not below both peaks, or a bound is violated.
        """
        if self.epochs < 1 or self.batch_size < 1 or self.accumulation < 1 or self.workers < 0:
            raise ValueError("epochs, batch_size and accumulation must be positive; workers must be >= 0.")
        if not self.lr > 0 or not self.lr_preserve > 0 or not 0 <= self.min_lr < min(self.lr, self.lr_preserve):
            raise ValueError("Learning rates must be positive and min_lr below both peak rates.")
        if self.weight_decay < 0 or not self.grad_clip > 0:
            raise ValueError("weight_decay must be nonnegative and grad_clip positive.")
        if self.adapt_only_epochs < 0 or self.patience < 1:
            raise ValueError("adapt_only_epochs must be >= 0 and patience >= 1.")
        if self.selection_metric not in SELECTION_METRICS:
            raise ValueError(f"selection_metric must be one of {sorted(SELECTION_METRICS)}.")
        if self.selection_metric != "val_loss" and self.val_diagnostics == 0:
            raise ValueError(f"selection_metric {self.selection_metric!r} requires val_diagnostics to be enabled.")
        if self.val_diagnostics is not None and (
            isinstance(self.val_diagnostics, bool)
            or not isinstance(self.val_diagnostics, int)
            or self.val_diagnostics < 0
        ):
            raise ValueError("val_diagnostics must be None (full validation), 0 (disabled) or a positive cap.")
        if isinstance(self.validation_macro_min_images, bool) or self.validation_macro_min_images < 1:
            raise ValueError("validation_macro_min_images must be a positive integer.")
        if isinstance(self.selection_guard_tolerance, bool) or self.selection_guard_tolerance < 0:
            raise ValueError("selection_guard_tolerance must be nonnegative.")

    def _validate_loss(self) -> None:
        """Check the alignment space and delegate loss-field validation.

        Raises:
            ValueError: If a loss field is outside its documented range.
        """
        if self.space not in {"inverse", "depth"}:
            raise ValueError("space must be 'inverse' or 'depth'.")
        self._validate_loss_weights()
        self._validate_loss_shapes()
        self._validate_ranking_fields()
        self._validate_sky_and_masks()

    def _validate_loss_weights(self) -> None:
        """Reject negative loss weights and out-of-range trim fractions."""
        if not 0 <= self.ssi_trim < 0.9:
            raise ValueError("ssi_trim must be in [0, 0.9).")
        if any(
            value < 0
            for value in (
                self.gradient_weight,
                self.local_ssi_weight,
                self.ranking_weight,
                self.stride_weight,
                self.sky_weight,
            )
        ):
            raise ValueError("Loss weights must be nonnegative.")
        if self.order_penalty < 0:
            raise ValueError("order_penalty must be nonnegative.")
        if not math.isfinite(self.negative_weight) or self.negative_weight < 0:
            raise ValueError("negative_weight must be finite and nonnegative.")
        if not 0 <= self.gradient_trim < 0.9:
            raise ValueError("gradient_trim must be in [0, 0.9).")
        if self.gradient_huber_delta <= 0:
            raise ValueError("gradient_huber_delta must be positive.")
        if not 0 < self.local_ssi_min_coverage <= 1:
            raise ValueError("local_ssi_min_coverage must be in (0, 1].")
        if not 0 <= self.local_ssi_spread_floor <= 1:
            raise ValueError("local_ssi_spread_floor must be in [0, 1].")

    def _validate_loss_shapes(self) -> None:
        """Validate counts, mask options and gradient loss mode."""
        if isinstance(self.mask_erode_px, bool) or not isinstance(self.mask_erode_px, int) or self.mask_erode_px < 0:
            raise ValueError("mask_erode_px must be an integer >= 0.")
        for name in ("gradient_scales", "ranking_pairs", "min_valid_pixels"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
        if self.gradient_scales < 1 or self.ranking_pairs < 1 or not self.ranking_temperature > 0:
            raise ValueError("gradient_scales and ranking_pairs must be positive; ranking_temperature > 0.")
        for name in (
            "local_ssi_patches",
            "ranking_global_min_bin_gap",
            "ranking_local_radius",
            "ordinal_global_pairs",
            "ordinal_local_pairs",
            "ordinal_local_radius",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.gradient_loss not in {"l1", "huber", "charbonnier"}:
            raise ValueError("gradient_loss must be 'l1', 'huber' or 'charbonnier'.")

    def _validate_ranking_fields(self) -> None:
        """Validate ranking mixture fractions, gap factors and margin."""
        if self.ranking_margin < 0:
            raise ValueError("ranking_margin must be nonnegative.")
        fractions = (self.ranking_local_fraction, self.ranking_global_fraction, self.ranking_hard_fraction)
        if any(not 0 <= value <= 1 for value in fractions) or sum(fractions) > 1.0 + 1e-9:
            raise ValueError("ranking local/global/hard fractions must be in [0, 1] and sum to at most 1.")
        if self.ranking_global_gap_factor < 0 or self.ranking_local_gap_factor < 0:
            raise ValueError("ranking gap factors must be nonnegative.")
        if self.ordinal_global_gap_factor < 0 or self.ordinal_local_gap_factor < 0:
            raise ValueError("ordinal gap factors must be nonnegative.")

    def _validate_sky_and_masks(self) -> None:
        """Validate sky settings, source-coverage filter and pixel floor."""
        if not 0 < self.sky_relative_depth <= 1:
            raise ValueError("sky_relative_depth must be in (0, 1].")
        if not 0 <= self.min_source_valid_fraction < 1:
            raise ValueError("min_source_valid_fraction must be in [0, 1).")
        if self.min_valid_pixels < 16:
            raise ValueError("min_valid_pixels must be at least 16, matching the evaluator floor.")

    def _validate_limits(self) -> None:
        """Allow the sample and batch caps to be omitted but not set below one.

        Raises:
            ValueError: If a limit is present and not positive.
        """
        for name in ("limit_samples", "limit_batches"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer or omitted.")

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.accumulation

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["crop_scale"] = list(self.crop_scale)
        payload["crop_ratio"] = list(self.crop_ratio)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DepthRecipe:
        known = {item.name for item in fields(cls)}
        unknown = set(payload) - known
        if unknown:
            raise ValueError(f"Unknown recipe keys: {sorted(unknown)}.")
        values = asdict(cls())
        values.update(payload)
        for key in ("crop_scale", "crop_ratio"):
            raw = values[key]
            if not isinstance(raw, (list, tuple)) or len(raw) != 2:
                raise ValueError(f"{key} must be a 2-element sequence.")
            if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in raw):
                raise ValueError(f"{key} values must be numeric, not booleans.")
            values[key] = (float(raw[0]), float(raw[1]))
        try:
            return cls(**values)
        except TypeError as error:
            raise ValueError(f"Recipe field has an invalid type: {error}") from error

    @classmethod
    def from_yaml(cls, path: str | Path) -> DepthRecipe:
        import yaml  # type: ignore[import-untyped]

        payload = cast(dict[str, Any] | None, yaml.safe_load(Path(path).read_text()))
        if not isinstance(payload, dict):
            raise ValueError("Recipe YAML must be a mapping.")
        return cls.from_dict(payload)

    def replace(self, **changes: Any) -> DepthRecipe:
        values = self.to_dict()
        values.update(changes)
        return DepthRecipe.from_dict(values)
