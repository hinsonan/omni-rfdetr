"""Validated hyperparameters for the open-vocabulary detection adapter.

Defaults match the documented ``zsd-adapt`` recipe: frozen RF-DETR base, a
trainable ``PromptHead.adapter`` projected into the frozen SigLIP 2 text space,
and a learned log-temperature. Hardware (device, precision, variant) is not part
of the recipe because it never changes the numerical objective.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from omni.zero_shot.core.text import DEFAULT_TEMPLATES

__all__ = ["ZeroShotHead", "ZeroShotRecipe", "load_recipe", "logit_scale_parameter"]

SCHEMA = 1


@dataclass(frozen=True)
class ZeroShotRecipe:
    """JSON/YAML-safe zero-shot adaptation configuration.

    ``match_iou`` and ``ignore_iou`` define the Hungarian query assignment band.
    ``proto_weight`` is reserved for episodic prototype training and must stay
    zero until that phase is implemented.
    """

    # Identity and run length.
    name: str = "zsd-adapt"
    epochs: int = 10
    batch_size: int = 8
    accumulation: int = 1
    workers: int = 2
    # Optimizer, schedule and EMA.
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_fraction: float = 0.05
    min_lr: float = 1e-6
    ema_decay: float = 0.99
    seed: int = 42
    # Text and matching.
    template: str = "a photo of a {class}"
    templates: tuple[str, ...] = DEFAULT_TEMPLATES
    use_synonyms: bool = False
    match_iou: float = 0.5
    ignore_iou: float = 0.3
    # Focal alignment and OVD regularization.
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    logit_bias_init: float = -4.6
    federated_negatives: int | None = None
    max_logit_scale: float | None = None
    mixup_weight: float = 0.0
    mixup_alpha: float = 0.4
    # Prompt-head improvements (query gating and query-to-text cross-attention).
    prompt_head_improvements: bool = True
    # Optional ZSD-only decoder adapters.
    decoder_adapter: bool = False
    decoder_adapter_kind: str = "residual"
    decoder_adapter_rank: int = 64
    decoder_adapter_sites: str = "layer"
    decoder_adapter_layers: str = "all"
    # Validation, selection and optional episodes.
    val_fraction: float = 0.1
    patience: int = 3
    proto_weight: float = 0.0
    ways: int = 8
    shots: int = 5
    limit_samples: int | None = None
    limit_batches: int | None = None

    def __post_init__(self) -> None:
        self._validate_scalars()
        self._validate_training()
        self._validate_matching()
        self._validate_limits()

    def _validate_scalars(self) -> None:
        """Reject non-finite scalars, an empty name or a template without a placeholder.

        Raises:
            ValueError: If a scalar is non-finite, the name is empty, or the
                template lacks ``{class}``.
        """
        numeric = (
            self.lr,
            self.weight_decay,
            self.warmup_fraction,
            self.min_lr,
            self.ema_decay,
            self.match_iou,
            self.ignore_iou,
            self.focal_alpha,
            self.focal_gamma,
            self.logit_bias_init,
            self.mixup_weight,
            self.mixup_alpha,
            self.val_fraction,
            self.proto_weight,
        )
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("Recipe scalar values must be finite.")
        if self.max_logit_scale is not None and (not math.isfinite(self.max_logit_scale) or self.max_logit_scale <= 0):
            raise ValueError("max_logit_scale must be finite and positive when set.")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Recipe name must be a non-empty string.")
        if not isinstance(self.template, str) or "{class}" not in self.template:
            raise ValueError("Recipe template must be a string containing {class}.")
        if (
            not isinstance(self.templates, tuple)
            or not self.templates
            or any(not isinstance(value, str) or "{class}" not in value for value in self.templates)
        ):
            raise ValueError("Recipe templates must be a non-empty sequence of strings containing {class}.")

    def _validate_training(self) -> None:
        """Check run length, learning rates, schedule, EMA and episode bounds.

        Raises:
            ValueError: If a count is not positive, a rate is out of range, or a
                probability lies outside its documented interval.
        """
        if self.epochs < 1 or self.batch_size < 1 or self.accumulation < 1 or self.workers < 0:
            raise ValueError("epochs, batch_size and accumulation must be positive; workers must be >= 0.")
        if not self.lr > 0 or not 0 <= self.min_lr < self.lr:
            raise ValueError("lr must be positive and min_lr must lie in [0, lr).")
        if not 0 < self.warmup_fraction < 1:
            raise ValueError("warmup_fraction must be in (0, 1).")
        if self.weight_decay < 0 or not 0 <= self.ema_decay < 1:
            raise ValueError("weight_decay must be nonnegative and ema_decay in [0, 1).")
        if not 0 <= self.val_fraction < 1:
            raise ValueError("val_fraction must lie in [0, 1).")
        if self.patience < 1 or self.ways < 1 or self.shots < 1:
            raise ValueError("patience, ways and shots must be positive.")
        if self.proto_weight < 0:
            raise ValueError("proto_weight must be nonnegative.")

    def _validate_matching(self) -> None:
        """Check the assignment band and focal parameters.

        Raises:
            ValueError: If IoU thresholds are unordered or focal parameters are
                outside their documented ranges.
        """
        if not 0 <= self.ignore_iou <= self.match_iou <= 1:
            raise ValueError("Require 0 <= ignore_iou <= match_iou <= 1.")
        if not 0 <= self.focal_alpha <= 1 or self.focal_gamma < 0:
            raise ValueError("focal_alpha must lie in [0, 1] and focal_gamma must be nonnegative.")
        if self.federated_negatives is not None and self.federated_negatives < 1:
            raise ValueError("federated_negatives must be positive or omitted.")
        if self.mixup_weight < 0 or self.mixup_alpha <= 0:
            raise ValueError("mixup_weight must be nonnegative and mixup_alpha must be positive.")
        if not isinstance(self.prompt_head_improvements, bool):
            raise ValueError("prompt_head_improvements must be a boolean.")
        if self.decoder_adapter_rank < 1:
            raise ValueError("decoder_adapter_rank must be positive.")
        if self.decoder_adapter_kind not in {"residual", "lora"}:
            raise ValueError("decoder_adapter_kind must be 'residual' or 'lora'.")
        if not isinstance(self.decoder_adapter_sites, str) or not isinstance(self.decoder_adapter_layers, str):
            raise ValueError("decoder_adapter_sites and decoder_adapter_layers must be strings.")
        from omni.zero_shot.core.decoder_adapter import (
            parse_decoder_adapter_sites,
            validate_decoder_adapter_layers,
        )

        parse_decoder_adapter_sites(self.decoder_adapter_sites, kind=self.decoder_adapter_kind)
        validate_decoder_adapter_layers(self.decoder_adapter_layers)

    def _validate_limits(self) -> None:
        """Allow the sample and batch caps to be omitted but not set below one.

        Raises:
            ValueError: If a limit is present and not positive.
        """
        for name in ("limit_samples", "limit_batches"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be positive or omitted.")

    @property
    def effective_batch_size(self) -> int:
        """Micro-batch size multiplied by the accumulation count."""
        return self.batch_size * self.accumulation

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe recipe payload."""
        data = asdict(self)
        data["templates"] = list(self.templates)
        return data

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ZeroShotRecipe:
        """Build a recipe from a payload, rejecting unknown keys.

        Args:
            payload: Mapping of recipe fields to override the defaults.

        Returns:
            The validated recipe.

        Raises:
            ValueError: If the payload contains keys this recipe does not define.
        """
        known = {item.name for item in fields(cls)}
        unknown = set(payload) - known
        if unknown:
            raise ValueError(f"Unknown recipe keys: {sorted(unknown)}.")
        values = asdict(cls())
        values.update(payload)
        if "template" in payload and "templates" not in payload:
            # A payload that only names one template must not silently keep the
            # seven defaults: build_text_bank renders ``templates``.
            values["templates"] = (str(values["template"]),)
        raw_templates = values.get("templates")
        if isinstance(raw_templates, (list, tuple)):
            values["templates"] = tuple(raw_templates)
        return cls(**values)


def load_recipe(path: str | Path) -> ZeroShotRecipe:
    """Read a recipe from a YAML or JSON file.

    Args:
        path: File ending in ``.yaml``/``.yml`` for YAML, otherwise JSON.

    Returns:
        The validated recipe.

    Raises:
        ValueError: If the document is not a mapping or carries unknown keys.
    """
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    if target.suffix.lower() in {".yaml", ".yml"}:
        import yaml  # type: ignore[import-untyped]

        payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Recipe file must contain a mapping.")
    return ZeroShotRecipe.from_dict(cast(dict[str, Any], payload))


class ZeroShotHead(nn.Module):
    """Prompt adapter plus the learnable log-temperature and logit bias trained together.

    Wrapping all three in one module gives ``training_state.pt`` and the EMA a
    single state dict. The adapter is shared with ``OmniRFDETR.prompt_head``;
    the scale and bias live solely here.
    """

    def __init__(
        self,
        prompt_head: nn.Module,
        logit_scale: nn.Parameter | None = None,
        logit_bias: nn.Parameter | None = None,
        *,
        logit_bias_init: float = -4.6,
    ) -> None:
        super().__init__()
        self.prompt_head = prompt_head
        self.logit_scale = (
            logit_scale
            if logit_scale is not None
            else nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))
        )
        self.logit_bias = (
            logit_bias
            if logit_bias is not None
            else nn.Parameter(torch.tensor(float(logit_bias_init), dtype=torch.float32))
        )


def logit_scale_parameter(head: nn.Module) -> nn.Parameter:
    """Return the learnable log-temperature stored on a zero-shot head.

    Args:
        head: Module holding a ``logit_scale`` parameter.

    Returns:
        The scalar parameter.

    Raises:
        ValueError: If the module has no ``logit_scale`` parameter.
    """
    value = getattr(head, "logit_scale", None)
    if not isinstance(value, nn.Parameter):
        raise ValueError("Zero-shot head has no logit_scale parameter.")
    return value
