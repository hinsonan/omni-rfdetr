"""Unified model loader that merges optional depth and zero-shot head checkpoints.

Both task heads attach to the same frozen RF-DETR Seg base without modifying it.
Pass ``depth_checkpoint``, ``prompt_checkpoint``, both, or neither to construct a
single ``OmniRFDETR`` ready for inference across any combination of modes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from omni.depth.core.checkpoint import depth_head_architecture, load_depth_head
from omni.models.rfdetr import OmniRFDETR
from omni.zero_shot.core.checkpoint import load_zero_shot_head


@dataclass(frozen=True)
class LoadedModel:
    """An ``OmniRFDETR`` instance together with metadata for any loaded task heads."""

    model: OmniRFDETR
    depth: dict[str, Any] | None = None
    prompt: dict[str, Any] | None = None
    logit_scale: float | None = None
    logit_bias: float | None = None


def load_omni_model(
    variant: str | None = None,
    *,
    weights: str | Path | None = None,
    device: str | torch.device | None = None,
    resolution: int | None = None,
    depth_checkpoint: str | Path | None = None,
    prompt_checkpoint: str | Path | None = None,
    depth: bool | None = None,
    prompts: bool | None = None,
    allow_untrained: bool = False,
) -> LoadedModel:
    """Build one ``OmniRFDETR`` and optionally load separate depth and ZSD heads.

    When ``depth_checkpoint`` and/or ``prompt_checkpoint`` are supplied, the base
    variant, input resolution (for ZSD checkpoints that record one), and depth-head
    architecture are inferred automatically from the checkpoint metadata so callers
    never need to repeat architecture flags manually.

    Args:
        variant: RF-DETR Seg variant (e.g. ``"seg-nano"``, ``"seg-large"``). When
            omitted, inferred from the provided checkpoint(s) or defaults to
            ``"seg-nano"``.
        weights: Optional local RF-DETR Seg base checkpoint path.
        device: Target device (e.g. ``"cuda"``, ``"cpu"``); ``None`` uses upstream's
            default device selection.
        resolution: Optional square input resolution override. When omitted and
            ``prompt_checkpoint`` records a resolution, that resolution is used.
        depth_checkpoint: Optional path to a trained depth-head checkpoint
            (``best_model.pt`` or ``depth_head.pt``).
        prompt_checkpoint: Optional path to a trained zero-shot prompt-head
            checkpoint (``best_model.pt`` or ``detection_head.pt``).
        depth: Explicitly enable/disable the depth head; defaults to
            ``depth_checkpoint is not None``.
        prompts: Explicitly enable/disable the prompt head; defaults to
            ``prompt_checkpoint is not None``.
        allow_untrained: Permit loading a checkpoint marked ``"untrained"``.

    Returns:
        A :class:`LoadedModel` holding the eval-mode ``OmniRFDETR`` and loaded
        checkpoint metadata (including ``logit_scale`` and ``logit_bias`` when a
        prompt checkpoint was loaded). The model itself stores that calibration,
        so ``model.predict(...)`` thresholds and returns calibrated probabilities
        for SigLIP2 prompt banks.

    Raises:
        FileNotFoundError: If a specified checkpoint path does not exist.
        ValueError: If checkpoints disagree on ``variant``, or if a requested
            checkpoint is incompatible with the base or requested flags.
    """
    depth_path = _resolve_checkpoint(depth_checkpoint, "depth_checkpoint")
    prompt_path = _resolve_checkpoint(prompt_checkpoint, "prompt_checkpoint")
    enable_depth = (depth_path is not None) if depth is None else bool(depth)
    enable_prompts = (prompt_path is not None) if prompts is None else bool(prompts)
    if depth_path is not None and not enable_depth:
        raise ValueError("depth_checkpoint was provided with depth=False.")
    if prompt_path is not None and not enable_prompts:
        raise ValueError("prompt_checkpoint was provided with prompts=False.")

    depth_meta = read_checkpoint(depth_path) if depth_path is not None else None
    prompt_meta = read_checkpoint(prompt_path) if prompt_path is not None else None
    resolved_variant = _resolve_variant(variant, depth_meta, prompt_meta)
    resolved_resolution = _resolve_resolution(resolution, prompt_meta)

    depth_kwargs: dict[str, Any] = {}
    if depth_path is not None:
        architecture = depth_head_architecture(depth_path)
        depth_kwargs = _depth_kwargs_from_architecture(architecture)
        depth_kwargs["depth_pretrained"] = False

    model = OmniRFDETR(
        resolved_variant,
        weights=weights,
        device=device,
        resolution=resolved_resolution,
        depth=enable_depth,
        prompts=enable_prompts,
        **depth_kwargs,
    )

    depth_info: dict[str, Any] | None = None
    prompt_info: dict[str, Any] | None = None
    logit_scale: float | None = None
    logit_bias: float | None = None

    if depth_path is not None:
        depth_info = load_depth_head(model, depth_path, allow_untrained=allow_untrained)
    if prompt_path is not None:
        prompt_info = load_zero_shot_head(model, prompt_path, allow_untrained=allow_untrained)
        logit_scale = float(prompt_info["logit_scale"])
        logit_bias = float(prompt_info["logit_bias"])

    model.eval()
    return LoadedModel(
        model=model,
        depth=depth_info,
        prompt=prompt_info,
        logit_scale=logit_scale,
        logit_bias=logit_bias,
    )


def _resolve_checkpoint(path: str | Path | None, label: str) -> Path | None:
    """Resolve an optional checkpoint path and verify it exists on disk."""
    if path is None:
        return None
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    return resolved


def read_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read a checkpoint's top-level mapping under weights-only loading.

    Args:
        path: Checkpoint file written by an Omni training run.

    Returns:
        The deserialized top-level dictionary.

    Raises:
        ValueError: If the file does not contain a mapping.
    """
    resolved = Path(path).expanduser().resolve()
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        payload = torch.load(resolved, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint is not a mapping: {resolved}")
    return payload


def _resolve_variant(
    explicit: str | None,
    depth_meta: dict[str, Any] | None,
    prompt_meta: dict[str, Any] | None,
) -> str:
    """Resolve and cross-check the RF-DETR variant across caller and checkpoints."""
    found: list[tuple[str, str]] = []
    if explicit is not None:
        found.append(("variant", explicit))
    if depth_meta is not None and isinstance(depth_meta.get("variant"), str):
        found.append(("depth_checkpoint", str(depth_meta["variant"])))
    if prompt_meta is not None and isinstance(prompt_meta.get("variant"), str):
        found.append(("prompt_checkpoint", str(prompt_meta["variant"])))
    if not found:
        return "seg-nano"
    chosen = found[0][1]
    for source, value in found[1:]:
        if value != chosen:
            raise ValueError(
                f"Variant mismatch: {found[0][0]} specifies {chosen!r}, but {source} specifies {value!r}."
            )
    return chosen


def _resolve_resolution(explicit: int | None, prompt_meta: dict[str, Any] | None) -> int | None:
    """Use the explicit resolution or fall back to the prompt checkpoint's resolution."""
    if explicit is not None:
        return explicit
    if prompt_meta is not None:
        saved = prompt_meta.get("resolution")
        if isinstance(saved, int) and not isinstance(saved, bool) and saved > 0:
            return saved
    return None


def _depth_kwargs_from_architecture(architecture: dict[str, Any]) -> dict[str, Any]:
    """Translate a saved depth-head architecture dict into ``OmniRFDETR`` kwargs."""
    attention_blocks = int(architecture.get("attention_blocks", 0))
    attention_dim = architecture.get("attention_dim")
    kwargs: dict[str, Any] = {
        "depth_adapters": bool(architecture.get("adapters", False)),
        "depth_attention": attention_blocks,
        "depth_rgb_refiner": bool(architecture.get("rgb_refiner", False)),
        "depth_rgb_pyramid": int(architecture.get("rgb_pyramid_levels", 0)),
        "depth_attention_dim": int(attention_dim) if attention_blocks and attention_dim else None,
        "depth_attention_rope": bool(architecture.get("attention_use_rope", True)),
        "depth_cross_stage": bool(architecture.get("cross_stage", False)),
        "depth_film": bool(architecture.get("film", False)),
    }
    encoder = architecture.get("encoder_adapters")
    if isinstance(encoder, dict):
        kwargs["depth_encoder_adapters"] = True
        kwargs["depth_encoder_lora_rank"] = int(encoder.get("lora_rank", 16))
        kwargs["depth_encoder_adapter_rank"] = int(encoder.get("adapter_rank", 32))
        kwargs["depth_encoder_residual_adapters"] = bool(encoder.get("residual_adapters", True))
        layers = encoder.get("layers")
        kwargs["depth_encoder_layers"] = [int(index) for index in layers] if isinstance(layers, list) else None
    return kwargs
