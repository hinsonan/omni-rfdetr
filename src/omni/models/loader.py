"""Unified model loader that merges optional depth and zero-shot head checkpoints.

Both task heads attach to the same frozen RF-DETR Seg base without modifying it.
Pass ``depth_checkpoint``, ``prompt_checkpoint``, both, or neither to construct a
single ``OmniRFDETR`` ready for inference across any combination of modes.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from omni.core.runtime import NATIVE_RESOLUTION, fingerprint
from omni.depth.core.checkpoint import depth_head_architecture, load_depth_head
from omni.models.rfdetr import OmniRFDETR
from omni.zero_shot.core.checkpoint import load_zero_shot_head

COMBINED_CHECKPOINT_KIND = "omni-rfdetr-model"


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
    depth_resolution = _resolve_depth_resolution(depth_meta or {}, resolved_variant) if depth_path is not None else None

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
        depth_resolution=depth_resolution,
        **depth_kwargs,
    )

    depth_info: dict[str, Any] | None = None
    prompt_info: dict[str, Any] | None = None
    logit_scale: float | None = None
    logit_bias: float | None = None

    if depth_path is not None:
        expected_fingerprint = fingerprint(model.base)
        if (
            depth_meta is not None
            and depth_meta.get("base_fingerprint") != expected_fingerprint
            and model.depth_resolution != int(model.config.resolution)
        ):
            reference = OmniRFDETR(
                resolved_variant,
                weights=weights,
                device="cpu",
                resolution=model.depth_resolution,
                depth=False,
                prompts=False,
            )
            expected_fingerprint = fingerprint(reference.base)
            del reference
        depth_info = load_depth_head(
            model,
            depth_path,
            allow_untrained=allow_untrained,
            expected_base_fingerprint=expected_fingerprint,
        )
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


def save_omni_checkpoint(
    model: Any,
    path: str | Path,
    *,
    depth: dict[str, Any] | None = None,
    prompt: dict[str, Any] | None = None,
) -> None:
    """Save one self-contained PyTorch checkpoint with the base and attached heads.

    Args:
        model: Eval-mode ``OmniRFDETR`` whose complete state is written.
        path: Destination ``.pt`` file, typically ``pytorch_models/omni_rfdetr.pt``.
        depth: Optional metadata returned by ``load_depth_head``.
        prompt: Optional metadata returned by ``load_zero_shot_head``.
    """
    depth_info = _checkpoint_head_info(depth) if model.depth_head is not None else None
    if depth_info is not None and not isinstance(depth_info.get("head_architecture"), dict):
        from omni.depth.core.checkpoint import head_architecture

        architecture = head_architecture(model.depth_head.state_dict())
        declared = getattr(model.depth_head, "architecture", None)
        if isinstance(declared, dict):
            architecture = {**architecture, **declared}
        depth_info["head_architecture"] = architecture
    prompt_info = _checkpoint_head_info(prompt) if model.prompt_head is not None else None
    payload = {
        "schema": 1,
        "kind": COMBINED_CHECKPOINT_KIND,
        "variant": model.variant,
        "resolution": int(model.config.resolution),
        "closed_set_resolution": int(getattr(model, "closed_set_resolution", model.config.resolution)),
        "prompt_resolution": getattr(model, "prompt_resolution", None),
        "depth_resolution": int(getattr(model, "depth_resolution", int(model.config.resolution))),
        "modes": _enabled_modes(model),
        "base_fingerprint": _base_fingerprint(model),
        "prompt_logit_scale": _optional_float(getattr(model, "prompt_logit_scale", None)),
        "prompt_logit_bias": _optional_float(getattr(model, "prompt_logit_bias", None)),
        "depth": depth_info,
        "prompt": prompt_info,
        "state_dict": {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        },
    }
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)


def load_omni_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device | None = None,
    base_weights: str | Path | None = None,
) -> LoadedModel:
    """Load one precombined ``omni_rfdetr.pt`` checkpoint without separate heads.

    Args:
        path: Combined checkpoint written by :func:`save_omni_checkpoint`.
        device: Target torch device or ``"cpu"``/``"cuda"``.
        base_weights: Optional local RF-DETR base checkpoint used while building
            the model; by default the base tensors inside the combined checkpoint
            are materialized temporarily, so no download is needed.

    Returns:
        A ``LoadedModel`` with the merged eval-mode model and recorded head metadata.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: If the payload is malformed, incompatible with its model, or
            its frozen base fingerprint does not match the stored base tensors.
    """
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Combined checkpoint does not exist: {resolved}")
    payload = read_checkpoint(resolved)
    variant, resolution, depth_resolution, state_dict, depth_info, prompt_info = _combined_checkpoint_parts(
        payload, resolved
    )
    depth_kwargs: dict[str, Any] = {}
    if depth_info is not None:
        architecture = depth_info.get("head_architecture")
        depth_kwargs = _depth_kwargs_from_architecture(architecture if isinstance(architecture, dict) else {})
        depth_kwargs["depth_pretrained"] = False
    weights_path = _resolve_checkpoint(base_weights, "base_weights") if base_weights is not None else None
    temporary_dir: Path | None = None
    if weights_path is None:
        weights_path, temporary_dir = _materialize_base_checkpoint(state_dict)
    try:
        model = OmniRFDETR(
            variant,
            weights=weights_path,
            device=device,
            resolution=resolution,
            depth=depth_info is not None,
            prompts=prompt_info is not None,
            depth_resolution=depth_resolution if depth_info is not None else None,
            **depth_kwargs,
        )
    finally:
        if temporary_dir is not None:
            shutil.rmtree(temporary_dir, ignore_errors=True)
    _configure_prompt_head(model, prompt_info)
    try:
        result = model.load_state_dict(state_dict, strict=False)
        missing = set(result.missing_keys)
        allowed_missing = {
            key for key in missing if key.startswith("_resolution_embeddings.")
        }
        if result.unexpected_keys or missing - allowed_missing:
            raise RuntimeError(
                f"missing={sorted(missing - allowed_missing)}, unexpected={sorted(result.unexpected_keys)}"
            )
    except RuntimeError as error:
        raise ValueError(f"Combined checkpoint does not fit this model: {resolved}") from error
    if payload.get("base_fingerprint") != _base_fingerprint(model):
        raise ValueError("Combined checkpoint base fingerprint does not match its stored base weights.")
    logit_scale, logit_bias = _combined_calibration(payload, prompt_info)
    if prompt_info is not None and logit_scale is not None and logit_bias is not None:
        model.set_prompt_calibration(logit_scale, logit_bias)
    for info in (depth_info, prompt_info):
        if info is not None:
            info["checkpoint"] = str(resolved)
    model.eval()
    return LoadedModel(
        model=model,
        depth=depth_info,
        prompt=prompt_info,
        logit_scale=logit_scale,
        logit_bias=logit_bias,
    )


def _combined_checkpoint_parts(
    payload: dict[str, Any], path: Path
) -> tuple[str, int, int, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Validate one combined checkpoint payload and return its model fields."""
    if payload.get("schema") != 1 or payload.get("kind") != COMBINED_CHECKPOINT_KIND:
        raise ValueError(f"Not an Omni combined model checkpoint: {path}")
    variant = payload.get("variant")
    resolution = payload.get("resolution")
    depth_resolution = payload.get("depth_resolution", resolution)
    state_dict = payload.get("state_dict")
    depth_raw = payload.get("depth")
    prompt_raw = payload.get("prompt")
    if not isinstance(variant, str) or not variant:
        raise ValueError("Combined checkpoint is missing its variant.")
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 1:
        raise ValueError("Combined checkpoint has an invalid resolution.")
    if isinstance(depth_resolution, bool) or not isinstance(depth_resolution, int) or depth_resolution < 1:
        raise ValueError("Combined checkpoint has an invalid depth resolution.")
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Combined checkpoint is missing its state dict.")
    if depth_raw is not None and not isinstance(depth_raw, dict):
        raise ValueError("Combined checkpoint has malformed depth metadata.")
    if prompt_raw is not None and not isinstance(prompt_raw, dict):
        raise ValueError("Combined checkpoint has malformed prompt metadata.")
    return (
        variant,
        resolution,
        depth_resolution,
        state_dict,
        dict(depth_raw) if depth_raw is not None else None,
        dict(prompt_raw) if prompt_raw is not None else None,
    )


def _configure_prompt_head(model: Any, prompt_info: dict[str, Any] | None) -> None:
    """Apply saved prompt component flags before loading the combined state dict."""
    if prompt_info is None:
        return
    metadata = prompt_info.get("metadata")
    recipe = metadata.get("recipe") if isinstance(metadata, dict) else None
    configure = getattr(model.prompt_head, "configure", None)
    if callable(configure) and isinstance(recipe, dict):
        configure(
            multi_level=bool(recipe.get("multi_level", True)),
            text_adapter=bool(recipe.get("text_adapter", True)),
            template_weighting=bool(recipe.get("template_weighting", True)),
        )


def _combined_calibration(
    payload: dict[str, Any], prompt_info: dict[str, Any] | None
) -> tuple[float | None, float | None]:
    """Return prompt calibration from head metadata with payload-level fallback."""
    raw_scale = prompt_info.get("logit_scale") if prompt_info is not None else None
    raw_bias = prompt_info.get("logit_bias") if prompt_info is not None else None
    if raw_scale is None:
        raw_scale = payload.get("prompt_logit_scale")
    if raw_bias is None:
        raw_bias = payload.get("prompt_logit_bias")
    return (
        None if raw_scale is None else float(raw_scale),
        None if raw_bias is None else float(raw_bias),
    )


def _checkpoint_head_info(info: dict[str, Any] | None) -> dict[str, Any]:
    """Return portable head metadata without local paths or conflicting hashes."""
    source = dict(info or {})
    checkpoint = source.pop("checkpoint", None)
    if checkpoint:
        source["source_checkpoint"] = Path(str(checkpoint)).name
    if "sha256" in source:
        source["source_sha256"] = source.pop("sha256")
    return source


def _enabled_modes(model: Any) -> list[str]:
    """Return canonical modes enabled by the attached heads."""
    modes = ["det", "seg"]
    if getattr(model, "depth_head", None) is not None:
        modes.append("depth")
    if getattr(model, "prompt_head", None) is not None:
        modes.extend(("prompt_det", "prompt_seg"))
    return modes


def _base_fingerprint(model: Any) -> str:
    """Return the frozen base fingerprint for a model or wrapper."""
    from omni.core.runtime import fingerprint

    base = getattr(model, "base", model)
    return fingerprint(base)


def _optional_float(value: Any) -> float | None:
    """Convert an optional scalar to a plain float."""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _materialize_base_checkpoint(state_dict: dict[str, Any]) -> tuple[Path, Path]:
    """Write temporary RF-DETR base weights so the model can initialize offline."""
    base_state = {
        name[len("base.") :]: value
        for name, value in state_dict.items()
        if name.startswith("base.")
    }
    if not base_state:
        raise ValueError("Combined checkpoint does not contain base weights.")
    directory = Path(tempfile.mkdtemp(prefix="omni-rfdetr-base-"))
    path = directory / "base.pt"
    try:
        torch.save({"model": base_state}, path)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return path, directory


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


def _resolve_depth_resolution(depth_meta: dict[str, Any], variant: str) -> int | None:
    """Use the depth checkpoint's recorded resolution or the variant native size.

    Args:
        depth_meta: Top-level depth checkpoint mapping.
        variant: Resolved RF-DETR Seg variant name.

    Returns:
        Positive square depth input size, or ``None`` when the variant is unknown.
    """
    saved = depth_meta.get("resolution")
    if isinstance(saved, int) and not isinstance(saved, bool) and saved > 0:
        return saved
    return NATIVE_RESOLUTION.get(variant)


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
