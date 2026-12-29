"""Schema-1 depth-head checkpoint save/load shared by training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omni.core.storage import sha256
from omni.models.depth_head import (
    ADAPTER_PREFIX,
    ATTENTION_PREFIX,
    CROSS_STAGE_PREFIX,
    ENCODER_ADAPTER_PREFIX,
    FILM_PREFIX,
    PYRAMID_PREFIX,
    REFINER_PREFIX,
)


def save_depth_head(
    model: Any,
    *,
    trained: bool,
    metadata: dict[str, Any] | None = None,
    base_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Construct the compact format accepted by evaluation (no optimizer/base copy).

    ``metadata`` must be JSON-safe; additional training fields may contain tensors.
    """
    from omni.core.runtime import fingerprint

    if model.depth_head is None:
        raise ValueError("Model has no depth head.")
    json.dumps(metadata or {}, allow_nan=False)
    state = model.depth_head.state_dict()
    architecture = head_architecture(state)
    declared = getattr(model.depth_head, "architecture", None)
    if isinstance(declared, dict):
        # Rich declarations (for example the zero-parameter RoPE setting) supplement
        # the tensor-inferred layout without contradicting it.
        architecture = {**architecture, **declared}
    resolution = getattr(model, "depth_resolution", getattr(getattr(model, "config", None), "resolution", None))
    payload: dict[str, Any] = {
        "schema": 1,
        "kind": "omni-depth-head",
        "variant": model.variant,
        "target": "relative_inverse_depth",
        "base_fingerprint": fingerprint(model.base) if base_fingerprint is None else base_fingerprint,
        "training_status": "trained" if trained else "untrained",
        "head_architecture": architecture,
        "depth_head_state_dict": {k: v.detach().cpu().clone() for k, v in state.items()},
        "metadata": metadata or {},
    }
    if isinstance(resolution, int) and not isinstance(resolution, bool) and resolution > 0:
        payload["resolution"] = resolution
    return payload


def load_depth_head(
    model: Any,
    path: Path,
    *,
    allow_untrained: bool = False,
    expected_base_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Load head-only tensors, defaulting optional layers absent from a checkpoint.

    Layers added after a checkpoint was written have zero-initialized outputs, so
    restoring the stored tensors and leaving those absent optional modules at their
    identity initialization reproduces the checkpoint's predictions; any other missing
    or unexpected tensor is still an error. ``expected_base_fingerprint`` optionally
    supplies the compatible base fingerprint when the model runs at another resolution.
    """
    import torch

    from omni.core.runtime import fingerprint

    checkpoint = _read_checkpoint(torch, path)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema") != 1
        or checkpoint.get("kind") != "omni-depth-head"
        or checkpoint.get("target") != "relative_inverse_depth"
        or checkpoint.get("variant") != model.variant
        or model.depth_head is None
    ):
        raise ValueError("Incompatible depth checkpoint schema/target/variant/head.")
    expected_fingerprint = expected_base_fingerprint or fingerprint(model.base)
    if checkpoint.get("base_fingerprint") != expected_fingerprint:
        raise ValueError("Depth checkpoint belongs to different RF-DETR base parameters/buffers.")
    status = checkpoint.get("training_status")
    if status not in {"trained", "untrained"} or (status == "untrained" and not allow_untrained):
        raise ValueError("Checkpoint is untrained/unspecified; use --allow-untrained only for an explicit baseline.")
    json.dumps(checkpoint.get("metadata", {}), allow_nan=False)
    state = checkpoint["depth_head_state_dict"]
    architecture = _checkpoint_architecture(checkpoint, state)
    target_arch = getattr(model.depth_head, "architecture", None)
    if isinstance(target_arch, dict):
        _validate_matching_zero_param_layout(architecture, target_arch)
        if "encoder_adapters" in target_arch:
            _validate_encoder_adapter_layout(architecture, target_arch)
    missing, unexpected = model.depth_head.load_state_dict(state, strict=False)
    optional_layers = (
        (ADAPTER_PREFIX, architecture.get("adapters", False)),
        (ATTENTION_PREFIX, architecture.get("attention_blocks", 0)),
        (REFINER_PREFIX, architecture.get("rgb_refiner", False)),
        (PYRAMID_PREFIX, architecture.get("rgb_pyramid_levels", 0)),
        (CROSS_STAGE_PREFIX, architecture.get("cross_stage", False)),
        (FILM_PREFIX, architecture.get("film", False)),
        (ENCODER_ADAPTER_PREFIX, architecture.get("encoder_adapters") is not None),
    )
    optional_prefixes = tuple(prefix for prefix, present in optional_layers if not present)
    saved_blocks = int(architecture.get("attention_blocks", 0))
    if saved_blocks:
        target_blocks = int(head_architecture(model.depth_head.state_dict())["attention_blocks"])
        optional_prefixes += tuple(f"{ATTENTION_PREFIX}layers.{index}." for index in range(saved_blocks, target_blocks))
    saved_levels = int(architecture.get("rgb_pyramid_levels", 0))
    if isinstance(target_arch, dict):
        target_levels = int(target_arch.get("rgb_pyramid_levels", 0))
        if saved_levels and target_levels > saved_levels:
            for index in range(saved_levels, target_levels):
                optional_prefixes += (
                    f"{PYRAMID_PREFIX}projections.{index}.",
                    f"{PYRAMID_PREFIX}downs.{index - 1}.",
                )
    initialized = [name for name in missing if name.startswith(optional_prefixes)]
    required = [name for name in missing if name not in initialized]
    if unexpected or required:
        raise ValueError(
            "Depth checkpoint does not fit this head: "
            f"missing {sorted(required)[:4]}, unexpected {sorted(unexpected)[:4]}."
        )
    return {
        "checkpoint": str(path.resolve()),
        "sha256": sha256(path),
        "training_status": status,
        "base_fingerprint": checkpoint["base_fingerprint"],
        "head_architecture": architecture,
        "initialized_layers": sorted(initialized),
        "metadata": checkpoint.get("metadata", {}),
    }


def depth_head_architecture(path: Path) -> dict[str, Any]:
    """Infer the optional depth layers a checkpoint holds before building its head.

    Args:
        path: Schema-1 depth-head checkpoint.

    Returns:
        The declared and tensor-inferred architecture mapping, including adapters,
        attention, RGB refiner, RGB pyramid, cross-stage mixer, FiLM flags and
        encoder side-stream adapters.

    Raises:
        ValueError: If the checkpoint carries no depth-head state dict.
    """
    import torch

    checkpoint = _read_checkpoint(torch, path)
    state = checkpoint.get("depth_head_state_dict") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Not a depth-head checkpoint: {path}")
    return _checkpoint_architecture(checkpoint, state)


def head_architecture(state: dict[str, Any]) -> dict[str, Any]:
    """Count the optional depth layers a head state dict contains.

    Args:
        state: ``depth_head.state_dict()``-style mapping.

    Returns:
        A mapping of inferred optional-layer flags: ``adapters``,
        ``attention_blocks``, ``attention_dim``, ``rgb_refiner``,
        ``rgb_pyramid_levels``, ``cross_stage``, ``film`` and
        ``encoder_adapters`` (``None`` or an inferred layout mapping).
    """
    blocks = 0
    attention_dim = 0
    levels = 0
    for name, value in state.items():
        parts = name.split(".")
        if len(parts) > 2 and parts[0] == "attention" and parts[1] == "layers" and parts[2].isdigit():
            blocks = max(blocks, int(parts[2]) + 1)
        if name.startswith(ATTENTION_PREFIX) and name.endswith("in_proj_weight"):
            shape = getattr(value, "shape", None)
            if shape is not None and len(shape) == 2:
                attention_dim = max(attention_dim, int(shape[1]))
        if (
            name.startswith(PYRAMID_PREFIX)
            and len(parts) > 2
            and parts[1] == "projections"
            and parts[2].isdigit()
        ):
            levels = max(levels, int(parts[2]) + 1)
    return {
        "adapters": any(name.startswith(ADAPTER_PREFIX) for name in state),
        "attention_blocks": blocks,
        "attention_dim": attention_dim if blocks else 0,
        "rgb_refiner": any(name.startswith(REFINER_PREFIX) for name in state),
        "rgb_pyramid_levels": levels,
        "cross_stage": any(name.startswith(CROSS_STAGE_PREFIX) for name in state),
        "film": any(name.startswith(FILM_PREFIX) for name in state),
        "encoder_adapters": _encoder_architecture(state),
    }


def _encoder_architecture(state: dict[str, Any]) -> dict[str, Any] | None:
    """Infer depth-only encoder adapter settings from stored state tensors.

    Args:
        state: ``depth_head.state_dict()``-style mapping.

    Returns:
        An adapter layout mapping, or ``None`` when no encoder adapters are stored.
    """
    layer_indices: set[int] = set()
    for name in state:
        if not name.startswith(ENCODER_ADAPTER_PREFIX):
            continue
        parts = name[len(ENCODER_ADAPTER_PREFIX) :].split(".")
        if len(parts) >= 3 and parts[0] == "layers" and parts[1].isdigit():
            layer_indices.add(int(parts[1]))
    if not layer_indices:
        return None
    first = str(min(layer_indices))

    def shape(suffix: str) -> tuple[int, ...] | None:
        """Read a stored tensor shape for the first adapted block."""
        value = state.get(f"{ENCODER_ADAPTER_PREFIX}layers.{first}.{suffix}")
        raw = getattr(value, "shape", None)
        return tuple(int(dimension) for dimension in raw) if raw is not None else None

    lora_down = shape("q.down.weight")
    fc1_up = shape("fc1.up.weight")
    fc2_down = shape("fc2.down.weight")
    residual_down = shape("attn_in.down.weight")
    result: dict[str, Any] = {
        "kind": "depth-encoder-adapters",
        "layers": sorted(layer_indices),
        "residual_adapters": residual_down is not None,
    }
    if lora_down is not None and len(lora_down) == 2:
        result["channels"] = int(lora_down[1])
        result["lora_rank"] = int(lora_down[0])
    if fc1_up is not None and len(fc1_up) == 2:
        result["feed_forward"] = int(fc1_up[0])
    if fc2_down is not None and len(fc2_down) == 2:
        result["feed_forward_in"] = int(fc2_down[1])
    if residual_down is not None and len(residual_down) == 2:
        result["adapter_rank"] = int(residual_down[0])
    return result


def _checkpoint_architecture(checkpoint: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Reject a declared optional layout that disagrees with its stored tensors."""
    inferred = head_architecture(state)
    declared = checkpoint.get("head_architecture")
    if isinstance(declared, dict):
        for key, value in inferred.items():
            if key not in declared:
                continue
            if key == "attention_dim" and inferred[key] == 0:
                # The width is declared metadata when no in_proj_weight tensor is present;
                # a missing stored tensor is still caught by load_state_dict below.
                continue
            if key == "encoder_adapters":
                _match_encoder_metadata(value, declared[key])
                continue
            if declared[key] != value:
                raise ValueError("Depth checkpoint architecture metadata does not match its stored tensors.")
        return {**inferred, **declared}
    return inferred


def _match_encoder_metadata(inferred: Any, declared: Any) -> None:
    """Reject declared encoder adapter metadata that disagrees with stored tensors.

    Args:
        inferred: Encoder adapter layout inferred from state tensors.
        declared: Encoder adapter layout declared in checkpoint metadata.

    Raises:
        ValueError: If presence or a shared layout field differs.
    """
    if inferred is None or declared is None:
        if inferred is None and isinstance(declared, dict) and declared.get("layers") == []:
            return
        if inferred is not None or declared is not None:
            raise ValueError("Depth checkpoint architecture metadata does not match its stored tensors.")
        return
    if not isinstance(inferred, dict) or not isinstance(declared, dict):
        raise ValueError("Depth checkpoint architecture metadata does not match its stored tensors.")
    for key, value in inferred.items():
        if key not in declared:
            continue
        if key == "layers" and isinstance(value, list) and isinstance(declared[key], list):
            if sorted(int(item) for item in declared[key]) != sorted(int(item) for item in value):
                raise ValueError("Depth checkpoint architecture metadata does not match its stored tensors.")
            continue
        if declared[key] != value:
            raise ValueError("Depth checkpoint architecture metadata does not match its stored tensors.")


def _validate_matching_zero_param_layout(declared: dict[str, Any], target: dict[str, Any]) -> None:
    """Reject disagreements in zero-parameter attention settings when attention exists."""
    blocks = int(declared.get("attention_blocks", 0))
    if blocks <= 0:
        return
    if "attention_use_rope" not in declared:
        raise ValueError("Depth checkpoint attention is missing attention_use_rope metadata; retrain this head.")
    for key in ("attention_dim", "attention_use_rope"):
        if key in declared and key in target and declared[key] != target[key]:
            raise ValueError(
                f"Depth checkpoint {key}={declared[key]!r} does not match this head's {target[key]!r}."
            )


def _validate_encoder_adapter_layout(declared: dict[str, Any], target: dict[str, Any]) -> None:
    """Reject encoder adapter layouts that differ between checkpoint and model.

    Args:
        declared: Checkpoint architecture metadata.
        target: Architecture declared by the constructed depth head.

    Raises:
        ValueError: If adapter presence or any layout field (layers, ranks, blocks,
            channels, feed-forward width or residual adapters) differs.
    """
    saved = declared.get("encoder_adapters")
    expected = target.get("encoder_adapters")
    if saved is None:
        # An adapter-free checkpoint may initialize new zero-identity adapter layers.
        return
    if expected is None:
        raise ValueError(
            "Depth checkpoint encoder adapters present=True does not match "
            "this model's present=False."
        )
    if not isinstance(saved, dict) or not isinstance(expected, dict):
        raise ValueError("Depth checkpoint encoder adapter architecture is malformed.")
    for key in (
        "kind",
        "channels",
        "feed_forward",
        "feed_forward_in",
        "blocks",
        "layers",
        "lora_rank",
        "adapter_rank",
        "residual_adapters",
    ):
        if key not in saved or key not in expected:
            continue
        saved_value, expected_value = saved[key], expected[key]
        if key == "layers" and isinstance(saved_value, list) and isinstance(expected_value, list):
            if sorted(int(item) for item in saved_value) != sorted(int(item) for item in expected_value):
                raise ValueError(
                    f"Depth checkpoint encoder adapters layers={saved_value!r} does not match "
                    f"this model's {expected_value!r}."
                )
            continue
        if saved_value != expected_value:
            raise ValueError(
                f"Depth checkpoint encoder adapters {key}={saved_value!r} does not match "
                f"this model's {expected_value!r}."
            )


def _read_checkpoint(torch: Any, path: Path) -> Any:
    """Read a schema-1 checkpoint under weights-only loading.

    Args:
        torch: The imported torch module, kept as an argument to keep this import lazy.
        path: Checkpoint file.

    Returns:
        The deserialized checkpoint mapping.
    """
    # Older training checkpoints may preserve torch.__version__ as a TorchVersion
    # subclass in JSON-safe provenance. Allow that metadata type while retaining
    # weights-only loading for all other checkpoint contents.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path, map_location="cpu", weights_only=True)
