"""Schema-1 zero-shot detection-head checkpoint save/load.

The payload holds only the trainable prompt adapter, its log-temperature, the
text-bank provenance and the frozen-base fingerprint. It never copies the base
and never unpickles arbitrary Python objects.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omni.core.storage import sha256


def save_zero_shot_head(
    model: Any,
    *,
    logit_scale: Any,
    logit_bias: Any = 0.0,
    text: Any,
    trained: bool,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct the compact format accepted by zero-shot evaluation.

    Args:
        model: Detector exposing ``prompt_head``, ``variant`` and ``base``.
        logit_scale: Raw log-temperature parameter (not its exponential).
        logit_bias: Learnable scalar logit bias parameter.
        text: Text bank or mapping supplying ``model``, ``template`` and ``dim``.
        trained: Whether the adapter came from a completed adaptation run.
        metadata: JSON-safe run metadata stored beside the adapter.

    Returns:
        The schema-2 checkpoint payload.

    Raises:
        ValueError: If the model has no prompt head or metadata is not JSON-safe.
    """
    from omni.core.runtime import fingerprint

    if model.prompt_head is None:
        raise ValueError("Model has no prompt head.")
    json.dumps(metadata or {}, allow_nan=False)
    payload: dict[str, Any] = {
        "schema": 2,
        "kind": "omni-zero-shot-head",
        "variant": model.variant,
        "base_fingerprint": fingerprint(model.base),
        "training_status": "trained" if trained else "untrained",
        "adapter_state_dict": {k: v.detach().cpu().clone() for k, v in model.prompt_head.state_dict().items()},
        "logit_scale": _scalar(logit_scale, "logit_scale"),
        "logit_bias": _scalar(logit_bias, "logit_bias"),
        "text": _text_provenance(text),
        "metadata": metadata or {},
    }
    resolution = getattr(getattr(model, "config", None), "resolution", None)
    if resolution is not None:
        payload["resolution"] = int(resolution)
    return payload


def load_zero_shot_head(
    model: Any,
    path: Path,
    *,
    allow_untrained: bool = False,
) -> dict[str, Any]:
    """Strictly load adapter-only tensors; never deserialize arbitrary objects.

    Args:
        model: Detector whose ``prompt_head`` receives the adapter state.
        path: Best-model checkpoint file to read (``checkpoints/best_model/best_model.pt`` from a run).
        allow_untrained: Permit a checkpoint whose ``training_status`` is
            ``"untrained"``; intended only for an explicit baseline.

    Returns:
        Checkpoint path, digest, status, base fingerprint and metadata.

    Raises:
        ValueError: If the schema, kind, variant, fingerprint, status or adapter
            layout does not match this model.
    """
    import torch

    from omni.core.runtime import fingerprint

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and checkpoint.get("schema") == 1:
        raise ValueError(
            "Zero-shot checkpoint schema 1 predates the query-context adapter and cannot be loaded; "
            "retrain the head (the base and text bank stay reusable)."
        )
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema") != 2
        or checkpoint.get("kind") != "omni-zero-shot-head"
        or checkpoint.get("variant") != model.variant
        or model.prompt_head is None
    ):
        raise ValueError("Incompatible zero-shot checkpoint schema/kind/variant/head.")
    if checkpoint.get("base_fingerprint") != fingerprint(model.base):
        raise ValueError("Zero-shot checkpoint belongs to different RF-DETR base parameters/buffers.")
    resolution = checkpoint.get("resolution")
    if resolution is not None:
        model_resolution = getattr(getattr(model, "config", None), "resolution", None)
        if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 1:
            raise ValueError("Zero-shot checkpoint has an invalid input resolution.")
        if model_resolution is not None and int(model_resolution) != resolution:
            raise ValueError(
                f"Zero-shot checkpoint was trained at resolution {resolution}, "
                f"but the model is at {model_resolution}."
            )
    status = checkpoint.get("training_status")
    if status not in {"trained", "untrained"} or (status == "untrained" and not allow_untrained):
        raise ValueError("Checkpoint is untrained/unspecified; use --allow-untrained only for an explicit baseline.")
    text = checkpoint.get("text")
    if (
        not isinstance(text, dict)
        or not {"model", "template", "dim"} <= set(text)
        or not isinstance(text["dim"], int)
    ):
        raise ValueError("Zero-shot checkpoint has malformed text-bank provenance.")
    if (
        not isinstance(checkpoint.get("adapter_state_dict"), dict)
        or "logit_scale" not in checkpoint
        or "logit_bias" not in checkpoint
    ):
        raise ValueError("Zero-shot checkpoint is missing adapter state, logit_scale or logit_bias.")
    json.dumps(checkpoint.get("metadata", {}), allow_nan=False)
    adapter_state = checkpoint["adapter_state_dict"]
    adapter_state = _with_legacy_prompt_head_defaults(model.prompt_head, adapter_state)
    model.prompt_head.load_state_dict(adapter_state, strict=True)
    metadata = checkpoint.get("metadata", {})
    recipe = metadata.get("recipe") if isinstance(metadata, dict) else None
    configure = getattr(model.prompt_head, "configure", None)
    if callable(configure) and isinstance(recipe, dict):
        configure(
            multi_level=bool(recipe.get("multi_level", True)),
            text_adapter=bool(recipe.get("text_adapter", True)),
            template_weighting=bool(recipe.get("template_weighting", True)),
        )
    logit_scale = _scalar(checkpoint["logit_scale"], "logit_scale")
    logit_bias = _scalar(checkpoint["logit_bias"], "logit_bias")
    setter = getattr(model, "set_prompt_calibration", None)
    if callable(setter):
        setter(logit_scale, logit_bias)
    return {
        "checkpoint": str(Path(path).resolve()),
        "sha256": sha256(path),
        "training_status": status,
        "base_fingerprint": checkpoint["base_fingerprint"],
        "resolution": resolution,
        "logit_scale": logit_scale,
        "logit_bias": logit_bias,
        "text": text,
        "metadata": checkpoint.get("metadata", {}),
    }


def _with_legacy_prompt_head_defaults(head: Any, state: dict[str, Any]) -> dict[str, Any]:
    """Fill zero-initialized new prompt-head modules for a legacy v13 checkpoint.

    Args:
        head: Prompt head whose current state defines the expected keys.
        state: Adapter state dictionary loaded from the checkpoint.

    Returns:
        The original state when keys match, or a copy with missing new-module keys
        taken from the head's zero-initialized defaults.

    Raises:
        ValueError: If keys are extra or a missing key is not a new optional module.
    """
    expected = set(head.state_dict())
    present = set(state)
    extra = present - expected
    if extra:
        raise ValueError(f"Zero-shot checkpoint has unexpected prompt-head keys: {sorted(extra)[:3]}.")
    missing = expected - present
    if not missing:
        return state
    new_prefixes = ("level_fusions.", "text_adapter.", "template_weighter.")
    if not all(key.startswith(new_prefixes) for key in missing):
        raise ValueError(f"Zero-shot checkpoint is missing prompt-head keys: {sorted(missing)[:3]}.")
    merged = dict(head.state_dict())
    merged.update(state)
    return merged


def _scalar(value: Any, name: str = "logit_scale") -> float:
    """Return a finite Python float from a scalar tensor or number.

    Args:
        value: Scalar tensor, Python number, or one-element sequence.
        name: Parameter name used in error messages.

    Returns:
        The scalar as a Python float.

    Raises:
        ValueError: If the value is not finite.
    """
    import math

    result = float(value.detach().cpu()) if hasattr(value, "detach") else float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _text_provenance(text: Any) -> dict[str, Any]:
    """Extract the model id, template and width from a bank or mapping.

    Args:
        text: ``TextBank``-like object or mapping with ``model``, ``template``
            and ``dim`` entries.

    Returns:
        A JSON-safe provenance mapping with the three documented keys.

    Raises:
        ValueError: If any required field is missing.
    """
    if isinstance(text, Mapping):
        source: Mapping[str, Any] = text
    else:
        source = {
            "model": getattr(text, "model", None),
            "template": getattr(text, "template", None),
            "dim": getattr(text, "dim", None),
        }
    if not {"model", "template", "dim"} <= set(source):
        raise ValueError("Text bank provenance must supply model, template and dim.")
    return {"model": str(source["model"]), "template": str(source["template"]), "dim": int(source["dim"])}
