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
    from omni.prompts import fingerprint

    if model.prompt_head is None:
        raise ValueError("Model has no prompt head.")
    json.dumps(metadata or {}, allow_nan=False)
    return {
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


def load_zero_shot_head(
    model: Any,
    path: Path,
    *,
    allow_untrained: bool = False,
    activate_decoder_adapter: bool = False,
) -> dict[str, Any]:
    """Strictly load adapter-only tensors; never deserialize arbitrary objects.

    Args:
        model: Detector whose ``prompt_head`` receives the adapter state.
        path: Best-model checkpoint file to read (``checkpoints/best_model/best_model.pt`` from a run).
        allow_untrained: Permit a checkpoint whose ``training_status`` is
            ``"untrained"``; intended only for an explicit baseline.
        activate_decoder_adapter: Run checkpoint decoder residual adapters on the ZSD
            side stream; pass true only for ZSD evaluation. Adapter weights are loaded
            either way, but remain inactive for standard/few-shot evaluation.

    Returns:
        Checkpoint path, digest, status, base fingerprint and metadata.

    Raises:
        ValueError: If the schema, kind, variant, fingerprint, status or adapter
            layout does not match this model.
    """
    import torch

    from omni.prompts import fingerprint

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
    has_decoder_adapter = any(str(key).startswith("decoder_adapter.") for key in adapter_state)
    if has_decoder_adapter and getattr(model.prompt_head, "decoder_adapter", None) is None:
        enable_adapter = getattr(model, "enable_decoder_adapter", None)
        if not callable(enable_adapter):
            raise ValueError("Checkpoint contains decoder adapters but the model cannot attach them.")
        rank, sites, layer_ids, kind = _decoder_adapter_layout(adapter_state)
        enable_adapter(rank=rank, sites=sites, layers=layer_ids, kind=kind)
    model.prompt_head.load_state_dict(adapter_state, strict=True)
    metadata = checkpoint.get("metadata", {})
    recipe = metadata.get("recipe") if isinstance(metadata, dict) else None
    improvements = recipe.get("prompt_head_improvements", True) if isinstance(recipe, dict) else True
    configure_prompt_head = getattr(model.prompt_head, "set_prompt_head_improvements", None)
    if callable(configure_prompt_head):
        configure_prompt_head(bool(improvements))
    toggle_adapter = getattr(model.prompt_head, "set_decoder_adapter_active", None)
    if callable(toggle_adapter):
        has_adapter = getattr(model.prompt_head, "decoder_adapter", None) is not None
        toggle_adapter(bool(activate_decoder_adapter and has_adapter))
    return {
        "checkpoint": str(Path(path).resolve()),
        "sha256": sha256(path),
        "training_status": status,
        "base_fingerprint": checkpoint["base_fingerprint"],
        "logit_scale": _scalar(checkpoint["logit_scale"], "logit_scale"),
        "logit_bias": _scalar(checkpoint["logit_bias"], "logit_bias"),
        "text": text,
        "metadata": checkpoint.get("metadata", {}),
    }


def _decoder_adapter_layout(adapter_state: dict[str, Any]) -> tuple[int, tuple[str, ...], tuple[int, ...], str]:
    """Infer decoder adapter rank, sites, layer indices and kind from state keys.

    Args:
        adapter_state: Checkpoint prompt-head state dictionary.

    Returns:
        ``(rank, sites, layer_ids, kind)`` reconstructed from adapter keys.

    Raises:
        ValueError: If no bottleneck projection exists, ranks disagree or a
            site name is unknown.
    """
    rank: int | None = None
    sites: set[str] = set()
    layer_ids: set[int] = set()
    residual = any(
        str(key).startswith("decoder_adapter.adapters.")
        and (".norm." in str(key) or str(key).endswith(".scale"))
        for key in adapter_state
    )
    for key, value in adapter_state.items():
        text = str(key)
        parts = text.split(".")
        if len(parts) < 6 or parts[:2] != ["decoder_adapter", "adapters"] or parts[-2:] != ["down", "weight"]:
            continue
        current_rank = int(value.shape[0])
        if rank is None:
            rank = current_rank
        elif rank != current_rank:
            raise ValueError("Checkpoint decoder adapter projections disagree on rank.")
        try:
            layer_ids.add(int(parts[2]))
        except ValueError as error:
            raise ValueError("Checkpoint decoder adapter has a malformed layer index.") from error
        sites.add(parts[3])
    if rank is None or not sites or not layer_ids:
        raise ValueError("Checkpoint decoder adapter state is missing its bottleneck projection.")
    kind = "residual" if residual else "lora"
    order = ("layer", "self_attn", "cross_attn", "ffn")
    allowed = {"cross_attn", "ffn"} if kind == "lora" else set(order)
    ordered_sites = tuple(site for site in order if site in sites)
    if len(ordered_sites) != len(sites) or not set(ordered_sites) <= allowed:
        raise ValueError("Checkpoint decoder adapter has an unknown site name.")
    return rank, ordered_sites, tuple(sorted(layer_ids)), kind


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
