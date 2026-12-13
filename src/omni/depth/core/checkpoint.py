"""Schema-1 depth-head checkpoint save/load shared by training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omni.core.storage import sha256
from omni.depth.head import ADAPTER_PREFIX, ATTENTION_PREFIX


def save_depth_head(model: Any, *, trained: bool, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Construct the compact format accepted by evaluation (no optimizer/base copy).

    ``metadata`` must be JSON-safe; additional training fields may contain tensors.
    """
    from omni.prompts import fingerprint

    if model.depth_head is None:
        raise ValueError("Model has no depth head.")
    json.dumps(metadata or {}, allow_nan=False)
    return {
        "schema": 1,
        "kind": "omni-depth-head",
        "variant": model.variant,
        "target": "relative_inverse_depth",
        "base_fingerprint": fingerprint(model.base),
        "training_status": "trained" if trained else "untrained",
        "head_architecture": head_architecture(model.depth_head.state_dict()),
        "depth_head_state_dict": {k: v.detach().cpu().clone() for k, v in model.depth_head.state_dict().items()},
        "metadata": metadata or {},
    }


def load_depth_head(model: Any, path: Path, *, allow_untrained: bool = False) -> dict[str, Any]:
    """Load head-only tensors, defaulting layers absent from older checkpoints.

    A checkpoint written before the optional adapters/attention existed has no tensors
    for them. Those layers start as the identity, so restoring every stored tensor and
    leaving them at their initialized values reproduces the checkpoint's predictions;
    any other missing or unexpected tensor is still an error.
    """
    import torch

    from omni.prompts import fingerprint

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
    if checkpoint.get("base_fingerprint") != fingerprint(model.base):
        raise ValueError("Depth checkpoint belongs to different RF-DETR base parameters/buffers.")
    status = checkpoint.get("training_status")
    if status not in {"trained", "untrained"} or (status == "untrained" and not allow_untrained):
        raise ValueError("Checkpoint is untrained/unspecified; use --allow-untrained only for an explicit baseline.")
    json.dumps(checkpoint.get("metadata", {}), allow_nan=False)
    state = checkpoint["depth_head_state_dict"]
    architecture = _checkpoint_architecture(checkpoint, state)
    missing, unexpected = model.depth_head.load_state_dict(state, strict=False)
    optional_layers = ((ADAPTER_PREFIX, architecture["adapters"]), (ATTENTION_PREFIX, architecture["attention_blocks"]))
    optional_prefixes = tuple(prefix for prefix, present in optional_layers if not present)
    saved_blocks = architecture["attention_blocks"]
    if saved_blocks and missing:
        target_blocks = head_architecture(model.depth_head.state_dict())["attention_blocks"]
        optional_prefixes += tuple(f"{ATTENTION_PREFIX}layers.{index}." for index in range(saved_blocks, target_blocks))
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
        ``{"adapters": bool, "attention_blocks": int}`` matching the stored tensors.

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
        ``{"adapters": bool, "attention_blocks": int}``; a plain DPT head is ``False``/``0``.
    """
    blocks = 0
    for name in state:
        parts = name.split(".")
        if len(parts) > 2 and parts[0] == "attention" and parts[1] == "layers" and parts[2].isdigit():
            blocks = max(blocks, int(parts[2]) + 1)
    return {"adapters": any(name.startswith(ADAPTER_PREFIX) for name in state), "attention_blocks": blocks}


def _checkpoint_architecture(checkpoint: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Reject a declared optional layout that disagrees with its stored tensors."""
    inferred = head_architecture(state)
    if "head_architecture" in checkpoint and checkpoint["head_architecture"] != inferred:
        raise ValueError("Depth checkpoint architecture metadata does not match its stored tensors.")
    return inferred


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
