"""Schema-1 depth-head checkpoint save/load shared by training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omni.depth_training.core.storage import sha256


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
        "depth_head_state_dict": {k: v.detach().cpu().clone() for k, v in model.depth_head.state_dict().items()},
        "metadata": metadata or {},
    }


def load_depth_head(model: Any, path: Path, *, allow_untrained: bool = False) -> dict[str, Any]:
    """Strictly load head-only tensors; never deserialize arbitrary Python objects."""
    import torch

    from omni.prompts import fingerprint

    # Older training checkpoints may preserve torch.__version__ as a TorchVersion
    # subclass in JSON-safe provenance. Allow that metadata type while retaining
    # weights-only loading for all other checkpoint contents.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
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
    model.depth_head.load_state_dict(checkpoint["depth_head_state_dict"], strict=True)
    return {
        "checkpoint": str(path.resolve()),
        "sha256": sha256(path),
        "training_status": status,
        "base_fingerprint": checkpoint["base_fingerprint"],
        "metadata": checkpoint.get("metadata", {}),
    }
