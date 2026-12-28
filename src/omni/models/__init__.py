"""Model architectures: frozen RF-DETR wrapper and trainable sibling heads.

Heavy torch imports are loaded lazily so importing ``omni.models`` stays cheap.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "DepthHead": "omni.models.depth_head",
    "build_adapter_bundle": "omni.models.bundle",
    "build_model_bundle": "omni.models.bundle",
    "load_model_bundle": "omni.models.bundle",
    "read_bundle_manifest": "omni.models.bundle",
    "EncoderAdapters": "omni.models.depth_encoder",
    "LoadedModel": "omni.models.loader",
    "OmniRFDETR": "omni.models.rfdetr",
    "PromptHead": "omni.models.prompts",
    "PromptSupport": "omni.models.prompts",
    "load_omni_model": "omni.models.loader",
}


def __getattr__(name: str) -> Any:
    """Load model classes lazily so package import stays lightweight."""
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


__all__ = [*_LAZY_EXPORTS]
