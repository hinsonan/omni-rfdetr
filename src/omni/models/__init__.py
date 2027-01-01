"""Model architectures: frozen RF-DETR wrapper and trainable sibling heads.

Heavy torch imports are loaded lazily so importing ``omni.models`` stays cheap.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any


def label_names(labels: Any, classes: Mapping[int, str] | Sequence[str]) -> list[str]:
    """Map integer prediction labels to human-readable class names.

    Args:
        labels: Integer label IDs/indices from a prediction tensor or sequence.
        classes: Mapping from integer ID to class name, or ordered class names.

    Returns:
        Class names in input order; unknown IDs are rendered as decimal strings.
    """
    mapping = classes if isinstance(classes, Mapping) else dict(enumerate(classes))
    values = labels.tolist() if hasattr(labels, "tolist") else list(labels)
    return [str(mapping.get(int(value), int(value))) for value in values]


def format_predictions(
    prediction: Mapping[str, Any],
    classes: Mapping[int, str] | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert one ``predict`` result to plain Python values and optional names.

    Args:
        prediction: Mapping returned by ``OmniRFDETR.predict``.
        classes: Optional detector ID-to-name mapping or ordered class names.
            When provided, adds ``label_names`` for the ``labels`` key.

    Returns:
        A dictionary with tensors converted to plain Python lists without
        requiring matplotlib, OpenCV or pandas.
    """
    formatted: dict[str, Any] = {}
    for key, value in prediction.items():
        formatted[key] = value.tolist() if hasattr(value, "tolist") else value
    if classes is not None and "labels" in formatted:
        formatted["label_names"] = label_names(formatted["labels"], classes)
    return formatted


_LAZY_EXPORTS = {
    "DEFAULT_TEMPLATES": "omni.zero_shot.core.text",
    "DepthHead": "omni.models.depth_head",
    "build_model_bundle": "omni.models.bundle",
    "build_text_bank": "omni.zero_shot.core.text",
    "load_model_bundle": "omni.models.bundle",
    "read_bundle_manifest": "omni.models.bundle",
    "EncoderAdapters": "omni.models.depth_encoder",
    "LoadedModel": "omni.models.loader",
    "OmniRFDETR": "omni.models.rfdetr",
    "PromptHead": "omni.models.prompts",
    "PromptSupport": "omni.models.prompts",
    "load_omni_model": "omni.models.loader",
    "load_omni_checkpoint": "omni.models.loader",
    "prepare_text_support": "omni.models.prompts",
}


def __getattr__(name: str) -> Any:
    """Load model classes lazily so package import stays lightweight."""
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


__all__ = [*_LAZY_EXPORTS, "label_names", "format_predictions"]
