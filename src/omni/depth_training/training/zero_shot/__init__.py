"""Zero-shot adaptation: detection data, text banks and query matching.

Torch-heavy names are exposed lazily so importing this package stays cheap.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DetectionDataset",
    "TextBank",
    "ZeroShotRecipe",
    "build_text_bank",
    "collate",
    "deterministic_split",
    "iou_matrix",
    "load_text_bank",
    "match_queries",
    "read_partition",
    "save_text_bank",
    "self_check",
    "train_zero_shot",
]


def __getattr__(name: str) -> Any:
    if name in {"DetectionDataset", "collate", "deterministic_split", "read_partition"}:
        from omni.depth_training.training.zero_shot import dataset

        return getattr(dataset, name)
    if name in {"TextBank", "build_text_bank", "load_text_bank", "save_text_bank"}:
        from omni.depth_training.training.zero_shot import text

        return getattr(text, name)
    if name in {"iou_matrix", "match_queries"}:
        from omni.depth_training.training.zero_shot import matching

        return getattr(matching, name)
    if name == "ZeroShotRecipe":
        from omni.depth_training.training.zero_shot.recipe import ZeroShotRecipe

        return ZeroShotRecipe
    if name == "train_zero_shot":
        from omni.depth_training.training.zero_shot.train import train_zero_shot

        return train_zero_shot
    if name == "self_check":
        from omni.depth_training.training.zero_shot.self_check import self_check

        return self_check
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
