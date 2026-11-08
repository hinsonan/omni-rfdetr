"""Depth adaptation: recipe, losses, optimizer, datasets and the training run.

Torch-heavy names are exposed lazily so importing this package stays cheap.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DepthDataset",
    "DepthRecipe",
    "NATIVE_RESOLUTION",
    "OmniDataset",
    "adaptation_loss",
    "build_datasets",
    "train_depth",
    "verify_datasets",
]


def __getattr__(name: str) -> Any:
    if name == "DepthRecipe":
        from omni.depth.training.recipe import DepthRecipe

        return DepthRecipe
    if name == "NATIVE_RESOLUTION":
        from omni.training.common.resolution import NATIVE_RESOLUTION

        return NATIVE_RESOLUTION
    if name == "OmniDataset":
        from omni.depth.training.dataset import OmniDataset

        return OmniDataset
    if name in {"DepthDataset", "build_datasets", "verify_datasets"}:
        from omni.depth.training import build

        return getattr(build, name)
    if name == "train_depth":
        from omni.depth.training.train import train_depth

        return train_depth
    if name == "adaptation_loss":
        from omni.depth.training.losses import adaptation_loss

        return adaptation_loss
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
