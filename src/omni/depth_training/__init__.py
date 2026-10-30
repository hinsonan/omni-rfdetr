"""Depth adaptation on a frozen RF-DETR base. Heavy imports stay in submodules."""

from omni.depth_training.recipe import NATIVE_RESOLUTION, DepthRecipe

__all__ = ["DepthRecipe", "NATIVE_RESOLUTION"]
