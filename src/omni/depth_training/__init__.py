"""Depth adaptation on a frozen RF-DETR base. Heavy imports stay in submodules."""

from omni.depth_training.training.common.resolution import NATIVE_RESOLUTION
from omni.depth_training.training.depth.recipe import DepthRecipe

__all__ = ["DepthRecipe", "NATIVE_RESOLUTION"]
