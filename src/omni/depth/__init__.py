"""Depth adaptation on a frozen RF-DETR base. Heavy imports stay in submodules."""

from omni.depth.training.recipe import DepthRecipe
from omni.training.common.resolution import NATIVE_RESOLUTION

__all__ = ["DepthRecipe", "NATIVE_RESOLUTION"]
