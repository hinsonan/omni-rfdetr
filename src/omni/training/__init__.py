"""Depth adaptation. Heavy imports stay in submodules so ``omni --help`` stays model-free."""

from omni.training.recipe import NATIVE_RESOLUTION, DepthRecipe

__all__ = ["DepthRecipe", "NATIVE_RESOLUTION"]
