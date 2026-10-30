"""Held-out evaluation. ``omni.eval_depth`` remains the implementation module."""

from omni.eval.reference import LITERATURE, compare_to_teacher, format_report
from omni.eval_depth import depth_checkpoint, load_depth_checkpoint, run_evaluation

__all__ = [
    "LITERATURE",
    "compare_to_teacher",
    "depth_checkpoint",
    "format_report",
    "load_depth_checkpoint",
    "run_evaluation",
]
