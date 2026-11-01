"""Held-out depth evaluation and comparison helpers."""

from omni.depth_training.eval.compare import compare_runs, load_run, protocol_identity
from omni.depth_training.eval.compare_report import format_report
from omni.depth_training.eval.gates import GATES, LITERATURE, REPORTED
from omni.depth_training.eval.types import Run

__all__ = [
    "GATES",
    "LITERATURE",
    "REPORTED",
    "Run",
    "compare_runs",
    "format_report",
    "load_run",
    "protocol_identity",
]
