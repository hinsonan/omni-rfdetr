"""Held-out depth evaluation and comparison helpers."""

from omni.depth.eval.compare import compare_runs, load_run, protocol_identity
from omni.depth.eval.compare_report import format_report
from omni.depth.eval.gates import GATES, LITERATURE, REPORTED
from omni.depth.eval.types import Run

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
