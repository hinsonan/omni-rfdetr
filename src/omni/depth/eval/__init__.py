"""Held-out depth evaluation and comparison helpers."""

from omni.depth.eval.compare import compare_runs, load_run, protocol_identity
from omni.depth.eval.config import GATES, LITERATURE, REPORTED, Run
from omni.depth.eval.report import format_report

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
