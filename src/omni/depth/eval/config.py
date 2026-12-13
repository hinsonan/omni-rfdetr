"""Frozen evaluation configuration, run and selection records, and teacher-gap gate tables.

Gates apply to the paired subset; ``REPORTED`` metrics are shown but never gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Default minimum paired coverage for ``eval compare`` to report ``passed``.
MIN_PAIRED_COVERAGE = 0.99


@dataclass(frozen=True)
class EvalConfig:
    """Fully resolved ``omni eval depth`` flags.

    Built once by ``eval_cli`` so no domain module sees an ``argparse`` object.
    ``manifest``/``checkpoint``/``base_weights`` are absolute paths after
    ``eval.run._validated_config`` has resolved them.
    """

    root: Path
    output: Path
    benchmarks: tuple[str, ...]
    manifest: tuple[Path, ...] | None = None
    collection: Path | None = None
    model: str = "omni"
    checkpoint: Path | None = None
    variant: str = "seg-nano"
    base_weights: Path | None = None
    allow_untrained: bool = False
    random_head: bool = False
    depth_adapters: bool = False
    depth_attention: int = 0
    device: str = "auto"
    precision: str = "fp32"
    process_res: int = 504
    kitti_crop: str | None = None
    nyuv2_crop: str = "standard"
    max_images: int | None = None
    previews: int = 3
    save_predictions: bool = False
    seed: int = 42
    cpu_threads: int = 1
    fail_fast: bool = False
    dry_run: bool = False
    min_coverage: float = 1.0


@dataclass(frozen=True)
class CompareConfig:
    """``omni eval compare`` inputs: two run directories and the bootstrap settings."""

    student: Path
    teacher: Path
    output: Path | None = None
    bootstrap: int = 2000
    seed: int = 42
    min_coverage: float = MIN_PAIRED_COVERAGE


@dataclass(frozen=True)
class Run:
    """One evaluation artifact directory."""

    path: Path
    summary: dict[str, Any]
    protocol: dict[str, Any]
    rows: list[dict[str, Any]]


@dataclass(frozen=True)
class Selection:
    """One validated held-out benchmark selection."""

    name: str
    manifest: dict[str, Any]
    rows: tuple[dict[str, Any], ...]
    pairs: dict[str, Any]
    annotation_records: tuple[dict[str, Any], ...]
    manifest_images: int
    benchmark_full_count: int
    source_index_count: int | None
    benchmark_metadata: dict[str, Any] | None
    selection_sha256: str

#: Floor for the teacher denominator so a near-zero metric cannot blow up the gap.
MIN_TEACHER_MAGNITUDE = 1e-8

GATES = {
    "abs_rel": {"direction": "lower", "allowance": 0.15},
    "delta1": {"direction": "higher", "allowance": 0.02},
    "pair_accuracy": {"direction": "higher", "allowance": 0.02},
}
REPORTED = {
    "sq_rel": {"direction": "lower", "allowance": 0.20},
    "rmse": {"direction": "lower", "allowance": 0.15},
    "rmse_log": {"direction": "lower", "allowance": 0.15},
    "log10": {"direction": "lower", "allowance": 0.15},
    "delta2": {"direction": "higher", "allowance": 0.01},
    "delta3": {"direction": "higher", "allowance": 0.005},
}
DENSE_METRICS = ("abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "delta1", "delta2", "delta3")

LITERATURE = {
    "depth_anything_v2": {
        "citation": "Yang et al., Depth Anything V2, arXiv:2406.09414",
        "note": "Author-protocol DA-2K accuracy is in the mid-to-high 90s; it is not an Omni number.",
    },
    "depth_anything_v3": {
        "citation": "Lin et al., Depth Anything 3, arXiv:2511.10647",
        "teacher": "depth-anything/DA3MONO-LARGE",
        "note": "DA3 predicts depth; Omni stores the reciprocal and evaluates inverse depth.",
    },
    "comparable": False,
}
