"""Frozen configuration for held-out evaluation and teacher-gap comparison."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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
    device: str = "auto"
    precision: str = "fp32"
    process_res: int = 504
    kitti_split: str = "eigen_benchmark"
    kitti_crop: str | None = None
    nyuv2_crop: str = "standard"
    max_images: int | None = None
    previews: int = 3
    save_predictions: bool = False
    seed: int = 42
    cpu_threads: int = 1
    fail_fast: bool = False
    dry_run: bool = False


@dataclass(frozen=True)
class CompareConfig:
    """``omni eval compare`` inputs: two run directories and the bootstrap settings."""

    student: Path
    teacher: Path
    output: Path | None = None
    bootstrap: int = 2000
    seed: int = 42
