"""Frozen configuration for zero/few-shot detection dataset preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DetectionConfig:
    """Fully resolved ``omni data prepare --kind detection`` flags."""

    root: Path
    name: str
    protocol: str
    base_manifest: Path
    novel_manifest: Path | None
    class_split: Path | None = None
    min_instances: int = 20
    shots: int = 5
    episodes: int | None = None
    seed: int = 42
    dry_run: bool = False
    val_manifest: Path | None = None
    val_fraction: float | None = None
    storage: str = "symlink"
    held_out: Path | None = None
