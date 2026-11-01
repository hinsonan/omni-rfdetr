"""Shared evaluation run value object."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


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

