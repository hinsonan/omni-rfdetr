"""Subset job, manifest writer and deterministic row sampling."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omni.depth_training.core.storage import Budget, atomic_json, safe_path


@dataclass(frozen=True)
class FetchJob:
    dataset: str
    split: str
    count: int | None
    seed: int
    role: str
    excluded: frozenset[str]


@dataclass
class SubsetWriter:
    root: Path
    base: str
    manifest: dict[str, Any]
    budget: Budget

    @property
    def path(self) -> Path:
        return safe_path(self.root, f"{self.base}/manifest.json")

    def write(self) -> None:
        atomic_json(self.path, self.manifest, budget=self.budget)

    def complete(self) -> None:
        self.manifest["status"] = "complete"
        self.write()

    def fail(self, error: BaseException) -> None:
        self.manifest["error"] = str(error)
        self.write()


def sample_rows(
    rows: list[dict[str, Any]], count: int | None, seed: int, excluded: frozenset[str]
) -> list[dict[str, Any]]:
    """Hash-order stable IDs; increasing the limit preserves previous selections."""
    eligible = [row for row in rows if row["image_key"] not in excluded]
    eligible.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['image_key']}".encode()).digest())
    if count is not None and count > len(eligible):
        raise ValueError(f"Requested {count} images but only {len(eligible)} are eligible; no silent substitution.")
    return eligible if count is None else eligible[:count]


