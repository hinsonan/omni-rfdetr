"""Torch-free index helpers for detection partitions and deterministic splits.

Keeping row reading and the validation split out of ``dataset.py`` lets
``omni train detect --dry-run`` inspect a dataset without importing torch or
building a model.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def image_key(row: dict[str, Any]) -> str:
    """Return the stable image identity used for splits and joins."""
    sample_id = row.get("sample_id")
    return str(sample_id) if sample_id else str(row["image"]["path"])


def read_partition(path: Path) -> list[dict[str, Any]]:
    """Read one JSONL partition, preserving file order and skipping blank lines.

    Args:
        path: Partition file such as ``base.jsonl`` or ``query.jsonl``.

    Returns:
        Parsed object rows in file order.

    Raises:
        ValueError: If a line is not a JSON object.
    """
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Partition row is not an object: {path}")
                rows.append(value)
    return rows


def deterministic_split(
    rows: Sequence[dict[str, Any]],
    fraction: float,
    *,
    key: str = "val:",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows by a stable image-key digest, returning ``(train, val)``.

    The holdout is independent of RNG state and worker order, so rerunning the
    same recipe selects the same validation images. ``fraction`` is the share
    kept for validation and must lie in ``[0, 1)``.

    Args:
        rows: Base partition rows.
        fraction: Share kept for validation, in ``[0, 1)``.
        key: Digest prefix separating this split from other hash uses.

    Returns:
        The ``(train, val)`` row lists in file order.

    Raises:
        ValueError: If ``fraction`` is outside ``[0, 1)``.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError("Validation fraction must lie in [0, 1).")
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for row in rows:
        (val if _val_bucket(image_key(row), key) < fraction else train).append(row)
    return train, val


def _val_bucket(value: str, key: str) -> float:
    """Map one image key into [0,1) with a stable SHA-256 digest.

    Args:
        value: Stable image identity.
        key: Digest prefix separating this split from other hash uses.

    Returns:
        A deterministic bucket in ``[0, 1)``.
    """
    digest = hashlib.sha256((key + value).encode()).hexdigest()
    return int(digest[:8], 16) / 2**32
