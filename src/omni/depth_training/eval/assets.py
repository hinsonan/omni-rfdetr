"""Evaluation asset lookup and native array loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from omni.depth_training.core.storage import safe_path


def asset_for_role(row: dict[str, Any], role: str) -> dict[str, Any]:
    """Return the single asset with ``role``; manifests must never be ambiguous.

    A missing ``role`` means "rgb", matching the fetch manifests.
    """
    matches = [a for a in row["assets"] if a.get("role", "rgb") == role]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {role} asset for {row['image_key']}, found {len(matches)}.")
    asset: dict[str, Any] = matches[0]
    return asset


def load_npy(path: Path) -> Any:
    array = np.load(path, allow_pickle=False)
    if not isinstance(array, np.ndarray):
        raise ValueError(f"Expected NPY, not an array archive: {path}")
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2 or array.dtype.kind not in "bfiu":
        raise ValueError(f"Expected numeric native 2D array: {path}")
    return array


def load_ground_truth(root: Path, row: dict[str, Any]) -> tuple[Any, Any]:
    """Load ``(depth, valid_mask)`` for a dense-benchmark row."""
    return (
        load_npy(safe_path(root, asset_for_role(row, "depth")["path"])),
        load_npy(safe_path(root, asset_for_role(row, "valid_mask")["path"])),
    )
