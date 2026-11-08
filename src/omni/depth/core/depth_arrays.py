"""The stored relative-inverse-depth label contract.

Both collection preparation and dataset loading validate the same array format,
so the rules live here once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class DepthLabel:
    inverse: NDArray[np.float32]
    valid: NDArray[np.bool_]
    original_wh: list[int]
    teacher_hw: list[int]


def read_depth_label(path: Path) -> DepthLabel:
    with np.load(path, allow_pickle=False) as arrays:
        return DepthLabel(
            inverse=arrays["inverse_depth"],
            valid=arrays["valid_mask"],
            original_wh=arrays["original_wh"].tolist(),
            teacher_hw=arrays["teacher_hw"].tolist(),
        )


def validate_depth_label(
    label: DepthLabel,
    *,
    label_hw: list[int],
    original_wh: list[int],
    teacher_hw: list[int],
    expected_fraction: float | None = None,
) -> float:
    """Return the valid fraction after checking shape, dtype and geometry."""
    inverse, mask = label.inverse, label.valid
    if (
        inverse.ndim != 2
        or inverse.dtype not in (np.dtype("float16"), np.dtype("float32"))
        or mask.dtype != bool
        or mask.shape != inverse.shape
        or list(inverse.shape) != label_hw
        or label.original_wh != original_wh
        or label.teacher_hw != teacher_hw
        or len(teacher_hw) != 2
        or min(teacher_hw) <= 0
        or not np.isfinite(inverse).all()
        or (inverse[~mask] != 0).any()
        or not mask.any()
        or (inverse[mask] <= 0).any()
    ):
        raise ValueError("Invalid depth arrays/geometry.")
    fraction = float(mask.mean())
    if expected_fraction is not None and abs(fraction - expected_fraction) > 1e-8:
        raise ValueError("Depth validity statistics disagree.")
    return fraction
