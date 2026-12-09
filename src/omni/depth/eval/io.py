"""Evaluation input reads and display-only preview artifacts.

Ground truth and assets are read only through the manifest-verified paths, and
previews are rendered for inspection only; metrics never consume them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from omni.core.storage import safe_path

#: Rendered panel width in pixels; height follows the source aspect ratio.
PANEL_WIDTH = 320
#: Height reserved under each panel for its label.
LABEL_HEIGHT = 24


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


def write_preview(path: Path, image_path: Path, inverse: Any, gt: Any, support: Any) -> None:
    """Visualization scaling only; never used by metrics or saved prediction arrays."""

    def color(array: Any, valid: Any) -> Image.Image:
        array = np.asarray(array, dtype=np.float64)
        mask = np.asarray(valid, dtype=bool) & np.isfinite(array)
        rgb = np.zeros((*array.shape, 3), dtype=np.uint8)
        if mask.any():
            low, high = np.percentile(array[mask], [2, 98])
            normalized = np.clip((array - low) / max(float(high - low), 1e-12), 0, 1)
            normalized[~mask] = 0
            # Display-only ramp: red near, blue far. Not a metric colormap.
            colors = np.stack((normalized, np.sqrt(normalized), 1 - normalized), axis=-1)
            rgb[mask] = (colors[mask] * 255).astype(np.uint8)
        return Image.fromarray(rgb)

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    prediction = color(inverse, np.ones(np.shape(inverse), dtype=bool))
    panels = [image, prediction]
    labels = ["RGB", "Prediction inverse (display scaled)"]
    if gt is not None:
        target_inverse = np.divide(1.0, gt, out=np.zeros_like(gt, dtype=np.float64), where=np.asarray(gt) > 0)
        panels.append(color(target_inverse, support))
        labels.append("Ground truth inverse (display scaled)")
    height = max(1, round(PANEL_WIDTH * image.height / image.width))
    canvas = Image.new("RGB", (PANEL_WIDTH * len(panels), height + LABEL_HEIGHT), "white")
    draw = ImageDraw.Draw(canvas)
    for i, panel in enumerate(panels):
        canvas.paste(panel.resize((PANEL_WIDTH, height)), (i * PANEL_WIDTH, LABEL_HEIGHT))
        draw.text((i * PANEL_WIDTH + 2, 4), labels[i], fill="black")
    canvas.save(path)
