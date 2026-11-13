"""Pixel rendering for one viewer sample: depth, validity overlay and boxes.

Every function here is pure: it takes arrays or images and returns a new image,
so the Gradio layer stays thin and the rendering can be tested directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib import colormaps
from numpy.typing import NDArray
from PIL import Image, ImageDraw

_BOX_COLORS = colormaps["tab20"]


def depth_panel(inverse: NDArray[Any], valid: NDArray[np.bool_], size: tuple[int, int]) -> Image.Image:
    """Colorize inverse depth at the RGB size; invalid pixels stay black.

    Scaling uses the 1st and 99th percentile of valid pixels in this image, so
    colors are only comparable within one sample.

    Args:
        inverse: Relative inverse depth at label resolution.
        valid: Boolean mask of pixels with a depth value.
        size: ``(width, height)`` of the RGB image to match.

    Returns:
        An RGB image of ``size``.
    """
    values = inverse[valid].astype(np.float32)
    rgb = np.zeros((*inverse.shape, 3), dtype=np.uint8)
    if values.size:
        low, high = np.percentile(values, [1, 99])
        scaled = np.clip((inverse.astype(np.float32) - low) / max(float(high - low), 1e-6), 0.0, 1.0)
        rgb = (colormaps["magma"](scaled)[..., :3] * 255).astype(np.uint8)
        rgb[~valid] = 0
    return Image.fromarray(rgb).resize(size, Image.Resampling.NEAREST)


def validity_overlay(image: Image.Image, valid: NDArray[np.bool_]) -> Image.Image:
    """Tint pixels without a depth value red over the RGB image.

    Args:
        image: RGB image.
        valid: Boolean mask at label resolution.

    Returns:
        A new RGB image with invalid pixels tinted.
    """
    mask = Image.fromarray(valid.astype(np.uint8) * 255).resize(image.size, Image.Resampling.NEAREST)
    pixels = np.asarray(image.convert("RGB")).copy()
    invalid = np.asarray(mask) == 0
    pixels[invalid] = (pixels[invalid] * 0.3 + np.array([255, 0, 0]) * 0.7).astype(np.uint8)
    return Image.fromarray(pixels)


def draw_boxes(image: Image.Image, boxes: Sequence[dict[str, Any]], class_index: dict[str, int]) -> Image.Image:
    """Draw ground-truth boxes with one color per class.

    Args:
        image: RGB image.
        boxes: Rows with ``class`` and native ``bbox`` ``[x, y, w, h]``.
        class_index: Position of each class name, used to pick its color.

    Returns:
        A new RGB image with boxes and class labels drawn.
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for box in boxes:
        name = str(box["class"])
        x, y, width, height = (float(value) for value in box["bbox"])
        red, green, blue, _ = _BOX_COLORS(class_index.get(name, 0) % 20)
        color = (int(red * 255), int(green * 255), int(blue * 255))
        draw.rectangle([x, y, x + width, y + height], outline=color, width=3)
        draw.text((x + 3, max(y - 12, 0)), name, fill=color)
    return canvas


def depth_stats(
    inverse: NDArray[Any], valid: NDArray[np.bool_], original_wh: list[int], teacher_hw: list[int]
) -> dict[str, Any]:
    """Summarize one depth label for the stats panel.

    Args:
        inverse: Relative inverse depth at label resolution.
        valid: Boolean mask at label resolution.
        original_wh: Source image ``[width, height]``.
        teacher_hw: Teacher resolution ``[height, width]``.

    Returns:
        Shape, dtype, valid fraction, value range and geometry.
    """
    values = inverse[valid]
    return {
        "label_shape": list(inverse.shape),
        "dtype": str(inverse.dtype),
        "valid_fraction": round(float(valid.mean()), 4),
        "inverse_min": float(values.min()) if values.size else None,
        "inverse_max": float(values.max()) if values.size else None,
        "original_wh": original_wh,
        "teacher_hw": teacher_hw,
    }


def box_table(boxes: Sequence[dict[str, Any]], novel: frozenset[str]) -> list[list[Any]]:
    """Return one table row per box: class, novel flag, crowd flag and rounded box.

    Args:
        boxes: Ground-truth rows.
        novel: Class names belonging to the novel split.

    Returns:
        Rows matching the detection table headers in the app.
    """
    return [
        [
            str(box["class"]),
            str(box["class"]) in novel,
            bool(box.get("iscrowd", False)),
            *(round(float(value), 1) for value in box["bbox"]),
        ]
        for box in boxes
    ]
