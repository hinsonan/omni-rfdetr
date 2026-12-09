"""Geometry primitives shared by every depth data loader.

One place for the deterministic flip/crop decisions, the pixel mapping, the RGB
transform order and the mask-aware depth resize, so the collection loader and the
image-directory loader cannot drift apart.

Order is crop, then resize, then flip. ``OmniDataset`` has always used that order for
RGB and for depth; anything that reorders it silently misaligns image and target.
"""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F  # noqa: N812
from torchvision.transforms import functional as tvf  # type: ignore[import-untyped]

Crop = tuple[float, float, float, float]


def sample_crop_box(
    rng: random.Random,
    width: int,
    height: int,
    crop_scale: tuple[float, float],
    crop_ratio: tuple[float, float],
) -> Crop:
    """Sample a fractional ``(y0, x0, h_frac, w_frac)`` crop box in ``[0, 1]``.

    Args:
        rng: Seeded local RNG for this sample and epoch.
        width: Original image width in pixels.
        height: Original image height in pixels.
        crop_scale: ``(min, max)`` target area fraction.
        crop_ratio: ``(min, max)`` target aspect ratio.

    Returns:
        Fractional ``(y0, x0, h_frac, w_frac)`` crop coordinates.
    """
    area = width * height
    log_ratio = (math.log(crop_ratio[0]), math.log(crop_ratio[1]))
    for _ in range(10):
        target_area = area * rng.uniform(crop_scale[0], crop_scale[1])
        aspect = math.exp(rng.uniform(log_ratio[0], log_ratio[1]))
        crop_w = int(round(math.sqrt(target_area * aspect)))
        crop_h = int(round(math.sqrt(target_area / aspect)))
        if 0 < crop_w <= width and 0 < crop_h <= height:
            top = rng.randint(0, height - crop_h)
            left = rng.randint(0, width - crop_w)
            return (top / height, left / width, crop_h / height, crop_w / width)
    in_ratio = width / height
    if in_ratio < crop_ratio[0]:
        crop_w = width
        crop_h = max(1, min(height, int(round(crop_w / crop_ratio[0]))))
    elif in_ratio > crop_ratio[1]:
        crop_h = height
        crop_w = max(1, min(width, int(round(crop_h * crop_ratio[1]))))
    else:
        crop_w, crop_h = width, height
    top = (height - crop_h) // 2
    left = (width - crop_w) // 2
    return (top / height, left / width, crop_h / height, crop_w / width)


def pixel_crop(crop: Crop, height: int, width: int) -> tuple[int, int, int, int]:
    """Map a fractional crop box onto integer pixel bounds for a ``(height, width)`` grid.

    Args:
        crop: Fractional ``(y0, x0, h_frac, w_frac)`` coordinates in ``[0, 1]``.
        height: Target grid height.
        width: Target grid width.

    Returns:
        Integer ``(top, left, crop_h, crop_w)`` slice bounds with at least 1 pixel per side.
    """
    y0, x0, h_frac, w_frac = crop
    top = min(max(int(round(y0 * height)), 0), height - 1)
    left = min(max(int(round(x0 * width)), 0), width - 1)
    crop_h = max(1, min(int(round(h_frac * height)), height - top))
    crop_w = max(1, min(int(round(w_frac * width)), width - left))
    return top, left, crop_h, crop_w


def flip_decision(seed: int, epoch: int, sample_id: str, probability: float) -> bool:
    """Decide deterministically whether one sample is mirrored in this epoch.

    Hashing seed, epoch and sample id keeps flips reproducible regardless of worker
    order, which is what makes a resume replay the same augmentation stream.

    Args:
        seed: Recipe seed.
        epoch: Current epoch index.
        sample_id: Stable sample identifier.
        probability: Probability of mirroring.

    Returns:
        ``True`` when the image and its targets should be mirrored.
    """
    if probability <= 0:
        return False
    digest = hashlib.sha256(f"{seed}:{epoch}:{sample_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < probability


def crop_decision(
    seed: int,
    epoch: int,
    sample_id: str,
    probability: float,
    crop_scale: tuple[float, float],
    crop_ratio: tuple[float, float],
    width: int,
    height: int,
) -> Crop | None:
    """Sample a deterministic fractional crop box for one sample and epoch.

    Args:
        seed: Recipe seed.
        epoch: Current epoch index.
        sample_id: Stable sample identifier.
        probability: Probability of applying a crop at all.
        crop_scale: ``(min, max)`` target area fraction.
        crop_ratio: ``(min, max)`` target aspect ratio.
        width: Original image width in pixels.
        height: Original image height in pixels.

    Returns:
        Fractional ``(y0, x0, h_frac, w_frac)``, or ``None`` when no crop applies.
    """
    if probability <= 0:
        return None
    digest = hashlib.sha256(f"{seed}:{epoch}:{sample_id}:crop".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    if rng.random() >= probability:
        return None
    return sample_crop_box(rng, width, height, crop_scale, crop_ratio)


def read_rgb(path: Path, expected_wh: tuple[int, int] | None = None) -> tuple[Tensor, tuple[int, int]]:
    """Decode one image as float RGB ``[3,H,W]`` in ``[0,1]`` plus its original size.

    Args:
        path: Image file path.
        expected_wh: When given, the file must still have this ``(width, height)``.

    Returns:
        The tensor and the original ``(width, height)``.

    Raises:
        ValueError: If the decoded size disagrees with ``expected_wh``.
    """
    with Image.open(path) as original:
        width, height = original.size
        if expected_wh is not None and (width, height) != expected_wh:
            raise ValueError(f"RGB dimensions changed since preparation: {path}")
        tensor = tvf.to_tensor(original.convert("RGB"))
    return tensor, (width, height)


def crop_rgb(tensor: Tensor, crop: Crop | None, height: int, width: int) -> Tensor:
    """Slice an RGB tensor with a fractional crop box expressed in source geometry.

    Args:
        tensor: ``[3,H,W]`` image at source resolution.
        crop: Fractional crop box, or ``None``.
        height: Source height the box is expressed against.
        width: Source width the box is expressed against.

    Returns:
        The cropped tensor, or the input when ``crop`` is ``None``.
    """
    if crop is None:
        return tensor
    top, left, crop_h, crop_w = pixel_crop(crop, height, width)
    return tensor[:, top : top + crop_h, left : left + crop_w]


def resize_rgb(tensor: Tensor, hw: tuple[int, int]) -> Tensor:
    """Resize an RGB tensor to ``hw`` without antialiasing, matching model preprocessing.

    Args:
        tensor: ``[3,H,W]`` image.
        hw: Target ``(height, width)``.

    Returns:
        The resized tensor.
    """
    if tuple(tensor.shape[-2:]) == hw:
        return tensor
    resized: Tensor = tvf.resize(tensor, [hw[0], hw[1]], antialias=False)
    return resized


def apply_geometry(
    tensor: Tensor,
    *,
    crop: Crop | None,
    hw: tuple[int, int],
    flip: bool,
    source_wh: tuple[int, int],
) -> Tensor:
    """Apply crop, resize and mirror to an image-like tensor in the canonical order.

    Args:
        tensor: ``[C,H,W]`` tensor at source resolution.
        crop: Fractional crop box, or ``None``.
        hw: Output ``(height, width)``.
        flip: Whether to mirror horizontally.
        source_wh: Source ``(width, height)`` the crop box is expressed against.

    Returns:
        The transformed tensor at ``hw``.
    """
    width, height = source_wh
    tensor = crop_rgb(tensor, crop, height, width)
    tensor = resize_rgb(tensor, hw)
    return tensor.flip(-1) if flip else tensor


def masked_resize(depth: Tensor, valid: Tensor, hw: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """Resize inverse depth without letting invalid pixels bleed into valid ones.

    Bilinear resampling of a depth map that stores zero outside its validity mask
    drags neighbouring values toward zero. The teacher avoids this by dividing the
    interpolated map by the interpolated support and keeping only fully covered
    cells; this reproduces that rule for a cached map.

    Args:
        depth: ``[H,W]`` inverse depth, zero where invalid.
        valid: ``[H,W]`` boolean validity mask.
        hw: Target ``(height, width)``.

    Returns:
        The resized inverse depth (zero where invalid) and its validity mask.

    Raises:
        ValueError: If ``depth`` and ``valid`` disagree in shape.
    """
    if depth.shape != valid.shape:
        raise ValueError("Depth and validity must share one geometry.")
    if tuple(depth.shape) == hw:
        return depth, valid
    downsampling = hw[0] < depth.shape[0] or hw[1] < depth.shape[1]
    weights = F.interpolate(
        valid[None, None].float(), hw, mode="bilinear", align_corners=False, antialias=downsampling
    )[0, 0]
    resized = F.interpolate(
        depth[None, None], hw, mode="bilinear", align_corners=False, antialias=downsampling
    )[0, 0]
    resized = resized / weights.clamp_min(1e-6)
    covered = (weights > 0.999) & torch.isfinite(resized) & (resized > 0)
    return torch.where(covered, resized, torch.zeros_like(resized)), covered
