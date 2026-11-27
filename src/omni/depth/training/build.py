"""Depth-only view and verification of existing immutable Omni collections.

This module does not download images, generate labels, or create another index.
Those operations are implemented in sibling modules. The held-out evaluation
bundle is never a dataset split here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omni.depth.training.dataset import OmniDataset, verify_dataset_asset


class DepthDataset(OmniDataset):
    """Read a collection's train or val RGB and pseudo-inverse-depth only.

    RGB is float32 CHW in [0, 1]; labels are float32 HW, larger means nearer,
    with a boolean validity mask. Geometry and deterministic flips are shared
    by image and target. Native-sized images require list collation.

    Depth-only extra images are already included in the published training split.
    """

    def __init__(
        self,
        collection: str | Path,
        split: str = "train",
        *,
        image_size: int | tuple[int, int] | None = None,
        horizontal_flip: float = 0.0,
        crop_prob: float = 0.0,
        crop_scale: tuple[float, float] = (0.5, 1.0),
        crop_ratio: tuple[float, float] = (0.75, 1.33),
        seed: int = 42,
        include_extra: bool = True,
    ) -> None:
        if not include_extra:
            raise ValueError("Depth-only extra images are part of train in the split layout; they cannot be excluded.")
        partitions: str | tuple[str, ...] = split
        super().__init__(
            collection,
            partitions,
            ("depth",),
            image_size=image_size,
            horizontal_flip=horizontal_flip,
            crop_prob=crop_prob,
            crop_scale=crop_scale,
            crop_ratio=crop_ratio,
            seed=seed,
        )


def build_datasets(
    collection: str | Path,
    *,
    image_size: int | tuple[int, int],
    horizontal_flip: float = 0.0,
    crop_prob: float = 0.0,
    crop_scale: tuple[float, float] = (0.5, 1.0),
    crop_ratio: tuple[float, float] = (0.75, 1.33),
    seed: int = 42,
) -> tuple[DepthDataset, DepthDataset]:
    """Construct paired train/val views; validation is never augmented."""
    return (
        DepthDataset(
            collection,
            "train",
            image_size=image_size,
            horizontal_flip=horizontal_flip,
            crop_prob=crop_prob,
            crop_scale=crop_scale,
            crop_ratio=crop_ratio,
            seed=seed,
        ),
        DepthDataset(collection, "val", image_size=image_size, seed=seed),
    )


def verify_datasets(train: DepthDataset, val: DepthDataset) -> dict[str, Any]:
    """Recheck all training assets and geometry; read-only and potentially slow.

    This verifies train/val indexes and taxonomy on construction, then hashes each
    RGB and label and loads every sample to check geometry/label validity. It also
    rejects train/val key and byte overlap. It does not revalidate the held-out
    evaluation bundle; use ``omni data prepare --dry-run`` for that preflight.
    """
    if train.root != val.root or train.collection != val.collection:
        raise ValueError("Train and val must come from the same collection.")
    keys: dict[str, set[str]] = {}
    hashes: dict[str, set[str]] = {}
    report: dict[str, Any] = {}
    for split, dataset in (("train", train), ("val", val)):
        keys[split], hashes[split] = set(), set()
        low_coverage = 0
        for index, row in enumerate(dataset.rows):
            if row["partition"] not in dataset.splits or row["sample_id"] in keys[split]:
                raise ValueError(f"Invalid or duplicate {split} sample: {row['sample_id']}")
            keys[split].add(row["sample_id"])
            image = row["image"]
            depth = row["targets"]["depth"]
            if depth["kind"] != "relative_inverse_depth" or depth["supervision"] != "pseudo":
                raise ValueError(f"Unexpected depth supervision: {row['sample_id']}")
            verify_dataset_asset(dataset.root, dataset.collection, image)
            verify_dataset_asset(dataset.root, dataset.collection, depth["asset"])
            hashes[split].add(image["sha256"])
            dataset[index]  # Also validates RGB dimensions and decoded labels.
            low_coverage += int(depth["valid_fraction"] < 0.1)
        report[split] = {"images": len(dataset), "source_valid_fraction_below_0_1": low_coverage}
    if keys["train"] & keys["val"] or hashes["train"] & hashes["val"]:
        raise ValueError("Train/val overlap by image key or RGB bytes.")
    return report
