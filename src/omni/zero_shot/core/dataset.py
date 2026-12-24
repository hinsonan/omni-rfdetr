"""Detection partitions for zero-shot adaptation: rows, splits and batching.

Rows are read from the immutable JSONL partitions produced by ``omni data
prepare``. Boxes stay in native pixel xywh on disk and become normalized xyxy
here, so the frozen detector's query geometry can be matched against them.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms import functional as tvf  # type: ignore[import-untyped]

from omni.data.detection.readers import (
    deterministic_split,
    image_key,
    read_partition,
)

__all__ = ["DetectionDataset", "collate", "deterministic_split", "image_key", "read_partition"]


class DetectionDataset(Dataset[dict[str, Any]]):
    """Read detection images and their boxes for zero-shot adapter training.

    Boxes use the ordered ``classes`` list rather than any annotation id, because
    base and novel partitions maintain separate id namespaces. Images are resized
    to the frozen detector's native square resolution without augmentation, and
    the frozen detector is the only source of queries at train time.
    """

    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        classes: Sequence[str],
        resolution: int,
        means: Sequence[float],
        stds: Sequence[float],
        *,
        root: Path,
        augment: bool = False,
        source_category_ids: dict[str, int] | None = None,
    ) -> None:
        self.rows = list(rows)
        self.classes = tuple(classes)
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError("Classes must be nonempty and unique.")
        self.class_ids = {name: index for index, name in enumerate(self.classes)}
        self.source_to_class = (
            {
                int(source_category_ids[name]): index
                for index, name in enumerate(self.classes)
                if name in source_category_ids
            }
            if source_category_ids
            else {}
        )
        self.resolution = int(resolution)
        if self.resolution < 1:
            raise ValueError("Resolution must be positive.")
        self.means, self.stds = tuple(means), tuple(stds)
        if len(self.means) != 3 or len(self.stds) != 3:
            raise ValueError("Means and standard deviations must have three channels.")
        self.root = Path(root)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        with Image.open(self.root / row["image"]["path"]) as source:
            image = source.convert("RGB")
        tensor = tvf.to_tensor(image)
        tensor = tvf.resize(tensor, [self.resolution, self.resolution], antialias=False)
        boxes, labels = self._targets(row)
        if self.augment:
            tensor, boxes = self._augment(tensor, boxes)
        tensor = tvf.normalize(tensor, self.means, self.stds)
        return {
            "image": tensor,
            "boxes": boxes,
            "labels": labels,
            "image_key": image_key(row),
            "image_id": row.get("source", {}).get("image_id"),
            "image_wh": (int(row["image"]["width"]), int(row["image"]["height"])),
            "federated": self._federated(row),
        }

    def _federated(self, row: dict[str, Any]) -> dict[str, list[int]] | None:
        """Map optional LVIS federated source category IDs to dense class indices."""
        federated = row.get("federated")
        if not isinstance(federated, dict):
            return None
        mapping = self.source_to_class
        neg = [mapping[int(cid)] for cid in federated.get("negative_category_ids", []) if int(cid) in mapping]
        not_ex = [mapping[int(cid)] for cid in federated.get("not_exhaustive_category_ids", []) if int(cid) in mapping]
        return {"negative": neg, "not_exhaustive": not_ex}

    def _augment(self, tensor: Tensor, boxes: Tensor) -> tuple[Tensor, Tensor]:
        """Apply random horizontal flip and mild photometric jitter to one sample.

        Args:
            tensor: Resized ``[3,S,S]`` RGB tensor in ``[0, 1]``.
            boxes: Normalized ``[N,4]`` xyxy boxes in ``[0, 1]``.

        Returns:
            Augmented image tensor and updated normalized xyxy boxes.
        """
        if random.random() < 0.5:
            tensor = tvf.hflip(tensor)
            if len(boxes):
                boxes = torch.stack((1.0 - boxes[:, 2], boxes[:, 1], 1.0 - boxes[:, 0], boxes[:, 3]), dim=-1)
        tensor = tvf.adjust_brightness(tensor, random.uniform(0.85, 1.15))
        tensor = tvf.adjust_contrast(tensor, random.uniform(0.85, 1.15))
        tensor = tvf.adjust_saturation(tensor, random.uniform(0.85, 1.15))
        return tensor.clamp(0.0, 1.0), boxes

    def _targets(self, row: dict[str, Any]) -> tuple[Tensor, Tensor]:
        """Convert one row's native xywh boxes to normalized, clipped xyxy targets."""
        height = float(row["image"]["height"])
        width = float(row["image"]["width"])
        if width <= 0 or height <= 0:
            raise ValueError(f"Image size must be positive: {row['image']['path']}")
        boxes: list[list[float]] = []
        labels: list[int] = []
        for target in row["targets"]["detection"]["boxes"]:
            if target.get("iscrowd"):
                continue
            label = self.class_ids.get(target["class"])
            if label is None:
                continue
            x, y, w, h = (float(value) for value in target["bbox"])
            if not all(math.isfinite(value) for value in (x, y, w, h)) or w <= 0 or h <= 0:
                continue
            x0, y0 = min(max(x / width, 0.0), 1.0), min(max(y / height, 0.0), 1.0)
            x1, y1 = min(max((x + w) / width, 0.0), 1.0), min(max((y + h) / height, 0.0), 1.0)
            if x1 <= x0 or y1 <= y0:
                continue
            boxes.append([x0, y0, x1, y1])
            labels.append(label)
        return (
            torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            torch.tensor(labels, dtype=torch.int64),
        )


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack images and keep variable-length boxes, labels and federated metadata as lists."""
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "boxes": [item["boxes"] for item in batch],
        "labels": [item["labels"] for item in batch],
        "image_keys": [item["image_key"] for item in batch],
        "image_ids": [item.get("image_id") for item in batch],
        "image_wh": [item.get("image_wh") for item in batch],
        "federated": [item.get("federated") for item in batch],
    }
