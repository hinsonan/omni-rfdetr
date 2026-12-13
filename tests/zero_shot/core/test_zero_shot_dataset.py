"""Synthetic detection partitions: box conversion, split stability and collate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from torchvision.transforms import functional as tvf  # type: ignore[import-untyped]

from omni.zero_shot.core.dataset import (
    DetectionDataset,
    collate,
    deterministic_split,
    read_partition,
)

MEANS = (0.485, 0.456, 0.406)
STDS = (0.229, 0.224, 0.225)
RESOLUTION = 64
CLASSES = ("cat", "person")


def _row(sample_id: str, boxes: list[dict[str, Any]], *, path: str = "raw/a.jpg") -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "partition": "base",
        "image": {"path": path, "sha256": "0" * 64, "width": 40, "height": 20},
        "targets": {"detection": {"annotation_set": "synthetic", "boxes": boxes}},
    }


def _box(name: str, bbox: list[float], *, iscrowd: bool = False) -> dict[str, Any]:
    return {"class": name, "class_id": 0, "bbox": bbox, "iscrowd": iscrowd}


ROW = _row(
    "synthetic:1",
    [
        _box("person", [0, 0, 20, 10]),
        _box("cat", [10, 5, 20, 10]),
        _box("person", [30, 10, 40, 20]),
        _box("person", [100, 100, 0, 10]),
        _box("dog", [0, 0, 10, 10]),
    ],
)


def _dataset(root: Path, rows: list[dict[str, Any]], **kwargs: Any) -> DetectionDataset:
    """Build a detection dataset over ``rows`` with the shared CPU preprocessing."""
    return DetectionDataset(rows, CLASSES, RESOLUTION, MEANS, STDS, root=root, **kwargs)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Write the synthetic source image under ``raw/`` and return the data root."""
    (tmp_path / "raw").mkdir()
    Image.new("RGB", (40, 20), (200, 30, 10)).save(tmp_path / "raw" / "a.jpg", format="JPEG")
    return tmp_path


@pytest.fixture
def dataset(root: Path) -> DetectionDataset:
    """Return a one-row dataset over the synthetic image."""
    return _dataset(root, [ROW])


def test_item_converts_boxes_and_matches_prepare_image(dataset: DetectionDataset, root: Path) -> None:
    item = dataset[0]
    with Image.open(root / "raw" / "a.jpg") as source:
        stored = source.convert("RGB")
    expected = tvf.normalize(tvf.resize(tvf.to_tensor(stored), [RESOLUTION, RESOLUTION], antialias=False), MEANS, STDS)
    torch.testing.assert_close(item["image"], expected)
    assert tuple(item["image"].shape) == (3, RESOLUTION, RESOLUTION)
    torch.testing.assert_close(
        item["boxes"],
        torch.tensor([[0.0, 0.0, 0.5, 0.5], [0.25, 0.25, 0.75, 0.75], [0.75, 0.5, 1.0, 1.0]], dtype=torch.float32),
    )
    assert item["labels"].tolist() == [1, 0, 1]
    assert item["labels"].dtype == torch.int64
    assert item["image_key"] == "synthetic:1"
    assert len(dataset) == 1


def test_collate_stacks_images_and_keeps_lists(dataset: DetectionDataset) -> None:
    batch = collate([dataset[0], dataset[0]])
    assert tuple(batch["image"].shape) == (2, 3, RESOLUTION, RESOLUTION)
    assert len(batch["boxes"]) == 2
    assert tuple(batch["boxes"][0].shape) == (3, 4)
    assert batch["labels"][0].tolist() == [1, 0, 1]
    assert batch["image_keys"] == ["synthetic:1", "synthetic:1"]


def test_read_partition_preserves_rows(root: Path) -> None:
    path = root / "base.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in (ROW, ROW)) + "\n", encoding="utf-8")
    assert [row["sample_id"] for row in read_partition(path)] == ["synthetic:1", "synthetic:1"]


def test_split_is_stable_disjoint_and_hash_based() -> None:
    rows = [_row(f"synthetic:{index}", []) for index in range(40)]
    train, val = deterministic_split(rows, 0.25)
    again_train, again_val = deterministic_split(rows, 0.25)
    assert [row["sample_id"] for row in val] == [row["sample_id"] for row in again_val]
    assert [row["sample_id"] for row in train] == [row["sample_id"] for row in again_train]
    assert {row["sample_id"] for row in train} | {row["sample_id"] for row in val} == {
        row["sample_id"] for row in rows
    }
    assert not {row["sample_id"] for row in train} & {row["sample_id"] for row in val}
    expected = [
        row["sample_id"]
        for row in rows
        if int(hashlib.sha256(("val:" + row["sample_id"]).encode()).hexdigest()[:8], 16) / 2**32 < 0.25
    ]
    assert [row["sample_id"] for row in val] == expected
    assert val and train


def test_split_rejects_invalid_fractions() -> None:
    rows = [_row("synthetic:1", [])]
    assert deterministic_split(rows, 0.0)[1] == []
    with pytest.raises(ValueError):
        deterministic_split(rows, 1.0)
    with pytest.raises(ValueError):
        deterministic_split(rows, -0.1)


def test_iscrowd_boxes_are_filtered_out(root: Path) -> None:
    row = _row(
        "synthetic:crowd",
        [
            _box("person", [0, 0, 20, 10], iscrowd=False),
            _box("cat", [10, 5, 20, 10], iscrowd=True),
            {"class": "person", "class_id": 0, "bbox": [5, 5, 10, 10], "iscrowd": 1},
        ],
    )
    item = _dataset(root, [row])[0]
    assert len(item["boxes"]) == 1
    assert item["labels"].tolist() == [1]


def test_augment_flips_boxes_horizontally(root: Path) -> None:
    dataset = _dataset(root, [ROW], augment=True)
    with patch("omni.zero_shot.core.dataset.random.random", return_value=0.0), patch(
        "omni.zero_shot.core.dataset.random.uniform", return_value=1.0
    ):
        item = dataset[0]
    expected = torch.tensor(
        [[0.5, 0.0, 1.0, 0.5], [0.25, 0.25, 0.75, 0.75], [0.0, 0.5, 0.25, 1.0]], dtype=torch.float32
    )
    torch.testing.assert_close(item["boxes"], expected)
