"""Synthetic detection partitions: box conversion, split stability and collate."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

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


class DetectionDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        (self.root / "raw").mkdir()
        self.image = Image.new("RGB", (40, 20), (200, 30, 10))
        self.image.save(self.root / "raw" / "a.jpg", format="JPEG")
        self.row = _row(
            "synthetic:1",
            [
                _box("person", [0, 0, 20, 10]),
                _box("cat", [10, 5, 20, 10]),
                _box("person", [30, 10, 40, 20]),
                _box("person", [100, 100, 0, 10]),
                _box("dog", [0, 0, 10, 10]),
            ],
        )
        self.dataset = DetectionDataset(
            [self.row], CLASSES, RESOLUTION, MEANS, STDS, root=self.root
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_item_converts_boxes_and_matches_prepare_image(self) -> None:
        item = self.dataset[0]
        with Image.open(self.root / "raw" / "a.jpg") as source:
            stored = source.convert("RGB")
        expected = tvf.normalize(
            tvf.resize(tvf.to_tensor(stored), [RESOLUTION, RESOLUTION], antialias=False),
            MEANS,
            STDS,
        )
        torch.testing.assert_close(item["image"], expected)
        self.assertEqual(tuple(item["image"].shape), (3, RESOLUTION, RESOLUTION))
        torch.testing.assert_close(
            item["boxes"],
            torch.tensor(
                [[0.0, 0.0, 0.5, 0.5], [0.25, 0.25, 0.75, 0.75], [0.75, 0.5, 1.0, 1.0]],
                dtype=torch.float32,
            ),
        )
        self.assertEqual(item["labels"].tolist(), [1, 0, 1])
        self.assertEqual(item["labels"].dtype, torch.int64)
        self.assertEqual(item["image_key"], "synthetic:1")
        self.assertEqual(len(self.dataset), 1)

    def test_collate_stacks_images_and_keeps_lists(self) -> None:
        batch = collate([self.dataset[0], self.dataset[0]])
        self.assertEqual(tuple(batch["image"].shape), (2, 3, RESOLUTION, RESOLUTION))
        self.assertEqual(len(batch["boxes"]), 2)
        self.assertEqual(tuple(batch["boxes"][0].shape), (3, 4))
        self.assertEqual(batch["labels"][0].tolist(), [1, 0, 1])
        self.assertEqual(batch["image_keys"], ["synthetic:1", "synthetic:1"])

    def test_read_partition_preserves_rows(self) -> None:
        path = self.root / "base.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in (self.row, self.row)) + "\n", encoding="utf-8")
        rows = read_partition(path)
        self.assertEqual([row["sample_id"] for row in rows], ["synthetic:1", "synthetic:1"])

    def test_split_is_stable_disjoint_and_hash_based(self) -> None:
        rows = [_row(f"synthetic:{index}", []) for index in range(40)]
        train, val = deterministic_split(rows, 0.25)
        again_train, again_val = deterministic_split(rows, 0.25)
        self.assertEqual([row["sample_id"] for row in val], [row["sample_id"] for row in again_val])
        self.assertEqual([row["sample_id"] for row in train], [row["sample_id"] for row in again_train])
        self.assertEqual(
            {row["sample_id"] for row in train} | {row["sample_id"] for row in val},
            {row["sample_id"] for row in rows},
        )
        self.assertFalse({row["sample_id"] for row in train} & {row["sample_id"] for row in val})
        expected = [
            row["sample_id"]
            for row in rows
            if int(hashlib.sha256(("val:" + row["sample_id"]).encode()).hexdigest()[:8], 16) / 2**32 < 0.25
        ]
        self.assertEqual([row["sample_id"] for row in val], expected)
        self.assertTrue(val)
        self.assertTrue(train)

    def test_split_rejects_invalid_fractions(self) -> None:
        rows = [_row("synthetic:1", [])]
        self.assertEqual(deterministic_split(rows, 0.0)[1], [])
        with self.assertRaises(ValueError):
            deterministic_split(rows, 1.0)
        with self.assertRaises(ValueError):
            deterministic_split(rows, -0.1)

    def test_iscrowd_boxes_are_filtered_out(self) -> None:
        row = _row(
            "synthetic:crowd",
            [
                _box("person", [0, 0, 20, 10], iscrowd=False),
                _box("cat", [10, 5, 20, 10], iscrowd=True),
                {"class": "person", "class_id": 0, "bbox": [5, 5, 10, 10], "iscrowd": 1},
            ],
        )
        dataset = DetectionDataset([row], CLASSES, RESOLUTION, MEANS, STDS, root=self.root)
        item = dataset[0]
        self.assertEqual(len(item["boxes"]), 1)
        self.assertEqual(item["labels"].tolist(), [1])

    def test_augment_flips_boxes_horizontally(self) -> None:
        dataset = DetectionDataset([self.row], CLASSES, RESOLUTION, MEANS, STDS, root=self.root, augment=True)
        with patch("omni.zero_shot.core.dataset.random.random", return_value=0.0), patch(
            "omni.zero_shot.core.dataset.random.uniform", return_value=1.0
        ):
            item = dataset[0]
        expected = torch.tensor(
            [[0.5, 0.0, 1.0, 0.5], [0.25, 0.25, 0.75, 0.75], [0.0, 0.5, 0.25, 1.0]],
            dtype=torch.float32,
        )
        torch.testing.assert_close(item["boxes"], expected)


if __name__ == "__main__":
    unittest.main()
