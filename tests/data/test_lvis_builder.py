"""Synthetic unit tests for OV-LVIS v1 dataset preparation and federated targets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from omni.core.storage import file_record
from omni.data.detection.lvis import (
    LvisConfig,
    build_lvis_classes,
    filter_lvis_annotations,
    prepare_lvis,
)
from omni.data.detection.readers import read_published_classes, read_published_partition
from omni.zero_shot.core.dataset import DetectionDataset, collate
from omni.zero_shot.eval.lvis import to_lvis_results
from omni.zero_shot.training.epoch import _apply_federated_ignore


def _write_rgb(root: Path, rel: str, color: tuple[int, int, int]) -> dict[str, Any]:
    """Write a small unique RGB PNG under ``root`` and return its file record."""
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), color=color).save(path)
    return file_record(root, path)


def _make_lvis_selection(
    root: Path,
    name: str,
    split: str,
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    categories: list[dict[str, Any]],
) -> Path:
    """Create a valid completed LVIS selection manifest and annotation file."""
    sel_dir = root / "selections" / "lvis" / name
    sel_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    for img in images:
        img_id = int(img["id"])
        rec = _write_rgb(
            root,
            f"raw/lvis/v1/images/{name}_{img_id}.png",
            ((img_id * 17) % 256, (img_id * 31) % 256, (img_id * 47) % 256),
        )
        samples.append(
            {
                "image_key": f"lvis-v1:{img['id']}",
                "image_id": img["id"],
                "status": "complete",
                "assets": {"rgb": rec},
            }
        )
    ann_path = sel_dir / "annotations.json"
    ann_path.write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": categories}),
        encoding="utf-8",
    )
    manifest_path = sel_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "status": "complete",
                "dataset": "lvis",
                "version": "v1",
                "split": split,
                "annotations": file_record(root, ann_path),
                "samples": samples,
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def _categories() -> list[dict[str, Any]]:
    """Return a tiny LVIS v1 category table covering frequent, common, and rare."""
    return [
        {"id": 10, "name": "dog", "frequency": "frequent", "def": "a canine", "synonyms": ["hound", "dog"]},
        {"id": 20, "name": "toaster", "frequency": "common", "def": "bread heater", "synonyms": ["bread_toaster"]},
        {"id": 30, "name": "axolotl", "frequency": "rare", "def": "amphibian", "synonyms": ["walking_fish"]},
    ]


def test_build_lvis_classes_splits_by_frequency() -> None:
    classes = build_lvis_classes(_categories())
    assert classes["base"] == ["dog", "toaster"]
    assert classes["novel"] == ["axolotl"]
    assert classes["source_category_ids"] == {"dog": 10, "toaster": 20, "axolotl": 30}
    assert classes["category_ids"] == {"dog": 1, "toaster": 2, "axolotl": 3}
    assert classes["synonyms"] == {"hound": "dog", "bread_toaster": "toaster", "walking_fish": "axolotl"}
    assert classes["counts"] == {"base": 2, "novel": 1, "frequent": 1, "common": 1, "rare": 1}


def test_prepare_lvis_publishes_federated_splits_and_official_assets(tmp_path: Path) -> None:
    cats = _categories()
    train_images = [
        {"id": 1, "width": 64, "height": 48, "neg_category_ids": [20], "not_exhaustive_category_ids": [10]},
        {"id": 2, "width": 64, "height": 48, "neg_category_ids": [10], "not_exhaustive_category_ids": []},
        {"id": 3, "width": 64, "height": 48, "neg_category_ids": [20], "not_exhaustive_category_ids": []},
    ]
    train_anns = [
        {"id": 101, "image_id": 1, "category_id": 10, "bbox": [4, 4, 20, 20], "segmentation": [[4, 4, 24, 4, 24, 24]]},
        # rare box in train -> must be stripped
        {"id": 102, "image_id": 1, "category_id": 30, "bbox": [30, 10, 12, 12]},
        {"id": 103, "image_id": 2, "category_id": 20, "bbox": [5, 5, 18, 18]},
        {"id": 104, "image_id": 3, "category_id": 10, "bbox": [6, 6, 15, 15]},
    ]
    val_images = [
        {"id": 10, "width": 64, "height": 48, "neg_category_ids": [30], "not_exhaustive_category_ids": []},
        {"id": 11, "width": 64, "height": 48, "neg_category_ids": [], "not_exhaustive_category_ids": [30]},
    ]
    val_anns = [
        # Image 10 has NO rare boxes -> must still be kept in test as an explicit negative!
        {"id": 201, "image_id": 10, "category_id": 10, "bbox": [2, 2, 10, 10]},
        {"id": 202, "image_id": 11, "category_id": 30, "bbox": [8, 8, 16, 16], "segmentation": [[8, 8, 24, 8, 24, 24]]},
    ]
    train_manifest = _make_lvis_selection(tmp_path, "v1-train", "train", train_images, train_anns, cats)
    eval_manifest = _make_lvis_selection(tmp_path, "v1-val", "val", val_images, val_anns, cats)

    dry_dest = prepare_lvis(
        LvisConfig(
            root=tmp_path,
            name="lvis-ovd",
            train_manifest=train_manifest,
            eval_manifest=eval_manifest,
            val_fraction=0.34,
            dry_run=True,
        )
    )
    assert not dry_dest.exists()

    dest = prepare_lvis(
        LvisConfig(
            root=tmp_path,
            name="lvis-ovd",
            train_manifest=train_manifest,
            eval_manifest=eval_manifest,
            val_fraction=0.34,
        )
    )
    assert dest.exists()
    dataset_json = dest / "dataset.json"
    dataset_doc = json.loads(dataset_json.read_text(encoding="utf-8"))
    assert dataset_doc["annotation_coverage"]["scheme"] == "lvis-federated"
    assert dataset_doc["annotation_coverage"]["known_novel_boxes_in_base"] == 1

    train_rows = read_published_partition(dataset_json, dataset_doc, "train")
    valid_rows = read_published_partition(dataset_json, dataset_doc, "valid")
    test_rows = read_published_partition(dataset_json, dataset_doc, "test")
    assert len(train_rows) == 2
    assert len(valid_rows) == 1
    # Both test images retained, including the one with 0 rare boxes.
    assert len(test_rows) == 2
    assert sorted(len(row["targets"]["detection"]["boxes"]) for row in test_rows) == [0, 1]

    # Rare boxes stripped from train/valid.
    for row in train_rows + valid_rows:
        assert all(box["class"] != "axolotl" for box in row["targets"]["detection"]["boxes"])
        assert "federated" in row

    # Official annotation assets exist and preserve masks + federated fields.
    test_official = json.loads((dest / "annotations/lvis_v1_test.json").read_text(encoding="utf-8"))
    assert len(test_official["images"]) == 2
    assert any("segmentation" in ann for ann in test_official["annotations"])

    # DetectionDataset passes mapped federated indices and _apply_federated_ignore masks unknown/not_exhaustive.
    classes_doc = read_published_classes(dataset_json, dataset_doc)
    ds = DetectionDataset(
        train_rows,
        classes_doc["base"],
        64,
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5),
        root=dest,
        source_category_ids=classes_doc["source_category_ids"],
    )
    batch = collate([ds[0], ds[1]])
    assert len(batch["federated"]) == 2
    assert all(isinstance(item, dict) for item in batch["federated"])

    target = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    _apply_federated_ignore(target, {"negative": [1], "not_exhaustive": [0]}, num_classes=2)
    assert target[0, 0].item() == 1.0  # matched positive stays 1.0
    assert target[1, 0].item() == -1.0  # not_exhaustive unmatched becomes -1.0
    assert target[0, 1].item() == 0.0  # verified negative stays 0.0
    assert target[1, 1].item() == 0.0

    # LVIS result conversion maps dense labels to original source_category_ids and enforces max_dets.
    results = to_lvis_results(
        [
            {
                "image_id": 11,
                "boxes": [[8.0, 8.0, 24.0, 24.0], [1.0, 1.0, 5.0, 5.0]],
                "scores": [0.9, 0.4],
                "labels": [0, 0],
            }
        ],
        class_names=["axolotl"],
        source_category_ids=classes_doc["source_category_ids"],
        max_dets=1,
    )
    assert results == [{"image_id": 11, "category_id": 30, "bbox": [8.0, 8.0, 16.0, 16.0], "score": 0.9}]


def test_filter_lvis_annotations_keeps_only_requested_images_and_categories() -> None:
    doc = {
        "images": [{"id": 1, "neg_category_ids": [20]}, {"id": 2, "neg_category_ids": []}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 10},
            {"id": 2, "image_id": 1, "category_id": 30},
            {"id": 3, "image_id": 2, "category_id": 10},
        ],
        "categories": _categories(),
    }
    filtered = filter_lvis_annotations(doc, {1}, {10})
    assert [img["id"] for img in filtered["images"]] == [1]
    assert [ann["id"] for ann in filtered["annotations"]] == [1]
    assert len(filtered["categories"]) == 3


def test_build_lvis_classes_rejects_invalid_frequency() -> None:
    with pytest.raises(ValueError, match="invalid frequency"):
        build_lvis_classes([{"id": 1, "name": "dog", "frequency": "unknown"}])
