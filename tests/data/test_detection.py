"""Detection label extraction and class-split regression tests; CPU fixtures only."""

from __future__ import annotations

from pathlib import Path

import pytest
from factories import manifest_asset_record, write_json

from omni.core.storage import Budget
from omni.data.detection.labels import detection_label_set, detection_labels
from omni.data.detection.taxonomy import (
    COCO_CLASSES,
    DEFAULT_BLOCKLIST,
    DEFAULT_SYNONYMS,
    build_class_split,
    canonical_name,
)

BY = "https://creativecommons.org/licenses/by/4.0/"

BOX_HEADER = (
    "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,"
    "IsGroupOf,IsDepiction,IsInside\n"
)
BOX_ROWS = (
    "aaa,xclick,/m/01,1,0.1,0.2,0.3,0.4,0,0,0,0,0\n"
    "aaa,xclick,/m/02,1,0.5,0.6,0.7,0.8,1,0,0,0,0\n"
    "bbb,xclick,/m/03,1,0.2,0.4,0.1,0.5,0,1,1,0,0\n"
    "zzz,xclick,/m/01,1,0.1,0.2,0.3,0.4,0,0,0,0,0\n"
)
CLASS_ROWS = "LabelName,DisplayName\n/m/01,Dog\n/m/02,Cat\n/m/03,Automobile\n"


def test_canonical_name_folds_curated_synonyms_and_case() -> None:
    assert canonical_name("Automobile", DEFAULT_SYNONYMS) == "car"
    assert canonical_name("Mobile phone", DEFAULT_SYNONYMS) == "cell phone"
    assert canonical_name("Doughnut", DEFAULT_SYNONYMS) == "donut"
    assert canonical_name("Dog", DEFAULT_SYNONYMS) == "dog"
    assert canonical_name("  Novel Thing ", DEFAULT_SYNONYMS) == "novel thing"


def test_class_split_keeps_base_blocks_and_rare_classes() -> None:
    rows = [
        *({"ImageID": f"w{i}", "class_name": "Wheelchair", "canonical_name": "wheelchair"} for i in range(3)),
        *({"ImageID": f"t{i}", "class_name": "Telescope", "canonical_name": "telescope"} for i in range(2)),
        *({"ImageID": f"b{i}", "class_name": "Tennis ball", "canonical_name": "tennis ball"} for i in range(3)),
        *({"ImageID": f"c{i}", "class_name": "Automobile", "canonical_name": "car"} for i in range(4)),
        *({"ImageID": f"f{i}", "class_name": "Furniture", "canonical_name": "furniture"} for i in range(4)),
        *({"ImageID": "l0", "class_name": "Llama", "canonical_name": "llama"} for _ in range(1)),
    ]
    split = build_class_split(rows, min_instances=2)
    assert split["base"] == list(COCO_CLASSES)
    assert split["novel"] == ["wheelchair", "telescope"]
    assert split["excluded"] == ["furniture", "llama", "tennis ball"]
    assert split["counts"] == {"base": 80, "novel": 2}
    assert "car" in split["base"]
    assert "car" not in split["novel"]
    assert "furniture" in DEFAULT_BLOCKLIST


def test_custom_base_canonicalized_hyponyms_and_crowd_excluded() -> None:
    rows = [
        *({"ImageID": f"c{i}", "class_name": "Automobile", "canonical_name": "car"} for i in range(3)),
        *({"ImageID": f"t{i}", "class_name": "Coffee table", "canonical_name": "coffee table"} for i in range(3)),
        *({"ImageID": f"x{i}", "class_name": "Taxi", "canonical_name": "taxi"} for i in range(3)),
        *({"ImageID": f"g{i}", "class_name": "Accordion", "canonical_name": "accordion", "IsGroupOf": True}
          for i in range(3)),
        *({"ImageID": f"w{i}", "class_name": "Wheelchair", "canonical_name": "wheelchair", "IsGroupOf": False}
          for i in range(2)),
    ]
    coco_split = build_class_split(rows, min_instances=2)
    assert coco_split["novel"] == ["wheelchair"]
    assert "coffee table" in coco_split["excluded"]
    assert "taxi" in coco_split["excluded"]
    assert "accordion" not in coco_split["novel"]

    custom = build_class_split(rows, min_instances=2, base_classes=["Automobile", "  Dog "])
    assert custom["base"] == ["car", "dog"]
    assert "car" not in custom["novel"]
    assert "wheelchair" in custom["novel"]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def budget(root: Path) -> Budget:
    return Budget(root, 0, 10_000_000, 0)


def _openimages_selection(root: Path) -> Path:
    """Write raw Open Images CSVs and a selection manifest selecting aaa/bbb."""
    raw = root / "raw/openimages/v7"
    raw.mkdir(parents=True)
    boxes = raw / "oidv6-train-annotations-bbox.csv"
    classes = raw / "oidv7-class-descriptions-boxable.csv"
    boxes.write_text(BOX_HEADER + BOX_ROWS)
    classes.write_text(CLASS_ROWS)
    manifest_path = root / "selections/openimages/train-novel/manifest.json"
    write_json(
        manifest_path,
        {
            "schema": 1,
            "status": "complete",
            "dataset": "openimages",
            "version": "v7",
            "split": "train",
            "role": "train",
            "samples": [
                {
                    "id": image_id,
                    "image_key": f"openimages-v7:{image_id}",
                    "status": "complete",
                    "image": {"id": image_id, "license": BY},
                }
                for image_id in ("aaa", "bbb")
            ],
            "sources": [
                manifest_asset_record(root, boxes),
                manifest_asset_record(root, classes),
            ],
            "annotations": [],
        },
    )
    return manifest_path


def _coco_selection(root: Path) -> Path:
    """Write a COCO instances subset and a selection manifest selecting 1/2."""
    directory = root / "selections/coco/train"
    directory.mkdir(parents=True)
    annotations = directory / "annotations.json"
    write_json(
        annotations,
        {
            "images": [
                {"id": 1, "file_name": "1.png", "width": 8, "height": 6},
                {"id": 2, "file_name": "2.png", "width": 8, "height": 6},
            ],
            "annotations": [
                {"id": 10, "image_id": 1, "category_id": 1, "bbox": [1, 1, 3, 4], "iscrowd": 0},
                {"id": 11, "image_id": 2, "category_id": 2, "bbox": [0, 0, 4, 3], "iscrowd": 1},
            ],
            "categories": [
                {"id": 1, "name": "person"},
                {"id": 2, "name": "hair drier"},
            ],
        },
    )
    manifest_path = directory / "manifest.json"
    write_json(
        manifest_path,
        {
            "schema": 1,
            "status": "complete",
            "dataset": "coco",
            "version": "2017",
            "split": "train",
            "role": "train",
            "samples": [
                {"id": image_id, "image_key": f"coco2017:{image_id}", "status": "complete"}
                for image_id in (1, 2)
            ],
            "sources": [],
            "annotations": [manifest_asset_record(root, annotations)],
        },
    )
    return manifest_path


def test_openimages_boxes_are_subset_and_normalized(root: Path, budget: Budget) -> None:
    manifest = _openimages_selection(root)
    rows, classes = detection_labels(root, manifest, budget)

    assert [row["ImageID"] for row in rows] == ["aaa", "aaa", "bbb"]
    assert [row["class_name"] for row in rows] == ["Dog", "Cat", "Automobile"]
    assert [row["canonical_name"] for row in rows] == ["dog", "cat", "car"]
    assert rows[0]["LabelName"] == "/m/01"
    assert (rows[0]["XMin"], rows[0]["XMax"]) == (0.1, 0.2)
    assert rows[1]["IsOccluded"]
    assert rows[2]["IsTruncated"]
    assert rows[2]["IsGroupOf"]
    assert classes["classes"] == {"Automobile": "/m/03", "Cat": "/m/02", "Dog": "/m/01"}
    assert classes["counts"] == {"Automobile": 1, "Cat": 1, "Dog": 1}

    relative = detection_label_set(manifest)
    assert relative == "labels/detection/openimages-v7-train-novel"
    assert (root / relative / "boxes.jsonl").is_file()
    assert (root / relative / "classes.json").is_file()

    again, _ = detection_labels(root, manifest, budget)
    assert again == rows


def test_coco_instances_are_normalized_from_bbox(root: Path, budget: Budget) -> None:
    manifest = _coco_selection(root)
    rows, classes = detection_labels(root, manifest, budget)

    assert [row["ImageID"] for row in rows] == ["1", "2"]
    assert [row["class_name"] for row in rows] == ["person", "hair drier"]
    assert rows[0]["canonical_name"] == "person"
    assert rows[0]["XMin"] == pytest.approx(1 / 8)
    assert rows[0]["XMax"] == pytest.approx(4 / 8)
    assert rows[0]["YMin"] == pytest.approx(1 / 6)
    assert rows[0]["YMax"] == pytest.approx(5 / 6)
    assert not rows[0]["IsGroupOf"]
    assert rows[1]["IsGroupOf"]
    assert classes["classes"] == {"hair drier": "2", "person": "1"}
    assert detection_label_set(manifest) == "labels/detection/coco-2017-train"
