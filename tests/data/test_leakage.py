"""Leakage audit: clean datasets pass and each planted overlap is caught."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from omni.data.detection.leakage import HeldOut, audit_detection, load_held_out


def _image(path: Path, seed: int) -> str:
    """Write a deterministic gradient image and return its file digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (32, 32))
    image.putdata([((x * seed) % 256, (y * 3 + seed) % 256, (x + y) % 256) for y in range(32) for x in range(32)])
    image.save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row(split: str, index: int, source_id: str, box_class: str, digest: str, path: str) -> dict:
    """Build one published index row with a single box."""
    return {
        "sample_id": f"{split}-{index}",
        "partition": split,
        "source": {"dataset": "openimages", "version": "v7", "split": "train", "image_id": source_id},
        "image": {"path": path, "sha256": digest, "width": 32, "height": 32},
        "targets": {"detection": {"boxes": [{"class": box_class, "bbox": [1, 1, 8, 8]}]}},
    }


def _publish(dataset: Path, splits: dict[str, list[dict]], novel: list[str], generalized: bool = False) -> None:
    """Write indexes, class split and dataset metadata for synthetic rows."""
    for name, rows in splits.items():
        (dataset / f"{name}.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    (dataset / "classes.json").write_text(json.dumps({"base": ["dog"], "novel": novel}))
    (dataset / "dataset.json").write_text(
        json.dumps(
            {
                "annotation_coverage": {"generalized_test": generalized, "known_novel_boxes_in_base": 3},
            }
        )
    )


def _clean_splits(dataset: Path) -> dict[str, list[dict]]:
    """Return train, valid and test rows with distinct images, sources and classes."""
    train = _row("train", 0, "a1", "dog", _image(dataset / "train/a.png", 3), "train/a.png")
    valid = _row("valid", 0, "b1", "dog", _image(dataset / "valid/b.png", 7), "valid/b.png")
    test = _row("test", 0, "c1", "wheel", _image(dataset / "test/c.png", 11), "test/c.png")
    return {"train": [train], "valid": [valid], "test": [test]}


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    directory = tmp_path / "dataset"
    directory.mkdir()
    return directory


def test_clean_dataset_passes_and_reports_dropped_boxes(dataset: Path) -> None:
    _publish(dataset, _clean_splits(dataset), novel=["wheel"])
    report = audit_detection(dataset, None)
    assert report["passed"], report["violations"]
    assert report["dropped_novel_boxes"] == 3
    assert report["checks"]["novel_boxes_in_training"] == 0


def test_source_shared_across_splits_fails(dataset: Path) -> None:
    splits = _clean_splits(dataset)
    splits["test"][0]["source"]["image_id"] = "a1"
    _publish(dataset, splits, novel=["wheel"])
    report = audit_detection(dataset, None)
    assert not report["passed"]
    assert report["checks"]["source_identity_overlaps"] == 1


def test_identical_pixels_under_different_ids_fail(dataset: Path) -> None:
    splits = _clean_splits(dataset)
    splits["test"][0]["image"]["path"] = "train/a.png"
    _publish(dataset, splits, novel=["wheel"])
    report = audit_detection(dataset, None)
    assert not report["passed"]
    assert report["checks"]["pixel_overlaps"] == 1


def test_held_out_image_in_training_fails(dataset: Path) -> None:
    _publish(dataset, _clean_splits(dataset), novel=["wheel"])
    held = HeldOut(ids=frozenset({("openimages", "a1")}), digests=frozenset())
    report = audit_detection(dataset, held)
    assert not report["passed"]
    assert report["checks"]["held_out_hits"] == 1


def test_novel_box_in_training_fails(dataset: Path) -> None:
    splits = _clean_splits(dataset)
    splits["train"][0]["targets"]["detection"]["boxes"].append({"class": "wheel", "bbox": [1, 1, 4, 4]})
    _publish(dataset, splits, novel=["wheel"])
    report = audit_detection(dataset, None)
    assert not report["passed"]
    assert report["checks"]["novel_boxes_in_training"] == 1


def test_base_box_in_test_fails_unless_generalized(dataset: Path) -> None:
    splits = _clean_splits(dataset)
    splits["test"][0]["targets"]["detection"]["boxes"].append({"class": "dog", "bbox": [1, 1, 4, 4]})
    _publish(dataset, splits, novel=["wheel"])
    assert not audit_detection(dataset, None)["passed"]
    _publish(dataset, splits, novel=["wheel"], generalized=True)
    assert audit_detection(dataset, None)["passed"]


def test_near_duplicate_is_reported_without_failing(dataset: Path) -> None:
    splits = _clean_splits(dataset)
    brighter = Image.open(dataset / "train/a.png").convert("RGB").point(lambda value: min(255, value + 2))
    (dataset / "test").mkdir(exist_ok=True)
    brighter.save(dataset / "test/near.png")
    splits["test"][0]["image"]["path"] = "test/near.png"
    _publish(dataset, splits, novel=["wheel"])
    report = audit_detection(dataset, None)
    assert report["passed"], report["violations"]
    assert report["near_duplicates"]["count"] >= 1


def test_fsod_support_reusing_a_training_image_fails(dataset: Path) -> None:
    splits = _clean_splits(dataset)
    support = _row("support", 0, "a1", "wheel", splits["train"][0]["image"]["sha256"], "train/a.png")
    splits["support"] = [support]
    _publish(dataset, splits, novel=["wheel"])
    report = audit_detection(dataset, None)
    assert not report["passed"]
    assert report["checks"]["source_identity_overlaps"] >= 1


def test_registry_loads_entries_and_rejects_malformed_files(tmp_path: Path) -> None:
    registry = tmp_path / "held.json"
    registry.write_text(json.dumps({"entries": [{"dataset": "coco", "image_id": 7, "sha256": "ab"}]}))
    held = load_held_out(registry)
    assert held.contains("coco", 7, "zz")
    assert held.contains("openimages", "x", "ab")
    registry.write_text(json.dumps({"entries": [{"dataset": "coco"}]}))
    with pytest.raises(ValueError):
        load_held_out(registry)


def test_fsod_support_query_and_held_out_and_disk_hash_and_flipped_near_dup(dataset: Path) -> None:
    splits = _clean_splits(dataset)
    # Spoof JSONL sha256 on train; audit must hash bytes on disk and still catch held-out digest.
    real_train_sha = splits["train"][0]["image"]["sha256"]
    splits["train"][0]["image"]["sha256"] = "0" * 64
    _publish(dataset, splits, novel=["wheel"])
    held = HeldOut(ids=frozenset(), digests=frozenset({real_train_sha}))
    report = audit_detection(dataset, held)
    assert not report["passed"]
    assert report["checks"]["held_out_hits"] == 1

    # FSOD support/query overlap and support held-out hit.
    splits = _clean_splits(dataset)
    sup = _row("support", 0, "c1", "wheel", splits["test"][0]["image"]["sha256"], "test/c.png")
    qry = _row("query", 0, "c1", "wheel", splits["test"][0]["image"]["sha256"], "test/c.png")
    splits["support"] = [sup]
    splits["query"] = [qry]
    _publish(dataset, splits, novel=["wheel"])
    report = audit_detection(dataset, HeldOut(ids=frozenset({("openimages", "c1")}), digests=frozenset()))
    assert not report["passed"]
    assert report["checks"]["source_identity_overlaps"] >= 1
    assert report["checks"]["pixel_overlaps"] >= 1
    assert report["checks"]["held_out_hits"] == 1

    # Clean up support/query indexes before testing horizontally flipped near-duplicate.
    (dataset / "support.jsonl").unlink()
    (dataset / "query.jsonl").unlink()
    splits = _clean_splits(dataset)
    flipped = Image.open(dataset / "train/a.png").convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    (dataset / "test").mkdir(exist_ok=True)
    flipped.save(dataset / "test/flipped.png")
    splits["test"][0]["image"]["path"] = "test/flipped.png"
    _publish(dataset, splits, novel=["wheel"])
    report = audit_detection(dataset, None)
    assert report["passed"], report["violations"]
    assert report["near_duplicates"]["count"] >= 1
