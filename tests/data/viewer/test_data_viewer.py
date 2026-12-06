"""Tests for the read-only dataset viewer on small synthetic depth and detection datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from omni.data import cli
from omni.data.viewer import app, readers, render

WIDTH, HEIGHT = 32, 24


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> bytes:
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(payload)
    return payload


def _receipt(name: str, payload: bytes) -> dict[str, Any]:
    return {"path": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def _make_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (WIDTH, HEIGHT), (40, 90, 160)).save(path)


@pytest.fixture
def depth_root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    _make_image(root / "raw" / "coco" / "a.jpg")
    inverse = np.linspace(0.1, 2.0, WIDTH * HEIGHT, dtype=np.float32).reshape(HEIGHT, WIDTH)
    valid = np.ones((HEIGHT, WIDTH), dtype=bool)
    valid[:, : WIDTH // 2] = False
    inverse[~valid] = 0
    label = root / "labels" / "depth" / "demo" / "labels" / "a.npz"
    label.parent.mkdir(parents=True)
    np.savez(
        label,
        inverse_depth=inverse,
        valid_mask=valid,
        original_wh=np.array([WIDTH, HEIGHT]),
        teacher_hw=np.array([HEIGHT, WIDTH]),
    )
    row = {
        "sample_id": "coco2017:a.jpg",
        "partition": "train",
        "source": {"dataset": "coco"},
        "image": {"path": "raw/coco/a.jpg", "width": WIDTH, "height": HEIGHT},
        "targets": {"depth": {"asset": {"path": "labels/depth/demo/labels/a.npz"}}},
    }
    folder = root / "datasets" / "depth" / "demo"
    folder.mkdir(parents=True)
    _write_jsonl(folder / "train.jsonl", [row])
    (folder / "collection.json").write_text(json.dumps({"name": "demo", "rows": {"train": 1}, "nested": {"x": 1}}))
    return root


@pytest.fixture
def detection_root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    folder = root / "datasets" / "detection" / "zsd"
    _make_image(folder / "train" / "a.jpg")
    classes = json.dumps({"base": ["cat"], "novel": ["dog"]}).encode()
    (folder / "classes.json").write_bytes(classes)
    box = {"class": "cat", "class_id": 0, "bbox": [4, 2, 10, 8], "iscrowd": False}
    novel = {"class": "dog", "class_id": 1, "bbox": [16, 4, 8, 12], "iscrowd": True}
    row = {
        "sample_id": "zsd:a",
        "partition": "train",
        "image": {"path": "train/a.jpg", "sha256": "unused", "width": WIDTH, "height": HEIGHT},
        "targets": {"detection": {"boxes": [box, novel]}},
    }
    train = _write_jsonl(folder / "train.jsonl", [row])
    document = {
        "schema": 2,
        "kind": "omni-detection-dataset",
        "name": "zsd",
        "storage": "copy",
        "counts": {"train": 1},
        "class_split": "classes.json",
        "files": {"classes.json": _receipt("classes.json", classes), "train.jsonl": _receipt("train.jsonl", train)},
    }
    (folder / "dataset.json").write_text(json.dumps(document))
    return root


def test_depth_dataset_infers_kind_and_reads_scalar_metadata(depth_root: Path) -> None:
    view = readers.open_dataset(depth_root, "demo")
    assert view.kind == "depth"
    assert list(view.splits) == ["train"]
    assert view.summary == {"name": "demo"}


def test_published_depth_layout_is_read(depth_root: Path) -> None:
    folder = depth_root / "datasets" / "depth" / "demo"
    (folder / "train").mkdir()
    (folder / "train.jsonl").rename(folder / "train" / "depth.jsonl")
    (folder / "collection.json").unlink()
    (folder / "dataset.json").write_text(
        json.dumps({"schema": 1, "kind": "omni-depth-dataset", "name": "demo"})
    )
    view = readers.open_dataset(depth_root, "demo")
    assert list(view.splits) == ["train"]
    assert view.summary == {"schema": 1, "kind": "omni-depth-dataset", "name": "demo"}
    meta, _, _, _ = app.depth_outputs(view, "train", 0)
    assert meta["sample_id"] == "coco2017:a.jpg"


def test_depth_label_and_stats_match_the_stored_arrays(depth_root: Path) -> None:
    view = readers.open_dataset(depth_root, "demo", "depth")
    row = view.splits["train"][0]
    label = readers.read_depth_label(view, row)
    stats = render.depth_stats(label.inverse, label.valid, label.original_wh, label.teacher_hw)
    assert stats["valid_fraction"] == 0.5
    assert stats["label_shape"] == [HEIGHT, WIDTH]
    assert stats["original_wh"] == [WIDTH, HEIGHT]


def test_detection_dataset_splits_classes_and_novel_flags(detection_root: Path) -> None:
    view = readers.open_dataset(detection_root, "zsd")
    assert view.kind == "detection"
    assert view.classes == ["cat", "dog"]
    assert view.novel == frozenset({"dog"})
    boxes = readers.detection_boxes(view.splits["train"][0])
    assert [box["class"] for box in boxes] == ["cat", "dog"]
    table = render.box_table(boxes, view.novel)
    assert table[0][:3] == ["cat", False, False]
    assert table[1][:3] == ["dog", True, True]


def test_symlinked_detection_images_resolve_into_the_data_root(detection_root: Path) -> None:
    folder = detection_root / "datasets" / "detection" / "zsd"
    raw = detection_root / "raw" / "coco" / "a.jpg"
    _make_image(raw)
    (folder / "train" / "a.jpg").unlink()
    (folder / "train" / "a.jpg").symlink_to(raw)
    view = readers.open_dataset(detection_root, "zsd", "detection")
    assert readers.image_path(view, view.splits["train"][0]).exists()


def test_detection_checksum_mismatch_is_refused(detection_root: Path) -> None:
    (detection_root / "datasets" / "detection" / "zsd" / "train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="checksum"):
        readers.open_dataset(detection_root, "zsd", "detection")


def test_missing_or_ambiguous_dataset_names_are_rejected(depth_root: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        readers.open_dataset(depth_root, "absent")
    (depth_root / "datasets" / "detection" / "demo").mkdir(parents=True)
    with pytest.raises(ValueError, match="pass --kind"):
        readers.open_dataset(depth_root, "demo")


def test_depth_outputs_render_at_rgb_size_and_mark_invalid_pixels(depth_root: Path) -> None:
    view = readers.open_dataset(depth_root, "demo")
    meta, rgb, depth, overlay = app.depth_outputs(view, "train", 99)
    assert meta["sample_id"] == "coco2017:a.jpg"
    assert meta["position"] == "1 of 1"
    assert rgb.size == depth.size == overlay.size == (WIDTH, HEIGHT)
    left = np.asarray(overlay)[:, : WIDTH // 2]
    assert (left[..., 0] > left[..., 2]).all()


def test_detection_outputs_filter_boxes_by_selected_classes(detection_root: Path) -> None:
    view = readers.open_dataset(detection_root, "zsd")
    meta, _, table = app.detection_outputs(view, "train", 0, {"cat"})
    assert meta["boxes"] == 2
    assert meta["shown"] == 1
    assert [row[0] for row in table] == ["cat"]


def test_draw_boxes_keeps_the_image_size(detection_root: Path) -> None:
    view = readers.open_dataset(detection_root, "zsd")
    image = Image.new("RGB", (WIDTH, HEIGHT))
    drawn = render.draw_boxes(image, readers.detection_boxes(view.splits["train"][0]), {"cat": 0, "dog": 1})
    assert drawn.size == (WIDTH, HEIGHT)
    assert np.asarray(drawn).sum() > 0


def test_gradio_app_builds_for_both_kinds(depth_root: Path, detection_root: Path) -> None:
    pytest.importorskip("gradio")
    assert app.build_app(readers.open_dataset(depth_root, "demo")) is not None
    assert app.build_app(readers.open_dataset(detection_root, "zsd")) is not None


def test_view_finds_the_first_root_holding_the_dataset(
    depth_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("OMNI_DATA_HOME", str(empty))
    with pytest.raises(ValueError, match="pass --root"):
        cli.find_view_root("demo")
    monkeypatch.setenv("OMNI_DATA_HOME", str(depth_root))
    assert cli.find_view_root("demo") == depth_root.resolve()
