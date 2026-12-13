"""Layered path helpers: names, existing paths and data-root discovery."""

from __future__ import annotations

from pathlib import Path

from omni.core.paths import (
    data_root,
    dataset_dir,
    label_set_dir,
    raw_dir,
    resolve_dataset,
    resolve_label_set,
    resolve_selection,
    run_dir,
    selection_dir,
)


def _touch(path: Path) -> Path:
    """Create ``path`` holding an empty JSON object, with its parents.

    Args:
        path: File to create; its parent must not exist yet.

    Returns:
        The same path.
    """
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    return path


def test_layer_helpers_build_pipeline_directories(tmp_path: Path) -> None:
    assert raw_dir(tmp_path, "coco", "2017") == tmp_path / "raw/coco/2017"
    assert selection_dir(tmp_path, "coco", "train-train-3500-seed42") == (
        tmp_path / "selections/coco/train-train-3500-seed42"
    )
    assert label_set_dir(tmp_path, "depth", "pilot-v3") == tmp_path / "labels/depth/pilot-v3"
    assert dataset_dir(tmp_path, "detection", "oi-coco-5shot") == tmp_path / "datasets/detection/oi-coco-5shot"
    assert run_dir(tmp_path, "depth", "pilot-v3") == tmp_path / "runs/depth/pilot-v3"


def test_resolve_selection_accepts_a_dataset_qualified_name(tmp_path: Path) -> None:
    manifest = _touch(selection_dir(tmp_path, "coco", "train-train-3500-seed42") / "manifest.json")
    assert resolve_selection(tmp_path, "coco/train-train-3500-seed42") == manifest


def test_resolve_selection_accepts_an_existing_directory_or_file(tmp_path: Path) -> None:
    manifest = _touch(selection_dir(tmp_path, "openimages", "train-novel-2000-seed42") / "manifest.json")
    assert resolve_selection(tmp_path, manifest.parent) == manifest
    assert resolve_selection(tmp_path, manifest) == manifest


def test_resolve_label_set_returns_the_depth_manifest(tmp_path: Path) -> None:
    manifest = _touch(label_set_dir(tmp_path, "depth", "pilot-v3") / "manifest.json")
    assert resolve_label_set(tmp_path, "pilot-v3") == manifest


def test_resolve_dataset_uses_the_task_file_name(tmp_path: Path) -> None:
    depth = _touch(dataset_dir(tmp_path, "depth", "pilot-v3") / "dataset.json")
    assert resolve_dataset(tmp_path, "pilot-v3") == depth
    detection = _touch(dataset_dir(tmp_path, "detection", "oi-coco-5shot") / "dataset.json")
    assert resolve_dataset(tmp_path, "oi-coco-5shot", task="detection") == detection


def test_data_root_walks_up_from_a_raw_file_or_dataset_directory(tmp_path: Path) -> None:
    archive = raw_dir(tmp_path, "coco", "2017") / "annotations_trainval2017.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"zip")
    assert data_root(archive) == tmp_path
    assert data_root(archive.parent) == tmp_path

    dataset = dataset_dir(tmp_path, "depth", "pilot-v3")
    dataset.mkdir(parents=True)
    assert data_root(dataset) == tmp_path


def test_data_root_falls_back_to_the_file_parent(tmp_path: Path) -> None:
    payload = _touch(tmp_path / "plain" / "record.json")
    assert data_root(payload) == payload.parent
