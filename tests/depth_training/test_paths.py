"""Layered path helpers: names, existing paths and data-root discovery."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from omni.depth_training.core.paths import (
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


class LayerPathTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-paths-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_layer_helpers_build_pipeline_directories(self) -> None:
        self.assertEqual(raw_dir(self.root, "coco", "2017"), self.root / "raw/coco/2017")
        self.assertEqual(
            selection_dir(self.root, "coco", "train-train-3500-seed42"),
            self.root / "selections/coco/train-train-3500-seed42",
        )
        self.assertEqual(label_set_dir(self.root, "depth", "pilot-v3"), self.root / "labels/depth/pilot-v3")
        self.assertEqual(
            dataset_dir(self.root, "detection", "oi-coco-5shot"),
            self.root / "datasets/detection/oi-coco-5shot",
        )
        self.assertEqual(run_dir(self.root, "depth", "pilot-v3"), self.root / "runs/depth/pilot-v3")

    def test_resolve_selection_accepts_a_dataset_qualified_name(self) -> None:
        manifest = selection_dir(self.root, "coco", "train-train-3500-seed42") / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}")
        self.assertEqual(resolve_selection(self.root, "coco/train-train-3500-seed42"), manifest)

    def test_resolve_selection_accepts_an_existing_directory_or_file(self) -> None:
        manifest = selection_dir(self.root, "openimages", "train-novel-2000-seed42") / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}")
        self.assertEqual(resolve_selection(self.root, manifest.parent), manifest)
        self.assertEqual(resolve_selection(self.root, manifest), manifest)

    def test_resolve_label_set_returns_the_depth_manifest(self) -> None:
        manifest = label_set_dir(self.root, "depth", "pilot-v3") / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}")
        self.assertEqual(resolve_label_set(self.root, "pilot-v3"), manifest)

    def test_resolve_dataset_uses_the_task_file_name(self) -> None:
        depth = dataset_dir(self.root, "depth", "pilot-v3") / "collection.json"
        depth.parent.mkdir(parents=True)
        depth.write_text("{}")
        self.assertEqual(resolve_dataset(self.root, "pilot-v3"), depth)

        detection = dataset_dir(self.root, "detection", "oi-coco-5shot") / "dataset.json"
        detection.parent.mkdir(parents=True)
        detection.write_text("{}")
        self.assertEqual(resolve_dataset(self.root, "oi-coco-5shot", task="detection"), detection)

    def test_data_root_walks_up_from_a_raw_file_or_dataset_directory(self) -> None:
        archive = raw_dir(self.root, "coco", "2017") / "annotations_trainval2017.zip"
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b"zip")
        self.assertEqual(data_root(archive), self.root)
        self.assertEqual(data_root(archive.parent), self.root)

        dataset = dataset_dir(self.root, "depth", "pilot-v3")
        dataset.mkdir(parents=True)
        self.assertEqual(data_root(dataset), self.root)

    def test_data_root_falls_back_to_the_file_parent(self) -> None:
        payload = self.root / "plain" / "record.json"
        payload.parent.mkdir()
        payload.write_text("{}")
        self.assertEqual(data_root(payload), payload.parent)


if __name__ == "__main__":
    unittest.main()
