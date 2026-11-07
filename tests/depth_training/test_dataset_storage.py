"""Storage accounting for materialized dataset assets."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from omni.depth_training.core.storage import used_bytes
from omni.depth_training.data_cli import _layer_bytes, _report_layout


class StorageAccountingTest(unittest.TestCase):
    def test_asset_links_are_not_counted_as_copies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "raw" / "image.jpg"
            source.parent.mkdir()
            source.write_bytes(b"abcde")
            split = root / "datasets" / "standard" / "example" / "train"
            split.mkdir(parents=True)
            (split / "linked.jpg").symlink_to(source)
            (split / "copied.jpg").write_bytes(source.read_bytes())
            self.assertEqual(_layer_bytes(root / "datasets"), 5)
            self.assertEqual(used_bytes(root), 10)

    def test_receipt_verification_detects_changed_link_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "raw" / "image.jpg"
            source.parent.mkdir()
            source.write_bytes(b"abcde")
            dataset = root / "datasets" / "standard" / "example"
            (dataset / "train").mkdir(parents=True)
            (dataset / "train/image.jpg").symlink_to(source)
            document = dataset / "dataset.json"
            document.write_text('{"kind":"standard"}')
            receipt = {
                "schema": 1,
                "storage": "symlink",
                "files": {
                    "dataset.json": {
                        "kind": "generated", "bytes": document.stat().st_size,
                        "sha256": hashlib.sha256(document.read_bytes()).hexdigest(),
                    },
                    "train/image.jpg": {
                        "kind": "asset", "bytes": 5, "sha256": hashlib.sha256(b"abcde").hexdigest()
                    }
                },
            }
            (dataset / "_omni_assets.json").write_text(json.dumps(receipt))
            self.assertEqual(_report_layout(root, document, True, {}), 0)
            source.write_bytes(b"vwxyz")
            self.assertEqual(_report_layout(root, document, True, {}), 1)

    def test_receipt_verification_detects_overlapping_coco_images(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "datasets" / "standard" / "example"
            dataset.mkdir(parents=True)
            document = dataset / "dataset.json"
            document.write_text('{"kind":"standard"}')
            files: dict[str, dict[str, object]] = {
                "dataset.json": {
                    "kind": "generated", "bytes": document.stat().st_size,
                    "sha256": hashlib.sha256(document.read_bytes()).hexdigest(),
                }
            }
            for split in ("train", "valid"):
                folder = dataset / split
                folder.mkdir()
                image = folder / "image.jpg"
                image.write_bytes(b"same image")
                files[f"{split}/image.jpg"] = {
                    "kind": "asset", "bytes": image.stat().st_size,
                    "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                }
                coco = {
                    "images": [{"id": 1, "file_name": "image.jpg", "width": 1, "height": 1}],
                    "annotations": [], "categories": [],
                }
                annotation = folder / "_annotations.coco.json"
                annotation.write_text(json.dumps(coco))
                files[f"{split}/_annotations.coco.json"] = {
                    "kind": "generated", "bytes": annotation.stat().st_size,
                    "sha256": hashlib.sha256(annotation.read_bytes()).hexdigest(),
                }
            (dataset / "_omni_assets.json").write_text(json.dumps({"schema": 1, "storage": "copy", "files": files}))
            self.assertEqual(_report_layout(root, document, True, {}), 1)

    def test_receipt_rejects_symlink_outside_data_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "root"
            outside = parent / "outside.jpg"
            outside.write_bytes(b"outside")
            dataset = root / "datasets" / "standard" / "example"
            (dataset / "train").mkdir(parents=True)
            document = dataset / "dataset.json"
            document.write_text('{"kind":"standard"}')
            (dataset / "train/image.jpg").symlink_to(outside)
            files = {
                "dataset.json": {
                    "kind": "generated", "bytes": document.stat().st_size,
                    "sha256": hashlib.sha256(document.read_bytes()).hexdigest(),
                },
                "train/image.jpg": {
                    "kind": "asset", "bytes": outside.stat().st_size,
                    "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
                },
            }
            (dataset / "_omni_assets.json").write_text(json.dumps({"schema": 1, "storage": "symlink", "files": files}))
            self.assertEqual(_report_layout(root, document, True, {}), 1)


if __name__ == "__main__":
    unittest.main()
