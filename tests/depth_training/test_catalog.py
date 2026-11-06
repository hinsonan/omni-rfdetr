"""Raw catalog round-trips and filename-keyed deduplication."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from omni.depth_training.data.catalog import read_catalog, record_source


class CatalogTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-catalog-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.record = {
            "url": "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
            "bytes": 638123456,
            "sha256": "0" * 64,
            "path": "raw/openimages/v7/openimages-v7-train-images.csv",
            "status": "complete",
        }

    def test_record_source_writes_a_schema_one_catalog(self) -> None:
        record_source(self.root, "openimages", "v7", self.record)
        path = self.root / "raw/openimages/v7/catalog.json"
        self.assertTrue(path.is_file())
        on_disk = json.loads(path.read_text())
        self.assertEqual(on_disk["schema"], 1)
        self.assertEqual(on_disk["dataset"], "openimages")
        self.assertEqual(on_disk["version"], "v7")
        self.assertIn("openimages-v7-train-images.csv", on_disk["sources"])

    def test_read_catalog_returns_the_recorded_source(self) -> None:
        record_source(self.root, "openimages", "v7", self.record)
        catalog = read_catalog(self.root, "openimages", "v7")
        source = catalog["sources"]["openimages-v7-train-images.csv"]
        self.assertEqual(source["url"], self.record["url"])
        self.assertEqual(source["bytes"], self.record["bytes"])
        self.assertEqual(source["sha256"], self.record["sha256"])
        self.assertEqual(source["path"], self.record["path"])
        self.assertEqual(source["status"], "complete")
        self.assertIn("created_utc", source)

    def test_recording_the_same_filename_updates_one_entry(self) -> None:
        record_source(self.root, "openimages", "v7", self.record)
        created = read_catalog(self.root, "openimages", "v7")["sources"]["openimages-v7-train-images.csv"][
            "created_utc"
        ]
        record_source(self.root, "openimages", "v7", {**self.record, "bytes": 42})
        catalog = read_catalog(self.root, "openimages", "v7")
        self.assertEqual(list(catalog["sources"]), ["openimages-v7-train-images.csv"])
        self.assertEqual(catalog["sources"]["openimages-v7-train-images.csv"]["bytes"], 42)
        self.assertEqual(catalog["sources"]["openimages-v7-train-images.csv"]["created_utc"], created)


if __name__ == "__main__":
    unittest.main()
