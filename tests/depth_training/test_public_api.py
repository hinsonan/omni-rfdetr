"""Happy-path checks for shared storage and the fetch entry point."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from factories import run_stub_fetch

from omni import main
from omni.depth_training.core.storage import atomic_json, file_record, safe_path, verify_record


class StorageTest(unittest.TestCase):
    def test_atomic_json_and_receipt_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = safe_path(root, "nested/value.json")
            path.parent.mkdir(parents=True)
            atomic_json(path, {"answer": 42})
            self.assertEqual(json.loads(path.read_text()), {"answer": 42})
            record = file_record(root, path)
            checked: dict[str, str] = {}
            self.assertEqual(verify_record(root, record, checked), path)
            self.assertEqual(record["bytes"], path.stat().st_size)


class FetchConfigTest(unittest.TestCase):
    def test_fetch_config_dispatches_and_publishes_a_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            self.assertEqual(run_stub_fetch(root), 0)
            manifest_path = root / "selections/da2k/test-smoke-1-seed42/manifest.json"
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["dataset"], "da2k")


class CliTest(unittest.TestCase):
    def test_data_list_is_model_free_and_succeeds(self) -> None:
        self.assertEqual(main(["data", "list"]), 0)


if __name__ == "__main__":
    unittest.main()
