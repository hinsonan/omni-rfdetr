"""CLI boundaries for split-folder dataset creation."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import test_fsod
from factories import make_collection_root
from test_standard_builder import coco_selection

from omni import main
from omni.depth_training.data.collection import CollectionConfig, prepare_collection
from omni.depth_training.data.fsod import prepare_detection


class PrepareLayoutHelpTest(unittest.TestCase):
    def test_prepare_help_is_model_free_for_all_kinds(self) -> None:
        script = textwrap.dedent(
            """
            import sys
            from omni import main

            for kind in ('standard', 'depth', 'detection'):
                try:
                    main(['data', 'prepare', kind, '--help'])
                except SystemExit as error:
                    assert error.code in (0, None)
            assert 'torch' not in sys.modules
            assert 'rfdetr' not in sys.modules
            """
        )
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--storage", completed.stdout)
        self.assertIn("--dry-run", completed.stdout)

    def test_create_and_verify_standard_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            coco_selection(root, "all", [1, 2, 3, 4, 5])
            path = root / "selections/coco/all/manifest.json"
            manifest = json.loads(path.read_text())
            manifest["sources"] = []
            path.write_text(json.dumps(manifest))
            command = [
                "data", "prepare", "standard", "--root", str(root), "--name", "example",
                "--train-selection", "coco/all", "--val-fraction", "0.2", "--storage", "symlink",
            ]
            self.assertEqual(main([*command, "--dry-run"]), 0)
            self.assertFalse((root / "datasets").exists())
            self.assertEqual(main(command), 0)
            self.assertEqual(main(["data", "verify", "--root", str(root)]), 0)

    def test_verify_depth_dataset_with_linked_assets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = make_collection_root(root)
            config = CollectionConfig(
                root=root, name="depth", train_manifest=fixture.paths["train"],
                val_manifest=fixture.paths["val"], depth_manifest=fixture.paths["depth"], storage="symlink",
            )
            self.assertEqual(prepare_collection(config), 0)
            self.assertEqual(main(["data", "verify", "--root", str(root)]), 0)

    def test_verify_zero_shot_dataset_with_linked_assets(self) -> None:
        fixture = test_fsod.DetectionDatasetTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.assertEqual(prepare_detection(fixture.config("layout", "zsd")), 0)
        self.assertEqual(main(["data", "verify", "--root", str(fixture.root)]), 0)


if __name__ == "__main__":
    unittest.main()
