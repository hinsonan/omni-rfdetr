"""CLI boundaries for split-folder dataset creation."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

from factories import coco_selection, make_collection_root

from omni import main
from omni.data.depth.collection import CollectionConfig, prepare_collection


def test_prepare_help_is_model_free_for_all_kinds() -> None:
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
    assert completed.returncode == 0, completed.stderr
    assert "--storage" in completed.stdout
    assert "--dry-run" in completed.stdout


def test_create_and_verify_standard_dataset(tmp_path: Path) -> None:
    coco_selection(tmp_path, "all", [1, 2, 3, 4, 5])
    path = tmp_path / "selections/coco/all/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["sources"] = []
    path.write_text(json.dumps(manifest))
    command = [
        "data", "prepare", "standard", "--root", str(tmp_path), "--name", "example",
        "--train-selection", "coco/all", "--val-fraction", "0.2", "--storage", "symlink",
    ]
    assert main([*command, "--dry-run"]) == 0
    assert not (tmp_path / "datasets").exists()
    assert main(command) == 0
    assert main(["data", "verify", "--root", str(tmp_path)]) == 0


def test_verify_depth_dataset_with_linked_assets(tmp_path: Path) -> None:
    fixture = make_collection_root(tmp_path)
    config = CollectionConfig(
        root=tmp_path, name="depth", train_manifest=fixture.paths["train"],
        val_manifest=fixture.paths["val"], depth_manifest=fixture.paths["depth"], storage="symlink",
    )
    assert prepare_collection(config) == 0
    assert main(["data", "verify", "--root", str(tmp_path)]) == 0
