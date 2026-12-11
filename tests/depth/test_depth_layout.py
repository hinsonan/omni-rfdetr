"""Offline depth split-layout and portable-loader regression tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from factories import (
    FakeTeacher,
    add_openimages,
    fake_prepare,
    make_collection_root,
    make_eval_root,
)

from omni.data.collection import CollectionConfig, prepare_collection
from omni.depth.training.build import build_datasets, verify_datasets


@pytest.mark.parametrize("storage", ["copy", "symlink"])
def test_depth_layout_and_extra(tmp_path: Path, storage: str) -> None:
    """Extra depth-only images must not be COCO negatives, in either storage mode."""
    root = tmp_path / "root"
    fixture = make_collection_root(root)
    extra = add_openimages(root, fixture.paths["depth"])
    config = CollectionConfig(
        root=root, name="layout", train_manifest=fixture.paths["train"], val_manifest=fixture.paths["val"],
        depth_manifest=fixture.paths["depth"], extra_manifests=(extra,), storage=storage,
    )
    assert prepare_collection(config) == 0
    output = root / "datasets/depth/layout"
    metadata = json.loads((output / "dataset.json").read_text())
    assert metadata["counts"] == {"train": 4, "valid": 1}
    coco = json.loads((output / "train/_annotations.coco.json").read_text())
    assert len(coco["images"]) == 2
    assert not (output / "test").exists()
    train, val = build_datasets(output, image_size=8)
    assert (len(train), len(val)) == (4, 1)
    assert verify_datasets(train, val)["train"]["images"] == 4
    assert (output / train.rows[0]["image"]["path"]).is_symlink() == (storage == "symlink")
    with pytest.raises(ValueError, match="exists"):
        prepare_collection(config)
    if storage == "copy":
        moved = tmp_path / "portable"
        shutil.move(str(output), moved)
        train, val = build_datasets(moved, image_size=8)
        assert verify_datasets(train, val)["val"]["images"] == 1
    else:
        moved_root = tmp_path / "moved-root"
        root.rename(moved_root)
        train, val = build_datasets(moved_root / "datasets/depth/layout", image_size=8)
        assert verify_datasets(train, val)["train"]["images"] == 4


def test_seeded_depth_split(tmp_path: Path) -> None:
    """Seeded validation uses only the training selection and remains disjoint."""
    fixture = make_collection_root(tmp_path)
    config = CollectionConfig(
        root=tmp_path, name="seeded", train_manifest=fixture.paths["train"], val_manifest=fixture.paths["train"],
        depth_manifest=fixture.paths["depth"], val_fraction=0.5, test_manifest=fixture.paths["val"],
    )
    assert prepare_collection(config) == 0
    train, valid = build_datasets(tmp_path / "datasets/depth/seeded", image_size=8)
    assert (len(train), len(valid)) == (1, 1)
    assert train.rows[0]["sample_id"] != valid.rows[0]["sample_id"]
    from omni.depth.training.build import DepthDataset

    test = DepthDataset(tmp_path / "datasets/depth/seeded", "test", image_size=8)
    assert len(test) == 1
    assert test.rows[0]["sample_id"] not in {train.rows[0]["sample_id"], valid.rows[0]["sample_id"]}
    report = json.loads((tmp_path / "datasets/depth/seeded/report.json").read_text())
    assert report["partitions"]["train"]["images"] == 1
    assert report["partitions"]["val"]["images"] == 1
    assert report["partitions"]["train"]["depth_labels"] == 1
    assert report["partitions"]["val"]["depth_labels"] == 1


def test_auto_label_dry_run_and_reuse(tmp_path: Path) -> None:
    """Auto-label uses a resumable cache; another dataset may reuse that cache."""
    from omni import main

    fixture = make_collection_root(tmp_path)
    command = [
        "data", "prepare", "depth", "--root", str(tmp_path), "--name", "auto",
        "--train-selection", str(fixture.paths["train"]), "--val-selection", str(fixture.paths["val"]),
        "--auto-label", "--process-res", "28", "--label-size", "4", "--device", "cpu",
    ]
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert main([*command, "--dry-run"]) == 0
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with (
        patch("omni.data.label_session.Teacher", FakeTeacher),
        patch("omni.data.label_session._prepare_row", fake_prepare),
    ):
        assert main(command) == 0
    with patch("omni.data.label_session.Teacher", side_effect=AssertionError("no inference")):
        assert main([
            "data", "prepare", "depth", "--root", str(tmp_path), "--name", "reuse",
            "--train-selection", str(fixture.paths["train"]), "--val-selection", str(fixture.paths["val"]),
            "--label-set", "auto", "--storage", "copy",
        ]) == 0
    recipe = tmp_path / "labels/depth/auto/recipe.json"
    sidecar = json.loads(recipe.read_text())
    sidecar["hash"] = "stale"
    recipe.write_text(json.dumps(sidecar))
    assert main([
        "data", "prepare", "depth", "--root", str(tmp_path), "--name", "stale",
        "--train-selection", str(fixture.paths["train"]), "--val-selection", str(fixture.paths["val"]),
        "--label-set", "auto",
    ]) == 1
    assert not (tmp_path / "datasets/depth/stale").exists()


def test_auto_label_dry_run_does_not_import_models(tmp_path: Path) -> None:
    """The auto-label dry run works even when model imports are blocked."""
    fixture = make_collection_root(tmp_path)
    script = """
import sys
class BlockModels:
    def find_spec(self, name, path, target=None):
        if name.split('.')[0] in {'torch', 'rfdetr', 'torchvision', 'transformers'}:
            raise ImportError(name)
        return None
sys.meta_path.insert(0, BlockModels())
from omni import main
raise SystemExit(main(sys.argv[1:]))
"""
    result = subprocess.run(
        [
            sys.executable, "-c", script, "data", "prepare", "depth", "--root", str(tmp_path),
            "--name", "dry", "--train-selection", str(fixture.paths["train"]),
            "--val-selection", str(fixture.paths["val"]), "--auto-label", "--dry-run",
        ],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_pinned_benchmarks_remain_separate(tmp_path: Path) -> None:
    """Pinned benchmark selections resolve separately and never enter depth indexes."""
    from omni.depth.eval.config import EvalConfig
    from omni.depth.eval.run import _resolve_collection

    fixture = make_collection_root(tmp_path)
    benchmarks = make_eval_root(tmp_path)
    config = CollectionConfig(
        root=tmp_path, name="pinned", train_manifest=fixture.paths["train"], val_manifest=fixture.paths["val"],
        depth_manifest=fixture.paths["depth"], eval_manifests=(benchmarks.manifests["da2k"],),
    )
    assert prepare_collection(config) == 0
    directory = tmp_path / "datasets/depth/pinned"
    eval_config = EvalConfig(root=tmp_path, output=tmp_path / "results", benchmarks=("da2k",), collection=directory)
    assert _resolve_collection(eval_config, tmp_path) == (benchmarks.manifests["da2k"],)
    train, valid = build_datasets(directory, image_size=8)
    assert (len(train), len(valid)) == (2, 1)
    assert all(not row["sample_id"].startswith("da2k:") for row in [*train.rows, *valid.rows])


def test_collection_must_live_in_the_datasets_depth_layer(tmp_path: Path) -> None:
    """Only ``datasets/depth/<name>`` is a collection; the retired ``collections/`` layer is refused."""
    from omni.depth.eval.config import EvalConfig
    from omni.depth.eval.run import _resolve_collection

    fixture = make_collection_root(tmp_path)
    benchmarks = make_eval_root(tmp_path)
    config = CollectionConfig(
        root=tmp_path, name="pinned", train_manifest=fixture.paths["train"], val_manifest=fixture.paths["val"],
        depth_manifest=fixture.paths["depth"], eval_manifests=(benchmarks.manifests["da2k"],),
    )
    assert prepare_collection(config) == 0
    legacy = tmp_path / "collections/pinned"
    shutil.copytree(tmp_path / "datasets/depth/pinned", legacy)
    eval_config = EvalConfig(root=tmp_path, output=tmp_path / "results", benchmarks=("da2k",), collection=legacy)
    with pytest.raises(ValueError, match="datasets"):
        _resolve_collection(eval_config, tmp_path)


def test_collection_path_resolves_names_and_directories(tmp_path: Path) -> None:
    """A bare name resolves under the data root; a directory resolves to its document."""
    from omni.depth.training.collection import collection_path

    fixture = make_collection_root(tmp_path)
    config = CollectionConfig(
        root=tmp_path, name="named", train_manifest=fixture.paths["train"], val_manifest=fixture.paths["val"],
        depth_manifest=fixture.paths["depth"],
    )
    assert prepare_collection(config) == 0
    directory = tmp_path / "datasets/depth/named"
    expected = (directory / "dataset.json").resolve()
    assert collection_path(directory) == expected
    assert collection_path(expected) == expected
    assert collection_path("named", tmp_path) == expected
    assert collection_path(directory, tmp_path) == expected


def test_auto_label_resumes_incomplete_cache(tmp_path: Path) -> None:
    """An incomplete cache resumes without rerunning the teacher on cached images."""
    from omni import main
    from omni.data.label_config import LabelConfig
    from omni.data.pseudo_labels import generate_labels


    fixture = make_collection_root(tmp_path)
    options = LabelConfig(
        root=tmp_path, name="resume", manifests=(fixture.paths["train"], fixture.paths["val"]),
        device="cpu", process_res=28, label_size=4,
    )
    with (
        patch("omni.data.label_session.Teacher", FakeTeacher),
        patch("omni.data.label_session._prepare_row", fake_prepare),
    ):
        assert generate_labels(options) == 0
    manifest_path = tmp_path / "labels/depth/resume/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "incomplete"
    manifest_path.write_text(json.dumps(manifest))
    command = [
        "data", "prepare", "depth", "--root", str(tmp_path), "--name", "resume",
        "--train-selection", str(fixture.paths["train"]), "--val-selection", str(fixture.paths["val"]),
        "--auto-label", "--process-res", "28", "--label-size", "4", "--device", "cpu",
    ]
    with patch("omni.data.label_session.Teacher", side_effect=AssertionError("all labels cached")):
        assert main(command) == 0
    assert json.loads(manifest_path.read_text())["status"] == "complete"


def test_one_epoch_trains_from_layout(tmp_path: Path) -> None:
    """Train a CPU probe from split-local assets without changing the base."""
    import torch
    from factories import ProbeModel, probe_recipe

    from omni.depth.training.train import train_depth

    fixture = make_collection_root(tmp_path)
    config = CollectionConfig(
        root=tmp_path, name="trainable", train_manifest=fixture.paths["train"], val_manifest=fixture.paths["val"],
        depth_manifest=fixture.paths["depth"], storage="copy",
    )
    assert prepare_collection(config) == 0
    train, valid = build_datasets(tmp_path / "datasets/depth/trainable", image_size=16)
    result = train_depth(
        ProbeModel(), train, valid, probe_recipe(epochs=1), tmp_path / "run", device=torch.device("cpu")
    )
    assert result["base_unchanged"]
    assert (tmp_path / "run/checkpoints/best_model/best_model.pt").is_file()
