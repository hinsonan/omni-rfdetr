"""CPU tests for packing a published dataset into verified tar shards."""

import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path
from types import ModuleType

import pytest
from factories import make_collection_root

from omni.data.collection import CollectionConfig, prepare_collection

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
DATASET = "fixture"


def _load(filename: str) -> ModuleType:
    """Import a script by path so its module-level code runs unmodified.

    Args:
        filename: Script file name inside ``scripts/``.

    Returns:
        The imported module.

    Raises:
        AssertionError: If the spec cannot be created.
    """
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(f"_test_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _publish(parent: Path, storage: str) -> Path:
    """Publish the synthetic collection under one storage mode.

    Args:
        parent: Directory that becomes the data root.
        storage: ``symlink`` or ``copy``.

    Returns:
        The published ``datasets/depth/<name>`` directory.
    """
    fixture = make_collection_root(parent)
    prepare_collection(
        CollectionConfig(
            root=fixture.root,
            name=DATASET,
            train_manifest=fixture.paths["train"],
            val_manifest=fixture.paths["val"],
            depth_manifest=fixture.paths["depth"],
            storage=storage,
        )
    )
    return fixture.root / "datasets" / "depth" / DATASET


@pytest.fixture(name="published")
def published_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Publish the same collection as a symlink dataset and as a copy.

    Both roots use the same dataset name so the documents differ only in the
    storage mode being packed.

    Args:
        tmp_path: Temporary root for both publications.

    Returns:
        The symlink dataset directory, the copy dataset directory and the pack.
    """
    symlink = _publish(tmp_path / "symlink-root", "symlink")
    copy = _publish(tmp_path / "copy-root", "copy")
    packer = _load("pack_depth_dataset.py")
    output = tmp_path / "exports" / DATASET
    status = packer.main(
        [
            "--root", str(symlink.parents[2]),
            "--name", DATASET,
            "--repo-id", "user/repo",
            "--output", str(output),
            "--shard-gb", "0.00002",
        ]
    )
    assert status == 0
    return symlink, copy, output


def _members(output: Path) -> dict[str, bytes]:
    """Read every tar member of a shard pack into memory.

    Args:
        output: Pack directory.

    Returns:
        Member name to contents.
    """
    members: dict[str, bytes] = {}
    for shard in sorted((output / "shards").glob("*.tar")):
        with tarfile.open(shard) as archive:
            for member in archive.getmembers():
                extracted = archive.extractfile(member)
                assert extracted is not None
                members[member.name] = extracted.read()
    return members


def test_packing_a_symlink_dataset_matches_a_published_copy(published: tuple[Path, Path, Path]) -> None:
    """Resolving the links must reproduce the copy-mode dataset byte for byte."""
    _symlink, copy, output = published
    expected = {
        path.relative_to(copy).as_posix(): path.read_bytes()
        for path in copy.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    assert expected
    members = _members(output)
    assert set(members) == set(expected)
    for name, payload in expected.items():
        assert members[name] == payload, name


def test_pack_records_shard_digests(published: tuple[Path, Path, Path]) -> None:
    """The pack manifest lists every shard with its byte count and digest."""
    _symlink, _copy, output = published
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["dataset_files"] == len(_members(output))
    for entry in manifest["shards"]:
        payload = (output / entry["path"]).read_bytes()
        assert entry["bytes"] == len(payload)
        assert entry["sha256"] == hashlib.sha256(payload).hexdigest()
