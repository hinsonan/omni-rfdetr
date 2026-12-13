"""Storage accounting for materialized dataset assets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from omni.core.storage import used_bytes
from omni.data.cli import _layer_bytes, _report_layout


def _entry(path: Path, kind: str) -> dict[str, object]:
    """Describe a file the way a storage receipt records it.

    Args:
        path: File to describe; symlinks are followed.
        kind: Receipt kind, ``asset`` or ``generated``.

    Returns:
        The receipt entry with byte count and SHA-256.
    """
    return {"kind": kind, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _standard_dataset(root: Path) -> tuple[Path, Path]:
    """Create ``datasets/standard/example`` with a ``dataset.json`` document.

    Args:
        root: Data root.

    Returns:
        The dataset directory and its document path.
    """
    dataset = root / "datasets" / "standard" / "example"
    dataset.mkdir(parents=True)
    document = dataset / "dataset.json"
    document.write_text('{"kind":"standard"}')
    return dataset, document


def _write_receipt(dataset: Path, storage: str, files: dict[str, dict[str, object]]) -> None:
    """Write the ``_omni_assets.json`` receipt that accounts for a dataset's files.

    Args:
        dataset: Dataset directory that receives the receipt.
        storage: Recorded storage mode, ``copy`` or ``symlink``.
        files: Receipt entries keyed by dataset-relative path.
    """
    (dataset / "_omni_assets.json").write_text(json.dumps({"schema": 1, "storage": storage, "files": files}))


def test_asset_links_are_not_counted_as_copies(tmp_path: Path) -> None:
    source = tmp_path / "raw" / "image.jpg"
    source.parent.mkdir()
    source.write_bytes(b"abcde")
    split = tmp_path / "datasets" / "standard" / "example" / "train"
    split.mkdir(parents=True)
    (split / "linked.jpg").symlink_to(source)
    (split / "copied.jpg").write_bytes(source.read_bytes())
    assert _layer_bytes(tmp_path / "datasets") == 5
    assert used_bytes(tmp_path) == 10


def test_receipt_verification_detects_changed_link_target(tmp_path: Path) -> None:
    source = tmp_path / "raw" / "image.jpg"
    source.parent.mkdir()
    source.write_bytes(b"abcde")
    dataset, document = _standard_dataset(tmp_path)
    (dataset / "train").mkdir()
    (dataset / "train/image.jpg").symlink_to(source)
    _write_receipt(dataset, "symlink", {
        "dataset.json": _entry(document, "generated"),
        "train/image.jpg": _entry(source, "asset"),
    })
    assert _report_layout(tmp_path, document, True, {}) == 0
    source.write_bytes(b"vwxyz")
    assert _report_layout(tmp_path, document, True, {}) == 1


def test_receipt_verification_detects_overlapping_coco_images(tmp_path: Path) -> None:
    dataset, document = _standard_dataset(tmp_path)
    files: dict[str, dict[str, object]] = {"dataset.json": _entry(document, "generated")}
    for split in ("train", "valid"):
        folder = dataset / split
        folder.mkdir()
        image = folder / "image.jpg"
        image.write_bytes(b"same image")
        files[f"{split}/image.jpg"] = _entry(image, "asset")
        coco = {
            "images": [{"id": 1, "file_name": "image.jpg", "width": 1, "height": 1}],
            "annotations": [], "categories": [],
        }
        annotation = folder / "_annotations.coco.json"
        annotation.write_text(json.dumps(coco))
        files[f"{split}/_annotations.coco.json"] = _entry(annotation, "generated")
    _write_receipt(dataset, "copy", files)
    assert _report_layout(tmp_path, document, True, {}) == 1


def test_receipt_rejects_symlink_outside_data_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"outside")
    dataset, document = _standard_dataset(root)
    (dataset / "train").mkdir()
    (dataset / "train/image.jpg").symlink_to(outside)
    _write_receipt(dataset, "symlink", {
        "dataset.json": _entry(document, "generated"),
        "train/image.jpg": _entry(outside, "asset"),
    })
    assert _report_layout(root, document, True, {}) == 1
