"""Load one published depth or detection dataset for inspection.

Read-only and torch-free. Detection indexes are read through the verified
readers, so their checksums are checked; depth rows are plain JSONL because
the depth collection has no verified reader for viewing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from omni.core.storage import safe_path
from omni.zero_shot.core.index import read_published_classes, read_published_partition

DEPTH_SPLITS = ("train", "val", "extra")
DETECTION_SPLITS = ("train", "valid", "test", "support", "query")


@dataclass(frozen=True)
class DatasetView:
    """A loaded dataset: its rows per split plus the paths needed to resolve assets."""

    kind: str
    name: str
    root: Path
    image_prefix: str
    splits: dict[str, list[dict[str, Any]]]
    classes: list[str] = field(default_factory=list)
    novel: frozenset[str] = frozenset()
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DepthLabel:
    """Stored relative inverse depth for one image, with its validity mask."""

    inverse: NDArray[np.float32]
    valid: NDArray[np.bool_]
    original_wh: list[int]
    teacher_hw: list[int]


def open_dataset(root: Path, name: str, kind: str | None = None) -> DatasetView:
    """Load a published dataset from a data root.

    Args:
        root: Omni data root holding ``datasets/``.
        name: Dataset name under ``datasets/<kind>/``.
        kind: ``"depth"`` or ``"detection"``; inferred from the folder if omitted.

    Returns:
        The loaded dataset view.

    Raises:
        ValueError: If no matching dataset exists or its metadata is invalid.
    """
    resolved = root.expanduser().resolve()
    if kind is None:
        kind = _infer_kind(resolved, name)
    if kind == "depth":
        return _open_depth(resolved, name)
    if kind == "detection":
        return _open_detection(resolved, name)
    raise ValueError(f"Unknown dataset kind: {kind!r}")


def image_path(view: DatasetView, row: dict[str, Any]) -> Path:
    """Return the absolute RGB image path for one row.

    Detection image paths are dataset-relative, but symlinked images point into
    the shared ``raw/`` tree, so they are resolved against the data root.
    """
    return safe_path(view.root, view.image_prefix + str(row["image"]["path"]))


def detection_boxes(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the ground-truth boxes of a detection row, or an empty list."""
    return list(row.get("targets", {}).get("detection", {}).get("boxes", []))


def read_depth_label(view: DatasetView, row: dict[str, Any]) -> DepthLabel:
    """Load the depth label ``.npz`` referenced by a depth row."""
    path = safe_path(view.root, str(row["targets"]["depth"]["asset"]["path"]))
    with np.load(path, allow_pickle=False) as arrays:
        return DepthLabel(
            inverse=arrays["inverse_depth"],
            valid=arrays["valid_mask"],
            original_wh=arrays["original_wh"].tolist(),
            teacher_hw=arrays["teacher_hw"].tolist(),
        )


def _infer_kind(root: Path, name: str) -> str:
    """Return the dataset kind whose folder exists under ``root``.

    Args:
        root: Resolved omni data root.
        name: Dataset name.

    Returns:
        ``"depth"`` or ``"detection"``.

    Raises:
        ValueError: If the name is absent or ambiguous.
    """
    found = [kind for kind in ("depth", "detection") if (root / "datasets" / kind / name).is_dir()]
    if len(found) != 1:
        raise ValueError(f"Dataset {name!r} not found once under {root}/datasets/; pass --kind.")
    return found[0]


def _open_depth(root: Path, name: str) -> DatasetView:
    """Load a depth collection's split JSONL files and its collection metadata.

    Args:
        root: Resolved omni data root.
        name: Depth dataset name.

    Returns:
        The loaded dataset view.

    Raises:
        ValueError: If the folder has no split files.
    """
    folder = root / "datasets" / "depth" / name
    splits = {
        split: _read_jsonl(folder / f"{split}.jsonl")
        for split in DEPTH_SPLITS
        if (folder / f"{split}.jsonl").is_file()
    }
    if not splits:
        raise ValueError(f"No depth split files in {folder}.")
    summary = _scalars(_read_json(folder / "collection.json"))
    return DatasetView("depth", name, root, "", splits, summary=summary)


def _open_detection(root: Path, name: str) -> DatasetView:
    """Load a detection dataset through its verified index and class mapping.

    Args:
        root: Resolved omni data root.
        name: Detection dataset name.

    Returns:
        The loaded dataset view.

    Raises:
        ValueError: If the index, receipts or class mapping are invalid.
    """
    folder = root / "datasets" / "detection" / name
    document_path = folder / "dataset.json"
    document = _read_json(document_path)
    counts = document.get("counts", {})
    splits = {
        split: read_published_partition(document_path, document, split)
        for split in DETECTION_SPLITS
        if split in counts
    }
    if not splits:
        raise ValueError(f"No published splits in {document_path}.")
    classes = read_published_classes(document_path, document)
    base, novel = list(classes.get("base", [])), list(classes.get("novel", []))
    summary = {**_scalars(document), "classes": {"base": len(base), "novel": len(novel)}}
    prefix = f"datasets/detection/{name}/"
    return DatasetView("detection", name, root, prefix, splits, base + novel, frozenset(novel), summary)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSONL file as object rows, preserving file order.

    Args:
        path: JSONL file to read.

    Returns:
        Parsed rows.

    Raises:
        ValueError: If a line is not a JSON object.
    """
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Row is not an object: {path}")
            rows.append(value)
    return rows


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object from disk.

    Args:
        path: JSON file.

    Returns:
        The parsed object.

    Raises:
        ValueError: If the file does not hold a JSON object.
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _scalars(document: dict[str, Any]) -> dict[str, Any]:
    """Keep only the short scalar fields of a metadata document for display.

    Args:
        document: Parsed metadata object.

    Returns:
        Top-level string, number, boolean and null fields.
    """
    return {
        key: value for key, value in document.items() if value is None or isinstance(value, (str, int, float, bool))
    }
