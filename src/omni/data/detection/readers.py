"""Torch-free index helpers for detection partitions and deterministic splits.

Keeping row reading and the validation split out of ``dataset.py`` lets
``omni train detect --dry-run`` inspect a dataset without importing torch or
building a model.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from omni.core.storage import sha256


def image_key(row: dict[str, Any]) -> str:
    """Return the stable image identity used for splits and joins."""
    sample_id = row.get("sample_id")
    return str(sample_id) if sample_id else str(row["image"]["path"])


def read_partition(path: Path) -> list[dict[str, Any]]:
    """Read one JSONL partition, preserving file order and skipping blank lines.

    Args:
        path: Partition file such as ``base.jsonl`` or ``query.jsonl``.

    Returns:
        Parsed object rows in file order.

    Raises:
        ValueError: If a line is not a JSON object.
    """
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Partition row is not an object: {path}")
                rows.append(value)
    return rows


def read_published_classes(dataset: Path, document: dict[str, Any]) -> dict[str, Any]:
    """Read and verify the published class mapping before returning it."""
    if document.get("class_split", "classes.json") != "classes.json":
        raise ValueError("Dataset class_split must be the local classes.json.")
    classes = json.loads(_verified_index(dataset.parent.resolve(strict=True), document, "classes.json"))
    if not isinstance(classes, dict):
        raise ValueError("classes.json must contain an object.")
    return classes


def read_published_partition(dataset: Path, document: dict[str, Any], name: str) -> list[dict[str, Any]]:
    """Read and verify one named split or few-shot index before returning it."""
    if name not in {"train", "valid", "test", "support", "query"}:
        raise ValueError(f"Unknown published partition: {name}")
    return _verified_rows(dataset.parent.resolve(strict=True), document, f"{name}.jsonl")


def validate_published_splits(dataset: Path, document: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Validate disjoint published splits and few-shot references without importing torch.

    Args:
        dataset: Path to the dataset document.
        document: Parsed dataset metadata.

    Returns:
        Split and support/query rows keyed by their published names.

    Raises:
        ValueError: If indexes, assets or split memberships are inconsistent.
    """
    if document.get("schema") != 2 or document.get("kind") != "omni-detection-dataset":
        raise ValueError("Expected a schema-2 detection dataset with published splits.")
    dataset = dataset.expanduser().absolute()
    storage = document.get("storage")
    if storage not in {"copy", "symlink"}:
        raise ValueError("Dataset storage must be 'copy' or 'symlink'.")
    dataset_dir = dataset.parent.resolve(strict=True)
    allowed_root = _asset_root(dataset_dir, storage)
    classes = read_published_classes(dataset, document)
    base, novel = classes.get("base"), classes.get("novel")
    if not isinstance(base, list) or not base or not isinstance(novel, list):
        raise ValueError("Dataset requires ordered base and novel class lists.")
    names = [str(name) for name in base + novel]
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Base and novel classes must be unique and disjoint.")
    class_ids = {name: index for index, name in enumerate(names)}
    counts = document.get("counts", {})
    names = [name for name in ("train", "valid", "test", "support", "query") if name in counts]
    if not {"train", "valid"}.issubset(names):
        raise ValueError("Dataset requires published train and valid splits.")
    rows_by_name = {
        name: read_published_partition(dataset, document, name) for name in names
    }
    keys: set[str] = set()
    hashes: set[str] = set()
    for name in names:
        rows = rows_by_name[name]
        if not rows or len(rows) != counts[name]:
            raise ValueError(f"Missing, empty or inconsistent published {name} split.")
        if name in {"support", "query"}:
            continue
        _validate_rows(dataset_dir, name, rows, class_ids, set(base), keys, hashes, storage, allowed_root)
    _validate_few_shot(rows_by_name)
    coverage = document.get("annotation_coverage", {})
    known = coverage.get("known_novel_boxes_in_base", 0) if isinstance(coverage, dict) else 0
    if isinstance(known, int) and known > 0:
        print(f"Warning: base source selections contain {known} annotated novel-class boxes. "
              "These boxes are excluded from base targets, so novel objects may be treated as background; "
              "the base data is not guaranteed closed-world.", file=sys.stderr)
    return rows_by_name


def _asset_root(dataset_dir: Path, storage: str) -> Path:
    """Resolve the permitted root for image assets under the chosen storage mode.

    Args:
        dataset_dir: Resolved dataset directory.
        storage: Published storage mode.

    Returns:
        The dataset directory for copies or enclosing layered data root for links.

    Raises:
        ValueError: If a linked dataset is not in the expected layered layout.
    """
    if storage == "copy":
        return dataset_dir
    if dataset_dir.parent.name != "detection" or dataset_dir.parent.parent.name != "datasets":
        raise ValueError("Symlink storage requires a datasets/detection/<name> directory under the data root.")
    return dataset_dir.parent.parent.parent


def _verified_index(dataset_dir: Path, document: dict[str, Any], name: str) -> bytes:
    """Read an internal generated index only after checking its recorded digest.

    Args:
        dataset_dir: Resolved dataset directory.
        document: Parsed dataset manifest.
        name: Fixed dataset-relative index filename.

    Returns:
        Verified index bytes.

    Raises:
        ValueError: If the receipt, path, size or digest is invalid.
    """
    files = document.get("files")
    record = files.get(name) if isinstance(files, dict) else None
    if not isinstance(record, dict) or record.get("path") != name:
        raise ValueError(f"Missing or invalid dataset receipt: {name}")
    path = dataset_dir / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe generated dataset index: {name}")
    payload = path.read_bytes()
    if record.get("bytes") != len(payload) or record.get("sha256") != hashlib.sha256(payload).hexdigest():
        raise ValueError(f"Dataset index checksum mismatch: {name}")
    return payload


def _verified_rows(dataset_dir: Path, document: dict[str, Any], name: str) -> list[dict[str, Any]]:
    """Parse verified JSONL bytes as object rows.

    Args:
        dataset_dir: Resolved dataset directory.
        document: Parsed dataset manifest.
        name: Fixed dataset-relative index filename.

    Returns:
        Verified index rows in file order.

    Raises:
        ValueError: If an index row is not a JSON object.
    """
    rows = [json.loads(line) for line in _verified_index(dataset_dir, document, name).splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Partition row is not an object: {name}")
    return rows


def _validate_rows(
    dataset: Path, name: str, rows: list[dict[str, Any]], class_ids: dict[str, int],
    base: set[str], keys: set[str], hashes: set[str], storage: str, allowed_root: Path,
) -> None:
    """Validate split-local images and classes, updating seen identities.

    Args:
        dataset: Resolved dataset directory.
        name: Split name.
        rows: Published split rows.
        class_ids: Canonical class IDs.
        base: Allowed base class names.
        keys: Image keys already encountered.
        hashes: Image digests already encountered.
        storage: Published storage mode.
        allowed_root: Permitted resolved image target root.

    Raises:
        ValueError: If images or classes are inconsistent or overlap.
    """
    split_hashes: set[str] = set()
    for row in rows:
        key, image = str(row["sample_id"]), row["image"]
        digest = str(image["sha256"])
        path = Path(str(image["path"]))
        image_path = _asset_path(dataset, name, path, storage, allowed_root)
        if key in keys or digest in hashes:
            raise ValueError(f"Published train/valid/test splits overlap: {key}")
        if sha256(image_path) != digest:
            raise ValueError(f"Image checksum mismatch: {path}")
        for box in row["targets"]["detection"]["boxes"]:
            label = str(box["class"])
            if label not in class_ids or box["class_id"] != class_ids[label]:
                raise ValueError(f"Unknown or mismatched class in {name}: {label}")
            if name in {"train", "valid"} and label not in base:
                raise ValueError(f"Novel class leaked into {name}: {label}")
        keys.add(key)
        split_hashes.add(digest)
    hashes.update(split_hashes)


def _asset_path(dataset: Path, split: str, path: Path, storage: str, allowed_root: Path) -> Path:
    """Validate one split-local asset and its resolved target.

    Args:
        dataset: Resolved dataset directory.
        split: Expected split directory.
        path: Dataset-relative image path.
        storage: Published storage mode.
        allowed_root: Permitted root for the resolved target.

    Returns:
        The verified image path.

    Raises:
        ValueError: If the image or one of its parent components is unsafe.
    """
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != split:
        raise ValueError(f"Missing or unsafe {split} split image: {path}")
    current = dataset
    for part in path.parts[:-1]:
        current /= part
        if current.is_symlink():
            raise ValueError(f"Unsafe symlinked image directory: {path}")
    image = dataset / path
    if storage == "copy" and image.is_symlink():
        raise ValueError(f"Copy-mode image cannot be a symlink: {path}")
    if not image.is_file() or not image.resolve().is_relative_to(allowed_root):
        raise ValueError(f"Missing or escaping {split} split image: {path}")
    return image


def _validate_few_shot(rows_by_name: dict[str, list[dict[str, Any]]]) -> None:
    """Validate that support and query exactly partition the test references.

    Args:
        rows_by_name: Published row lists by split or few-shot role.

    Raises:
        ValueError: If references overlap, differ from test, or omit test rows.
    """
    if "support" in rows_by_name or "query" in rows_by_name:
        if not {"test", "support", "query"}.issubset(rows_by_name):
            raise ValueError("Few-shot indexes require test, support and query.")
        test = {str(row["sample_id"]): row for row in rows_by_name["test"]}
        seen: set[str] = set()
        for name in ("support", "query"):
            for row in rows_by_name[name]:
                key = str(row["sample_id"])
                original = test.get(key)
                if (key in seen or original is None or row["image"] != original["image"]
                        or row["targets"] != original["targets"]):
                    raise ValueError(f"Invalid or overlapping few-shot test reference: {key}")
                seen.add(key)
        if seen != set(test):
            raise ValueError("Few-shot support and query must partition the test set.")


def deterministic_split(
    rows: Sequence[dict[str, Any]],
    fraction: float,
    *,
    key: str = "val:",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows by a stable image-key digest, returning ``(train, val)``.

    The holdout is independent of RNG state and worker order, so rerunning the
    same recipe selects the same validation images. ``fraction`` is the share
    kept for validation and must lie in ``[0, 1)``.

    Args:
        rows: Base partition rows.
        fraction: Share kept for validation, in ``[0, 1)``.
        key: Digest prefix separating this split from other hash uses.

    Returns:
        The ``(train, val)`` row lists in file order.

    Raises:
        ValueError: If ``fraction`` is outside ``[0, 1)``.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError("Validation fraction must lie in [0, 1).")
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for row in rows:
        (val if _val_bucket(image_key(row), key) < fraction else train).append(row)
    return train, val


def _val_bucket(value: str, key: str) -> float:
    """Map one image key into [0,1) with a stable SHA-256 digest.

    Args:
        value: Stable image identity.
        key: Digest prefix separating this split from other hash uses.

    Returns:
        A deterministic bucket in ``[0, 1)``.
    """
    digest = hashlib.sha256((key + value).encode()).hexdigest()
    return int(digest[:8], 16) / 2**32
