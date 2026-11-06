"""Migrate a legacy flat data root into the layered layout.

The migration is a one-time, dry-runnable move: raw downloads, extracted
images, selections, label sets, collections and runs are relocated, then every
root-relative path recorded in manifests, collections, indexes, evaluation
bundles and receipts is rewritten. Originals of rewritten files are copied to a
timestamped backup directory before anything changes.
"""

from __future__ import annotations

import copy
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omni.depth_training.core.storage import atomic_write_bytes, json_bytes
from omni.depth_training.data.sources import (
    DATASETS,
    DIODE_INDEX,
    NYUV2_SPLIT,
    OPENIMAGES_BOXES,
    OPENIMAGES_CLASSES,
)

#: Standalone metadata sources that are not listed under ``DatasetSpec.sources``.
_STANDALONE_SOURCES = (
    ("diode", DIODE_INDEX),
    ("nyuv2", NYUV2_SPLIT),
    ("openimages", OPENIMAGES_BOXES),
    ("openimages", OPENIMAGES_CLASSES),
)

#: Legacy run directory names that already match a layered task.
_TASK_DIRS = frozenset({"depth", "detection"})


def migrate_layout(
    root: Path,
    *,
    dry_run: bool,
    backup_dir: Path | None,
    label_names: dict[str, str],
) -> int:
    """Move a legacy data root into the five-layer layout and rewrite its paths.

    Args:
        root: Legacy data root holding ``downloads/``, ``manifests/``,
            ``derived/depth/``, ``collections/`` and ``runs/``.
        dry_run: Print the complete move and rewrite plan without changing
            anything.
        backup_dir: Directory receiving a copy of every rewritten file before
            it changes; defaults to ``<root>/.migrate-backup-<utc>``.
        label_names: Legacy ``da3mono-<hash>`` hash to friendly label-set name
            map; an unmapped hash becomes ``legacy-<hash[:8]>``.

    Returns:
        Zero after printing the dry-run plan or completing the migration.

    Raises:
        ValueError: If the root does not exist or a destination already holds
            non-empty content.
    """
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Data root does not exist: {root}")
    moves = _moves(root, label_names)
    backups = (
        backup_dir.expanduser().resolve()
        if backup_dir is not None
        else root / f".migrate-backup-{_utc_stamp()}"
    )
    targets = _rewrite_targets(root, backups)
    changes = _planned_rewrites(root, targets, moves)
    _print_plan(root, moves, changes, backups, dry_run)
    if dry_run:
        return 0
    _check_destinations(root, moves)
    _backup_rewrites(root, changes, backups, moves)
    _write_rewrites(root, changes)
    _apply_moves(root, moves)
    print(f"Migration complete: {len(moves)} move(s), {len(changes)} rewrite(s); backup: {backups}")
    return 0


def _moves(root: Path, label_names: dict[str, str]) -> dict[str, str]:
    """Return every legacy relative path and its layered destination.

    Args:
        root: Legacy data root to inspect.
        label_names: Legacy recipe hash to friendly label-set name map.

    Returns:
        Old relative path to new relative path, including download receipts.
    """
    moves: dict[str, str] = {}
    moves.update(_download_moves(root))
    moves.update(_image_moves(root))
    for dataset in ("da2k", "diode", "kitti", "nyuv2"):
        legacy = f"datasets/{dataset}"
        if (root / legacy).is_dir():
            moves[legacy] = f"raw/{dataset}/{_raw_version(dataset)}"
    moves.update(_selection_moves(root))
    moves.update(_label_moves(root, label_names))
    moves.update(_collection_moves(root))
    moves.update(_run_moves(root))
    return moves


def _download_moves(root: Path) -> dict[str, str]:
    """Map legacy ``downloads/`` files to their raw dataset directories.

    Args:
        root: Legacy data root holding ``downloads/``.

    Returns:
        Old relative path to new relative path, including ``.omni.json``
        receipts that sit beside a moved download.
    """
    base = root / "downloads"
    if not base.is_dir():
        return {}
    locations = _source_locations()
    moves: dict[str, str] = {}
    for path in sorted(base.iterdir()):
        if not path.is_file() or path.name.endswith(".omni.json"):
            continue
        location = locations.get(path.name)
        if location is None:
            continue
        dataset, version = location
        destination = f"raw/{dataset}/{version}/{path.name}"
        moves[path.relative_to(root).as_posix()] = destination
        receipt = path.with_name(f"{path.name}.omni.json")
        if receipt.is_file():
            moves[receipt.relative_to(root).as_posix()] = f"{destination}.omni.json"
    return moves


def _source_locations() -> dict[str, tuple[str, str]]:
    """Index every configured source filename by its dataset and raw version.

    Returns:
        File name to ``(dataset, raw_version)`` for every ``sources.DATASETS``
        entry; the first configured dataset wins on a duplicate name.
    """
    locations: dict[str, tuple[str, str]] = {}
    for dataset, spec in DATASETS.items():
        version = spec.raw_version or spec.version
        for source in spec.sources.values():
            locations.setdefault(source.filename, (dataset, version))
    for dataset, source in _STANDALONE_SOURCES:
        spec = DATASETS[dataset]
        locations.setdefault(source.filename, (dataset, spec.raw_version or spec.version))
    return locations


def _image_moves(root: Path) -> dict[str, str]:
    """Map legacy extracted-image directories to their raw destinations.

    Args:
        root: Legacy data root holding ``images/``.

    Returns:
        Old relative path to new relative path for directories that exist.
    """
    candidates = {
        "images/coco2017/train2017": f"raw/coco/{_raw_version('coco')}/train2017",
        "images/openimages-v7/train": f"raw/openimages/{_raw_version('openimages')}/train",
    }
    return {old: new for old, new in candidates.items() if (root / old).is_dir()}


def _selection_moves(root: Path) -> dict[str, str]:
    """Map legacy ``manifests/<tag>`` directories to ``selections/<dataset>/<tag>``.

    Args:
        root: Legacy data root holding ``manifests/``.

    Returns:
        Old relative path to new relative path for every readable selection.
    """
    base = root / "manifests"
    if not base.is_dir():
        return {}
    moves: dict[str, str] = {}
    for path in sorted(base.iterdir()):
        if not path.is_dir():
            continue
        dataset = _manifest_dataset(path)
        if dataset is None:
            continue
        moves[path.relative_to(root).as_posix()] = f"selections/{dataset}/{path.name}"
    return moves


def _manifest_dataset(path: Path) -> str | None:
    """Read the dataset name of one legacy manifest directory.

    Args:
        path: Legacy ``manifests/<tag>`` directory.

    Returns:
        The recorded dataset when it is a known source, else a known tag
        prefix, else ``None``.
    """
    manifest = path / "manifest.json"
    if manifest.is_file():
        try:
            document: dict[str, Any] = json.loads(manifest.read_text())
        except json.JSONDecodeError:
            document = {}
        dataset = document.get("dataset")
        if isinstance(dataset, str) and dataset in DATASETS:
            return dataset
    prefix = path.name.split("-", 1)[0]
    return prefix if prefix in DATASETS else None


def _label_moves(root: Path, label_names: dict[str, str]) -> dict[str, str]:
    """Map legacy ``derived/depth/da3mono-<hash>`` directories to named label sets.

    Args:
        root: Legacy data root holding ``derived/depth/``.
        label_names: Legacy recipe hash to friendly label-set name map.

    Returns:
        Old relative path to new relative path for every legacy label directory.
    """
    base = root / "derived/depth"
    if not base.is_dir():
        return {}
    moves: dict[str, str] = {}
    for path in sorted(base.iterdir()):
        if not path.is_dir() or not path.name.startswith("da3mono-"):
            continue
        digest = path.name[len("da3mono-") :]
        name = label_names.get(digest) or label_names.get(path.name) or f"legacy-{digest[:8]}"
        moves[path.relative_to(root).as_posix()] = f"labels/depth/{name}"
    return moves


def _collection_moves(root: Path) -> dict[str, str]:
    """Map legacy ``collections/<name>`` directories to ``datasets/depth/<name>``.

    Args:
        root: Legacy data root holding ``collections/``.

    Returns:
        Old relative path to new relative path for every collection directory.
    """
    base = root / "collections"
    if not base.is_dir():
        return {}
    return {
        path.relative_to(root).as_posix(): f"datasets/depth/{path.name}"
        for path in sorted(base.iterdir())
        if path.is_dir()
    }


def _run_moves(root: Path) -> dict[str, str]:
    """Map legacy ``runs/<name>`` directories to ``runs/depth/<name>``.

    Args:
        root: Legacy data root holding ``runs/``.

    Returns:
        Old relative path to new relative path, skipping the layered task
        directories that are already in place.
    """
    base = root / "runs"
    if not base.is_dir():
        return {}
    return {
        path.relative_to(root).as_posix(): f"runs/depth/{path.name}"
        for path in sorted(base.iterdir())
        if path.is_dir() and path.name not in _TASK_DIRS
    }


def _raw_version(dataset: str) -> str:
    """Return a dataset's short raw version used by the ``raw/`` layer.

    Args:
        dataset: Dataset name such as ``coco``.

    Returns:
        The configured ``raw_version``, falling back to the full version.
    """
    spec = DATASETS[dataset]
    return spec.raw_version or spec.version


def _rewrite_targets(root: Path, backups: Path) -> list[tuple[str, str]]:
    """List every existing file whose root-relative paths may need rewriting.

    Args:
        root: Data root to scan; migration backups are skipped.
        backups: Backup directory this run writes to, excluded from the scan.

    Returns:
        ``(relative path, kind)`` pairs, deduplicated and in scan order.
    """
    patterns = (
        ("manifests/**/manifest*.json", "manifest"),
        ("derived/depth/*/manifest*.json", "manifest"),
        ("selections/**/manifest*.json", "manifest"),
        ("labels/depth/*/manifest*.json", "manifest"),
        ("collections/*/collection.json", "collection"),
        ("collections/*/evaluation.json", "evaluation"),
        ("collections/*/train.jsonl", "jsonl"),
        ("collections/*/val.jsonl", "jsonl"),
        ("collections/*/extra.jsonl", "jsonl"),
        ("datasets/depth/*/collection.json", "collection"),
        ("datasets/depth/*/evaluation.json", "evaluation"),
        ("datasets/depth/*/train.jsonl", "jsonl"),
        ("datasets/depth/*/val.jsonl", "jsonl"),
        ("datasets/depth/*/extra.jsonl", "jsonl"),
        ("**/*.omni.json", "receipt"),
    )
    targets: list[tuple[str, str]] = []
    seen: set[str] = set()
    for pattern, kind in patterns:
        for path in sorted(root.glob(pattern)):
            if not path.is_file() or _is_backup(path, root, backups):
                continue
            relative = path.relative_to(root).as_posix()
            if relative in seen:
                continue
            seen.add(relative)
            targets.append((relative, kind))
    return targets


def _is_backup(path: Path, root: Path, backups: Path) -> bool:
    """Whether a path lives inside a migration backup directory.

    Args:
        path: File or directory under the data root.
        root: Data root that contains it.
        backups: Backup directory this run writes to.

    Returns:
        True when the path is inside ``backups`` or any stale timestamped
        ``.migrate-backup-*`` directory.
    """
    if path.is_relative_to(backups):
        return True
    return any(part.startswith(".migrate-backup-") for part in path.relative_to(root).parts)


def _planned_rewrites(
    root: Path, targets: list[tuple[str, str]], moves: dict[str, str]
) -> dict[str, bytes]:
    """Compute the new bytes of every file whose paths actually change.

    Args:
        root: Data root holding the files.
        targets: ``(relative path, kind)`` pairs to inspect.
        moves: Old relative path to new relative path map.

    Returns:
        Relative path to rewritten bytes for changed files only.
    """
    changes: dict[str, bytes] = {}
    for relative, kind in targets:
        path = root / relative
        if not path.is_file():
            continue
        original = path.read_bytes()
        updated = _rewrite_bytes(relative, original, kind, moves)
        if updated != original:
            changes[relative] = updated
    return changes


def _rewrite_bytes(relative: str, payload: bytes, kind: str, moves: dict[str, str]) -> bytes:
    """Rewrite one file's root-relative path values while keeping its keys.

    Args:
        relative: File path relative to the data root, used only to classify
            depth-label manifests.
        payload: Original file bytes.
        kind: ``manifest``, ``collection``, ``evaluation``, ``jsonl`` or
            ``receipt``.
        moves: Old relative path to new relative path map.

    Returns:
        Re-encoded file bytes with the same keys and rewritten path values.
    """
    if kind == "jsonl":
        original = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
        rows = _rewrite_jsonl(copy.deepcopy(original), moves)
        if rows == original:
            return payload
        return b"".join((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode() for row in rows)
    original_document: dict[str, Any] = json.loads(payload)
    document = copy.deepcopy(original_document)
    if kind == "manifest":
        label = document.get("kind") == "depth-pseudo-labels" or relative.startswith(
            ("derived/depth/", "labels/depth/")
        )
        document = _rewrite_manifest(document, moves, label=label)
    elif kind == "collection":
        document = _rewrite_collection(document, moves)
    elif kind == "evaluation":
        document = _rewrite_evaluation(document, moves)
    elif kind == "receipt":
        document = _rewrite_receipt(document, moves)
    if document == original_document:
        return payload
    return json_bytes(document, sort_keys=False, allow_nan=True)


def _rewrite_manifest(
    document: dict[str, Any], moves: dict[str, str], *, label: bool
) -> dict[str, Any]:
    """Rewrite root-relative paths in one selection or depth-label manifest.

    Args:
        document: Parsed manifest; mutated in place.
        moves: Old relative path to new relative path map.
        label: True for a pseudo-depth label manifest, which also records
            ``input_manifest`` and ``image.path``.

    Returns:
        The same manifest with path values rewritten.
    """
    for sample in document.get("samples", []):
        if not isinstance(sample, dict):
            continue
        if label:
            _rewrite_field(sample, "input_manifest", moves)
        else:
            _rewrite_field(sample, "path", moves)
        image = sample.get("image")
        if isinstance(image, dict):
            _rewrite_field(image, "path", moves)
        for asset in sample.get("assets", []):
            if isinstance(asset, dict):
                _rewrite_field(asset, "path", moves)
    for key in ("sources", "annotations"):
        for record in document.get(key, []):
            if isinstance(record, dict):
                _rewrite_field(record, "path", moves)
    return document


def _rewrite_collection(document: dict[str, Any], moves: dict[str, str]) -> dict[str, Any]:
    """Rewrite root-relative paths in one ``collection.json``.

    Args:
        document: Parsed collection document; mutated in place.
        moves: Old relative path to new relative path map.

    Returns:
        The same document with input, file and annotation-set paths rewritten.
    """
    for record in document.get("inputs", []):
        if isinstance(record, dict):
            _rewrite_field(record, "path", moves)
    for group in ("files", "annotation_sets"):
        records = document.get(group, {})
        if isinstance(records, dict):
            records = records.values()
        for record in records:
            if isinstance(record, dict):
                _rewrite_field(record, "path", moves)
    return document


def _rewrite_evaluation(document: dict[str, Any], moves: dict[str, str]) -> dict[str, Any]:
    """Rewrite the pinned benchmark manifest paths in ``evaluation.json``.

    Args:
        document: Parsed evaluation bundle; mutated in place.
        moves: Old relative path to new relative path map.

    Returns:
        The same bundle with every ``benchmarks[].manifest`` path rewritten.
    """
    for entry in document.get("benchmarks", {}).values():
        if not isinstance(entry, dict):
            continue
        manifest = entry.get("manifest")
        if isinstance(manifest, dict):
            _rewrite_field(manifest, "path", moves)
        elif isinstance(manifest, str):
            entry["manifest"] = _rewrite_value(manifest, moves)
    return document


def _rewrite_jsonl(rows: list[dict[str, Any]], moves: dict[str, str]) -> list[dict[str, Any]]:
    """Rewrite the image, depth asset and source manifest paths in index rows.

    Args:
        rows: Parsed collection or detection rows; mutated in place.
        moves: Old relative path to new relative path map.

    Returns:
        The same rows with their recorded paths rewritten.
    """
    for row in rows:
        image = row.get("image")
        if isinstance(image, dict):
            _rewrite_field(image, "path", moves)
        targets = row.get("targets", {})
        if isinstance(targets, dict):
            depth = targets.get("depth")
            if isinstance(depth, dict):
                asset = depth.get("asset")
                if isinstance(asset, dict):
                    _rewrite_field(asset, "path", moves)
            detection = targets.get("detection")
            if isinstance(detection, dict):
                _rewrite_field(detection, "annotation_set", moves)
        source = row.get("source")
        if isinstance(source, dict):
            _rewrite_field(source, "manifest", moves)
    return rows


def _rewrite_receipt(document: dict[str, Any], moves: dict[str, str]) -> dict[str, Any]:
    """Rewrite the ``path`` field of one ``.omni.json`` receipt.

    Args:
        document: Parsed receipt; mutated in place.
        moves: Old relative path to new relative path map.

    Returns:
        The same receipt with its recorded path rewritten.
    """
    _rewrite_field(document, "path", moves)
    return document


def _rewrite_field(record: dict[str, Any], key: str, moves: dict[str, str]) -> None:
    """Rewrite one string field in a record when it names a moved path.

    Args:
        record: JSON record holding the field.
        key: Field name to rewrite.
        moves: Old relative path to new relative path map.
    """
    value = record.get(key)
    if isinstance(value, str):
        record[key] = _rewrite_value(value, moves)


def _rewrite_value(value: str, moves: dict[str, str]) -> str:
    """Rewrite one root-relative path from a legacy prefix to its new prefix.

    Args:
        value: Recorded relative path.
        moves: Old relative path to new relative path map.

    Returns:
        The rewritten path, or the original value when no move matches.
    """
    for old in sorted(moves, key=len, reverse=True):
        new = moves[old]
        if value == old:
            return new
        if value.startswith(f"{old}/"):
            return f"{new}{value[len(old):]}"
    return value


def _print_plan(
    root: Path,
    moves: dict[str, str],
    changes: dict[str, bytes],
    backups: Path,
    dry_run: bool,
) -> None:
    """Print the complete move and rewrite plan.

    Args:
        root: Data root the plan applies to.
        moves: Old relative path to new relative path map.
        changes: Relative paths of files whose contents change.
        backups: Backup directory the real run would use.
        dry_run: Whether the plan is being printed without applying it.
    """
    prefix = "Dry run: " if dry_run else ""
    print(f"{prefix}migration plan for {root}")
    print(f"Moves ({len(moves)}):")
    for old in sorted(moves):
        print(f"  {old} -> {moves[old]}")
    print(f"Rewrites ({len(changes)}):")
    for relative in sorted(changes):
        print(f"  {relative}")
    print(f"Backup: {backups}" + (" (not created)" if dry_run else ""))


def _check_destinations(root: Path, moves: dict[str, str]) -> None:
    """Refuse a move whose destination already holds content.

    Args:
        root: Data root the moves apply to.
        moves: Old relative path to new relative path map.

    Raises:
        ValueError: If a destination is a non-empty file or directory.
    """
    for old, new in moves.items():
        source, destination = root / old, root / new
        if not source.exists() or not destination.exists():
            continue
        if destination.is_dir():
            if any(destination.iterdir()):
                raise ValueError(f"Destination is not empty; refusing to overwrite: {destination}")
        elif destination.stat().st_size:
            raise ValueError(f"Destination is not empty; refusing to overwrite: {destination}")


def _backup_rewrites(
    root: Path, changes: dict[str, bytes], backup_dir: Path, moves: dict[str, str]
) -> None:
    """Copy every file that will be rewritten into the backup directory.

    Copies are written at both the legacy and the layered relative path, so a
    backup remains findable whichever side of the migration is inspected.

    Args:
        root: Data root holding the original files.
        changes: Relative paths of files whose contents change.
        backup_dir: Directory receiving the copies.
        moves: Old relative path to new relative path map.
    """
    for relative in sorted(changes):
        payload = (root / relative).read_bytes()
        for target_relative in {relative, _rewrite_value(relative, moves)}:
            target = backup_dir / target_relative
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)


def _write_rewrites(root: Path, changes: dict[str, bytes]) -> None:
    """Replace every changed file atomically.

    Args:
        root: Data root holding the files.
        changes: Relative path to new bytes.
    """
    for relative, payload in changes.items():
        atomic_write_bytes(root / relative, payload)


def _apply_moves(root: Path, moves: dict[str, str]) -> None:
    """Move each legacy path to its layered destination, skipping absent sources.

    Args:
        root: Data root the moves apply to.
        moves: Old relative path to new relative path map.
    """
    for old in sorted(moves, key=len):
        source, destination = root / old, root / moves[old]
        if not source.exists():
            continue
        if destination.exists():
            if destination.is_dir():
                destination.rmdir()
            else:
                destination.unlink()
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))


def _utc_stamp() -> str:
    """Return a compact UTC timestamp suitable for a backup directory name.

    Returns:
        A ``YYYYmmddTHHMMSSZ`` timestamp.
    """
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
