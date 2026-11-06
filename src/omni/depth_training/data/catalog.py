"""Raw-source catalog: one verified record per downloaded file.

The catalog lives beside the raw bytes so a fetch can prove what it already
holds without trusting directory listings or receipts alone.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omni.depth_training.core.paths import raw_dir
from omni.depth_training.core.storage import atomic_json


def record_source(root: Path, dataset: str, version: str, record: dict[str, Any]) -> None:
    """Add or refresh one source record in a raw dataset catalog.

    Records are keyed by filename, so fetching the same source twice updates one
    entry instead of appending a duplicate.

    Args:
        root: Data root holding the ``raw/`` layer.
        dataset: Dataset name such as ``openimages``.
        version: Short raw version such as ``v7``.
        record: Source receipt fields, including ``url``, ``bytes``, ``sha256``,
            ``path`` and ``status``.

    Raises:
        ValueError: If the record names neither a filename nor a path.
    """
    filename = _source_filename(record)
    catalog = read_catalog(root, dataset, version)
    previous = catalog["sources"].get(filename, {})
    created = previous.get("created_utc") or record.get("created_utc") or _utc_now()
    catalog["sources"][filename] = {
        **record,
        "status": record.get("status", "complete"),
        "created_utc": created,
    }
    atomic_json(_catalog_path(root, dataset, version), catalog)


def read_catalog(root: Path, dataset: str, version: str) -> dict[str, Any]:
    """Read one raw dataset catalog, returning an empty schema-1 catalog if absent.

    Args:
        root: Data root holding the ``raw/`` layer.
        dataset: Dataset name such as ``openimages``.
        version: Short raw version such as ``v7``.

    Returns:
        The parsed catalog document.

    Raises:
        ValueError: If an existing catalog is not schema 1 or names another
            dataset/version.
    """
    path = _catalog_path(root, dataset, version)
    if not path.is_file():
        return {"schema": 1, "dataset": dataset, "version": version, "sources": {}}
    catalog: dict[str, Any] = json.loads(path.read_text())
    if catalog.get("schema") != 1:
        raise ValueError(f"Unsupported raw catalog schema: {path}")
    if catalog.get("dataset") != dataset or catalog.get("version") != version:
        raise ValueError(f"Raw catalog belongs to another dataset version: {path}")
    return catalog


def _catalog_path(root: Path, dataset: str, version: str) -> Path:
    """Return the catalog file for one raw dataset version."""
    return raw_dir(root, dataset, version) / "catalog.json"


def _source_filename(record: dict[str, Any]) -> str:
    """Return the catalog key for a raw source record."""
    filename = record.get("filename")
    if isinstance(filename, str) and filename:
        return filename
    path = record.get("path")
    if isinstance(path, str) and path:
        return Path(path).name
    raise ValueError("A source record needs a 'filename' or 'path'.")


def _utc_now() -> str:
    """Return the current UTC time in ISO 8601 form."""
    return datetime.now(timezone.utc).isoformat()
