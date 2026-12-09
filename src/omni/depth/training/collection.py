"""Resolve depth dataset names, directories and documents to their JSON document.

Kept free of torch so the CLI's dry-run and help paths stay model-free.
"""

from __future__ import annotations

import json
from pathlib import Path

from omni.core.paths import resolve_dataset


def collection_path(collection: str | Path, root: Path | None = None) -> Path:
    """Resolve a dataset name, directory or document to its top-level JSON path.

    Args:
        collection: Existing dataset directory or document, or a bare dataset name.
        root: Data root that resolves bare names under ``datasets/depth/``; omit it
            to treat ``collection`` strictly as a path.

    Returns:
        The absolute path to the dataset document (``dataset.json`` for directories).

    Raises:
        ValueError: If ``root`` is given and a bare name matches no prepared depth dataset.
    """
    path = Path(collection).expanduser()
    if root is not None and not path.exists():
        return resolve_dataset(root.expanduser().resolve(), collection)
    path = path.resolve()
    return path / "dataset.json" if path.is_dir() else path


def collection_partitions(collection: str | Path) -> tuple[str, ...]:
    """Partition names a collection records, in reading order.

    Args:
        collection: Directory holding the collection, or the document itself.

    Returns:
        The subset of ``train``, ``valid`` and ``test`` present in the collection.
    """
    files = json.loads(collection_path(collection).read_text()).get("files", {})
    return tuple(name for name in ("train", "valid", "test") if name in files)
