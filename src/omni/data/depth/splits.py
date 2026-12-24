"""Binary stat indexes and run-local stat snapshots for image splits.

A split is ``train.txt``, ``val.txt`` and ``manifest.json``; the binary index
(``rows.idx``) and run-local snapshot (``split-rows.json``) cache ``size`` and
``mtime_ns`` for every listed image so a launch can rebuild its rows without
one metadata call per file.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from omni.core.storage import atomic_write_bytes

#: File name of the binary index inside a split directory.
SPLIT_INDEX = "rows.idx"
#: File name of the run-local stat snapshot.
SPLIT_SNAPSHOT = "split-rows.json"
#: On-disk schema version written by :func:`write_split_index`.
INDEX_VERSION = 1
#: Magic bytes identifying ``rows.idx``, so a stray JSON file is rejected cheaply.
MAGIC = b"OMNIDX01"
#: Header layout: magic, version, flags, row count.
_HEADER = struct.Struct("<8sIIQ")
#: Byte offset and width of the binding digest inside the header.
_BINDING_OFFSET = 24
_BINDING_BYTES = 32
#: Byte offset and width of the packed-stats digest inside the header.
_STATS_DIGEST_OFFSET = _BINDING_OFFSET + _BINDING_BYTES
#: Header size plus the binding and stats digests.
_HEADER_BYTES = _STATS_DIGEST_OFFSET + _BINDING_BYTES
#: Bytes per row on disk: one int64 size and one int64 mtime.
_ROW_BYTES = 16


def split_index_binding(root: Path, digests: Mapping[str, str]) -> dict[str, str]:
    """Return the binding a split index is keyed by.

    Args:
        root: Image root the split lists were written against.
        digests: Manifest and list digests from :func:`omni.data.depth.image_source.read_split_index`.

    Returns:
        A JSON-serializable binding stored in the index header.
    """
    return {
        "root": str(root),
        "manifest_sha256": digests["manifest_sha256"],
        "train_txt_sha256": digests["train_txt_sha256"],
        "val_txt_sha256": digests["val_txt_sha256"],
    }


def write_split_index(
    path: Path,
    binding: Mapping[str, Any],
    sizes: Iterable[int],
    mtimes: Iterable[int],
    count: int,
) -> None:
    """Write the packed size and mtime arrays atomically.

    Args:
        path: Destination ``rows.idx``.
        binding: Identity the index is keyed to.
        sizes: File sizes in split order.
        mtimes: File modification times in split order.
        count: Row count; must match both iterables.
    """
    import numpy as np

    sizes_array = np.fromiter(sizes, dtype="<i8", count=count)
    mtimes_array = np.fromiter(mtimes, dtype="<i8", count=count)
    block = np.empty(count * 2, dtype="<i8")
    block[:count] = sizes_array
    block[count:] = mtimes_array
    raw = block.tobytes()
    header = (
        _HEADER.pack(MAGIC, INDEX_VERSION, 0, count)
        + _binding_digest(binding)
        + hashlib.sha256(raw).digest()
    )
    atomic_write_bytes(path, header + raw)


def read_split_index_rows(
    path: Path, paths: list[tuple[str, str]], binding: Mapping[str, Any]
) -> list[dict[str, Any]] | None:
    """Restore rows from the index, or return ``None`` for anything unusable.

    Args:
        path: Candidate ``rows.idx``.
        paths: Validated ``(relative, partition)`` pairs in split order.
        binding: Identity the index must be keyed to.

    Returns:
        Rows in ``paths`` order, or ``None`` when the file is absent, stale,
        truncated or keyed to another split.
    """
    import numpy as np

    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if len(data) < _HEADER_BYTES:
        return None
    magic, version, _flags, count = _HEADER.unpack_from(data)
    if magic != MAGIC or version != INDEX_VERSION or count != len(paths):
        return None
    if data[_BINDING_OFFSET:_STATS_DIGEST_OFFSET] != _binding_digest(binding):
        return None
    body = memoryview(data)[_HEADER_BYTES:]
    if len(body) != count * _ROW_BYTES:
        return None
    if hashlib.sha256(body).digest() != data[_STATS_DIGEST_OFFSET:_HEADER_BYTES]:
        return None
    stats = np.frombuffer(body, dtype="<i8")
    sizes = stats[:count].tolist()
    mtimes = stats[count:].tolist()
    return [
        {
            "sample_id": relative,
            "partition": partition,
            "image": {"path": relative, "size": size, "mtime_ns": mtime},
        }
        for (relative, partition), size, mtime in zip(paths, sizes, mtimes, strict=True)
    ]


def load_split_snapshot(
    path: Path, paths: list[tuple[str, str]], binding: dict[str, Any]
) -> list[dict[str, Any]] | None:
    """Restore rows in split-list order, or return ``None`` for an unusable snapshot.

    The caller supplies the current split and selection binding. No image files
    are opened or statted here.
    """
    try:
        snapshot = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(snapshot, dict) or snapshot.get("version") != 1 or snapshot.get("binding") != binding:
        return None
    stats = snapshot.get("stats")
    if not isinstance(stats, list) or len(stats) != len(paths):
        return None
    rows = []
    for (relative, partition), pair in zip(paths, stats, strict=True):
        if not isinstance(pair, list) or len(pair) != 2 or any(type(value) is not int for value in pair):
            return None
        size, mtime_ns = pair
        rows.append({
            "sample_id": relative,
            "partition": partition,
            "image": {"path": relative, "size": size, "mtime_ns": mtime_ns},
        })
    if image_stat_digest(rows) != snapshot.get("stat_sha256"):
        return None
    return rows


def write_split_snapshot(path: Path, binding: dict[str, Any], rows: list[dict[str, Any]], stat_sha256: str) -> None:
    """Atomically save the stat pairs of rows already ordered by the split index."""
    payload = {
        "version": 1,
        "binding": binding,
        "stat_sha256": stat_sha256,
        "stats": [[row["image"]["size"], row["image"]["mtime_ns"]] for row in rows],
    }
    atomic_write_bytes(path, json.dumps(payload, separators=(",", ":")).encode())


def image_stat_digest(rows: list[dict[str, Any]]) -> str:
    """Hash ordered image path, size and mtime triples in the run provenance format."""
    digest = hashlib.sha256()
    for row in rows:
        image = row["image"]
        digest.update(f"{row['sample_id']}\t{image['size']}\t{image['mtime_ns']}\n".encode())
    return digest.hexdigest()


def _binding_digest(binding: Mapping[str, Any]) -> bytes:
    """Hash the binding with a canonical encoding shared by writer and reader."""
    canonical = json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).digest()
