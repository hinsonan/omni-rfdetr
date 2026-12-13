"""Binary stat index saved beside an image split's lists.

A split is ``train.txt``, ``val.txt`` and ``manifest.json``; the index adds the
``size`` and ``mtime_ns`` of every listed image so a launch can rebuild its rows
without one metadata call per file. It is keyed to the split's own digests, so a
regenerated list, a moved root or a portable manifest mounted elsewhere falls back
to re-statting. The index caches stats, not contents: changed bytes are still
caught by the caller's first-use check or ``--verify-bytes``.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from omni.core.storage import atomic_write_bytes

#: File name of the index inside a split directory.
SPLIT_INDEX = "rows.idx"
#: On-disk schema version written by :func:`write_split_index`.
INDEX_VERSION = 1
#: Magic bytes identifying the file, so a stray JSON file is rejected cheaply.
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
        digests: Manifest and list digests from :func:`omni.data.image_source.read_split_index`.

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


def _binding_digest(binding: Mapping[str, Any]) -> bytes:
    """Hash the binding with a canonical encoding shared by writer and reader."""
    canonical = json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).digest()
