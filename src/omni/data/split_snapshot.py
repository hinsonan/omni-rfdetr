"""Run-local stat snapshots for an already validated image split."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from omni.core.storage import atomic_write_bytes

SPLIT_SNAPSHOT = "split-rows.json"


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
