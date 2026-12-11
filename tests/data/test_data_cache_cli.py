"""``omni data cache``: prune safety and verification of the in-training teacher cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from omni.data import cli
from omni.data.teacher_cache import CacheSpec, entry_path, write_entry

REVISION = "rev-1234567890ab"
CODE_REVISION = "code-v1"


def _cache_fixture(tmp_path: Path) -> tuple[Path, Path, list[Path]]:
    """Build a minimal teacher cache with two referenced entries and return its paths.

    Args:
        tmp_path: Test root created by pytest.

    Returns:
        ``(images root, cache directory, entry paths)`` for ``a.jpg`` and ``b.jpg``.
    """
    root = tmp_path / "images"
    root.mkdir()
    cache = tmp_path / "images.cache"
    (cache / "splits").mkdir(parents=True)
    (cache / "splits" / "train.txt").write_text("a.jpg\n")
    (cache / "splits" / "val.txt").write_text("b.jpg\n")
    spec = CacheSpec(
        root=root,
        cache=cache,
        teacher_revision=REVISION,
        code_revision=CODE_REVISION,
        teacher_precision="bf16",
        sky_threshold=0.3,
        preprocess="da3-upper-bound-504",
        storage_dtype="float16",
    )
    entries: list[Path] = []
    for relative in ("a.jpg", "b.jpg"):
        source = root / relative
        source.write_bytes(b"image-bytes")
        stat = source.stat()
        key = spec.key_for(relative)
        path = entry_path(cache, key, REVISION)
        write_entry(
            path,
            np.ones((3, 3), dtype=np.float32),
            {
                "source_size": stat.st_size,
                "source_mtime_ns": stat.st_mtime_ns,
                "original_wh": (8, 8),
                "key": key,
            },
            cache / "tmp",
        )
        entries.append(path)
    (cache / "index.json").write_text(
        json.dumps(
            {
                "kind": "omni-teacher-cache",
                "schema": 3,
                "image_root": str(root),
                "teacher": {
                    "model": "depth-anything/DA3MONO-LARGE",
                    "revision": REVISION,
                    "code_revision": CODE_REVISION,
                    "precision": "bf16",
                    "sky_threshold": 0.3,
                },
                "preprocess": "da3-upper-bound-504",
                "dtype": "float16",
                "key_version": "omni-depth-teacher-v3-root",
            }
        )
    )
    return root, cache, entries


def _run(cache: Path, command: str, **extra: object) -> int:
    """Invoke ``omni data cache <command>`` through the public dispatch.

    Args:
        cache: Teacher cache directory.
        command: ``status``, ``verify`` or ``prune``.
        extra: Extra namespace fields (``orphans``, ``older_than``, ``force``).

    Returns:
        The dispatch exit status.
    """
    args = argparse.Namespace(
        data_command="cache",
        cache_command=command,
        cache=cache,
        orphans=False,
        older_than=None,
        force=False,
    )
    for key, value in extra.items():
        setattr(args, key, value)
    return cli.run(args)


def test_prune_without_a_criterion_refuses_and_deletes_nothing(tmp_path: Path) -> None:
    """``--force`` alone must not be read as 'delete every entry'."""
    _root, cache, entries = _cache_fixture(tmp_path)
    assert _run(cache, "prune", force=True) == 1
    assert all(path.is_file() for path in entries)


def test_prune_orphans_keeps_referenced_entries(tmp_path: Path) -> None:
    """An entry no split references is deleted; referenced entries survive."""
    _root, cache, entries = _cache_fixture(tmp_path)
    orphan = cache / "entries" / REVISION[:8] / "zz" / ("0" * 64 + ".npz")
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"orphan")
    assert _run(cache, "prune", force=True, orphans=True) == 0
    assert not orphan.exists()
    assert all(path.is_file() for path in entries)


def test_verify_fails_when_a_referenced_source_image_is_missing(tmp_path: Path) -> None:
    """A vanished source image drops out of the rows; verify must not call that healthy."""
    root, cache, _entries = _cache_fixture(tmp_path)
    assert _run(cache, "verify") == 0
    (root / "b.jpg").unlink()
    assert _run(cache, "verify") == 1


def test_status_reports_the_recorded_index(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Status prints the teacher identity from ``index.json``."""
    _root, cache, _entries = _cache_fixture(tmp_path)
    assert _run(cache, "status") == 0
    out = capsys.readouterr().out
    assert "kind=omni-teacher-cache" in out
    assert REVISION in out
