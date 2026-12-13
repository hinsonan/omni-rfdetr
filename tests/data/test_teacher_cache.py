"""Teacher depth cache: key identity, entry round-trip, corruption handling and index/verify."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest

from omni.data.teacher_cache import (
    CacheSpec,
    cache_key,
    entry_is_fresh,
    entry_path,
    load_index,
    read_entry,
    update_index,
    verify_cache,
    write_entry,
)

REVISION = "rev-abcdef123456"


def _key(root: Path, relpath: str = "scene.png", **overrides: Any) -> str:
    """Compute a cache key with defaults that tests override one field at a time."""
    params: dict[str, Any] = {
        "teacher_revision": REVISION,
        "code_revision": "code-v1",
        "preprocess": "da3-518-resize",
        "teacher_precision": "float16",
        "sky_threshold": 0.2,
    }
    params.update(overrides)
    return cache_key(relpath, root, **params)


def _write(cache: Path, root: Path, depth: np.ndarray, *, source_sha256: str | None = None) -> Path:
    """Write one entry under the canonical path and return it."""
    key = _key(root)
    path = entry_path(cache, key, REVISION)
    meta: dict[str, Any] = {
        "source_size": 123,
        "source_mtime_ns": 456,
        "original_wh": (50, 40),
        "key": key,
    }
    if source_sha256 is not None:
        meta["source_sha256"] = source_sha256
    write_entry(path, depth, meta, cache / "tmp")
    return path


def _read(path: Path) -> dict[str, Any] | None:
    """Read an entry using the source stat recorded by ``_write``."""
    return read_entry(path, size=123, mtime_ns=456)


def _rewrite_zip(path: Path, *, member: str, data: bytes | None = None, drop: bool = False) -> None:
    """Rebuild a zip in place, replacing or dropping one member."""
    with zipfile.ZipFile(path) as archive:
        items = [(info.filename, archive.read(info.filename)) for info in archive.infolist()]
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in items:
            if drop and name == member:
                continue
            archive.writestr(name, data if name == member and data is not None else payload)


class TestCacheKey:
    def test_every_input_changes_the_key(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        base = _key(root)
        variants = {
            "relpath": _key(root, "other.png"),
            "root": _key(tmp_path / "dataset2"),
            "teacher_revision": _key(root, teacher_revision="rev-other"),
            "code_revision": _key(root, code_revision="code-v2"),
            "preprocess": _key(root, preprocess="da3-392-resize"),
            "teacher_precision": _key(root, teacher_precision="float32"),
            "sky_threshold": _key(root, sky_threshold=0.3),
            "storage_dtype": _key(root, storage_dtype="float32"),
        }
        self_keys = [base, *variants.values()]
        assert len(set(self_keys)) == len(self_keys)
        for name, value in variants.items():
            assert value != base, name
        assert len(base) == 64
        assert base == base.lower()

    def test_key_is_stable_for_the_same_inputs(self, tmp_path: Path) -> None:
        assert _key(tmp_path) == _key(tmp_path)

    def test_spec_uses_pinned_root_without_changing_keys(self, tmp_path: Path) -> None:
        dataset = tmp_path / "dataset"
        dataset.mkdir()
        alias = tmp_path / "alias"
        alias.symlink_to(dataset)
        spec = CacheSpec(
            dataset.resolve(), tmp_path / "cache", REVISION, "code-v1", "float16", 0.2, "da3-518-resize",
            root_is_resolved=True,
        )
        names = ["scene.png", "other.png"]
        expected = [_key(alias, name) for name in names]
        with mock.patch.object(Path, "resolve", autospec=True, side_effect=Path.resolve) as resolve:
            assert [spec.key_for(name) for name in names] == expected
        resolve.assert_not_called()


class TestEntryPath:
    def test_fanout_shape(self, tmp_path: Path) -> None:
        key = "ab" + "cd" * 31
        path = entry_path(tmp_path, key, "0123456789abcdef")
        assert path == tmp_path / "entries" / "01234567" / "ab" / f"{key}.npz"


class TestRoundTrip:
    def test_write_then_read_preserves_depth_and_validity(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        cache = tmp_path / "cache"
        depth = np.array([[0.0, 0.5], [2.0, 0.0]], dtype=np.float32)
        path = _write(cache, root, depth, source_sha256="11" * 32)
        entry = _read(path)
        assert entry is not None
        np.testing.assert_allclose(entry["depth"], depth.astype(np.float16).astype(np.float32))
        np.testing.assert_array_equal(entry["valid"], entry["depth"] > 0)
        assert entry["source_size"] == 123
        assert entry["source_mtime_ns"] == 456
        assert entry["original_wh"] == (50, 40)
        assert entry["teacher_hw"] == (2, 2)

    def test_source_sha256_member_is_optional(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        cache = tmp_path / "cache"
        plain = _write(cache, root, np.ones((2, 3), dtype=np.float32))
        with np.load(plain) as arrays:
            assert "source_sha256" not in arrays.files

        hashed = entry_path(cache, _key(root, "hashed.png"), REVISION)
        write_entry(
            hashed,
            np.ones((2, 3), dtype=np.float32),
            {
                "source_size": 1,
                "source_mtime_ns": 2,
                "original_wh": (3, 2),
                "key": _key(root, "hashed.png"),
                "source_sha256": "ab" * 32,
            },
            cache / "tmp",
        )
        with np.load(hashed) as arrays:
            assert "source_sha256" in arrays.files
            assert arrays["source_sha256"].tobytes() == bytes.fromhex("ab" * 32)


class TestFreshness:
    def test_size_and_mtime_combination(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        cache = tmp_path / "cache"
        entry = _read(_write(cache, root, np.ones((2, 2), dtype=np.float32)))
        assert entry is not None
        assert entry_is_fresh(entry, size=123, mtime_ns=456)
        assert not entry_is_fresh(entry, size=124, mtime_ns=456)
        assert not entry_is_fresh(entry, size=123, mtime_ns=457)
        assert not entry_is_fresh(entry, size=124, mtime_ns=457)


class TestReadFailures:
    def test_zero_length_file_is_a_miss(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        cache = tmp_path / "cache"
        path = entry_path(cache, _key(root), REVISION)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        stat = path.stat()
        assert stat.st_size == 0
        assert read_entry(path, size=123, mtime_ns=456) is None

    def test_truncated_entry_is_a_miss(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        cache = tmp_path / "cache"
        path = _write(cache, root, np.ones((8, 8), dtype=np.float32))
        payload = path.read_bytes()
        path.write_bytes(payload[: len(payload) // 2])
        assert _read(path) is None

    def test_removed_member_is_a_miss(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        cache = tmp_path / "cache"
        path = _write(cache, root, np.ones((4, 4), dtype=np.float32))
        _rewrite_zip(path, member="key.npy", drop=True)
        assert _read(path) is None

    def test_bit_flip_inside_depth_is_a_miss(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        cache = tmp_path / "cache"
        path = _write(cache, root, np.ones((4, 4), dtype=np.float32))
        with zipfile.ZipFile(path) as archive:
            original = archive.read("depth.npy")
        flipped = bytearray(original)
        flipped[len(flipped) // 2] ^= 0xFF
        _rewrite_zip(path, member="depth.npy", data=bytes(flipped))
        assert _read(path) is None

    def test_tampered_key_stem_is_a_miss(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        cache = tmp_path / "cache"
        path = _write(cache, root, np.ones((2, 2), dtype=np.float32))
        wrong = path.with_name("f" * 64 + ".npz")
        wrong.write_bytes(path.read_bytes())
        assert _read(wrong) is None


class TestIndex:
    def test_update_merges_fields(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        assert load_index(cache) == {}
        update_index(cache, phase="scan", count=1)
        update_index(cache, count=2, extra=True)
        assert load_index(cache) == {"phase": "scan", "count": 2, "extra": True}

    def test_held_lock_raises_and_is_not_stolen(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        cache.mkdir()
        lock = cache / "index.json.lock"
        lock.write_bytes(b"someone-else")
        with mock.patch("omni.data.teacher_cache._LOCK_TIMEOUT_SECONDS", 0.1):
            with pytest.raises(RuntimeError):
                update_index(cache, phase="scan")
        assert lock.exists()
        assert load_index(cache) == {}

    def test_lock_is_released_when_the_write_fails(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        with mock.patch("omni.data.teacher_cache._write_index", side_effect=ValueError("boom")):
            with pytest.raises(ValueError):
                update_index(cache, phase="scan")
        assert not (cache / "index.json.lock").exists()
        assert load_index(cache) == {}


class TestVerifyCache:
    def test_counts_missing_stale_corrupt_and_orphan(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        cache = tmp_path / "cache"
        valid = _write(cache, root, np.ones((3, 3), dtype=np.float32))

        stale_key = _key(root, "stale.png")
        stale = entry_path(cache, stale_key, REVISION)
        write_entry(
            stale,
            np.ones((3, 3), dtype=np.float32),
            {"source_size": 9, "source_mtime_ns": 9, "original_wh": (9, 9), "key": stale_key},
            cache / "tmp",
        )

        corrupt_key = _key(root, "corrupt.png")
        corrupt = entry_path(cache, corrupt_key, REVISION)
        corrupt.parent.mkdir(parents=True, exist_ok=True)
        corrupt.write_bytes(b"not a zip archive")

        orphan_key = "b" * 64
        write_entry(
            entry_path(cache, orphan_key, REVISION),
            np.ones((2, 2), dtype=np.float32),
            {"source_size": 1, "source_mtime_ns": 1, "original_wh": (2, 2), "key": orphan_key},
            cache / "tmp",
        )

        valid_stat = valid.stat()
        stale_stat = stale.stat()
        corrupt_stat = corrupt.stat()
        rows = [
            {"path": str(valid), "size": 123, "mtime_ns": 456, "split": "train"},
            {"path": str(tmp_path / "missing.npz"), "size": 1, "mtime_ns": 1, "split": "train"},
            {"path": str(stale), "size": 10, "mtime_ns": 9, "split": "train"},
            {"path": str(corrupt), "size": 1, "mtime_ns": 1, "split": "train"},
        ]
        report = verify_cache(cache, rows)
        assert report == {
            "entries": 4,
            "bytes": valid_stat.st_size + stale_stat.st_size + corrupt_stat.st_size,
            "missing": 1,
            "stale": 1,
            "corrupt": 1,
            "orphans": 1,
            "split_mismatch": False,
        }

    def test_split_disagreement_is_reported(self, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        rows = [
            {"path": str(cache / "same.npz"), "size": 0, "mtime_ns": 0, "split": "train", "key": "k" * 64},
            {"path": str(cache / "other.npz"), "size": 0, "mtime_ns": 0, "split": "valid", "key": "k" * 64},
        ]
        report = verify_cache(cache, rows)
        assert report["split_mismatch"] is True
        assert report["missing"] == 2
