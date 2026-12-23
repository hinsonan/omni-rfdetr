"""Split manifests: one scan, few opens, exact round-trip and no re-listing."""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import pytest

from omni.data.depth.image_source import (
    read_split,
    read_split_index,
    read_split_rows,
    scan_image_directory,
    write_split,
)


@pytest.fixture
def images(tmp_path: Path) -> Path:
    directory = tmp_path / "images"
    directory.mkdir()
    return directory


def _write(images: Path, count: int) -> list[str]:
    """Write ``count`` flat files and return their relative paths."""
    relatives = []
    for index in range(count):
        relative = f"img-{index:05d}.jpg"
        (images / relative).write_bytes(b"x" * 3)
        relatives.append(relative)
    return relatives


def _holdout(images: Path, relatives: list[str]) -> Path:
    """Write a holdout file forcing the given relatives into validation."""
    path = images.parent / "holdout.txt"
    path.write_text("\n".join(relatives) + "\n")
    return path


def _scan(images: Path, *, split_out: Path | None = None) -> list[dict]:
    """Scan the fixture images with a holdout large enough for the floor."""
    relatives = [f"img-{index:05d}.jpg" for index in range(150)]
    return scan_image_directory(images, holdout=_holdout(images, relatives[:120]), split_out=split_out)


def test_scan_calls_scandir_exactly_once(images: Path) -> None:
    _write(images, 150)
    real_scandir = os.scandir
    calls: list[object] = []

    def counted(path: object = ".") -> object:
        calls.append(path)
        return real_scandir(path)  # type: ignore[arg-type]

    with patch("os.scandir", counted):
        _scan(images)
    assert len(calls) == 1


def test_split_write_uses_at_most_three_opens(images: Path) -> None:
    _write(images, 150)
    real_open = builtins.open
    calls: list[object] = []

    def counted(file: object, *args: object, **kwargs: object) -> object:
        calls.append(file)
        return real_open(file, *args, **kwargs)  # type: ignore[arg-type]

    with patch("builtins.open", counted):
        _scan(images, split_out=images.parent / "splits")
    assert len(calls) <= 3


def test_write_then_read_round_trips_the_scanned_rows(images: Path) -> None:
    _write(images, 150)
    split = images.parent / "splits"
    scanned = _scan(images, split_out=split)
    loaded = read_split(split, images)
    assert scanned == loaded
    manifest = json.loads((split / "manifest.json").read_text())
    assert manifest["kind"] == "omni-image-split"
    assert manifest["version"] == 1
    assert manifest["image_root"] == str(images.resolve())
    assert manifest["counts"] == {"train": 30, "valid": 120}
    assert manifest["train_txt_sha256"] == hashlib.sha256((split / "train.txt").read_bytes()).hexdigest()
    assert manifest["val_txt_sha256"] == hashlib.sha256((split / "val.txt").read_bytes()).hexdigest()


def test_read_split_reuses_the_index_without_touching_images(images: Path) -> None:
    relatives = _write(images, 150)
    split = images.parent / "splits"
    scanned = _scan(images, split_out=split)
    assert (split / "rows.idx").is_file()
    image_names = set(relatives)
    real_stat, real_lstat = os.stat, os.lstat

    def guard(original: object) -> object:
        """Reject a metadata call naming an image, delegating everything else."""

        def checked(path: object, *args: object, **kwargs: object) -> object:
            if os.path.basename(str(path)) in image_names:
                raise AssertionError(f"read_split touched image metadata: {path}")
            return original(path, *args, **kwargs)  # type: ignore[operator]

        return checked

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("read_split must not list the image directory")

    with (
        patch("os.listdir", forbidden),
        patch("os.scandir", forbidden),
        patch("os.stat", guard(real_stat)),
        patch("os.lstat", guard(real_lstat)),
    ):
        loaded = read_split(split, images)
    assert loaded == scanned


def test_read_split_without_index_stats_each_image_once_and_rewrites_it(images: Path) -> None:
    relatives = _write(images, 150)
    split = images.parent / "splits"
    scanned = _scan(images, split_out=split)
    (split / "rows.idx").unlink()
    image_names = set(relatives)
    counts: dict[str, int] = {}
    real_lstat = os.lstat

    def counted_lstat(path: object, *args: object, **kwargs: object) -> object:
        name = os.path.basename(str(path))
        if name in image_names:
            counts[name] = counts.get(name, 0) + 1
        return real_lstat(path, *args, **kwargs)  # type: ignore[arg-type]

    with patch("os.lstat", counted_lstat):
        loaded = read_split(split, images)
    assert loaded == scanned
    assert set(counts) == image_names
    assert max(counts.values()) == 1
    assert (split / "rows.idx").is_file()
    assert read_split(split, images) == scanned


def test_corrupt_index_falls_back_and_is_replaced(images: Path) -> None:
    _write(images, 150)
    split = images.parent / "splits"
    scanned = _scan(images, split_out=split)
    index = split / "rows.idx"
    index.write_bytes(b"not an index")
    stderr = io.StringIO()
    with redirect_stderr(stderr):
        assert read_split(split, images) == scanned
    assert "is unusable" in stderr.getvalue()
    assert index.read_bytes() != b"not an index"


def test_scan_index_is_accepted_and_bound_to_the_written_manifest(images: Path) -> None:
    _write(images, 150)
    split = images.parent / "splits"
    scanned = _scan(images, split_out=split)
    rows, cached, paths, digests = read_split_rows(split, images)
    assert cached is True
    assert rows == scanned
    assert paths == [(row["sample_id"], row["partition"]) for row in scanned]
    assert (paths, digests) == read_split_index(split, images)
    manifest_bytes = (split / "manifest.json").read_bytes()
    assert digests["manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest()


def test_read_split_rows_without_index_returns_the_same_paths_and_digests(images: Path) -> None:
    _write(images, 150)
    split = images.parent / "splits"
    scanned = _scan(images, split_out=split)
    (split / "rows.idx").unlink()
    rows, cached, paths, digests = read_split_rows(split, images)
    assert cached is False
    assert rows == scanned
    assert (paths, digests) == read_split_index(split, images)


def test_index_binding_follows_the_lists_and_root(images: Path) -> None:
    _write(images, 150)
    split = images.parent / "splits"
    _scan(images, split_out=split)
    index = split / "rows.idx"
    original = index.read_bytes()
    (split / "train.txt").write_text("different.jpg\n")
    with pytest.raises(ValueError, match="manifest digest"):
        read_split(split, images)
    assert index.read_bytes() == original


def test_portable_split_is_read_but_never_indexed(images: Path) -> None:
    _write(images, 150)
    split = images.parent / "splits"
    _scan(images, split_out=split)
    manifest = json.loads((split / "manifest.json").read_text())
    manifest["portable"] = True
    (split / "manifest.json").write_text(json.dumps(manifest))
    moved = images.parent / "moved"
    moved.mkdir()
    for entry in images.iterdir():
        (moved / entry.name).write_bytes(entry.read_bytes())
    before = (split / "rows.idx").read_bytes()
    assert len(read_split(split, moved)) == 150
    assert (split / "rows.idx").read_bytes() == before


def test_tampering_with_the_train_list_changes_its_digest(tmp_path: Path) -> None:
    split = tmp_path / "splits"
    meta = {"image_root": str(tmp_path), "algorithm": "manual", "seed": 1,
            "holdout_fraction": 0.1, "holdout_file": None}
    write_split(split, ["a.jpg"], [], meta)
    first = json.loads((split / "manifest.json").read_text())["train_txt_sha256"]
    assert first == hashlib.sha256(b"a.jpg\n").hexdigest()
    document = write_split(split, ["a.jpg", "b.jpg"], [], meta)
    second = json.loads((split / "manifest.json").read_text())["train_txt_sha256"]
    assert first != second
    assert second == hashlib.sha256(b"a.jpg\nb.jpg\n").hexdigest()
    assert document["train_txt_sha256"] == second


def test_read_split_rejects_a_mismatched_image_root(images: Path) -> None:
    _write(images, 150)
    split = images.parent / "splits"
    _scan(images, split_out=split)
    other = images.parent / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="image root"):
        read_split(split, other)


def test_threaded_stat_failure_names_the_missing_image(images: Path) -> None:
    for index in range(1500):
        (images / f"img-{index:05d}.jpg").write_bytes(b"x" * 3)
    relatives = [f"img-{index:05d}.jpg" for index in range(1500)]
    split = images.parent / "splits"
    with patch.dict(os.environ, {"OMNI_SCAN_THREADS": "4"}):
        scan_image_directory(images, holdout=_holdout(images, relatives[:300]), split_out=split)
        (split / "rows.idx").unlink()
        (images / "img-00700.jpg").unlink()
        with pytest.raises(ValueError, match="missing file: 'img-00700.jpg'"):
            read_split(split, images)


def test_read_split_requires_a_manifest(images: Path) -> None:
    (images.parent / "splits").mkdir()
    with pytest.raises(ValueError, match="without --split"):
        read_split(images.parent / "splits", images)
