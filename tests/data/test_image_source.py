"""Image source scanning: extensions, seeded splits, holdouts and guards."""

from __future__ import annotations

import io
import os
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import pytest

from omni.data.depth.image_source import scan_image_directory


@pytest.fixture
def images(tmp_path: Path) -> Path:
    directory = tmp_path / "images"
    directory.mkdir()
    return directory


def _make_flat(images: Path, count: int, *, prefix: str = "img", ext: str = ".jpg",
               size: int = 3, start: int = 0) -> list[str]:
    """Write ``count`` flat image files and return their relative paths."""
    relatives = []
    for index in range(start, start + count):
        relative = f"{prefix}-{index:05d}{ext}"
        (images / relative).write_bytes(b"x" * size)
        relatives.append(relative)
    return relatives


def _holdout(images: Path, relatives: list[str], *, extra: tuple[str, ...] = ()) -> Path:
    """Write a holdout file with a comment and a blank line, plus any extra lines."""
    path = images.parent / "holdout.txt"
    path.write_text("# forced validation\n\n" + "\n".join([*relatives, *extra]) + "\n")
    return path


def test_extension_filtering(images: Path) -> None:
    jpg = _make_flat(images, 130, prefix="jpg")
    _make_flat(images, 5, prefix="png", ext=".png")
    _make_flat(images, 3, prefix="txt", ext=".txt")
    _make_flat(images, 2, prefix="webp", ext=".webp")
    rows = scan_image_directory(images, extensions=(".jpg",), holdout=_holdout(images, jpg[:110]))
    assert len(rows) == 130
    assert all(row["sample_id"].endswith(".jpg") for row in rows)


def test_hidden_files_are_included_but_cache_directories_are_not(images: Path) -> None:
    normal = _make_flat(images, 130)
    (images / ".hidden.jpg").write_bytes(b"x")
    (images / ".hidden").mkdir()
    (images / ".hidden" / "inside.jpg").write_bytes(b"x")
    (images / ".cache").mkdir()
    (images / ".cache" / "skip.jpg").write_bytes(b"x")
    rows = scan_image_directory(images, holdout=_holdout(images, normal[:110]))
    paths = {row["sample_id"] for row in rows}
    assert ".hidden.jpg" in paths
    assert ".hidden/inside.jpg" in paths
    assert ".cache/skip.jpg" not in paths


def test_symlinks_resolve_or_are_skipped_when_dangling(images: Path) -> None:
    relatives = _make_flat(images, 200)
    (images / "alias.jpg").symlink_to(images / relatives[0])
    (images / "broken.jpg").symlink_to(images / "missing.jpg")
    rows = scan_image_directory(images, holdout=_holdout(images, relatives[:120]))
    paths = {row["sample_id"] for row in rows}
    assert "alias.jpg" in paths
    assert "broken.jpg" not in paths
    assert len(rows) == 201


def test_seeded_fraction_is_approximately_requested_and_scans_are_stable(images: Path) -> None:
    relatives = _make_flat(images, 2000)
    rows = scan_image_directory(images, holdout_fraction=0.2)
    valid = sum(1 for row in rows if row["partition"] == "valid")
    assert abs(valid - 0.2 * len(relatives)) <= 0.02 * len(relatives)
    assert rows == scan_image_directory(images, holdout_fraction=0.2)
    assert [row["sample_id"] for row in rows] == sorted(row["sample_id"] for row in rows)
    other = scan_image_directory(images, holdout_fraction=0.2, seed=7)
    assert {row["sample_id"] for row in rows if row["partition"] == "valid"} != {
        row["sample_id"] for row in other if row["partition"] == "valid"
    }
    with patch.dict(os.environ, {"OMNI_SCAN_THREADS": "1"}):
        serial = scan_image_directory(images, holdout_fraction=0.2)
    with patch.dict(os.environ, {"OMNI_SCAN_THREADS": "4"}):
        threaded = scan_image_directory(images, holdout_fraction=0.2)
    assert serial == threaded
    with patch.dict(os.environ, {"OMNI_SCAN_THREADS": "zero"}), pytest.raises(ValueError, match="OMNI_SCAN_THREADS"):
        scan_image_directory(images, holdout_fraction=0.2)


def test_holdout_comments_and_blanks_are_ignored(images: Path) -> None:
    relatives = _make_flat(images, 200)
    rows = scan_image_directory(images, holdout=_holdout(images, relatives[:120]))
    valid = [row["sample_id"] for row in rows if row["partition"] == "valid"]
    assert sorted(valid) == sorted(relatives[:120])


def test_unknown_holdout_entry_names_the_path(images: Path) -> None:
    relatives = _make_flat(images, 200)
    holdout = _holdout(images, relatives[:120], extra=("missing.jpg",))
    with pytest.raises(ValueError, match="missing.jpg"):
        scan_image_directory(images, holdout=holdout)


def test_valid_floor_rejects_a_single_image(images: Path) -> None:
    _make_flat(images, 1)
    with pytest.raises(ValueError, match="Validation split has"):
        scan_image_directory(images, holdout_fraction=0.5)


def test_benchmark_match_warns_and_can_be_silenced(images: Path) -> None:
    relatives = _make_flat(images, 199)
    (images / "sub").mkdir()
    (images / "sub" / "target.jpg").write_bytes(b"x" * 123)
    (images / "evaluation.json").write_text(
        '{"benchmarks": {"da2k": {"records": [{"path": "sub/target.jpg", "bytes": 123}]}}}'
    )
    holdout = _holdout(images, relatives[:120])
    stderr = io.StringIO()
    with redirect_stderr(stderr):
        rows = scan_image_directory(images, holdout=holdout)
    assert "sub/target.jpg" in stderr.getvalue()
    assert "sub/target.jpg" in {row["sample_id"] for row in rows}
    quiet = io.StringIO()
    with redirect_stderr(quiet):
        scan_image_directory(images, holdout=holdout, allow_benchmark_path=True)
    assert "sub/target.jpg" not in quiet.getvalue()


def test_unparseable_benchmark_bundle_warns_instead_of_crashing(images: Path) -> None:
    relatives = _make_flat(images, 200)
    (images / "evaluation.json").write_text("{not json")
    stderr = io.StringIO()
    with redirect_stderr(stderr):
        rows = scan_image_directory(images, holdout=_holdout(images, relatives[:120]))
    assert len(rows) == 200


def test_equal_size_cross_split_warns_and_strict_split_raises(images: Path) -> None:
    relatives = _make_flat(images, 200, size=7)
    holdout = _holdout(images, relatives[:120])
    stderr = io.StringIO()
    with redirect_stderr(stderr):
        scan_image_directory(images, holdout=holdout)
    assert "share byte size 7" in stderr.getvalue()
    with pytest.raises(ValueError, match="equal-size"):
        scan_image_directory(images, holdout=holdout, strict_split=True)


def test_scan_never_opens_an_image(images: Path) -> None:
    _make_flat(images, 200)
    with (
        patch("builtins.open", side_effect=AssertionError("scan must not open files")),
        patch("PIL.Image.open", side_effect=AssertionError("scan must not decode images")),
    ):
        rows = scan_image_directory(images, holdout_fraction=0.9)
    assert len(rows) == 200
    assert all("sha256" not in row["image"] for row in rows)
