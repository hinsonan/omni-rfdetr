"""CPU tests for atomic dataset publication and its integrity receipt."""

import ctypes
import errno
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from omni.data import layout


@pytest.mark.parametrize("storage", ["copy", "symlink"])
def test_receipt_and_final_relative_assets(tmp_path: Path, storage: str) -> None:
    source = tmp_path / "raw" / "image.jpg"
    source.parent.mkdir()
    source.write_bytes(b"pixels")
    dest = tmp_path / "datasets" / "standard" / "one"
    files = {"train/image.jpg": source, "train/_annotations.coco.json": b"{}"}
    expected = layout.publish_layout(tmp_path, dest, files, storage=storage, dry_run=True)
    assert not dest.parent.exists()
    actual = layout.publish_layout(tmp_path, dest, files, storage=storage, dry_run=False)
    assert expected == actual
    receipt = json.loads((dest / "_omni_assets.json").read_text())
    assert receipt == {
        "schema": 1,
        "storage": storage,
        "files": {
            "train/image.jpg": {"sha256": hashlib.sha256(b"pixels").hexdigest(), "bytes": 6, "kind": "asset"},
            "train/_annotations.coco.json": {
                "sha256": hashlib.sha256(b"{}").hexdigest(),
                "bytes": 2,
                "kind": "generated",
            },
        },
    }
    image = dest / "train/image.jpg"
    assert image.read_bytes() == b"pixels"
    assert image.is_symlink() == (storage == "symlink")
    assert actual == len((dest / "_omni_assets.json").read_bytes()) + 2 + (6 if storage == "copy" else 0)
    if storage == "symlink":
        assert not os.path.isabs(os.readlink(image))
        moved = tmp_path.with_name(tmp_path.name + "-moved")
        tmp_path.rename(moved)
        assert (moved / "datasets/standard/one/train/image.jpg").read_bytes() == b"pixels"
    else:
        source.unlink()
        assert image.read_bytes() == b"pixels"


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a//b", "a/./b", "a\\b", "_omni_assets.json"])
def test_reject_unsafe_and_reserved_names(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        layout.publish_layout(tmp_path, tmp_path / "dataset", {name: b"x"}, storage="copy", dry_run=True)


def test_reject_escapes_collisions_and_existing(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.write_bytes(b"outside")
    try:
        (tmp_path / "link").symlink_to(outside)
        with pytest.raises(ValueError):
            layout.publish_layout(tmp_path, tmp_path / "x", {"x": tmp_path / "link"}, storage="copy", dry_run=True)
        with pytest.raises(ValueError):
            layout.publish_layout(tmp_path, tmp_path / "x", {"a": b"x", "a/b": b"y"}, storage="copy", dry_run=True)
        (tmp_path / "x").symlink_to(tmp_path / "missing")
        with pytest.raises(ValueError, match="exists"):
            layout.publish_layout(tmp_path, tmp_path / "x", {}, storage="copy", dry_run=False)
    finally:
        outside.unlink()


def test_failed_publish_cleans_only_own_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "datasets" / "out"
    destination.parent.mkdir()
    unrelated = destination.parent / ".out.staging-user"
    unrelated.mkdir()

    def fail(source: Path, target: Path) -> None:
        raise OSError("simulated rename failure")

    monkeypatch.setattr(layout, "_rename_new", fail)
    with pytest.raises(OSError, match="simulated"):
        layout.publish_layout(tmp_path, destination, {"file": b"data"}, storage="copy", dry_run=False)
    assert not destination.exists()
    assert list(destination.parent.iterdir()) == [unrelated]
    assert not (tmp_path / ".omni-data.lock").exists()


def test_copy_space_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "asset"
    source.write_bytes(b"abc")
    dest = tmp_path / "datasets" / "item"
    files = {"image": source, "annotation": b"{}"}
    size = layout.publish_layout(tmp_path, dest, files, storage="copy", dry_run=True)
    assert size > 5
    monkeypatch.setattr(layout.shutil, "disk_usage", lambda _: type("Usage", (), {"free": size - 1})())
    with pytest.raises(ValueError, match="Insufficient free space"):
        layout.publish_layout(tmp_path, dest, files, storage="copy", dry_run=False)
    assert not dest.exists()
    assert not list(dest.parent.glob(".item.staging-*"))


def test_receipt_detects_tampering_and_missing_link(tmp_path: Path) -> None:
    source = tmp_path / "asset"
    source.write_bytes(b"abc")
    dest = tmp_path / "dataset"
    layout.publish_layout(tmp_path, dest, {"image": source, "annotations": b"{}"}, storage="symlink", dry_run=False)
    receipt = json.loads((dest / "_omni_assets.json").read_text())["files"]
    (dest / "annotations").write_bytes(b"tampered")
    assert hashlib.sha256((dest / "annotations").read_bytes()).hexdigest() != receipt["annotations"]["sha256"]
    source.unlink()
    assert (dest / "image").is_symlink()
    assert not (dest / "image").exists()


@pytest.mark.parametrize("platform,symbol", [("linux", "renameat2"), ("darwin", "renamex_np")])
def test_native_rename_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, symbol: str) -> None:
    dest = tmp_path / "dataset"

    def rename(*arguments: object) -> int:
        source = arguments[1] if platform == "linux" else arguments[0]
        target = arguments[3] if platform == "linux" else arguments[1]
        os.rename(source, target)  # Simulate a successful native call, not its exclusivity.
        return 0

    native = Mock(side_effect=rename)
    library = SimpleNamespace(**{symbol: native})
    loader = Mock(return_value=library)
    monkeypatch.setattr(layout.sys, "platform", platform)
    monkeypatch.setattr(layout.ctypes, "CDLL", loader)
    layout.publish_layout(tmp_path, dest, {"file": b"data"}, storage="copy", dry_run=False)
    loader.assert_called_once_with(None, use_errno=True)
    arguments = native.call_args.args
    if platform == "linux":
        assert arguments[0] == arguments[2] == -100  # AT_FDCWD
        assert arguments[3:] == (os.fsencode(dest), 1)  # RENAME_NOREPLACE
        assert native.argtypes == [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    else:
        assert arguments[1:] == (os.fsencode(dest), 4)  # RENAME_EXCL
        assert native.argtypes == [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    assert native.restype == ctypes.c_int
    assert (dest / "file").read_bytes() == b"data"


@pytest.mark.parametrize("platform,symbol", [("linux", "renameat2"), ("darwin", "renamex_np")])
def test_native_collision_preserves_competing_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, symbol: str
) -> None:
    dest = tmp_path / "dataset"

    def collide(*arguments: object) -> int:
        dest.mkdir()
        (dest / "user-file").write_bytes(b"keep")
        ctypes.set_errno(errno.EEXIST)
        return -1

    native = Mock(side_effect=collide)
    monkeypatch.setattr(layout.sys, "platform", platform)
    monkeypatch.setattr(layout.ctypes, "CDLL", Mock(return_value=SimpleNamespace(**{symbol: native})))
    with pytest.raises(OSError) as error:
        layout.publish_layout(tmp_path, dest, {"file": b"data"}, storage="copy", dry_run=False)
    assert error.value.errno == errno.EEXIST
    assert (dest / "user-file").read_bytes() == b"keep"
    assert not (dest / "file").exists()
    assert not list(tmp_path.glob(".dataset.staging-*"))
    native.assert_called_once()


@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Native no-replace rename unavailable")
def test_native_rename_rejects_late_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest = tmp_path / "dataset"
    make_temporary_directory = tempfile.mkdtemp

    def create_competing_destination(*, prefix: str, dir: Path) -> str:
        stage = make_temporary_directory(prefix=prefix, dir=dir)
        dest.mkdir()
        (dest / "user-file").write_bytes(b"keep")
        return stage

    monkeypatch.setattr(layout.tempfile, "mkdtemp", create_competing_destination)
    with pytest.raises(OSError) as error:
        layout.publish_layout(tmp_path, dest, {"file": b"data"}, storage="copy", dry_run=False)
    assert error.value.errno in {errno.EEXIST, errno.ENOTEMPTY}
    assert (dest / "user-file").read_bytes() == b"keep"
    assert not list(tmp_path.glob(".dataset.staging-*"))


@pytest.mark.parametrize("platform", ["linux", "darwin", "unsupported"])
def test_missing_native_primitive_fails_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    dest = tmp_path / "dataset"
    loader = Mock(return_value=SimpleNamespace())
    monkeypatch.setattr(layout.sys, "platform", platform)
    monkeypatch.setattr(layout.ctypes, "CDLL", loader)
    monkeypatch.setattr(layout.os, "rename", Mock(side_effect=AssertionError("unsafe rename fallback")))
    with pytest.raises(OSError) as error:
        layout.publish_layout(tmp_path, dest, {"file": b"data"}, storage="copy", dry_run=False)
    assert error.value.errno == errno.ENOSYS
    assert not dest.exists()
    assert not list(tmp_path.glob(".dataset.staging-*"))
    if platform == "unsupported":
        loader.assert_not_called()
    else:
        loader.assert_called_once()


def test_generated_producer_streams_in_chunks(tmp_path: Path) -> None:
    """A producer writes straight to disk and is hashed as it goes."""
    chunks = [b"a" * 10, b"b" * 5]

    def write(stream: object) -> None:
        for chunk in chunks:
            stream.write(chunk)  # type: ignore[attr-defined]

    dest = tmp_path / "dataset"
    size = layout.publish_layout(
        tmp_path, dest, lambda: iter([("part.bin", layout.Generated(write))]), storage="copy", dry_run=False
    )
    payload = b"".join(chunks)
    receipt = json.loads((dest / "_omni_assets.json").read_text())["files"]
    assert (dest / "part.bin").read_bytes() == payload
    assert receipt["part.bin"] == {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "kind": "generated",
    }
    assert size == len(payload) + len((dest / "_omni_assets.json").read_bytes())


def test_plan_callable_is_replayed_for_dry_run_and_write(tmp_path: Path) -> None:
    """A callable plan is evaluated once per run, so it can stream a large dataset."""
    source = tmp_path / "raw.jpg"
    source.write_bytes(b"pixels")
    calls: list[int] = []

    def plan() -> object:
        calls.append(1)
        return iter([("train/raw.jpg", source), ("train/notes.txt", b"n")])

    dest = tmp_path / "dataset"
    expected = layout.publish_layout(tmp_path, dest, plan, storage="copy", dry_run=True)  # type: ignore[arg-type]
    actual = layout.publish_layout(tmp_path, dest, plan, storage="copy", dry_run=False)  # type: ignore[arg-type]
    assert expected == actual
    assert len(calls) == 2
    assert (dest / "train/raw.jpg").read_bytes() == b"pixels"


def test_known_digests_are_not_rehashed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A digest cache verified earlier in the same run replaces the receipt pass."""
    source = tmp_path / "raw.jpg"
    source.write_bytes(b"pixels")
    digest = hashlib.sha256(b"pixels").hexdigest()
    monkeypatch.setattr(layout, "sha256", Mock(side_effect=AssertionError("rehashed")))
    dest = tmp_path / "dataset"
    layout.publish_layout(
        tmp_path,
        dest,
        {"train/raw.jpg": source},
        storage="copy",
        dry_run=False,
        digests={source.relative_to(tmp_path).as_posix(): digest},
    )
    receipt = json.loads((dest / "_omni_assets.json").read_text())["files"]
    assert receipt["train/raw.jpg"]["sha256"] == digest


def test_changed_source_is_detected_while_copying(tmp_path: Path) -> None:
    """A stale digest fails the copy instead of a separate pre-write pass."""
    source = tmp_path / "raw.jpg"
    source.write_bytes(b"pixels")
    dest = tmp_path / "dataset"
    with pytest.raises(ValueError, match="Source changed"):
        layout.publish_layout(
            tmp_path,
            dest,
            {"train/raw.jpg": source},
            storage="copy",
            dry_run=False,
            digests={source.relative_to(tmp_path).as_posix(): "0" * 64},
        )
    assert not dest.exists()
    assert not list(tmp_path.glob(".dataset.staging-*"))


@pytest.mark.parametrize("entries", [[("a", b"x"), ("a", b"y")], [("a/b", b"x"), ("a", b"y")]])
def test_streamed_name_collisions_are_rejected(tmp_path: Path, entries: list[tuple[str, bytes]]) -> None:
    """Duplicate and file/directory collisions fail in stream order, either way round."""
    with pytest.raises(ValueError, match="collision"):
        layout.publish_layout(
            tmp_path, tmp_path / "dataset", lambda: iter(entries), storage="copy", dry_run=True
        )
