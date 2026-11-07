"""Atomic publication of split-local dataset files."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from omni.depth_training.core.storage import json_bytes, safe_path, sha256, write_lock


def publish_layout(
    root: Path, destination: Path, files: Mapping[str, bytes | Path], *, storage: str, dry_run: bool
) -> int:
    """Validate and atomically publish a new dataset; return physical payload bytes.

    Keys are nonempty POSIX dataset-relative file paths. Bytes are generated
    contents; Path values are existing regular source files under ``root``
    (relative paths are relative to root). Source symlinks must resolve inside
    root. Symlink mode links to the resolved source using a relative link from
    the *final* location; copy mode streams source bytes. Generated files are
    always regular files. The reserved ``_omni_assets.json`` receipt records
    schema 1, storage, and each input's SHA256, size and generated/asset kind;
    it excludes itself. The return value counts generated, receipt and copied
    bytes, not symlink targets or directory metadata; dry runs return the same
    estimate after reading and hashing all sources.

    The root must already exist. Destination may be absolute or root-relative,
    must be strictly inside root, and must not exist, even as a broken symlink.
    Existing destination ancestors must not be symlinks.
    Validation and dry runs do not write. Real publication uses the shared root
    lock, a private staging directory on the destination filesystem, and an
    atomic no-replace rename: Linux ``renameat2(RENAME_NOREPLACE)`` or macOS
    ``renamex_np(RENAME_EXCL)``. Other platforms, or systems without the required
    primitive, fail explicitly. It never replaces existing data and cleans its
    own staging directory on failure. Files and directories are not fsynced:
    atomic visibility does not imply durability across power loss. Source assets
    must remain immutable during publication and subsequent symlink use. Copy
    mode checks currently available destination-filesystem space against the
    estimated payload immediately before staging. This is not a reservation;
    other writers may consume space concurrently. This fixed interface has no
    custom storage budget or free-space reserve, and does not count filesystem
    allocation overhead.

    Raises:
        ValueError: If a path, source, storage mode or destination is invalid.
        OSError: If publication fails or atomic no-replace rename is unsupported.
    """
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Data root does not exist: {root}")
    if storage not in {"symlink", "copy"}:
        raise ValueError(f"Unknown storage mode: {storage!r}")
    dest = destination.expanduser()
    if not dest.is_absolute():
        dest = root / dest
    if ".." in dest.parts or not dest.is_relative_to(root) or dest == root:
        raise ValueError(f"Unsafe destination: {destination}")
    safe_path(root, dest.relative_to(root).as_posix())
    _check_ancestors(root, dest)
    if os.path.lexists(dest):
        raise ValueError(f"Destination already exists: {dest}")
    prepared, size = _validate(root, files, storage)
    receipt = _receipt(prepared, dest)
    payload = json_bytes({"schema": 1, "storage": storage, "files": receipt})
    prepared["_omni_assets.json"] = payload
    size += len(payload)
    if dry_run:
        return size
    with write_lock(root):
        safe_path(root, dest.relative_to(root).as_posix())
        _check_ancestors(root, dest)
        if os.path.lexists(dest):
            raise ValueError(f"Destination already exists: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if storage == "copy" and shutil.disk_usage(dest.parent).free < size:
            raise ValueError(f"Insufficient free space for {size} payload bytes at {dest.parent}")
        stage = Path(tempfile.mkdtemp(prefix=f".{dest.name}.staging-", dir=dest.parent))
        try:
            _populate(stage, dest, prepared, receipt, storage)
            _rename_new(stage, dest)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return size


def _check_ancestors(root: Path, dest: Path) -> None:
    """Reject symlinked destination ancestors to keep relative links correct."""
    for ancestor in dest.parent.parents:
        if ancestor == root:
            break
        if ancestor.is_symlink():
            raise ValueError(f"Destination ancestor is a symlink: {ancestor}")
    if dest.parent != root and dest.parent.is_symlink():
        raise ValueError(f"Destination ancestor is a symlink: {dest.parent}")


def _receipt(prepared: dict[str, bytes | Path], dest: Path) -> dict[str, dict[str, str | int]]:
    """Hash each input and build the reserved integrity receipt entries."""
    if "_omni_assets.json" in prepared or any(name.startswith("_omni_assets.json/") for name in prepared):
        raise ValueError("_omni_assets.json is reserved for the publication receipt.")
    receipt: dict[str, dict[str, str | int]] = {}
    for name, value in prepared.items():
        if isinstance(value, bytes):
            receipt[name] = {"sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value), "kind": "generated"}
        else:
            if value.is_relative_to(dest):
                raise ValueError(f"Source is inside the destination: {value}")
            receipt[name] = {"sha256": sha256(value), "bytes": value.stat().st_size, "kind": "asset"}
    return receipt


def _populate(
    stage: Path, dest: Path, files: dict[str, bytes | Path], receipt: dict[str, dict[str, str | int]], storage: str
) -> None:
    """Write staged files and confirm asset contents match their receipt."""
    for name, value in files.items():
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, bytes):
            target.write_bytes(value)
        elif storage == "copy":
            with value.open("rb") as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
        else:
            target.symlink_to(os.path.relpath(value, (dest / name).parent))
        if isinstance(value, Path):
            checked = target if storage == "copy" else value
            if checked.stat().st_size != receipt[name]["bytes"] or sha256(checked) != receipt[name]["sha256"]:
                raise ValueError(f"Source changed during publication: {value}")


def _validate(root: Path, files: Mapping[str, bytes | Path], storage: str) -> tuple[dict[str, bytes | Path], int]:
    """Validate file names, sources, collisions and payload size."""
    prepared: dict[str, bytes | Path] = {}
    size = 0
    for name, value in files.items():
        path = PurePosixPath(name)
        if not name or path.is_absolute() or "\\" in name or any(p in {"", ".", ".."} for p in name.split("/")):
            raise ValueError(f"Unsafe dataset path: {name!r}")
        if isinstance(value, bytes):
            size += len(value)
        elif isinstance(value, Path):
            source = value.expanduser()
            if not source.is_absolute():
                source = root / source
            if ".." in source.parts or not source.is_relative_to(root):
                raise ValueError(f"Unsafe source path: {value}")
            source = source.resolve(strict=True)
            if not source.is_relative_to(root) or not source.is_file():
                raise ValueError(f"Source is not an in-root regular file: {value}")
            value = source
            if storage == "copy":
                size += source.stat().st_size
        else:
            raise ValueError(f"Unsupported dataset file value: {name}")
        prepared[name] = value
    names = set(prepared)
    for name in names:
        if any(parent.as_posix() in names for parent in PurePosixPath(name).parents if str(parent) != "."):
            raise ValueError(f"Dataset file/directory collision: {name}")
    return prepared, size


def _rename_new(source: Path, destination: Path) -> None:
    """Rename atomically without replacement using the native OS primitive."""
    if sys.platform == "linux":
        name = "renameat2"
        argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        arguments = (-100, os.fsencode(source), -100, os.fsencode(destination), 1)  # RENAME_NOREPLACE
    elif sys.platform == "darwin":
        name = "renamex_np"
        argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        arguments = (os.fsencode(source), os.fsencode(destination), 4)  # RENAME_EXCL
    else:
        raise OSError(errno.ENOSYS, f"Atomic no-replace publication is unsupported on {sys.platform}")
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, name, None)
    if rename is None:
        raise OSError(errno.ENOSYS, f"{name} is required for safe publication")
    rename.argtypes = argtypes
    rename.restype = ctypes.c_int
    if rename(*arguments) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))
