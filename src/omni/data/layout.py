"""Atomic publication of split-local dataset files.

A dataset is published in one pass: each source is copied (or linked) while its
SHA-256 is computed, generated content is produced straight into the staging
directory, and the integrity receipt is written last. Nothing larger than one
1 MB chunk is held in memory, so a publication scales with the number of files,
not with their size.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Protocol

from omni.core.storage import json_bytes, safe_path, sha256, write_lock

#: Bytes copied per read while streaming a source file.
CHUNK = 1024 * 1024
#: Entries between free-space checks during a streaming publication.
SPACE_CHECK_EVERY = 4096
#: Free space left untouched on the destination filesystem.
RESERVE = 64 * 1024
#: Reserved name of the generated integrity receipt.
RECEIPT = "_omni_assets.json"


@dataclass(frozen=True)
class Source:
    """An existing regular file whose bytes are copied or linked."""

    path: Path


class Sink(Protocol):
    """Minimal writable binary stream accepted by a producer."""

    def write(self, data: bytes, /) -> int:
        """Write ``data`` and return the number of bytes accepted."""
        ...


@dataclass(frozen=True)
class Generated:
    """Content produced on demand into the destination stream."""

    write: Callable[[Sink], None]


@dataclass(frozen=True)
class Deferred:
    """Content that needs the receipt of every earlier file, written last.

    A dataset index must record the digest and size of the payloads generated
    beside it, so it cannot be produced until those are written. Deferred
    entries are streamed after all other files and before the receipt.
    """

    write: Callable[[Sink, Mapping[str, dict[str, str | int]]], None]


#: One destination file: literal bytes, an existing path, or a producer.
Entry = bytes | Path | Source | Generated | Deferred
#: A replayable plan yielding ``(dataset-relative name, entry)`` pairs in order.
Plan = Callable[[], Iterator[tuple[str, Entry]]]


def publish_layout(
    root: Path,
    destination: Path,
    files: Mapping[str, Entry] | Plan,
    *,
    storage: str,
    dry_run: bool,
    digests: Mapping[str, str] | None = None,
) -> int:
    """Validate and atomically publish a new dataset; return physical payload bytes.

    Keys are nonempty POSIX dataset-relative file paths. Values are literal
    bytes (generated content), a :class:`Path` or :class:`Source` naming an
    existing regular file under ``root``, or a :class:`Generated` producer that
    writes straight into the staging file. ``files`` may also be a callable that
    returns a fresh iterator, so a caller can stream a dataset far larger than
    memory; it is invoked once per run and never held.

    Each copied file is hashed as it is written, so one read both copies and
    verifies. ``digests`` supplies expected SHA-256 values keyed by the source's
    root-relative path (for example a digest cache already populated by an
    earlier verification pass); entries without an expected digest are recorded
    without comparison. Generated content is hashed as it is produced.

    The reserved ``_omni_assets.json`` receipt records schema 1, storage, and
    each input's SHA256, size and generated/asset kind; it excludes itself and is
    written after every other file. The return value counts generated, receipt
    and copied bytes, not symlink targets or directory metadata; dry runs hash
    the same content and return the same estimate.

    The root must already exist. Destination may be absolute or root-relative,
    must be strictly inside root, and must not exist, even as a broken symlink.
    Existing destination ancestors must not be symlinks. A dry run writes
    nothing. Real publication uses the shared root lock, a private staging
    directory on the destination filesystem, and an atomic no-replace rename:
    Linux ``renameat2(RENAME_NOREPLACE)`` or macOS ``renamex_np(RENAME_EXCL)``.
    Other platforms, or systems without the required primitive, fail explicitly.
    It never replaces existing data and cleans its own staging directory on
    failure. Files and directories are not fsynced: atomic visibility does not
    imply durability across power loss. Source assets must remain immutable
    during publication. Free space is checked before a mapping-based publication
    and re-checked while streaming, which is not a reservation; other writers may
    consume space concurrently. This fixed interface does not count filesystem
    allocation overhead.

    Args:
        root: Existing data root that contains every source path.
        destination: Path of the new dataset, inside ``root``.
        files: Mapping of dataset-relative name to entry, or a replayable plan.
        storage: ``copy`` streams source bytes; ``symlink`` links to them.
        dry_run: Validate and estimate without writing anything.
        digests: Optional expected SHA-256 per root-relative source path.

    Returns:
        The number of payload bytes the publication occupies.

    Raises:
        ValueError: If a path, source, storage mode or destination is invalid.
        OSError: If publication fails or atomic no-replace rename is unsupported.
    """
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Data root does not exist: {root}")
    if storage not in {"copy", "symlink"}:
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
    plan = _as_plan(files)
    expected = dict(digests or {})
    if dry_run:
        return _publish(root, dest, plan(), storage=storage, expected=expected, stage=None)

    with write_lock(root):
        safe_path(root, dest.relative_to(root).as_posix())
        _check_ancestors(root, dest)
        if os.path.lexists(dest):
            raise ValueError(f"Destination already exists: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        _require_space(root, dest, files, plan, storage=storage)
        headroom = shutil.disk_usage(dest.parent).free - RESERVE
        stage = Path(tempfile.mkdtemp(prefix=f".{dest.name}.staging-", dir=dest.parent))
        try:
            size = _publish(
                root, dest, plan(), storage=storage, expected=expected, stage=stage, headroom=headroom
            )
            _rename_new(stage, dest)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return size


def _as_plan(files: Mapping[str, Entry] | Plan) -> Plan:
    """Return a replayable iterator for a mapping or an existing plan.

    Args:
        files: Mapping of names to entries, or a callable returning an iterator.

    Returns:
        A callable that yields the entries from the start every time.
    """
    if callable(files):
        return files
    return lambda: iter(files.items())


def _publish(
    root: Path,
    dest: Path,
    entries: Iterable[tuple[str, Entry]],
    *,
    storage: str,
    expected: Mapping[str, str],
    stage: Path | None,
    headroom: int | None = None,
) -> int:
    """Stream every entry into ``stage`` and return the payload byte count.

    Args:
        root: Data root containing the sources.
        dest: Final dataset path, used for relative links.
        entries: ``(name, entry)`` pairs in publication order.
        storage: ``copy`` or ``symlink``.
        expected: Expected SHA-256 per root-relative source path.
        stage: Staging directory, or ``None`` for a dry run.
        headroom: Free bytes available at the start of a real run, or ``None``.

    Returns:
        Total payload bytes, including the receipt.

    Raises:
        ValueError: If a name is unsafe, duplicated or colliding, a source is
            unusable or changed, or the destination filesystem runs out of room.
    """
    receipt: dict[str, dict[str, str | int]] = {}
    deferred: list[tuple[str, Deferred]] = []
    names: set[str] = set()
    parents: set[str] = set()
    total = 0
    for index, (name, entry) in enumerate(entries):
        _claim_name(name, names, parents)
        if isinstance(entry, Deferred):
            deferred.append((name, entry))
            continue
        target = None
        if stage is not None:
            target = stage / name
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
            except (FileExistsError, NotADirectoryError):
                raise ValueError(f"Dataset file/directory collision: {name}") from None
        kind, digest, recorded, payload = _emit(
            root, dest, name, entry, storage=storage, expected=expected, target=target
        )
        receipt[name] = {"sha256": digest, "bytes": recorded, "kind": kind}
        total += payload
        if headroom is not None and index % SPACE_CHECK_EVERY == 0:
            _check_headroom(dest, total, headroom)
    for name, entry in deferred:
        target = None if stage is None else stage / name
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
        digest, size = _emit_deferred(entry, target, receipt)
        receipt[name] = {"sha256": digest, "bytes": size, "kind": "generated"}
        total += size
    receipt_bytes = json_bytes({"schema": 1, "storage": storage, "files": receipt})
    if stage is not None:
        (stage / RECEIPT).write_bytes(receipt_bytes)
    return total + len(receipt_bytes)


def _emit(
    root: Path,
    dest: Path,
    name: str,
    entry: Entry,
    *,
    storage: str,
    expected: Mapping[str, str],
    target: Path | None,
) -> tuple[str, str, int, int]:
    """Write one entry to ``target`` (or discard it) and describe it.

    Args:
        root: Data root containing the source.
        dest: Final dataset path, used for relative links.
        name: Dataset-relative destination name.
        entry: Literal bytes, a path, a :class:`Source` or a :class:`Generated`.
        storage: ``copy`` or ``symlink``.
        expected: Expected SHA-256 per root-relative source path.
        target: Destination file, or ``None`` for a dry run.

    Returns:
        A tuple of receipt kind, hex SHA-256, recorded bytes and payload bytes.

    Raises:
        ValueError: If a source escapes the root or no longer matches ``expected``.
    """
    if isinstance(entry, bytes):
        if target is not None:
            target.write_bytes(entry)
        digest = hashlib.sha256(entry).hexdigest()
        return "generated", digest, len(entry), len(entry)
    if isinstance(entry, Generated):
        return _emit_generated(entry, target)
    if isinstance(entry, Deferred):
        raise ValueError(f"Deferred entry cannot be streamed in order: {name}")
    source = _resolve_source(root, entry)
    known = expected.get(source.relative_to(root).as_posix())
    if storage == "symlink":
        digest = known if known is not None else sha256(source)
        if target is not None:
            target.symlink_to(os.path.relpath(source, (dest / name).parent))
        return "asset", digest, source.stat().st_size, 0
    if target is None:
        size = source.stat().st_size
        return "asset", known if known is not None else sha256(source), size, size
    writer = _HashingWriter(target.open("xb"))
    with source.open("rb") as stream:
        shutil.copyfileobj(stream, writer, CHUNK)
    writer.close()
    if known is not None and known != writer.hexdigest():
        raise ValueError(f"Source changed during publication: {source}")
    return "asset", writer.hexdigest(), writer.written, writer.written


def _emit_generated(entry: Generated, target: Path | None) -> tuple[str, str, int, int]:
    """Produce one generated file and return kind, digest and bytes.

    Args:
        entry: Producer that writes the content.
        target: Destination file, or ``None`` to count only.

    Returns:
        A tuple of receipt kind, hex SHA-256, recorded bytes and payload bytes.
    """
    if target is None:
        counter = _CountingWriter()
        entry.write(counter)
        return "generated", counter.hexdigest(), counter.written, counter.written
    writer = _HashingWriter(target.open("xb"))
    entry.write(writer)
    writer.close()
    return "generated", writer.hexdigest(), writer.written, writer.written


def _resolve_source(root: Path, entry: Path | Source) -> Path:
    """Resolve and validate one existing source file under ``root``.

    Args:
        root: Resolved data root.
        entry: Path or :class:`Source` naming the file.

    Returns:
        The resolved source path.

    Raises:
        ValueError: If the path escapes the root or is not a regular file.
    """
    value = entry.path if isinstance(entry, Source) else entry
    source = value.expanduser()
    if not source.is_absolute():
        source = root / source
    if ".." in source.parts or not source.is_relative_to(root):
        raise ValueError(f"Unsafe source path: {value}")
    source = source.resolve(strict=True)
    if not source.is_relative_to(root) or not source.is_file():
        raise ValueError(f"Source is not an in-root regular file: {value}")
    return source


def _claim_name(name: str, names: set[str], parents: set[str]) -> None:
    """Validate one destination name and record it against collisions.

    Args:
        name: Dataset-relative POSIX path.
        names: Names already claimed; updated in place.
        parents: Parent directories already claimed as files; updated in place.

    Raises:
        ValueError: If the name is unsafe, reserved, repeated, or collides with
            an existing file or directory.
    """
    relative = PurePosixPath(name)
    if (
        not name
        or relative.is_absolute()
        or "\\" in name
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise ValueError(f"Unsafe dataset path: {name!r}")
    if name == RECEIPT or name.startswith(RECEIPT + "/"):
        raise ValueError(f"{RECEIPT} is reserved for the publication receipt.")
    if name in names or name in parents:
        raise ValueError(f"Dataset file/directory collision: {name}")
    for parent in relative.parents:
        text = parent.as_posix()
        if text == ".":
            break
        if text in names:
            raise ValueError(f"Dataset file/directory collision: {name}")
        parents.add(text)
    names.add(name)


def _check_ancestors(root: Path, dest: Path) -> None:
    """Reject symlinked destination ancestors to keep relative links correct."""
    for ancestor in dest.parent.parents:
        if ancestor == root:
            break
        if ancestor.is_symlink():
            raise ValueError(f"Destination ancestor is a symlink: {ancestor}")
    if dest.parent != root and dest.parent.is_symlink():
        raise ValueError(f"Destination ancestor is a symlink: {dest.parent}")


def _require_space(root: Path, dest: Path, files: Mapping[str, Entry] | Plan, plan: Plan, *, storage: str) -> None:
    """Fail before staging when a sized plan does not fit; streamed plans check later.

    Args:
        root: Data root containing the sources.
        dest: Final dataset path.
        files: Original argument, used to detect a sized mapping.
        plan: Replayable iterator for ``files``.
        storage: ``copy`` or ``symlink``.

    Raises:
        ValueError: If the known payload does not fit in the free space.
    """
    if callable(files):
        return
    total = _sized_payload(root, plan(), storage=storage)
    if total is None:
        return
    free = shutil.disk_usage(dest.parent).free
    if free < total:
        raise ValueError(f"Insufficient free space for {total} payload bytes at {dest.parent}")


def _sized_payload(root: Path, entries: Iterable[tuple[str, Entry]], *, storage: str) -> int | None:
    """Return the exact payload size of a fully sized plan, or ``None``.

    The receipt encodes each digest as a fixed-width field, so its length does
    not depend on the digest values and can be measured before hashing.

    Args:
        root: Data root containing the sources.
        entries: Plan to measure.
        storage: ``copy`` or ``symlink``.

    Returns:
        Payload bytes, or ``None`` when any entry has an unknown size.
    """
    receipt: dict[str, dict[str, str | int]] = {}
    total = 0
    try:
        for name, entry in entries:
            payload = 0
            if isinstance(entry, bytes):
                size, kind, payload = len(entry), "generated", len(entry)
            elif isinstance(entry, Generated | Deferred):
                return None
            else:
                size = _resolve_source(root, entry).stat().st_size
                kind = "asset"
                payload = 0 if storage == "symlink" else size
            receipt[name] = {"sha256": "0" * 64, "bytes": size, "kind": kind}
            total += payload
    except ValueError:
        return None
    return total + len(json_bytes({"schema": 1, "storage": storage, "files": receipt}))


def _check_headroom(dest: Path, written: int, headroom: int) -> None:
    """Fail when a streaming publication outgrows the space it started with.

    Args:
        dest: Final dataset path whose filesystem is measured.
        written: Payload bytes written so far.
        headroom: Free bytes available when the publication started.

    Raises:
        ValueError: If the written bytes or the current free space left the reserve.
    """
    if written > headroom or shutil.disk_usage(dest.parent).free < RESERVE:
        raise ValueError(f"Insufficient free space for publication under {dest.parent}")


class _HashingWriter:
    """Count and hash every byte written through to a destination stream."""

    def __init__(self, handle: BinaryIO) -> None:
        """Wrap an open binary destination.

        Args:
            handle: File opened for writing.
        """
        self._handle = handle
        self._digest = hashlib.sha256()
        self.written = 0

    def write(self, data: bytes) -> int:
        """Hash ``data``, then write it.

        Args:
            data: Bytes to write.

        Returns:
            The number of bytes written.
        """
        self._digest.update(data)
        self.written += len(data)
        return self._handle.write(data)

    def hexdigest(self) -> str:
        """Return the hex SHA-256 of everything written."""
        return self._digest.hexdigest()

    def close(self) -> None:
        """Close the underlying file."""
        self._handle.close()

    def __getattr__(self, name: str) -> object:
        """Delegate every other attribute to the wrapped handle.

        Args:
            name: Attribute requested by a producer.

        Returns:
            The wrapped handle's attribute.
        """
        return getattr(self._handle, name)


def _emit_deferred(
    entry: Deferred, target: Path | None, receipt: Mapping[str, dict[str, str | int]]
) -> tuple[str, int]:
    """Produce one deferred file and return its digest and bytes.

    Args:
        entry: Producer that may read the receipt so far.
        target: Destination file, or ``None`` to count only.
        receipt: Records of every file written before this one.

    Returns:
        A tuple of hex SHA-256 and payload bytes.
    """
    if target is None:
        counter = _CountingWriter()
        entry.write(counter, receipt)
        return counter.hexdigest(), counter.written
    writer = _HashingWriter(target.open("xb"))
    entry.write(writer, receipt)
    writer.close()
    return writer.hexdigest(), writer.written


class _CountingWriter:
    """Discard bytes while counting and hashing them, for dry runs."""

    def __init__(self) -> None:
        """Start an empty counter."""
        self._digest = hashlib.sha256()
        self.written = 0

    def write(self, data: bytes) -> int:
        """Hash ``data`` and claim it was written.

        Args:
            data: Bytes produced by the caller.

        Returns:
            ``len(data)``.
        """
        self._digest.update(data)
        self.written += len(data)
        return len(data)

    def hexdigest(self) -> str:
        """Return the hex SHA-256 of everything discarded."""
        return self._digest.hexdigest()

    def flush(self) -> None:
        """Accept a flush from a producer that expects a writable stream."""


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
