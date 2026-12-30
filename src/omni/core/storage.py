"""Shared storage primitives: safe paths, hashing, receipts, atomic writes and budgets.

Every module that reads or writes tool-owned data goes through this module so the
path-safety, integrity and atomicity rules have exactly one implementation.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import threading
import uuid
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from stat import S_ISLNK
from typing import IO, Any

#: Streaming copy size for hashing and extraction.
CHUNK = 1024 * 1024
#: Distinct parent directories above which ``RootResolver.warm`` resolves on a pool.
_PARALLEL_WARM = 512


def safe_path(root: Path, relative: str) -> Path:
    """Reject absolute/traversal paths and symlinks escaping the selected root."""
    target = root.joinpath(*_relative_parts(relative))
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its root: {relative!r}")
    return target


def stat_worker_limit() -> int:
    """Resolve the stat worker limit from ``OMNI_SCAN_THREADS`` or the CPU count.

    Returns:
        A positive worker limit.

    Raises:
        ValueError: If ``OMNI_SCAN_THREADS`` is not a positive integer.
    """
    configured = os.environ.get("OMNI_SCAN_THREADS")
    if configured is None:
        return min(32, 4 * (os.cpu_count() or 4))
    try:
        limit = int(configured)
    except ValueError as error:
        raise ValueError(f"OMNI_SCAN_THREADS must be a positive integer, got {configured!r}.") from error
    if limit < 1:
        raise ValueError(f"OMNI_SCAN_THREADS must be a positive integer, got {configured!r}.")
    return limit


class RootResolver:
    """Stat many relative paths under one root with one resolve per directory.

    A split list is already validated lexically, so resolving the target is only
    needed when the final name is a symlink. The parent directory is resolved once
    and cached, which turns a cold split read from two ``resolve`` calls per image
    into one ``lstat`` and a handful of directory resolutions.
    """

    def __init__(self, root: Path, relatives: Iterable[str] | None = None) -> None:
        """Pin the root and optionally pre-resolve every parent in ``relatives``.

        Args:
            root: Root every relative path is measured from.
            relatives: Paths whose parent directories should be cached up front.
        """
        self.root = Path(root).expanduser().resolve()
        self._parents: dict[str, Path] = {}
        self._lock = threading.Lock()
        if relatives is not None:
            self.warm(relatives)

    def __getstate__(self) -> dict[str, Any]:
        """Drop the lock so a resolver can be pickled to a worker process."""
        state = self.__dict__.copy()
        state.pop("_lock", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Rebuild the lock a pickled resolver cannot carry."""
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def warm(self, relatives: Iterable[str]) -> None:
        """Resolve and cache each distinct parent directory under the root.

        Args:
            relatives: Relative posix paths whose parents should be cached.

        Raises:
            ValueError: If a parent directory resolves outside the root.
        """
        keys = {_parent_key(relative) for relative in relatives}
        if len(keys) <= _PARALLEL_WARM:
            for key in keys:
                self._parent(key)
            return
        workers = min(stat_worker_limit(), max(1, len(keys) // 256))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for key, resolved in zip(keys, pool.map(self._resolve_parent, keys), strict=True):
                self._parents[key] = resolved

    def stat(self, relative: str) -> os.stat_result:
        """Stat one file under the root, following only a contained symlink.

        Args:
            relative: Relative posix path below :attr:`root`.

        Returns:
            The file's ``os.stat_result``.

        Raises:
            ValueError: If the path is unsafe, a symlink loops, or a symlink
                resolves outside the root.
            OSError: If the file or one of its parent directories is missing.
        """
        parts = _relative_parts(relative)
        parent = self._parent(_join_parts(parts[:-1]))
        target = os.path.join(str(parent), parts[-1])
        info = os.lstat(target)
        if S_ISLNK(info.st_mode):
            try:
                resolved = Path(target).resolve(strict=True)
            except RuntimeError as error:  # A symlink loop before Python 3.13.
                raise ValueError(f"Path is a symlink loop: {relative!r}") from error
            if not resolved.is_relative_to(self.root):
                raise ValueError(f"Path escapes its root: {relative!r}")
            info = os.stat(resolved)
        return info

    def _parent(self, key: str) -> Path:
        """Return the cached, resolved parent directory for one parent key."""
        cached = self._parents.get(key)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._parents.get(key)
            if cached is None:
                self._parents[key] = cached = self._resolve_parent(key)
        return cached

    def _resolve_parent(self, key: str) -> Path:
        """Resolve and validate one parent directory key under the root."""
        directory = self.root.joinpath(*PurePosixPath(key).parts) if key else self.root
        resolved = directory.resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError(f"Path escapes its root: {key!r}")
        return resolved


def _relative_parts(relative: str) -> tuple[str, ...]:
    """Validate a relative posix path and return its parts.

    Args:
        relative: Path text from a split list or a caller.

    Returns:
        The validated parts, never empty.

    Raises:
        ValueError: If the path is empty, absolute, traversing or uses a backslash.
    """
    posix = PurePosixPath(relative)
    if posix.is_absolute() or ".." in posix.parts or "\\" in relative or not posix.parts:
        raise ValueError(f"Unsafe relative path: {relative!r}")
    return posix.parts


def _join_parts(parts: tuple[str, ...]) -> str:
    """Join validated path parts back to the relative text used as a cache key."""
    return "/".join(parts)


def _parent_key(relative: str) -> str:
    """Return the validated parent directory text of one relative path."""
    return _join_parts(_relative_parts(relative)[:-1])


def hash_file(path: Path, algorithm: str = "sha256") -> str:
    """Hash without loading large archives into memory."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256(path: Path) -> str:
    return hash_file(path)


def file_record(root: Path, path: Path) -> dict[str, Any]:
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size}


def used_bytes(root: Path) -> int:
    """Count file bytes under a data root without following asset symlinks."""
    total = 0
    stack = [os.fspath(root)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def verify_record(root: Path, record: dict[str, Any], checked: dict[str, str]) -> Path:
    path = safe_path(root, record["path"])
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        raise ValueError(f"Missing or wrong-size asset: {path}")
    digest = checked.setdefault(record["path"], "")
    if not digest:
        digest = checked[record["path"]] = sha256(path)
    if digest != record["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def json_bytes(
    value: Any,
    *,
    sort_keys: bool = True,
    ensure_ascii: bool = False,
    allow_nan: bool = False,
) -> bytes:
    return (
        json.dumps(value, sort_keys=sort_keys, indent=2, ensure_ascii=ensure_ascii, allow_nan=allow_nan) + "\n"
    ).encode()


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write bytes to a unique temporary file beside ``path`` and replace atomically."""
    temporary = unique_temp(path)
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_json(
    path: Path,
    value: Any,
    *,
    budget: Budget | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = False,
    allow_nan: bool = True,
) -> None:
    """Atomically update a tool-owned manifest or receipt within the data root.

    Unlike ``omni.core.artifacts.write_json`` this charges writes to ``budget`` when
    given, which data-root manifests need; run artifacts use ``write_json`` (fsync).
    """
    payload = json_bytes(value, sort_keys=sort_keys, ensure_ascii=ensure_ascii, allow_nan=allow_nan)
    if budget is not None:
        budget.check(len(payload))  # Old and temporary files coexist until replace.
        path = safe_path(budget.root, path.relative_to(budget.root).as_posix())
    path.parent.mkdir(parents=True, exist_ok=True)
    previous_size = path.stat().st_size if path.exists() else 0
    atomic_write_bytes(path, payload)
    if budget is not None:
        budget.spend(stored=len(payload) - previous_size)


def unique_temp(path: Path) -> Path:
    """Return a collision-free temporary sibling path for atomic replacement."""
    suffix = f".{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    return path.with_name(path.name + suffix)


def atomic_copy(source: Path, destination: Path) -> None:
    """Copy a file to ``destination`` atomically via a temporary sibling."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = unique_temp(destination)
    try:
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_torch(path: Path, value: Any) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = unique_temp(path)
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


@dataclass
class Budget:
    """Per-command transfer cap and total-root storage cap, including archives."""

    root: Path
    transfer_limit: int
    storage_limit: int
    reserve: int
    transferred: int = 0
    ledger_path: Path | None = None
    stored: int = field(init=False)
    reserved_stored: int = field(default=0, init=False)
    reserved_transfer: int = field(default=0, init=False)
    _lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.ledger_path is not None:
            self._init_ledger()
        else:
            self.stored = used_bytes(self.root)

    def check(self, size: int, *, network: bool = False) -> None:
        """Check actual bytes, reservations and free disk space atomically."""
        with self._lock:
            self._sync_from_ledger()
            self._check_locked(size, network=network)

    def reserve_bytes(self, size: int, *, network: bool = False) -> None:
        """Atomically check and reserve capacity before starting a transfer or write."""
        if size <= 0:
            return
        with self._lock:
            self._sync_from_ledger()
            self._check_locked(size, network=network)
            self.reserved_stored += size
            if network:
                self.reserved_transfer += size

    def release_bytes(self, size: int, *, network: bool = False) -> None:
        """Release a prior capacity reservation."""
        if size <= 0:
            return
        with self._lock:
            self.reserved_stored = max(0, self.reserved_stored - size)
            if network:
                self.reserved_transfer = max(0, self.reserved_transfer - size)

    @contextmanager
    def reservation(self, size: int, *, network: bool = False) -> Iterator[None]:
        """Context manager that reserves capacity for a transfer/write and always releases it."""
        self.reserve_bytes(size, network=network)
        try:
            yield
        finally:
            self.release_bytes(size, network=network)

    def spend(self, *, transferred: int = 0, stored: int = 0) -> None:
        """Record consumed bytes, keeping concurrent threads and processes consistent."""
        with self._lock:
            self.transferred += transferred
            self.stored += stored
            if self.ledger_path is not None:
                self._update_ledger(transferred=transferred, stored=stored)

    def transfer_allowance(self) -> int:
        """Bytes still available under the transfer cap."""
        with self._lock:
            self._sync_from_ledger()
            return self.transfer_limit - self.transferred - self.reserved_transfer

    def _check_locked(self, size: int, *, network: bool = False) -> None:
        """Validate storage, transfer and free-disk limits while holding ``_lock``.

        Args:
            size: Additional bytes about to be transferred or written.
            network: Whether to enforce the transfer cap in addition to storage.

        Raises:
            ValueError: If any budget or free-space limit would be exceeded.
        """
        if self.stored + self.reserved_stored + size > self.storage_limit:
            raise ValueError("Storage budget exceeded; increase --max-storage-gb or choose a smaller subset.")
        if network and self.transferred + self.reserved_transfer + size > self.transfer_limit:
            raise ValueError("Transfer budget exceeded; increase --max-transfer-gb (archives may be required in full).")
        if shutil.disk_usage(self.root).free < size + self.reserved_stored + self.reserve:
            raise ValueError("Insufficient free disk space including --reserve-gb.")

    def _init_ledger(self) -> None:
        """Initialize or attach to the cross-process budget ledger file."""
        assert self.ledger_path is not None
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with _flock_file(self.ledger_path.with_suffix(".lock"), exclusive=True):
            if self.ledger_path.is_file():
                state = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                self.stored = int(state["stored"]) if "stored" in state else used_bytes(self.root)
                self.transferred = int(state.get("transferred", 0))
            else:
                self.stored = used_bytes(self.root)
                self.transferred = 0
                atomic_write_bytes(
                    self.ledger_path,
                    json_bytes({"stored": self.stored, "transferred": self.transferred}),
                )

    def _sync_from_ledger(self) -> None:
        """Refresh local counters from the cross-process ledger when enabled."""
        if self.ledger_path is None or not self.ledger_path.is_file():
            return
        with _flock_file(self.ledger_path.with_suffix(".lock"), exclusive=False):
            state = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            self.stored = int(state.get("stored", self.stored))
            self.transferred = int(state.get("transferred", self.transferred))

    def _update_ledger(self, *, transferred: int, stored: int) -> None:
        """Apply a byte delta to the cross-process ledger under an exclusive file lock.

        Args:
            transferred: Newly transferred bytes.
            stored: Newly stored bytes (may be negative when files shrink/unlink).
        """
        assert self.ledger_path is not None
        with _flock_file(self.ledger_path.with_suffix(".lock"), exclusive=True):
            if self.ledger_path.is_file():
                state = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                total_stored = max(0, int(state.get("stored", 0)) + stored)
                total_transferred = max(0, int(state.get("transferred", 0)) + transferred)
            else:
                total_stored = max(0, self.stored)
                total_transferred = max(0, self.transferred)
            atomic_write_bytes(
                self.ledger_path,
                json_bytes({"stored": total_stored, "transferred": total_transferred}),
            )
            self.stored = total_stored
            self.transferred = total_transferred


def receipt_path(path: Path, root: Path) -> Path:
    return safe_path(root, str(path.relative_to(root)) + ".omni.json")


def cached_file(path: Path, source: str, root: Path) -> dict[str, Any] | None:
    """Reuse only files whose receipt, size and SHA256 still match."""
    receipt = receipt_path(path, root)
    if not path.exists():
        return None
    if not receipt.exists():
        raise ValueError(f"Unmanaged file already exists; not overwriting it: {path}")
    record: dict[str, Any] = json.loads(receipt.read_text())
    if record["source"] != source or path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError(f"Cached file failed integrity/source checks; inspect it before retrying: {path}")
    return record


def write_receipt(
    path: Path,
    source: str,
    budget: Budget,
    *,
    digest: str | None = None,
    size: int | None = None,
) -> dict[str, Any]:
    record = {
        "path": path.relative_to(budget.root).as_posix(),
        "source": source,
        "bytes": path.stat().st_size if size is None else size,
        "sha256": sha256(path) if digest is None else digest,
    }
    atomic_json(receipt_path(path, budget.root), record, budget=budget)
    return record


def extract_stream(stream: IO[bytes], size: int, relative: str, source: str, budget: Budget) -> dict[str, Any]:
    """Copy one explicitly selected regular archive member, never extractall()."""
    target = safe_path(budget.root, relative)
    cached = cached_file(target, source, budget.root)
    if cached is not None:
        return cached
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = safe_path(budget.root, relative + ".extracting")
    if temporary.exists():
        raise ValueError(f"Interrupted extraction exists; inspect before retrying: {temporary}")
    copied = 0
    hasher = hashlib.sha256()
    with budget.reservation(size):
        try:
            with temporary.open("xb") as output:
                while chunk := stream.read(CHUNK):
                    if copied + len(chunk) > size:
                        raise ValueError("Archive member exceeds its declared size.")
                    output.write(chunk)
                    hasher.update(chunk)
                    copied += len(chunk)
            if copied != size:
                raise ValueError("Truncated archive member.")
            temporary.replace(target)
        except BaseException:
            if temporary.exists():
                temporary.unlink()  # Only our just-created incomplete member.
            raise
        budget.spend(stored=copied)
    return write_receipt(target, source, budget, digest=hasher.hexdigest(), size=copied)


def save_npy_array(array: Any, relative: str, source: str, budget: Budget) -> dict[str, Any]:
    """Serialize a numeric target as NPY without lossy quantization."""
    import io

    import numpy as np

    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    stream.seek(0)
    return extract_stream(stream, stream.getbuffer().nbytes, relative, source, budget)


@contextmanager
def write_lock(root: Path) -> Iterator[None]:
    """One exclusive writer per root; refuses while any shared fetch or other writer holds the root."""
    root.mkdir(parents=True, exist_ok=True)
    lock = safe_path(root, ".omni-data.lock")
    flock_path = safe_path(root, ".omni-data.flock")
    with _flock_file(flock_path, exclusive=True, blocking=False, label=f"Exclusive root lock busy: {root}"):
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as error:
            raise ValueError(
                f"Downloader lock exists: {lock}. Check for another writer or a stale lock."
            ) from error
        try:
            with os.fdopen(descriptor, "w") as stream:
                stream.write(str(os.getpid()))
            yield
        finally:
            lock.unlink(missing_ok=True)


@contextmanager
def shared_lock(root: Path) -> Iterator[None]:
    """Shared root lock for concurrent dataset fetches; mutually exclusive with ``write_lock``."""
    root.mkdir(parents=True, exist_ok=True)
    exclusive = safe_path(root, ".omni-data.lock")
    if exclusive.exists():
        raise ValueError(f"Exclusive root lock exists: {exclusive}. Wait for the active writer to finish.")
    flock_path = safe_path(root, ".omni-data.flock")
    with _flock_file(flock_path, exclusive=False, blocking=False, label=f"Root held exclusively: {root}"):
        yield


@contextmanager
def selection_lock(root: Path, dataset: str, tag: str) -> Iterator[None]:
    """Per-selection exclusive lock so different datasets/selections download in parallel safely."""
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{dataset}__{tag}")
    lock = safe_path(root, f"locks/selection/{safe_name}.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise ValueError(
            f"Selection lock exists: {lock}. Another fetch is already writing {dataset}/{tag}."
        ) from error
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(f"{os.getpid()}:{threading.get_ident()}")
        yield
    finally:
        lock.unlink(missing_ok=True)


@contextmanager
def _flock_file(
    path: Path,
    *,
    exclusive: bool,
    blocking: bool = True,
    label: str | None = None,
) -> Iterator[None]:
    """Acquire an advisory ``fcntl.flock`` lock on ``path`` and release it on exit.

    Args:
        path: Lock file path (created if absent).
        exclusive: Acquire ``LOCK_EX`` when true, otherwise ``LOCK_SH``.
        blocking: Block until available when true, or raise ``ValueError`` immediately.
        label: Optional error message prefix when a non-blocking lock fails.

    Raises:
        ValueError: If ``blocking`` is false and the lock is already held.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    if not blocking:
        mode |= fcntl.LOCK_NB
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), mode)
        except BlockingIOError as error:
            raise ValueError(label or f"Lock is currently held: {path}") from error
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def utc_now() -> str:
    """Return the current UTC time in ISO 8601 form."""
    return datetime.now(timezone.utc).isoformat()
