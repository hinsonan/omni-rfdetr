"""Shared storage primitives: safe paths, hashing, receipts, atomic writes and budgets.

Every module that reads or writes tool-owned data goes through this module so the
path-safety, integrity and atomicity rules have exactly one implementation.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import IO, Any

#: Streaming copy size for hashing and extraction.
CHUNK = 1024 * 1024


def safe_path(root: Path, relative: str) -> Path:
    """Reject absolute/traversal paths and symlinks escaping the selected root."""
    posix = PurePosixPath(relative)
    if posix.is_absolute() or ".." in posix.parts or "\\" in relative or not posix.parts:
        raise ValueError(f"Unsafe relative path: {relative!r}")
    target = root.joinpath(*posix.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its root: {relative!r}")
    return target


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
    return sum(path.stat().st_size for path in root.rglob("*") if not path.is_symlink() and path.is_file())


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
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("xb") as stream:
        stream.write(payload)
    temporary.replace(path)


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
    if budget is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(path, payload)
        return
    budget.check(len(payload))  # Old and temporary files coexist until replace.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = safe_path(budget.root, str(path.relative_to(budget.root)) + ".tmp")
    if temporary.exists():
        raise ValueError(f"Temporary file already exists; inspect it before retrying: {temporary}")
    previous_size = path.stat().st_size if path.exists() else 0
    with temporary.open("xb") as stream:
        stream.write(payload)
    temporary.replace(path)
    budget.spend(stored=len(payload) - previous_size)


def atomic_torch(path: Path, value: Any) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


@dataclass
class Budget:
    """Per-command transfer cap and total-root storage cap, including archives."""

    root: Path
    transfer_limit: int
    storage_limit: int
    reserve: int
    transferred: int = 0
    stored: int = field(init=False)
    _lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.stored = used_bytes(self.root)

    def check(self, size: int, *, network: bool = False) -> None:
        """Check both actual bytes and known remaining lengths before writing."""
        with self._lock:
            stored, transferred = self.stored, self.transferred
        if stored + size > self.storage_limit:
            raise ValueError("Storage budget exceeded; increase --max-storage-gb or choose a smaller subset.")
        if network and transferred + size > self.transfer_limit:
            raise ValueError("Transfer budget exceeded; increase --max-transfer-gb (archives may be required in full).")
        if shutil.disk_usage(self.root).free < size + self.reserve:
            raise ValueError("Insufficient free disk space including --reserve-gb.")

    def spend(self, *, transferred: int = 0, stored: int = 0) -> None:
        """Record consumed bytes, keeping concurrent readers consistent."""
        with self._lock:
            self.transferred += transferred
            self.stored += stored

    def transfer_allowance(self) -> int:
        """Bytes still available under the transfer cap."""
        with self._lock:
            return self.transfer_limit - self.transferred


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


def write_receipt(path: Path, source: str, budget: Budget) -> dict[str, Any]:
    record = {
        "path": path.relative_to(budget.root).as_posix(),
        "source": source,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }
    atomic_json(receipt_path(path, budget.root), record, budget=budget)
    return record


def extract_stream(stream: IO[bytes], size: int, relative: str, source: str, budget: Budget) -> dict[str, Any]:
    """Copy one explicitly selected regular archive member, never extractall()."""
    target = safe_path(budget.root, relative)
    cached = cached_file(target, source, budget.root)
    if cached is not None:
        return cached
    budget.check(size)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = safe_path(budget.root, relative + ".extracting")
    if temporary.exists():
        raise ValueError(f"Interrupted extraction exists; inspect before retrying: {temporary}")
    copied = 0
    try:
        with temporary.open("xb") as output:
            while chunk := stream.read(CHUNK):
                if copied + len(chunk) > size:
                    raise ValueError("Archive member exceeds its declared size.")
                budget.check(len(chunk))
                output.write(chunk)
                copied += len(chunk)
                budget.spend(stored=len(chunk))
        if copied != size:
            raise ValueError("Truncated archive member.")
        temporary.replace(target)
    except BaseException:
        if temporary.exists():
            budget.spend(stored=-temporary.stat().st_size)
            temporary.unlink()  # Only our just-created incomplete member.
        raise
    return write_receipt(target, source, budget)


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
    """One writer per root; never delete another process's lock automatically."""
    lock = safe_path(root, ".omni-data.lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise ValueError(f"Downloader lock exists: {lock}. Check for another writer or a stale lock.") from error
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        lock.unlink(missing_ok=True)


def utc_now() -> str:
    """Return the current UTC time in ISO 8601 form."""
    return datetime.now(timezone.utc).isoformat()
