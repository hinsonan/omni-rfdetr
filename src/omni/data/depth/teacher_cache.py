"""Content-addressed cache of teacher depth predictions, keyed by source identity and recipe.

Each entry is a small uncompressed ``.npz`` holding inverse depth (0 where invalid),
the source file's size and mtime, the source and teacher shapes, the cache key and
optionally the source's SHA-256. The key covers the resolved source root, the source
relative path, the teacher model/revision/code revision, the teacher precision, the
preprocess recipe, the sky threshold, the storage dtype and the cache schema, so a
change to any of them lands on a different entry.

Known limitation: the temp file is fsynced before ``os.replace``, but the containing
directory is not fsynced, so a hard power loss can lose the rename even though a
process crash cannot leave a torn entry. ``index.json`` has a single writer of record
(the label session) and its counters are advisory, not a source of truth.

This module imports only the standard library and numpy so it stays importable from
``omni --help`` without torch or PIL.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from numpy.typing import NDArray

from omni.core.storage import atomic_write_bytes
from omni.data.depth.label_config import TEACHER

DEFAULT_PREPROCESS = "da3-upper-bound-504"


@dataclass(frozen=True)
class CacheSpec:
    """Everything that names a cache entry, plus where the cache lives.

    Kept free of torch so ``omni train depth --dry-run`` can estimate coverage
    without importing a model.

    Set ``root_is_resolved`` when the caller already pinned ``root`` with
    ``Path.resolve()``, so generating keys does not repeat the same resolution.
    """

    root: Path
    cache: Path
    teacher_revision: str
    code_revision: str
    teacher_precision: str = "bf16"
    sky_threshold: float = 0.3
    preprocess: str = DEFAULT_PREPROCESS
    storage_dtype: str = "float16"
    verify_bytes: bool = False
    root_is_resolved: bool = False

    def key_for(self, relpath: str) -> str:
        """Return the cache key for one image relative to the configured root.

        Args:
            relpath: Image path relative to :attr:`root`, in posix form.

        Returns:
            Lowercase hexadecimal cache key.
        """
        return _cache_key(
            relpath,
            str(self.root if self.root_is_resolved else self.root.resolve()),
            teacher_revision=self.teacher_revision,
            code_revision=self.code_revision,
            preprocess=self.preprocess,
            teacher_precision=self.teacher_precision,
            sky_threshold=self.sky_threshold,
            storage_dtype=self.storage_dtype,
        )

    def path_for(self, key: str) -> Path:
        """Return the on-disk entry path for one key.

        Args:
            key: Cache key.

        Returns:
            Path under ``<cache>/entries/<teacher-prefix>/``.
        """
        return entry_path(self.cache, key, self.teacher_revision)

    @property
    def tmp_dir(self) -> Path:
        """Staging directory for atomic entry writes under this cache."""
        return self.cache / "tmp" / "fill"

    def resolution(self) -> int:
        """Read the teacher resolution encoded in :attr:`preprocess`.

        Returns:
            The trailing integer of the preprocess identifier.

        Raises:
            ValueError: If the identifier carries no resolution.
        """
        _, _, tail = self.preprocess.rpartition("-")
        try:
            return int(tail)
        except ValueError as error:
            raise ValueError(f"Preprocess identifier has no resolution: {self.preprocess!r}") from error


def coverage(rows: list[dict[str, Any]], spec: CacheSpec, sample: int = 2000) -> dict[str, int]:
    """Estimate how much of the cache is warm without opening every entry.

    Args:
        rows: Scanned index rows.
        spec: Cache identity.
        sample: Evenly strided entries to inspect.

    Returns:
        ``{"present": n, "total": m}`` over the sampled rows.
    """
    if not rows:
        return {"present": 0, "total": 0}
    step = max(1, -(-len(rows) // max(1, sample)))
    picked = rows[::step][:sample]
    present = 0
    for row in picked:
        entry = read_entry(
            spec.path_for(spec.key_for(str(row["sample_id"]))),
            size=int(row["image"]["size"]),
            mtime_ns=int(row["image"]["mtime_ns"]),
        )
        if entry is not None:
            present += 1
    return {"present": present, "total": len(picked)}

#: Teacher model identity, imported so the pin page has one source of truth.
TEACHER_MODEL = TEACHER
#: Schema version folded into every cache key.
CACHE_SCHEMA = 3
#: Seconds to wait for the index lock before failing a writer.
_LOCK_TIMEOUT_SECONDS = 10.0
#: Seconds between index lock acquisition attempts.
_LOCK_RETRY_SECONDS = 0.05


def cache_key(
    relpath: str,
    root: Path,
    *,
    teacher_revision: str,
    code_revision: str,
    preprocess: str,
    teacher_precision: str,
    sky_threshold: float,
    storage_dtype: str = "float16",
) -> str:
    """Return the lowercase hex digest naming one teacher prediction.

    The digest is SHA-256 over a canonical JSON document (sorted keys, no whitespace)
    so it changes when the root, source path, teacher identity, preprocessing, sky
    threshold, storage dtype or schema changes.

    Args:
        relpath: Source path relative to ``root``, POSIX form without a leading slash.
        root: Source dataset root; resolved before hashing.
        teacher_revision: Teacher weight revision.
        code_revision: Teacher code revision.
        preprocess: Preprocessing recipe identity.
        teacher_precision: Inference precision that produced the prediction.
        sky_threshold: Threshold used to mask sky pixels.
        storage_dtype: On-disk inverse-depth dtype.

    Returns:
        The 64-character lowercase SHA-256 hex digest.
    """
    return _cache_key(
        relpath,
        str(root.resolve()),
        teacher_revision=teacher_revision,
        code_revision=code_revision,
        preprocess=preprocess,
        teacher_precision=teacher_precision,
        sky_threshold=sky_threshold,
        storage_dtype=storage_dtype,
    )


def _cache_key(
    relpath: str,
    resolved_root: str,
    *,
    teacher_revision: str,
    code_revision: str,
    preprocess: str,
    teacher_precision: str,
    sky_threshold: float,
    storage_dtype: str,
) -> str:
    """Hash the cache identity using an already-resolved source root."""
    normalized = PurePosixPath(relpath).as_posix().lstrip("/")
    payload = {
        "key_version": "omni-depth-teacher-v3-root",
        "root": resolved_root,
        "relpath": normalized,
        "teacher": {
            "model": TEACHER_MODEL,
            "revision": teacher_revision,
            "code_revision": code_revision,
        },
        "teacher_precision": teacher_precision,
        "sky_threshold": float(sky_threshold),
        "preprocess": preprocess,
        "storage_dtype": storage_dtype,
        "omni_cache_schema": CACHE_SCHEMA,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def entry_path(cache: Path, key: str, teacher_revision: str) -> Path:
    """Return the fan-out path of one cache entry under ``cache``.

    Args:
        cache: Cache root.
        key: Cache key hex digest.
        teacher_revision: Teacher revision whose first eight characters name the top bucket.

    Returns:
        ``<cache>/entries/<revision[:8]>/<key[:2]>/<key>.npz``.
    """
    return cache / "entries" / teacher_revision[:8] / key[:2] / f"{key}.npz"


def estimate_entry_bytes(teacher_resolution: int, storage_dtype: str = "float16", *, aspect_ratio: float = 0.75) -> int:
    """Estimate the uncompressed ``.npz`` size of one cache entry.

    The estimate covers one inverse-depth map at the teacher's long side times the
    expected short side, plus a fixed allowance for the zip and metadata members.

    Args:
        teacher_resolution: Teacher long side in pixels.
        storage_dtype: On-disk depth dtype, ``float16`` or ``float32``.
        aspect_ratio: Expected short-side over long-side ratio.

    Returns:
        Estimated bytes per entry.

    Raises:
        ValueError: If ``storage_dtype`` is not supported.
    """
    bytes_per_value = {"float16": 2, "float32": 4}.get(storage_dtype)
    if bytes_per_value is None:
        raise ValueError(f"Unsupported storage dtype: {storage_dtype!r}")
    short_side = teacher_resolution * aspect_ratio
    return int(teacher_resolution * short_side * bytes_per_value) + 4096


def hash_file(path: Path) -> str:
    """Return the lowercase SHA-256 of one file, for the opt-in byte check.

    Args:
        path: File to hash.

    Returns:
        Hexadecimal digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_entry(path: Path, *, size: int, mtime_ns: int) -> dict[str, Any] | None:
    """Read and validate one entry, returning ``None`` for any absent or broken artifact.

    ``np.load`` is lazy, so every member is materialised inside the error guard;
    a truncated member would otherwise only fail when the array is first touched.
    Invalid conditions are: missing or unreadable file, a stat mismatch against
    ``(size, mtime_ns)``, a zip/format error, a missing member, a stored key that
    disagrees with the file stem, a teacher shape that disagrees with the depth shape,
    NaN/Inf, or negative inverse depth.

    Args:
        path: Entry path.
        size: Expected **source image** size in bytes, as recorded at fill time.
        mtime_ns: Expected **source image** modification time in nanoseconds.

    Returns:
        A dict with ``depth`` (float32), ``valid`` (bool, ``depth > 0``), ``source_size``,
        ``source_mtime_ns``, ``original_wh`` and ``teacher_hw``, or ``None`` when invalid.
    """
    try:
        stored = _load_entry(path)
    except (OSError, EOFError, KeyError, TypeError, ValueError, OverflowError, zipfile.BadZipFile):
        return None
    if stored is None or stored["source_size"] != size or stored["source_mtime_ns"] != mtime_ns:
        return None
    return stored


def _load_entry(path: Path) -> dict[str, Any] | None:
    """Load and validate an entry without comparing it to a source file.

    Args:
        path: Entry path.

    Returns:
        The validated entry, or ``None`` when its contents are inconsistent.

    Raises:
        OSError: If the file cannot be opened or read.
        EOFError: If the file is zero-length.
        KeyError: If a required member is absent.
        ValueError: If a member is malformed.
        zipfile.BadZipFile: If the file is not a readable zip archive.
    """
    with np.load(path, allow_pickle=False) as arrays:
        stored = _materialize(arrays)
    depth = stored["depth"]
    key_bytes = stored["key"]
    if depth.ndim != 2 or key_bytes.dtype != np.uint8 or key_bytes.shape != (32,):
        return None
    if bytes(key_bytes.tolist()).hex() != path.stem:
        return None
    teacher_hw = tuple(stored["teacher_hw"])
    original_wh = tuple(stored["original_wh"])
    if len(teacher_hw) != 2 or len(original_wh) != 2 or teacher_hw != tuple(depth.shape):
        return None
    if not np.isfinite(depth).all() or (depth < 0).any():
        return None
    valid = np.asarray(depth > 0, dtype=bool)
    return {
        "depth": depth.astype(np.float32),
        "valid": valid,
        "source_size": stored["source_size"],
        "source_mtime_ns": stored["source_mtime_ns"],
        "original_wh": (int(original_wh[0]), int(original_wh[1])),
        "teacher_hw": (int(teacher_hw[0]), int(teacher_hw[1])),
        "source_sha256": stored.get("source_sha256"),
    }


def _materialize(arrays: Any) -> dict[str, Any]:
    """Copy every npz member into memory so deferred truncation errors surface here.

    Args:
        arrays: Open ``np.lib.npyio.NpzFile`` handled by the caller's context manager.

    Returns:
        A dict of fully loaded members: ``depth``, ``source_size``, ``source_mtime_ns``
        as ints, ``original_wh``/``teacher_hw`` as int lists, and ``key`` as a uint8 array.

    Raises:
        KeyError: If a required member is absent.
    """
    depth = np.array(arrays["depth"], copy=True)
    try:
        source_size = int(arrays["source_size"])
        source_mtime_ns = int(arrays["source_mtime_ns"])
        original_wh = [int(value) for value in np.array(arrays["original_wh"], copy=True).reshape(-1)]
        teacher_hw = [int(value) for value in np.array(arrays["teacher_hw"], copy=True).reshape(-1)]
    except (TypeError, ValueError) as error:
        raise ValueError(f"Entry metadata is malformed: {error}") from error
    key = np.array(arrays["key"], copy=True)
    digest = None
    if "source_sha256" in arrays.files:
        raw = np.array(arrays["source_sha256"], copy=True).reshape(-1)
        if raw.dtype != np.uint8 or raw.shape != (32,):
            raise ValueError("source_sha256 must be 32 bytes.")
        digest = bytes(raw.tolist()).hex()
    return {
        "depth": depth,
        "source_size": source_size,
        "source_mtime_ns": source_mtime_ns,
        "original_wh": original_wh,
        "teacher_hw": teacher_hw,
        "key": key,
        "source_sha256": digest,
    }


def write_entry(
    path: Path, depth: NDArray[Any], meta: dict[str, Any], tmp_dir: Path, *, dtype: str = "float16"
) -> None:
    """Write one entry atomically through ``tmp_dir`` and ``os.replace``.

    The temp file is fsynced before the replace so a process crash never leaves a
    torn entry at ``path``. The parent directory is not fsynced; see the module
    docstring for that known limitation.

    Args:
        path: Final entry path; parents are created when missing.
        depth: Two-dimensional inverse depth, finite and non-negative, 0 where invalid.
        meta: Entry metadata with ``source_size``, ``source_mtime_ns``, ``original_wh``
            and ``key`` (hex); ``source_sha256`` (hex) is stored only when supplied.
        tmp_dir: Directory for the temporary file, created when missing.

    Raises:
        ValueError: If ``depth`` is not 2-D, finite, non-negative, or overflows float16,
            or if ``meta["key"]``/``meta["source_sha256"]`` is not 32 hex-encoded bytes.
    """
    values = np.asarray(depth, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"depth must be 2-D, got shape {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("depth must be finite.")
    if (values < 0).any():
        raise ValueError("depth must be non-negative.")
    if dtype not in {"float16", "float32"}:
        raise ValueError(f"Unsupported storage dtype: {dtype!r}")
    stored = values.astype(dtype)
    if not np.isfinite(stored).all():
        raise ValueError(f"depth exceeds the {dtype} range.")
    arrays = _entry_arrays(stored, meta)
    key = str(meta["key"])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{key}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.npz"
    temporary = tmp_dir / suffix
    created = False
    try:
        with temporary.open("xb") as stream:
            created = True
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, path)
    except BaseException:
        if created:
            temporary.unlink(missing_ok=True)
        raise


def _entry_arrays(stored: NDArray[Any], meta: dict[str, Any]) -> dict[str, Any]:
    """Build the npz member mapping for one entry, validating hex key material.

    Args:
        stored: Inverse depth already cast to float16.
        meta: Entry metadata carrying ``key`` and optional ``source_sha256``.
        dtype: Stored depth dtype; must match the ``storage_dtype`` folded into the key.

    Returns:
        Member name to array, ready for ``np.savez``.

    Raises:
        ValueError: If the key or optional digest is not 32 hex-encoded bytes.
    """
    arrays: dict[str, Any] = {
        "depth": stored,
        "source_size": np.array(meta["source_size"], dtype=np.int64),
        "source_mtime_ns": np.array(meta["source_mtime_ns"], dtype=np.int64),
        "original_wh": np.array(meta["original_wh"], dtype=np.int32),
        "teacher_hw": np.array(stored.shape, dtype=np.int32),
        "key": _digest_array(str(meta["key"]), "key"),
    }
    if meta.get("source_sha256") is not None:
        arrays["source_sha256"] = _digest_array(str(meta["source_sha256"]), "source_sha256")
    return arrays


def _digest_array(value: str, field: str) -> NDArray[Any]:
    """Decode one 64-character hex digest into a uint8 array.

    Args:
        value: Hex digest text.
        field: Field name used in the error message.

    Returns:
        A uint8 array of 32 bytes.

    Raises:
        ValueError: If the text is not a 32-byte hex digest.
    """
    raw = bytes.fromhex(value)
    if len(raw) != 32:
        raise ValueError(f"{field} must be a 32-byte hex digest.")
    array: NDArray[Any] = np.frombuffer(raw, dtype=np.uint8).copy()
    return array


def load_index(cache: Path) -> dict[str, Any]:
    """Return the cache index, or an empty mapping when it does not exist yet.

    Args:
        cache: Cache root.

    Returns:
        The parsed ``index.json`` mapping.

    Raises:
        ValueError: If the index exists but is not a JSON object.
    """
    path = cache / "index.json"
    if not path.is_file():
        return {}
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Cache index is not a JSON object: {path}")
    return value


def record_index(cache: Path, spec: CacheSpec) -> None:
    """Record the cache identity in ``index.json``, refusing a different image root.

    ``index.json`` has a single writer of record: this run. Counters are advisory.

    Args:
        cache: Cache root.
        spec: Cache identity to record.

    Raises:
        ValueError: If the cache already belongs to another image root.
    """
    recorded = load_index(cache).get("image_root")
    if recorded and Path(recorded) != spec.root:
        raise ValueError(
            f"Cache {cache} belongs to image root {recorded}, not {spec.root}. "
            "Use a different --cache or the matching images."
        )
    update_index(
        cache,
        schema=3,
        kind="omni-teacher-cache",
        image_root=str(spec.root),
        teacher={
            "model": TEACHER,
            "revision": spec.teacher_revision,
            "code_revision": spec.code_revision,
            "precision": spec.teacher_precision,
            "sky_threshold": spec.sky_threshold,
        },
        preprocess=spec.preprocess,
        dtype=spec.storage_dtype,
        key_version="omni-depth-teacher-v3-root",
    )


def update_index(cache: Path, **fields: Any) -> None:
    """Merge fields into ``index.json`` under an exclusive lock.

    ``index.json`` has a single writer of record (the label session); the counters
    it carries are advisory, not a source of truth. The lock is removed in a
    ``finally`` block, so a write failure never leaves it behind.

    Args:
        cache: Cache root.
        **fields: Top-level fields to merge into the existing index mapping.

    Raises:
        RuntimeError: If another writer holds the lock beyond the retry budget.
    """
    cache.mkdir(parents=True, exist_ok=True)
    lock = cache / "index.json.lock"
    descriptor = _acquire_lock(lock)
    try:
        index = load_index(cache)
        index.update(fields)
        _write_index(cache, index)
    finally:
        os.close(descriptor)
        lock.unlink(missing_ok=True)


def _write_index(cache: Path, index: dict[str, Any]) -> None:
    """Replace ``index.json`` through a unique temp file.

    ``atomic_json`` uses a fixed temp name, so an interrupted writer would make every
    later update fail with ``FileExistsError``. A unique name cannot wedge the cache.

    Args:
        cache: Cache root.
        index: Mapping to serialise.
    """
    atomic_write_bytes(cache / "index.json", json.dumps(index, indent=2, sort_keys=True).encode())


def _acquire_lock(lock: Path) -> int:
    """Open the exclusive index lock file, retrying briefly before failing.

    Args:
        lock: Lock file path.

    Returns:
        The open file descriptor that owns the lock.

    Raises:
        RuntimeError: If the lock is still held after the retry budget.
    """
    deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
    while True:
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(descriptor, f"{os.getpid()} {time.time():.0f}".encode())
            return descriptor
        except FileExistsError:
            if _lock_is_stale(lock):
                lock.unlink(missing_ok=True)
                continue
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Depth teacher cache index lock is held: {lock}; "
                    f"delete it only if no writer is running."
                ) from None
            time.sleep(_LOCK_RETRY_SECONDS)


def _lock_is_stale(lock: Path, *, max_age_seconds: float = 600.0) -> bool:
    """Whether a lock file was abandoned by a dead or very old writer.

    Args:
        lock: Lock file path.
        max_age_seconds: Age after which a lock is considered abandoned.

    Returns:
        ``True`` when the lock can be removed.
    """
    try:
        text = lock.read_text().split()
        owner = int(text[0]) if text else 0
        age = time.time() - lock.stat().st_mtime
    except (OSError, ValueError):
        return False
    if age > max_age_seconds:
        return True
    if owner <= 0:
        return False
    try:
        os.kill(owner, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def verify_cache(cache: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Re-stat entries against index rows and report missing, stale, corrupt and orphan files.

    Each row supplies ``path`` (absolute or relative to ``cache``), ``size``,
    ``mtime_ns``, an optional ``key`` (else the file stem is used) and an optional
    ``split``. Nothing is deleted.

    Args:
        cache: Cache root.
        rows: Index rows referencing expected entries.

    Returns:
        A report with ``entries`` (rows checked), ``bytes`` (existing referenced entry
        sizes), ``missing``, ``stale``, ``corrupt``, ``orphans`` (npz files under
        ``entries/`` that no row references) and ``split_mismatch`` (one key is
        referenced by more than one split).
    """
    missing = stale = corrupt = 0
    total_bytes = 0
    referenced: set[str] = set()
    keys_by_split: dict[str, set[str]] = {}
    for row in rows:
        path = _row_path(cache, row)
        key = str(row.get("key") or path.stem)
        referenced.add(key)
        split = row.get("split")
        if isinstance(split, str) and split:
            keys_by_split.setdefault(split, set()).add(key)
        try:
            stat = path.stat()
        except OSError:
            missing += 1
            continue
        total_bytes += stat.st_size
        try:
            loaded = _load_entry(path)
        except (OSError, EOFError, KeyError, TypeError, ValueError, OverflowError, zipfile.BadZipFile):
            loaded = None
        if loaded is None:
            corrupt += 1
            continue
        if loaded["source_size"] != int(row.get("size", -1)) or loaded["source_mtime_ns"] != int(
            row.get("mtime_ns", -1)
        ):
            stale += 1
    orphans = 0
    entries_root = cache / "entries"
    if entries_root.is_dir():
        orphans = sum(1 for candidate in entries_root.rglob("*.npz") if candidate.stem not in referenced)
    seen: set[str] = set()
    overlap = False
    for keys in keys_by_split.values():
        overlap = overlap or bool(seen & keys)
        seen |= keys
    return {
        "entries": len(rows),
        "bytes": total_bytes,
        "missing": missing,
        "stale": stale,
        "corrupt": corrupt,
        "orphans": orphans,
        "split_mismatch": overlap,
    }


def _row_path(cache: Path, row: dict[str, Any]) -> Path:
    """Resolve one index row's entry path, keeping absolute paths as given.

    Args:
        cache: Cache root.
        row: Index row with a ``path`` field.

    Returns:
        The absolute entry path.
    """
    path = Path(str(row["path"]))
    return path if path.is_absolute() else cache / path
