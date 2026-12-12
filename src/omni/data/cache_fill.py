"""Prefill the teacher cache for an image directory, ahead of ``omni train depth --images``.

Entries are written with the exact :class:`CacheSpec` the trainer builds from the same
flags, so a warm prefill makes the trainer's batch sampler find nothing to fill. Images
are prepared on a thread pool, grouped by their snapped grid and run through the teacher
in batches, and each entry is written from a second pool. Prepared tensors are streamed
in bounded chunks so memory does not grow with the corpus.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from functools import partial
from pathlib import Path
from typing import Any

import torch
from numpy.typing import NDArray

from omni.data import teacher_cache
from omni.data.image_source import list_images
from omni.data.teacher import PreparedImage, Teacher, prepare_image
from omni.data.teacher_cache import CacheSpec
from omni.data.teacher_pins import CODE_REVISION, MODEL_REVISION, TEACHER

#: Images prepared per pool round, as a multiple of one full batch per prepare worker.
_PREPARE_CHUNK_FACTOR = 8
#: Pending writes allowed per write worker before the loop waits for some to finish.
_WRITES_IN_FLIGHT = 4


def fill_cache(
    images: Path,
    cache: Path,
    *,
    teacher_resolution: int = 504,
    teacher_precision: str = "auto",
    sky_threshold: float = 0.3,
    device: str = "cuda",
    batch_size: int = 4,
    workers: int = 4,
    write_workers: int = 2,
    max_images: int | None = None,
    verify_bytes: bool = False,
    teacher_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Warm the teacher cache entries that ``omni train depth --images`` will read.

    Args:
        images: Image directory; scanned without writing any split lists.
        cache: Cache directory; created when missing and recorded in ``index.json``.
        teacher_resolution: Teacher long side in pixels; part of the cache key.
        teacher_precision: ``auto``, ``fp32``, ``fp16`` or ``bf16``; part of the cache key.
        sky_threshold: Sky mask threshold; part of the cache key.
        device: Teacher device, used when ``teacher_factory`` is not given.
        batch_size: Maximum images per teacher call.
        workers: Threads preparing images.
        write_workers: Threads writing entries.
        max_images: Optional cap on the number of scanned images, in sorted order.
        verify_bytes: Also compare each entry's source SHA-256 before skipping it.
        teacher_factory: Zero-argument callable returning a teacher with ``predict``;
            defaults to the pinned DA3 teacher on ``device``. Built only when a
            miss needs labelling.

    Returns:
        ``total``, ``already_present``, ``filled``, ``failed`` and ``failures``, where
        each failure is a ``{"path", "error"}`` mapping.

    Raises:
        ValueError: If a count is below one, or the cache was built for another image root.
    """
    if batch_size < 1 or workers < 1 or write_workers < 1:
        raise ValueError("batch_size, workers and write_workers must be at least 1.")
    if max_images is not None and max_images < 1:
        raise ValueError("max_images must be at least 1 when given.")
    root = Path(images).expanduser().resolve()
    cache = Path(cache).expanduser().resolve()
    precision = _resolve_precision(device, teacher_precision)
    spec = CacheSpec(
        root=root,
        cache=cache,
        teacher_revision=MODEL_REVISION,
        code_revision=CODE_REVISION,
        teacher_precision=precision,
        sky_threshold=sky_threshold,
        preprocess=f"da3-upper-bound-{teacher_resolution}",
        verify_bytes=verify_bytes,
    )
    rows = list_images(root)
    if max_images is not None:
        rows = rows[:max_images]
    _record_index(cache, spec)
    missing = _partition(rows, spec, workers)
    summary: dict[str, Any] = {
        "total": len(rows),
        "already_present": len(rows) - len(missing),
        "filled": 0,
        "failed": 0,
        "failures": [],
    }
    if missing:
        factory = teacher_factory or partial(Teacher, torch.device(device), precision)
        filled, failures = _fill_missing(
            missing, spec, factory, batch_size=batch_size, workers=workers, write_workers=write_workers
        )
        summary["filled"], summary["failures"] = filled, failures
        summary["failed"] = len(failures)
    return summary


def _resolve_precision(device: str, choice: str) -> str:
    """Resolve ``auto`` to the teacher precision the trainer would pick on this device.

    Args:
        device: Teacher device name.
        choice: Requested precision, or ``auto``.

    Returns:
        ``fp32`` on CPU, otherwise ``bf16`` when supported and ``fp16`` when not.
    """
    if choice != "auto":
        return choice
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return "fp32"
    return "bf16" if torch.cuda.is_bf16_supported() else "fp16"


def _record_index(cache: Path, spec: CacheSpec) -> None:
    """Record the cache identity in ``index.json``, refusing a different image root.

    Args:
        cache: Cache root.
        spec: Cache identity to record.

    Raises:
        ValueError: If the cache already belongs to another image root.
    """
    recorded = teacher_cache.load_index(cache).get("image_root")
    if recorded and Path(recorded) != spec.root:
        raise ValueError(
            f"Cache {cache} belongs to image root {recorded}, not {spec.root}. "
            "Use a different --cache or the matching images."
        )
    teacher_cache.update_index(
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


def _partition(rows: list[dict[str, Any]], spec: CacheSpec, workers: int) -> list[dict[str, Any]]:
    """Return the rows whose entries are not yet fresh, checking entries in parallel.

    Args:
        rows: Scanned image rows.
        spec: Cache identity.
        workers: Threads reading existing entries.

    Returns:
        Rows that still need a teacher call, in input order.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fresh = list(pool.map(partial(_is_fresh, spec=spec), rows))
    return [row for row, ok in zip(rows, fresh, strict=True) if not ok]


def _is_fresh(row: dict[str, Any], *, spec: CacheSpec) -> bool:
    """Whether one row already has a readable entry matching its source image.

    Args:
        row: Scanned image row with ``sample_id`` and a stat-only ``image`` record.
        spec: Cache identity.

    Returns:
        ``True`` when the entry validates, and, under ``verify_bytes``, its source digest matches.
    """
    relpath = str(row["sample_id"])
    entry = teacher_cache.read_entry(
        spec.path_for(spec.key_for(relpath)),
        size=int(row["image"]["size"]),
        mtime_ns=int(row["image"]["mtime_ns"]),
    )
    if entry is None:
        return False
    if not spec.verify_bytes:
        return True
    try:
        return entry.get("source_sha256") == teacher_cache.hash_file(spec.root / relpath)
    except OSError:
        return False


def _fill_missing(
    missing: list[dict[str, Any]],
    spec: CacheSpec,
    factory: Callable[[], Any],
    *,
    batch_size: int,
    workers: int,
    write_workers: int,
) -> tuple[int, list[dict[str, str]]]:
    """Prepare, label and write every missing entry, streaming in bounded chunks.

    Args:
        missing: Rows that need a teacher call.
        spec: Cache identity.
        factory: Zero-argument callable returning the teacher; called once.
        batch_size: Maximum images per teacher call.
        workers: Threads preparing images.
        write_workers: Threads writing entries.

    Returns:
        The number of entries written and the list of per-image failures.
    """
    teacher = factory()
    failures: list[dict[str, str]] = []
    filled = 0
    chunk = max(1, workers * batch_size * _PREPARE_CHUNK_FACTOR)
    limit = write_workers * _WRITES_IN_FLIGHT
    buckets: dict[tuple[int, int], list[tuple[str, PreparedImage]]] = defaultdict(list)
    with (
        ThreadPoolExecutor(max_workers=workers) as prepare_pool,
        ThreadPoolExecutor(max_workers=write_workers) as write_pool,
    ):
        pending: dict[Future[None], str] = {}
        for start in range(0, len(missing), chunk):
            relpaths = [str(row["sample_id"]) for row in missing[start : start + chunk]]
            submitted = [(relpath, prepare_pool.submit(_prepare_one, relpath, spec)) for relpath in relpaths]
            for relpath, future in submitted:
                try:
                    prepared = future.result()
                except (OSError, ValueError) as error:
                    failures.append(_failure(relpath, error))
                    continue
                shape = (int(prepared.tensor.shape[-2]), int(prepared.tensor.shape[-1]))
                buckets[shape].append((relpath, prepared))
                if len(buckets[shape]) >= batch_size:
                    _label_group(buckets.pop(shape), spec, teacher, write_pool, pending, failures)
                    filled += _settle(pending, limit, failures)
        for group in buckets.values():
            _label_group(group, spec, teacher, write_pool, pending, failures)
            filled += _settle(pending, limit, failures)
        filled += _settle(pending, 0, failures)
    return filled, failures


def _label_group(
    group: list[tuple[str, PreparedImage]],
    spec: CacheSpec,
    teacher: Any,
    write_pool: ThreadPoolExecutor,
    pending: dict[Future[None], str],
    failures: list[dict[str, str]],
) -> None:
    """Run one snapped-shape group through the teacher, halving on CUDA OOM.

    Args:
        group: Relative paths paired with prepared images that share one grid.
        spec: Cache identity.
        teacher: Teacher with a batched ``predict`` method.
        write_pool: Pool that writes entries.
        pending: Writes in flight, keyed by future, mapped to their relative path.
        failures: Per-image failures, appended in place.
    """
    if not group:
        return
    try:
        inverse, valid, _sky = teacher.predict([prepared for _, prepared in group], None, spec.sky_threshold)
    except torch.cuda.OutOfMemoryError:
        if len(group) == 1:
            failures.append(
                _failure(
                    group[0][0],
                    ValueError("One teacher image does not fit GPU memory; lower --teacher-resolution."),
                )
            )
            return
        torch.cuda.empty_cache()
        middle = len(group) // 2
        _label_group(group[:middle], spec, teacher, write_pool, pending, failures)
        _label_group(group[middle:], spec, teacher, write_pool, pending, failures)
        return
    target_dtype = torch.float16 if spec.storage_dtype == "float16" else torch.float32
    for (relpath, prepared), depth, mask in zip(group, inverse, valid, strict=True):
        stored = torch.where(mask, depth, torch.zeros_like(depth)).to(target_dtype).cpu().numpy()
        future = write_pool.submit(_write_one, spec, relpath, stored, prepared.original_wh)
        pending[future] = relpath


def _settle(pending: dict[Future[None], str], limit: int, failures: list[dict[str, str]]) -> int:
    """Wait until at most ``limit`` writes remain in flight, collecting their outcomes.

    Args:
        pending: Writes in flight, keyed by future, mapped to their relative path.
        limit: Number of writes allowed to stay in flight.
        failures: Per-image failures, appended in place.

    Returns:
        The number of entries that were written successfully.
    """
    written = 0
    while len(pending) > limit:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            relpath = pending.pop(future)
            try:
                future.result()
            except (OSError, ValueError) as error:
                failures.append(_failure(relpath, error))
                continue
            written += 1
    return written


def _write_one(spec: CacheSpec, relpath: str, stored: NDArray[Any], original_wh: tuple[int, int]) -> None:
    """Write one entry, re-statting the source so a changed file cannot pass as fresh.

    Args:
        spec: Cache identity.
        relpath: Image path relative to the cache root.
        stored: Inverse depth at the teacher grid, 0 where invalid.
        original_wh: Source image width and height.
    """
    source = spec.root / relpath
    key = spec.key_for(relpath)
    current = source.stat()
    meta: dict[str, Any] = {
        "key": key,
        "source_size": current.st_size,
        "source_mtime_ns": current.st_mtime_ns,
        "original_wh": (int(original_wh[0]), int(original_wh[1])),
    }
    if spec.verify_bytes:
        meta["source_sha256"] = teacher_cache.hash_file(source)
    teacher_cache.write_entry(spec.path_for(key), stored, meta, spec.tmp_dir, dtype=spec.storage_dtype)


def _prepare_one(relpath: str, spec: CacheSpec) -> PreparedImage:
    """Decode and resize one image to the teacher grid, without hashing it.

    Args:
        relpath: Image path relative to the cache root.
        spec: Cache identity supplying the root and teacher resolution.

    Returns:
        The prepared image.
    """
    return prepare_image({"path": relpath}, spec.root, spec.resolution(), verify_hash=False)


def _failure(relpath: str, error: BaseException) -> dict[str, str]:
    """Describe one image that could not be labelled.

    Args:
        relpath: Image path that failed.
        error: The exception that stopped it.

    Returns:
        A ``{"path", "error"}`` mapping.
    """
    return {"path": relpath, "error": f"{type(error).__name__}: {error}"}
