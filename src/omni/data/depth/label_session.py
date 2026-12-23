"""Resumable label session: cache scan, batching, inference and checkpointing."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from omni.core.storage import (
    Budget,
    atomic_json,
    cached_file,
    extract_stream,
    safe_path,
    sha256,
)
from omni.data.depth.label_config import LabelConfig
from omni.data.depth.teacher import PreparedImage, Teacher, prepare_image

#: Upper bound applied before float16 cast so near-foreground inverse depth never overflows to inf.
_FLOAT16_MAX_SAFE = 65000.0


def bytes_per_pixel(storage_dtype: str) -> int:
    """On-disk bytes per labelled pixel: inverse depth plus valid and sky boolean masks.

    Args:
        storage_dtype: On-disk inverse-depth dtype, ``"float32"`` or ``"float16"``.

    Returns:
        Bytes per labelled pixel, counting both boolean masks.

    Raises:
        ValueError: If the dtype is not one of the two supported names.
    """
    if storage_dtype == "float32":
        return 6
    if storage_dtype == "float16":
        return 4
    raise ValueError(f"Unsupported storage dtype {storage_dtype!r}; use 'float32' or 'float16'.")


def shard_of(image_key: str, shards: int) -> int:
    """Stable rank for an image key, uniform regardless of selection order.

    Args:
        image_key: Source image key hashed into the rank.
        shards: Number of ranks; must be at least 1.

    Returns:
        The rank in ``[0, shards)`` that owns the key.

    Raises:
        ValueError: If ``shards`` is less than 1.
    """
    if shards < 1:
        raise ValueError("shards must be at least 1.")
    return int(hashlib.sha256(image_key.encode()).hexdigest(), 16) % shards


def _prepare_row(row: dict[str, Any], root: Path, resolution: int) -> PreparedImage:
    """Prepare a source row's RGB asset, keeping the row for the label record."""
    prepared = prepare_image(row["image"], root, resolution)
    return PreparedImage(row=row, tensor=prepared.tensor, original_wh=prepared.original_wh)


def _save(
    item: PreparedImage,
    inverse: Any,
    valid: Any,
    relative: str,
    source: str,
    dtype: str,
    budget: Budget,
    lock: threading.Lock,
    sky_mask: Any = None,
) -> dict[str, Any]:
    """Encode in background; serialize the short shared budget/receipt critical section.

    Only the extraction and receipt step runs under ``lock``; encoding happens first
    so writer threads do not serialize on it. Invalid pixels are zeroed before the
    npz payload is built. Images with no surviving valid pixels are still written
    and recorded with an explicit skipped status so resume never wedges.

    Args:
        item: Prepared source image; supplies ``row``, ``original_wh`` and the teacher tensor shape.
        inverse: Teacher inverse depth (1/meters, larger is nearer) at tensor resolution.
        valid: Teacher validity mask; sky and otherwise unsupervised pixels are false.
        relative: Target path relative to the budget root.
        source: Provenance string recorded in the receipt.
        dtype: On-disk dtype for inverse depth, ``"float32"`` or ``"float16"``.
        budget: Shared storage budget.
        lock: Serializes the shared budget and receipt writes across writer threads.
        sky_mask: Optional boolean sky mask aligned with ``valid``.

    Returns:
        The manifest record for the sample, as built by ``_label_record``.
    """
    if dtype == "float16":
        inverse = np.where(np.isfinite(inverse), np.clip(inverse, 0.0, _FLOAT16_MAX_SAFE), inverse)
    inverse = inverse.astype(dtype)
    valid = valid & np.isfinite(inverse) & (inverse > 0)
    inverse[~valid] = 0
    payload = io.BytesIO()
    arrays: dict[str, Any] = {
        "inverse_depth": inverse,
        "valid_mask": valid,
        "original_wh": np.array(item.original_wh),
        "teacher_hw": np.array(item.tensor.shape[-2:]),
    }
    if sky_mask is not None:
        arrays["sky_mask"] = np.asarray(sky_mask, dtype=bool)
    np.savez(payload, **arrays)
    payload.seek(0)
    with lock:
        record = extract_stream(payload, payload.getbuffer().nbytes, relative, source, budget)
    return _label_record(item.row, record, inverse, valid, list(item.original_wh), list(item.tensor.shape[-2:]))


def _label_record(
    row: dict[str, Any],
    artifact: dict[str, Any],
    inverse: Any,
    valid: Any,
    original_wh: list[int],
    teacher_hw: list[int],
) -> dict[str, Any]:
    """Derive the index from stored arrays, also recovering completed orphan writes.

    Args:
        row: Source sample row; its ``image`` asset and keys are carried into the record.
        artifact: Receipt of the written pseudo-label npz.
        inverse: Inverse depth (1/meters, larger is nearer) as stored; sets ``label_hw``.
        valid: Validity mask aligned with ``inverse``; statistics use only true pixels.
        original_wh: Source image (W, H), copied into the record unchanged.
        teacher_hw: Teacher tensor (H, W), copied into the record unchanged.

    Returns:
        A manifest record for the sample, ``row`` extended with:
            status: ``"complete"`` when valid pixels exist, or ``"skipped_empty_supervision"``
                when all pixels were sky/invalid.
            label_hw: Stored label (H, W), equal to ``inverse.shape``.
            valid_fraction: Share of stored pixels that carry supervision.
            statistics: ``min``, ``max``, ``std`` and ``near_constant`` over valid inverse depth
                (omitted or empty when skipped).
            assets: The RGB asset from ``row["image"]`` and ``artifact`` as pseudo inverse depth.
    """
    values = inverse[valid].astype(np.float32)
    if not len(values):
        return {
            **row,
            "status": "skipped_empty_supervision",
            "skip_reason": "no_valid_non_sky_supervision",
            "original_wh": original_wh,
            "teacher_hw": teacher_hw,
            "label_hw": list(inverse.shape),
            "valid_fraction": 0.0,
            "assets": [{**row["image"], "role": "rgb"}, {**artifact, "role": "pseudo_inverse_depth"}],
        }
    return {
        **row,
        "status": "complete",
        "original_wh": original_wh,
        "teacher_hw": teacher_hw,
        "label_hw": list(inverse.shape),
        "valid_fraction": float(valid.mean()),
        "statistics": {
            "min": float(values.min()),
            "max": float(values.max()),
            "std": float(values.std()),
            "near_constant": bool(float(np.ptp(values)) < 1e-6),
        },
        "assets": [{**row["image"], "role": "rgb"}, {**artifact, "role": "pseudo_inverse_depth"}],
    }


class LabelSession:
    """One resumable label-generation run over a fixed recipe and selection."""

    def __init__(
        self,
        root: Path,
        config: LabelConfig,
        rows: list[dict[str, Any]],
        device: torch.device,
        precision: str,
        recipe: dict[str, Any],
        manifest: dict[str, Any],
        path: Path,
        base: str,
        source: str,
        budget: Budget,
        lock: threading.Lock,
    ) -> None:
        self.root, self.config, self.rows = root, config, rows
        self.device, self.precision, self.recipe = device, precision, recipe
        self.manifest, self.path, self.base, self.source = manifest, path, base, source
        self.budget, self.lock = budget, lock
        self.records: dict[str, dict[str, Any]] = {}
        self.locations: dict[str, str] = {}
        self.assigned: list[dict[str, Any]] = []
        self.pending: list[dict[str, Any]] = []
        self.writes: deque[Future[dict[str, Any]]] = deque()
        self.buckets: dict[tuple[int, ...], list[PreparedImage]] = defaultdict(list)
        self.completed_since_checkpoint = 0
        self.initially_cached = 0
        self.start = 0.0

    def checkpoint(self) -> None:
        self.manifest["samples"] = [
            self.records.get(row["image_key"], {**row, "status": "pending", "assets": []}) for row in self.rows
        ]
        with self.lock:
            atomic_json(self.path, self.manifest, budget=self.budget)

    def _assigned(self, image_key: str) -> bool:
        """Whether this rank owns the key under the configured shard count."""
        return shard_of(image_key, self.config.shards) == self.config.shard_rank

    def scan_cache(self) -> None:
        self.assigned = [row for row in self.rows if self._assigned(row["image_key"])]
        for row in self.assigned:
            uid = hashlib.sha256(row["image_key"].encode()).hexdigest()
            self.locations[row["image_key"]] = f"{self.base}/labels/{uid}.npz"
            cached = cached_file(safe_path(self.root, self.locations[row["image_key"]]), self.source, self.root)
            if not cached:
                self.pending.append(row)
                continue
            if sha256(safe_path(self.root, row["image"]["path"])) != row["image"]["sha256"]:
                raise ValueError("Source image changed after pseudo-label generation.")
            with np.load(safe_path(self.root, cached["path"]), allow_pickle=False) as arrays:
                inverse, valid = arrays["inverse_depth"], arrays["valid_mask"]
                if (
                    inverse.shape != (self.config.label_size, self.config.label_size)
                    or inverse.dtype != np.dtype(self.config.storage_dtype)
                    or valid.dtype != bool
                    or valid.shape != inverse.shape
                    or not np.isfinite(inverse).all()
                    or (inverse[~valid] != 0).any()
                ):
                    raise ValueError("Cached pseudo-label has unexpected dimensions/types.")
                self.records[row["image_key"]] = _label_record(
                    row, cached, inverse, valid, arrays["original_wh"].tolist(), arrays["teacher_hw"].tolist()
                )

    def collect(self) -> None:
        record = self.writes.popleft().result()
        self.records[record["image_key"]] = record
        self.completed_since_checkpoint += 1
        if self.completed_since_checkpoint < self.config.checkpoint_every:
            return
        self.checkpoint()
        elapsed = time.perf_counter() - self.start
        rate = (len(self.records) - self.initially_cached) / max(elapsed, 1e-9)
        print(
            f"{len(self.records)}/{len(self.assigned)} complete; {rate:.2f} new images/s; {elapsed:.1f}s elapsed",
            flush=True,
        )
        self.completed_since_checkpoint = 0

    def infer(self, teacher: Teacher, writers: ThreadPoolExecutor, batch: list[PreparedImage]) -> None:
        prediction = None
        try:
            prediction = teacher.predict(batch, self.config.label_size, self.config.sky_threshold)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise ValueError(
                    "One teacher image does not fit GPU memory; free GPU memory or lower "
                    "--process-res to another multiple of 14 (for example 392)."
                ) from None
            print(f"CUDA OOM at batch {len(batch)}; retrying independent half batches.", flush=True)
        if prediction is None:
            # Leave the exception scope before retrying, releasing traceback-held GPU tensors.
            torch.cuda.empty_cache()
            middle = len(batch) // 2
            self.infer(teacher, writers, batch[:middle])
            self.infer(teacher, writers, batch[middle:])
            return
        if len(prediction) == 3:
            inverse, valid, sky = prediction
            sky_arrays: Any = sky.numpy()
        else:
            inverse, valid = prediction
            sky_arrays = [None] * len(batch)
        for item, pred_inv, mask, sky_mask in zip(batch, inverse.numpy(), valid.numpy(), sky_arrays, strict=True):
            self.writes.append(
                writers.submit(
                    _save,
                    item,
                    pred_inv,
                    mask,
                    self.locations[item.row["image_key"]],
                    self.source,
                    self.config.storage_dtype,
                    self.budget,
                    self.lock,
                    sky_mask,
                )
            )
            if len(self.writes) >= self.config.prefetch:
                self.collect()

    def run_pending(self, teacher: Teacher) -> None:
        with ThreadPoolExecutor(self.config.workers) as loaders, ThreadPoolExecutor(
            self.config.write_workers
        ) as writers:
            iterator = iter(self.pending)
            reads: deque[Future[PreparedImage]] = deque()
            for row in iterator:
                reads.append(loaders.submit(_prepare_row, row, self.root, self.config.process_res))
                if len(reads) >= self.config.prefetch:
                    break
            while reads:
                item = reads.popleft().result()
                next_row = next(iterator, None)
                if next_row is not None:
                    reads.append(loaders.submit(_prepare_row, next_row, self.root, self.config.process_res))
                shape = tuple(item.tensor.shape)
                self.buckets[shape].append(item)
                if len(self.buckets[shape]) >= self.config.batch_size:
                    self.infer(teacher, writers, self.buckets.pop(shape))
                elif sum(map(len, self.buckets.values())) >= self.config.prefetch:
                    largest = max(self.buckets, key=lambda shape: len(self.buckets[shape]))
                    self.infer(teacher, writers, self.buckets.pop(largest))
            for batch in self.buckets.values():
                self.infer(teacher, writers, batch)
            while self.writes:
                self.collect()

    def run(self) -> None:
        previous = json.loads(self.path.read_text()) if self.path.exists() else None
        if previous is not None and previous.get("recipe") != self.recipe:
            raise ValueError("Existing label manifest has a different recipe; refusing to overwrite.")
        if previous and "teacher" in previous:
            self.manifest["teacher"] = previous["teacher"]
        self.scan_cache()
        self.checkpoint()
        self.initially_cached = len(self.records)
        self.start = time.perf_counter()
        try:
            if self.pending:
                self.budget.check(
                    len(self.pending) * (self.config.label_size**2 * bytes_per_pixel(self.config.storage_dtype) + 4096)
                )
                try:
                    import cv2
                except ImportError as error:
                    raise ValueError(
                        'Install preprocessing dependencies: python -m pip install -e ".[pseudo]"'
                    ) from error
                cv2.setNumThreads(1)
                torch.set_num_threads(1)
                teacher = Teacher(self.device, self.precision)
                self.manifest["teacher"] = teacher.provenance
                self.checkpoint()
                self.run_pending(teacher)
            self.manifest["status"] = "complete"
        except BaseException as error:
            self.manifest["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            elapsed = time.perf_counter() - self.start
            self.manifest["last_run"] = {
                "elapsed_seconds": elapsed,
                "reused_images": self.initially_cached,
                "new_images": len(self.records) - self.initially_cached,
                "batch_size": self.config.batch_size,
                "workers": self.config.workers,
                "write_workers": self.config.write_workers,
                "prefetch": self.config.prefetch,
                "shards": self.config.shards,
                "shard_rank": self.config.shard_rank,
            }
            self.checkpoint()
        if self.config.shards > 1:
            print(
                f"Complete: {len(self.records)} pseudo-labels "
                f"(shard {self.config.shard_rank}/{self.config.shards}) → {self.path}"
            )
        else:
            print(f"Complete: {len(self.records)} pseudo-labels → {self.path}")
        print(f"Elapsed {time.perf_counter() - self.start:.1f}s; source data and held-out benchmarks unchanged.")

    def merge(self, record: dict[str, Any] | None = None) -> None:
        """Publish the final manifest, refusing while any image still lacks a label.

        Args:
            record: Extra ``last_run`` fields describing the fan-out that wrote the parts.

        Raises:
            ValueError: If any selected row has no cached pseudo-label.
        """
        self.scan_cache()
        if self.pending:
            raise ValueError(
                f"{len(self.pending)} of {len(self.assigned)} images still lack labels; "
                "rerun the incomplete rank(s)."
            )
        part_teachers = _collect_part_teachers(self.path.parent)
        if part_teachers:
            merged_teacher = dict(part_teachers[0])
            if len(part_teachers) > 1:
                merged_teacher["shard_provenance"] = part_teachers
            self.manifest["teacher"] = merged_teacher
        self.manifest["status"] = "complete"
        self.manifest["last_run"] = {
            "elapsed_seconds": 0.0,
            "reused_images": len(self.records),
            "new_images": 0,
            **(record or {}),
        }
        self.checkpoint()


def _collect_part_teachers(directory: Path) -> list[dict[str, Any]]:
    """Aggregate teacher provenance dictionaries from sharded ``manifest.part*.json`` files.

    Args:
        directory: Label output directory containing shard manifests.

    Returns:
        List of teacher provenance dicts found in sorted part-manifest order.
    """
    teachers: list[dict[str, Any]] = []
    for part_path in sorted(directory.glob("manifest.part*.json")):
        part = json.loads(part_path.read_text())
        teacher = part.get("teacher")
        if isinstance(teacher, dict):
            teachers.append(teacher)
    return teachers

