"""Subset job, manifest writer, deterministic row sampling and generated assets."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omni.core.storage import (
    Budget,
    atomic_json,
    atomic_write_bytes,
    cached_file,
    json_bytes,
    safe_path,
    write_receipt,
)
from omni.data.sources import Source
from omni.data.transfer import download


@dataclass(frozen=True)
class FetchJob:
    dataset: str
    split: str
    count: int | None
    seed: int
    role: str
    excluded: frozenset[str]
    download_workers: int = 8
    checkpoint_every: int = 500
    name: str | None = None
    required_classes: frozenset[str] = frozenset()


def selection_tag(job: FetchJob) -> str:
    """Return the deterministic directory name for one fetch job.

    Args:
        job: Fetch job supplying split, role, count, seed, exclusions and an
            optional explicit name.

    Returns:
        The explicit name when set, otherwise a tag of the form
        ``<split>-<role>-<count|full>-seed<seed>[-excl-<8hex>][-cls-<8hex>]``.
    """
    if job.name:
        return job.name
    tag = f"{job.split}-{job.role}-{'full' if job.count is None else job.count}-seed{job.seed}"
    if job.excluded:
        digest = hashlib.sha256("\n".join(sorted(job.excluded)).encode()).hexdigest()
        tag += f"-excl-{digest[:8]}"
    if job.required_classes:
        digest = hashlib.sha256("\n".join(sorted(job.required_classes)).encode()).hexdigest()
        tag += f"-cls-{digest[:8]}"
    return tag


@dataclass
class SubsetWriter:
    root: Path
    base: str
    manifest: dict[str, Any]
    budget: Budget

    @property
    def path(self) -> Path:
        return safe_path(self.root, f"{self.base}/manifest.json")

    def write(self) -> None:
        atomic_json(self.path, self.manifest, budget=self.budget)

    def complete(self) -> None:
        self.manifest["status"] = "complete"
        self.write()

    def fail(self, error: BaseException) -> None:
        self.manifest["error"] = str(error)
        self.write()


def fetch_images(writer: SubsetWriter, *, workers: int = 8, checkpoint_every: int = 500) -> None:
    """Download every sample's RGB asset with a bounded worker pool.

    Downloads are I/O-bound: a worker spends almost all of its time waiting on the
    network. One sample owns one target path, so no two workers write the same
    file, and ``Budget`` is thread-safe, so they can share it. Results are applied
    on the calling thread in submission order, which keeps the manifest identical
    to a sequential run.

    A failing sample is marked ``missing`` with its error before the exception is
    re-raised, so the selected ids stay exactly as requested.

    Args:
        writer: Manifest writer whose samples receive ``assets`` and ``status``.
        workers: Number of concurrent download threads.
        checkpoint_every: Completed samples between manifest checkpoints.

    Raises:
        ValueError: If a setting is not positive, or a download is rejected.
        OSError: If a download fails in transport or on disk.
    """
    if workers <= 0 or checkpoint_every <= 0:
        raise ValueError("workers and checkpoint_every must be positive.")
    samples = writer.manifest["samples"]
    remaining = iter(samples)
    pending: deque[tuple[dict[str, Any], Future[dict[str, Any]]]] = deque()
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while len(pending) < workers * 2:
                sample = next(remaining, None)
                if sample is None:
                    break
                future = pool.submit(
                    download,
                    Source(sample["url"], ""),
                    sample["path"],
                    writer.budget,
                    attempts=5,
                    verbose=False,
                )
                pending.append((sample, future))
            if not pending:
                break
            sample, future = pending.popleft()
            try:
                result = future.result()
            except BaseException as error:
                sample["status"] = "missing"
                sample["error"] = str(error)
                for _, in_flight in pending:
                    in_flight.cancel()
                raise  # Keep the exact selected IDs; do not silently replace failures.
            sample["assets"] = [result]
            sample["status"] = "complete"
            completed += 1
            if completed % checkpoint_every == 0:
                writer.write()
                print(f"Downloaded {completed}/{len(samples)} images", flush=True)


def generated_json(relative: str, value: Any, budget: Budget) -> dict[str, Any]:
    """Write generated annotations, or verify an identical earlier copy.

    Args:
        relative: Target path relative to the data root.
        value: JSON-serializable annotations to publish.
        budget: Shared storage budget.

    Returns:
        The receipt record for the generated file.

    Raises:
        ValueError: If an existing file differs or has no valid receipt.
    """
    return _publish_generated(relative, json_bytes(value, sort_keys=False, allow_nan=True), budget)


def generated_jsonl(relative: str, rows: list[dict[str, Any]], budget: Budget) -> dict[str, Any]:
    """Write one JSON object per line, or verify an identical earlier copy.

    Args:
        relative: Target path relative to the data root.
        rows: JSON-serializable records, one per line.
        budget: Shared storage budget.

    Returns:
        The receipt record for the generated file.

    Raises:
        ValueError: If an existing file differs or has no valid receipt.
    """
    payload = b"".join((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode() for row in rows)
    return _publish_generated(relative, payload, budget)


def _publish_generated(relative: str, payload: bytes, budget: Budget) -> dict[str, Any]:
    """Publish generated bytes once; a differing earlier copy is an error.

    Args:
        relative: Target path relative to the data root.
        payload: Exact bytes to write.
        budget: Shared storage budget, charged for the payload and its receipt.

    Returns:
        The receipt record for the generated file.

    Raises:
        ValueError: If an existing file differs or has no valid receipt.
    """
    target = safe_path(budget.root, relative)
    if target.exists():
        if target.read_bytes() != payload:
            raise ValueError(f"Existing generated annotations differ; not overwriting: {target}")
        cached = cached_file(target, "generated-subset", budget.root)
        if cached is None:
            raise ValueError(f"Generated annotation has no valid receipt: {target}")
        return cached
    budget.check(len(payload))
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(target, payload)
    budget.spend(stored=len(payload))
    return write_receipt(target, "generated-subset", budget)


def sample_rows(
    rows: list[dict[str, Any]], count: int | None, seed: int, excluded: frozenset[str]
) -> list[dict[str, Any]]:
    """Hash-order stable IDs; increasing the limit preserves previous selections."""
    eligible = [row for row in rows if row["image_key"] not in excluded]
    eligible.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['image_key']}".encode()).digest())
    if count is not None and count > len(eligible):
        raise ValueError(f"Requested {count} images but only {len(eligible)} are eligible; no silent substitution.")
    return eligible if count is None else eligible[:count]


