"""Subset job, manifest writer, deterministic row sampling and generated assets."""

from __future__ import annotations

import hashlib
import json
import tarfile
import zipfile
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omni.core.storage import (
    Budget,
    atomic_json,
    atomic_write_bytes,
    cached_file,
    extract_stream,
    file_record,
    json_bytes,
    safe_path,
    write_receipt,
)
from omni.data.sources import Source
from omni.data.transfer import HostLimiter, HttpClient, download


@dataclass(frozen=True)
class DownloadContext:
    """Shared transport objects and callbacks passed to parallel dataset fetchers."""

    client: HttpClient | None = None
    host_limiter: HostLimiter | None = None
    attempts: int = 5
    on_progress: Callable[[int, int], None] | None = None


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
    max_per_group: int | None = None
    options: tuple[tuple[str, str], ...] = ()

    def option(self, key: str, default: str | None = None) -> str | None:
        """Return one optional string setting from ``options``."""
        for name, value in self.options:
            if name == key:
                return value
        return default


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
    context: DownloadContext | None = None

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


def fetch_images(
    writer: SubsetWriter,
    *,
    workers: int = 8,
    checkpoint_every: int = 500,
    attempts: int | None = None,
) -> None:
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
        attempts: Optional retry count override; defaults to context attempts or 5.

    Raises:
        ValueError: If a setting is not positive, or a download is rejected.
        OSError: If a download fails in transport or on disk.
    """
    if workers <= 0 or checkpoint_every <= 0:
        raise ValueError("workers and checkpoint_every must be positive.")
    ctx = writer.context
    retries = attempts if attempts is not None else (ctx.attempts if ctx is not None else 5)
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
                future = pool.submit(_download_sample, sample, writer.budget, retries, ctx)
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
                if ctx is not None and ctx.on_progress is not None:
                    ctx.on_progress(completed, len(samples))
                print(f"Downloaded {completed}/{len(samples)} images", flush=True)
    if ctx is not None and ctx.on_progress is not None:
        ctx.on_progress(completed, len(samples))


def _download_sample(
    sample: Mapping[str, Any],
    budget: Budget,
    attempts: int,
    ctx: DownloadContext | None,
) -> dict[str, Any]:
    """Download one sample's RGB file using the shared client and host limiter when present.

    Args:
        sample: Sample dict providing ``url``, ``path`` and optional ``headers``.
        budget: Shared transfer and storage budget.
        attempts: Maximum transport attempts.
        ctx: Optional shared transport context.

    Returns:
        The stored-file receipt.
    """
    kwargs: dict[str, Any] = {"attempts": attempts, "verbose": False}
    if ctx is not None:
        if ctx.client is not None:
            kwargs["client"] = ctx.client
        if ctx.host_limiter is not None:
            kwargs["host_limiter"] = ctx.host_limiter
    if sample.get("headers"):
        kwargs["headers"] = sample["headers"]
    return download(Source(sample["url"], ""), sample["path"], budget, **kwargs)


def fetch_archives(
    writer: SubsetWriter,
    archives: list[tuple[Source, str, list[tuple[dict[str, Any], str]]]],
    *,
    workers: int = 4,
    checkpoint_every: int = 100,
) -> list[dict[str, Any]]:
    """Download multiple archives in parallel and extract only selected members.

    Each entry in ``archives`` names ``(source, archive_relative_path, members)``,
    where ``members`` maps each selected sample row to its member path inside the
    archive (ZIP or TAR). Downloads and extractions run concurrently across
    archives; manifest updates are applied on the calling thread in submission
    order so the resulting manifest is deterministic.

    Args:
        writer: Manifest writer receiving per-sample receipts and checkpoints.
        archives: Archive download and member-extraction specifications.
        workers: Number of concurrent archive worker threads.
        checkpoint_every: Completed samples between manifest checkpoints.

    Returns:
        Source receipts for every downloaded archive.

    Raises:
        ValueError: If ``workers`` or ``checkpoint_every`` is not positive, or an
            expected member is absent from an archive.
        OSError: If a transfer or extraction fails.
    """
    if workers <= 0 or checkpoint_every <= 0:
        raise ValueError("workers and checkpoint_every must be positive.")
    ctx = writer.context
    retries = ctx.attempts if ctx is not None else 3
    total_samples = sum(len(members) for _, _, members in archives)
    completed = 0
    archive_records: list[dict[str, Any]] = []
    pending: deque[
        tuple[list[tuple[dict[str, Any], str]], Future[tuple[dict[str, Any], list[dict[str, Any]]]]]
    ] = deque()
    remaining = iter(archives)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while len(pending) < workers * 2:
                item = next(remaining, None)
                if item is None:
                    break
                source, archive_rel, members = item
                future = pool.submit(_fetch_one_archive, source, archive_rel, members, writer.budget, retries, ctx)
                pending.append((members, future))
            if not pending:
                break
            members, future = pending.popleft()
            try:
                source_record, sample_records = future.result()
            except BaseException as error:
                for sample, _ in members:
                    sample["status"] = "missing"
                    sample["error"] = str(error)
                for _, in_flight in pending:
                    in_flight.cancel()
                raise
            archive_records.append(source_record)
            for (sample, _), receipt in zip(members, sample_records, strict=True):
                sample["assets"] = [receipt]
                sample["status"] = "complete"
                completed += 1
                if completed % checkpoint_every == 0:
                    writer.write()
                    if ctx is not None and ctx.on_progress is not None:
                        ctx.on_progress(completed, total_samples)
    if ctx is not None and ctx.on_progress is not None:
        ctx.on_progress(completed, total_samples)
    return archive_records


def _fetch_one_archive(
    source: Source,
    archive_rel: str,
    members: list[tuple[dict[str, Any], str]],
    budget: Budget,
    attempts: int,
    ctx: DownloadContext | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Download one ZIP or TAR archive and extract its selected members.

    Args:
        source: Archive source URL and optional digests.
        archive_rel: Relative path for storing the downloaded archive.
        members: ``(sample, member_name)`` pairs to extract.
        budget: Shared transfer and storage budget.
        attempts: Maximum transport attempts.
        ctx: Optional shared transport context.

    Returns:
        ``(archive_receipt, member_receipts)``.

    Raises:
        ValueError: If an archive format is unsupported or a member is missing.
    """
    kwargs: dict[str, Any] = {"attempts": attempts, "verbose": False}
    if ctx is not None:
        if ctx.client is not None:
            kwargs["client"] = ctx.client
        if ctx.host_limiter is not None:
            kwargs["host_limiter"] = ctx.host_limiter
    record = download(source, archive_rel, budget, **kwargs)
    archive_path = safe_path(budget.root, record["path"])
    receipts: list[dict[str, Any]] = []
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as bundle:
            for sample, member_name in members:
                info = bundle.getinfo(member_name)
                with bundle.open(info) as stream:
                    receipts.append(
                        extract_stream(stream, info.file_size, sample["path"], f"{source.url}#{member_name}", budget)
                    )
        return record, receipts
    with tarfile.open(archive_path) as bundle:
        index = {item.name.lstrip("./"): item for item in bundle.getmembers() if item.isfile()}
        for sample, member_name in members:
            key = member_name.lstrip("./")
            if key not in index:
                raise ValueError(f"Archive {archive_rel} is missing expected member: {member_name}")
            info_tar = index[key]
            extracted = bundle.extractfile(info_tar)
            if extracted is None:
                raise ValueError(f"Cannot read archive member {member_name} from {archive_rel}")
            with extracted:
                receipts.append(
                    extract_stream(extracted, info_tar.size, sample["path"], f"{source.url}#{member_name}", budget)
                )
    return record, receipts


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


def sample_grouped_rows(
    rows: list[dict[str, Any]],
    count: int | None,
    seed: int,
    excluded: frozenset[str],
    *,
    group_key: str = "group_id",
    max_per_group: int | None = None,
) -> list[dict[str, Any]]:
    """Hash-order stable IDs with an optional cap per scene or sequence group.

    Args:
        rows: Candidate sample rows containing ``image_key`` and optionally ``group_key``.
        count: Desired sample count, or ``None`` for all eligible rows after capping.
        seed: Deterministic hash seed.
        excluded: Image keys to drop before sampling.
        group_key: Row key identifying the scene or sequence group.
        max_per_group: Maximum samples retained per group, or ``None`` for uncapped.

    Returns:
        Selected rows in deterministic hash order.

    Raises:
        ValueError: If ``max_per_group`` is non-positive or fewer than ``count`` rows remain.
    """
    if max_per_group is not None and max_per_group <= 0:
        raise ValueError("max_per_group must be positive.")
    eligible = [row for row in rows if row["image_key"] not in excluded]
    eligible.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['image_key']}".encode()).digest())
    if max_per_group is not None:
        counts: dict[str, int] = {}
        capped: list[dict[str, Any]] = []
        for row in eligible:
            group = str(row.get(group_key) or "")
            if group:
                seen = counts.get(group, 0)
                if seen >= max_per_group:
                    continue
                counts[group] = seen + 1
            capped.append(row)
        eligible = capped
    if count is not None and count > len(eligible):
        raise ValueError(
            f"Requested {count} images but only {len(eligible)} are eligible after group capping; "
            "no silent substitution."
        )
    return eligible if count is None else eligible[:count]


#: Manifest status for an image the teacher found entirely sky/invalid.
SKIPPED_SUPERVISION = "skipped_empty_supervision"


def read_manifest(root: Path, path: Path, *, allow_skipped: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a completed manifest and its integrity record.

    Every input manifest must live under the data root so the relative asset
    paths it records stay meaningful.

    Args:
        root: Data root that must contain ``path``.
        path: Manifest file to read.
        allow_skipped: Accept ``skipped_empty_supervision`` samples, which depth
            labelling writes when the teacher finds no valid non-sky pixels. Such
            samples still have to be excluded from rows by the caller.

    Returns:
        A tuple of the parsed manifest and its on-disk record.

    Raises:
        ValueError: If the manifest is outside ``root``, is not a complete
            schema-1 manifest, has no samples, or holds a disallowed status.
    """
    path = path.expanduser().resolve()
    if not path.is_relative_to(root):
        raise ValueError("All input manifests must be inside --root.")
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema") != 1 or manifest.get("status") != "complete":
        raise ValueError(f"Expected a complete schema-1 manifest: {path}")
    allowed = {"complete", SKIPPED_SUPERVISION} if allow_skipped else {"complete"}
    if not manifest.get("samples") or any(s.get("status") not in allowed for s in manifest["samples"]):
        raise ValueError(f"Empty/incomplete source samples: {path}")
    return manifest, file_record(root, path)



