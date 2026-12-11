"""Per-dataset subset fetching and manifest publication."""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from omni import __version__
from omni.core.artifacts import code_fingerprint
from omni.core.storage import (
    Budget,
    extract_stream,
    safe_path,
    selection_lock,
    shared_lock,
)
from omni.data.diode import fetch_diode
from omni.data.downloads import PlanState
from omni.data.expansion import EXPANSION_FETCHERS
from omni.data.openimages import fetch_openimages
from omni.data.sources import DA2K, DATASETS, GB, Source, raw_location, record_source
from omni.data.subset import (
    DownloadContext,
    FetchJob,
    SubsetWriter,
    fetch_images,
    generated_json,
    sample_rows,
    selection_tag,
)
from omni.data.transfer import HostLimiter, HttpClient, download


def fetch(config: FetchConfig) -> int:
    """Fetch every selected job concurrently under a shared root lock and budget.

    Args:
        config: Validated fetch configuration, jobs, concurrency and budget caps.

    Returns:
        ``0`` when all jobs succeed, or ``1`` when ``keep_going`` recorded failures.

    Raises:
        ValueError: If terms are not accepted or concurrency settings are invalid.
    """
    root = config.root.expanduser().resolve()
    if not config.accept_terms:
        raise ValueError("Review `omni data list` source terms, then pass --accept-terms.")
    if config.dataset_workers <= 0 or config.max_host_connections <= 0:
        raise ValueError("dataset_workers and max_host_connections must be positive.")
    root.mkdir(parents=True, exist_ok=True)
    lock = shared_lock(root) if config.take_lock else nullcontext()
    ledger = safe_path(root, "raw/.omni-budget.json") if config.use_ledger else None
    max_pool = max(
        config.max_host_connections,
        min(256, config.dataset_workers * max((job.download_workers for job in config.jobs), default=8)),
    )
    failures = 0
    with lock, HttpClient(max_pool_size=max_pool) as client:
        budget = Budget(root, config.transfer_limit, config.storage_limit, config.reserve, ledger_path=ledger)
        limiter = HostLimiter(config.max_host_connections)
        base_context = DownloadContext(client=client, host_limiter=limiter)
        state = PlanState(root, config.plan_name, config.jobs) if config.plan_name else None
        failures = _run_jobs(config, budget, base_context, state)
        if state is not None:
            state.finish(failed=failures)
        print(
            f"Transferred this command: {budget.transferred / GB:.3f} GB; "
            f"root storage: {budget.stored / GB:.3f} GB"
        )
    return 1 if failures else 0


@dataclass(frozen=True)
class FetchConfig:
    root: Path
    jobs: tuple[FetchJob, ...]
    transfer_limit: int
    storage_limit: int
    reserve: int
    accept_terms: bool
    dataset_workers: int = 1
    max_host_connections: int = 32
    keep_going: bool = False
    take_lock: bool = True
    plan_name: str | None = None
    use_ledger: bool = False


def fetch_one(
    job: FetchJob,
    budget: Budget,
    *,
    context: DownloadContext | None = None,
    state: PlanState | None = None,
) -> None:
    """Fetch one job into ``selections/<dataset>/<tag>``, reusing an identical recipe.

    Args:
        job: Dataset, split, count, seed, role and concurrency settings.
        budget: Shared transfer and storage budget.
        context: Optional shared HTTP client and host limiter.
        state: Optional persistent plan ledger updated as this job progresses.
    """
    tag = selection_tag(job)
    base = f"selections/{job.dataset}/{tag}"
    manifest = _manifest_template(job)
    job_context = _job_context(job, context, state)
    with selection_lock(budget.root, job.dataset, tag):
        writer = SubsetWriter(budget.root, base, manifest, budget, context=job_context)
        if writer.path.exists():
            previous = json.loads(writer.path.read_text())
            empty_classes = _exclusion_digest(frozenset())
            if (
                previous.get("schema") != 1
                or any(
                    previous.get(k) != manifest[k]
                    for k in ("dataset", "version", "split", "role", "seed", "requested_images", "exclusion_sha256")
                )
                or previous.get("required_classes_sha256", empty_classes) != manifest["required_classes_sha256"]
                or previous.get("selection_filter") != manifest.get("selection_filter")
            ):
                raise ValueError(f"Existing manifest has another recipe; choose a different root: {writer.path}")
        if state is not None:
            state.mark_running(job)
        writer.write()
        try:
            FETCHERS[job.dataset](job, writer)
            writer.complete()
        except (ValueError, OSError, KeyError, zipfile.BadZipFile, tarfile.TarError) as error:
            writer.fail(error)
            if state is not None:
                state.mark_failed(job, error)
            raise
        finally:
            writer.write()
        if state is not None:
            state.mark_complete(job, len(manifest["samples"]))
    print(f"Complete: {len(manifest['samples'])} images → {writer.path}")


def _run_jobs(
    config: FetchConfig,
    budget: Budget,
    context: DownloadContext,
    state: PlanState | None,
) -> int:
    """Execute plan jobs sequentially or across a dataset-level thread pool.

    Args:
        config: Fetch configuration carrying jobs, ``dataset_workers`` and ``keep_going``.
        budget: Shared transfer and storage budget.
        context: Shared HTTP client and per-host limiter.
        state: Optional persistent plan ledger.

    Returns:
        Count of failed jobs (nonzero only when ``keep_going`` is true).
    """
    if config.dataset_workers == 1 or len(config.jobs) <= 1:
        failures = 0
        for job in config.jobs:
            try:
                fetch_one(job, budget, context=context, state=state)
            except Exception as error:
                if not config.keep_going:
                    raise
                failures += 1
                print(f"Job failed ({job.dataset}/{selection_tag(job)}): {error}", file=sys.stderr, flush=True)
        return failures
    failures = 0
    max_workers = min(config.dataset_workers, len(config.jobs))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(fetch_one, job, budget, context=context, state=state): job for job in config.jobs}
        for future in as_completed(future_map):
            job = future_map[future]
            try:
                future.result()
            except Exception as error:
                if not config.keep_going:
                    for pending in future_map:
                        pending.cancel()
                    raise
                failures += 1
                print(f"Job failed ({job.dataset}/{selection_tag(job)}): {error}", file=sys.stderr, flush=True)
    return failures


def _job_context(
    job: FetchJob,
    base: DownloadContext | None,
    state: PlanState | None,
) -> DownloadContext | None:
    """Attach a per-job progress callback to ``base`` when a plan ledger is active.

    Args:
        job: Fetch job being executed.
        base: Shared transport context, if any.
        state: Optional persistent plan ledger.

    Returns:
        A ``DownloadContext`` with ``on_progress`` wired to ``state``, or ``base``.
    """
    if state is None:
        return base
    return DownloadContext(
        client=base.client if base is not None else None,
        host_limiter=base.host_limiter if base is not None else None,
        attempts=base.attempts if base is not None else 5,
        on_progress=lambda done, total: state.mark_progress(job, done, total),
    )


def fetch_coco(job: FetchJob, writer: SubsetWriter) -> None:
    source: Source = DATASETS[job.dataset].sources[job.split]
    version, raw = raw_location(job.dataset)
    record = download(source, f"{raw}/{source.filename}", writer.budget)
    writer.manifest["sources"].append(record)
    record_source(writer.budget.root, job.dataset, version, record)
    archive = safe_path(writer.budget.root, record["path"])
    member = (
        f"annotations/instances_{job.split}2017.json"
        if job.dataset == "coco"
        else f"lvis_v1_{job.split}.json"
    )
    with zipfile.ZipFile(archive) as bundle, bundle.open(member) as stream:
        metadata: dict[str, Any] = json.load(stream)
    writer.manifest["samples"] = sample_rows(_coco_rows(metadata), job.count, job.seed, job.excluded)
    writer.write()
    ids = {row["id"] for row in writer.manifest["samples"]}
    writer.manifest["annotations"].append(
        generated_json(f"{writer.base}/annotations.json", _subset_annotations(metadata, ids), writer.budget)
    )
    if job.dataset == "coco":
        with zipfile.ZipFile(archive) as bundle, bundle.open(
            f"annotations/person_keypoints_{job.split}2017.json"
        ) as stream:
            keypoints: dict[str, Any] = json.load(stream)
        writer.manifest["annotations"].append(
            generated_json(f"{writer.base}/person_keypoints.json", _subset_annotations(keypoints, ids), writer.budget)
        )
    fetch_images(writer, workers=job.download_workers, checkpoint_every=job.checkpoint_every)


def fetch_da2k(job: FetchJob, writer: SubsetWriter) -> None:
    version, raw = raw_location("da2k")
    record = download(DA2K, f"{raw}/{DA2K.filename}", writer.budget)
    writer.manifest["sources"].append(record)
    record_source(writer.budget.root, "da2k", version, record)
    with zipfile.ZipFile(safe_path(writer.budget.root, record["path"])) as archive:
        names = archive.namelist()
        annotations = [name for name in names if PurePosixPath(name).name == "annotations.json"]
        if len(annotations) != 1:
            raise ValueError("Expected exactly one DA-2K annotations.json.")
        with archive.open(annotations[0]) as stream:
            metadata = json.load(stream)
        prefix = PurePosixPath(annotations[0]).parent
        rows = [{"id": key, "image_key": f"da2k:{key}"} for key in metadata]
        writer.manifest["samples"] = sample_rows(rows, job.count, job.seed, job.excluded)
        writer.write()
        subset = {row["id"]: metadata[row["id"]] for row in writer.manifest["samples"]}
        writer.manifest["annotations"].append(
            generated_json(f"{writer.base}/annotations.json", subset, writer.budget)
        )
        for sample in writer.manifest["samples"]:
            member = str(prefix / sample["id"])
            safe_path(writer.budget.root, member)  # Validate untrusted annotation/archive paths.
            info = _zip_member(archive, member)
            sample["archive_member"] = info.filename
            if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("DA-2K image is not a regular archive member.")
            with archive.open(info) as stream:
                sample["assets"] = [
                    extract_stream(
                        stream,
                        info.file_size,
                        f"{raw}/{sample['id']}",
                        f"{DA2K.url}#{member}",
                        writer.budget,
                    )
                ]
            sample["status"] = "complete"


def fetch_nyuv2(job: FetchJob, writer: SubsetWriter) -> None:
    from omni.data.nyuv2 import fetch_nyuv2 as _fetch

    _fetch(job, writer)


def fetch_kitti(job: FetchJob, writer: SubsetWriter) -> None:
    from omni.data.kitti import fetch_kitti as _fetch

    _fetch(job, writer)


FETCHERS: dict[str, Callable[[FetchJob, SubsetWriter], None]] = {
    "coco": fetch_coco,
    "lvis": fetch_coco,
    "da2k": fetch_da2k,
    "diode": fetch_diode,
    "nyuv2": fetch_nyuv2,
    "kitti": fetch_kitti,
    "openimages": fetch_openimages,
    **EXPANSION_FETCHERS,
}


def _coco_rows(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve actual source paths, not annotation IDs, for COCO/LVIS sharing."""
    from urllib.parse import urlparse

    from omni.data.sources import COCO_HOST

    rows = []
    for image in metadata["images"]:
        parsed = urlparse(image["coco_url"])
        if parsed.hostname != "images.cocodataset.org":
            raise ValueError(f"Unexpected COCO image source: {image['coco_url']}")
        relative = parsed.path.lstrip("/")
        if len(PurePosixPath(relative).parts) != 2 or PurePosixPath(relative).parts[0] not in {
            "train2017",
            "val2017",
            "test2017",
        }:
            raise ValueError(f"Unexpected COCO image path: {relative}")
        rows.append(
            {
                "id": image["id"],
                "image_key": f"coco2017:{relative}",
                "image": image,
                "url": f"{COCO_HOST}/{relative}",
                "path": f"raw/coco/2017/{relative}",
            }
        )
    return rows


def _subset_annotations(metadata: dict[str, Any], ids: set[int]) -> dict[str, Any]:
    """Preserve category IDs, licenses and LVIS federated image metadata.

    Args:
        metadata: Full COCO/LVIS annotations object; its other top-level keys are kept as-is.
        ids: Image ids to keep; an annotation is kept when its ``image_id`` is in this set.

    Returns:
        A shallow copy of ``metadata`` holding only the selected ``images`` and
        ``annotations``, with categories, licenses and federated metadata untouched.
    """
    return {
        **metadata,
        "images": [row for row in metadata["images"] if row["id"] in ids],
        "annotations": [row for row in metadata["annotations"] if row["image_id"] in ids],
    }


def _zip_member(archive: zipfile.ZipFile, name: str) -> zipfile.ZipInfo:
    """Resolve exact names first, then unambiguously recover unflagged UTF-8 bytes.

    Args:
        archive: Open archive that holds the member.
        name: Member path as written in the manifest, before encoding repair.

    Returns:
        The matching ``ZipInfo``. For a recovered name its ``filename`` stays in
        cp437 form, so callers must open the returned object rather than ``name``.

    Raises:
        ValueError: If no unflagged member decodes to ``name``, or more than one does.
    """
    try:
        return archive.getinfo(name)
    except KeyError:
        matches = []
        for info in archive.infolist():
            if info.flag_bits & 0x800:
                continue
            try:
                recovered = info.filename.encode("cp437").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
            if recovered == name:
                matches.append(info)
        if len(matches) != 1:
            raise ValueError(f"ZIP member {name!r} is missing or has ambiguous filename encoding.") from None
        return matches[0]


def _exclusion_digest(excluded: frozenset[str]) -> str:
    """Stable digest of the excluded image keys, recorded in the manifest."""
    return hashlib.sha256("\n".join(sorted(excluded)).encode()).hexdigest()


def _manifest_template(job: FetchJob) -> dict[str, Any]:
    """Build the manifest skeleton recorded before any asset is fetched.

    Args:
        job: Fetch job supplying dataset, split, role, seed, count and exclusions.

    Returns:
        A manifest with provenance fields filled in and empty sample/source lists.
    """
    exclusion_hash = _exclusion_digest(job.excluded)
    version = (
        "eigen-benchmark-652-improved-b017a816"
        if job.dataset == "kitti" and job.split == "eigen_benchmark"
        else DATASETS[job.dataset].version
    )
    manifest = {
        "schema": 1,
        "downloader_version": __version__,
        "downloader_sha256": code_fingerprint(
            [
                Path(__file__).with_name("sources.py"),
                Path(__file__).with_name("transfer.py"),
                Path(__file__).with_name("fetch.py"),
                Path(__file__).with_name("subset.py"),
                Path(__file__).with_name("diode.py"),
                Path(__file__).with_name("nyuv2.py"),
                Path(__file__).with_name("kitti.py"),
                Path(__file__).with_name("openimages.py"),
            ]
        ),
        "dataset": job.dataset,
        "version": version,
        "split": job.split,
        "role": job.role,
        "seed": job.seed,
        "requested_images": job.count,
        "exclusion_sha256": exclusion_hash,
        "required_classes_sha256": _exclusion_digest(job.required_classes),
        "terms": DATASETS[job.dataset].terms,
        "license_note": DATASETS[job.dataset].license_note,
        "license_acknowledged": True,
        "sampling": "sha256-image-key" if job.dataset != "diode" else "sha256-with-domain-interleave",
        "status": "incomplete",
        "samples": [],
        "sources": [],
        "annotations": [],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if job.required_classes:
        manifest["selection_filter"] = {"required_classes": sorted(job.required_classes)}
    return manifest
