"""Per-dataset subset fetching and manifest publication."""

from __future__ import annotations

import hashlib
import json
import tarfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from omni import __version__
from omni.depth_training.core.provenance import code_fingerprint
from omni.depth_training.core.storage import (
    Budget,
    atomic_json,
    cached_file,
    extract_stream,
    safe_path,
    write_lock,
    write_receipt,
)
from omni.depth_training.data.diode import fetch_diode
from omni.depth_training.data.sources import DA2K, DATASETS, GB, Source
from omni.depth_training.data.subset import FetchJob, SubsetWriter, sample_rows
from omni.depth_training.data.transfer import download


def _coco_rows(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve actual source paths, not annotation IDs, for COCO/LVIS sharing."""
    from urllib.parse import urlparse

    from omni.depth_training.data.sources import COCO_HOST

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
                "path": f"images/coco2017/{relative}",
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


def _generated(relative: str, value: Any, budget: Budget) -> dict[str, Any]:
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
    target = safe_path(budget.root, relative)
    if target.exists():
        if json.loads(target.read_text()) != value:
            raise ValueError(f"Existing generated annotations differ; not overwriting: {target}")
        cached = cached_file(target, "generated-subset", budget.root)
        if cached is None:
            raise ValueError(f"Generated annotation has no valid receipt: {target}")
        return cached
    atomic_json(target, value, budget=budget)
    return write_receipt(target, "generated-subset", budget)


def _fetch_images(manifest: dict[str, Any], budget: Budget) -> None:
    """Download the RGB asset of every sample, updating the manifest in place.

    A failing sample is marked ``missing`` with its error before the exception is
    re-raised, so the selected ids stay exactly as requested.

    Args:
        manifest: Manifest whose ``samples`` receive ``assets`` and ``status``.
        budget: Shared transfer and storage budget.

    Raises:
        ValueError: If a download is rejected by the source or budget.
        OSError: If a download fails in transport or on disk.
    """
    for sample in manifest["samples"]:
        try:
            sample["assets"] = [download(Source(sample["url"], ""), sample["path"], budget)]
            sample["status"] = "complete"
        except (ValueError, OSError) as error:
            sample["status"] = "missing"
            sample["error"] = str(error)
            raise  # Keep the exact selected IDs; do not silently replace failures.


def fetch_coco(job: FetchJob, writer: SubsetWriter) -> None:
    source: Source = DATASETS[job.dataset].sources[job.split]
    record = download(source, f"downloads/{source.filename}", writer.budget)
    writer.manifest["sources"].append(record)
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
        _generated(f"{writer.base}/annotations.json", _subset_annotations(metadata, ids), writer.budget)
    )
    if job.dataset == "coco":
        with zipfile.ZipFile(archive) as bundle, bundle.open(
            f"annotations/person_keypoints_{job.split}2017.json"
        ) as stream:
            keypoints: dict[str, Any] = json.load(stream)
        writer.manifest["annotations"].append(
            _generated(f"{writer.base}/person_keypoints.json", _subset_annotations(keypoints, ids), writer.budget)
        )
    _fetch_images(writer.manifest, writer.budget)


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


def fetch_da2k(job: FetchJob, writer: SubsetWriter) -> None:
    record = download(DA2K, f"downloads/{DA2K.filename}", writer.budget)
    writer.manifest["sources"].append(record)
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
            _generated(f"{writer.base}/annotations.json", subset, writer.budget)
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
                        f"datasets/da2k/{sample['id']}",
                        f"{DA2K.url}#{member}",
                        writer.budget,
                    )
                ]
            sample["status"] = "complete"



def fetch_nyuv2(job: FetchJob, writer: SubsetWriter) -> None:
    from omni.depth_training.data.nyuv2 import fetch_nyuv2 as _fetch

    _fetch(job, writer)


def fetch_kitti(job: FetchJob, writer: SubsetWriter) -> None:
    from omni.depth_training.data.kitti import fetch_kitti as _fetch

    _fetch(job, writer)


FETCHERS: dict[str, Callable[[FetchJob, SubsetWriter], None]] = {
    "coco": fetch_coco,
    "lvis": fetch_coco,
    "da2k": fetch_da2k,
    "diode": fetch_diode,
    "nyuv2": fetch_nyuv2,
    "kitti": fetch_kitti,
}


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
    return {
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
            ]
        ),
        "dataset": job.dataset,
        "version": version,
        "split": job.split,
        "role": job.role,
        "seed": job.seed,
        "requested_images": job.count,
        "exclusion_sha256": exclusion_hash,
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


def fetch_one(job: FetchJob, budget: Budget) -> None:
    """Fetch one job into ``manifests/<tag>``, reusing an identical existing recipe."""
    tag = f"{job.dataset}-{job.split}-{job.role}-{'full' if job.count is None else job.count}-seed{job.seed}"
    if job.excluded:
        tag += f"-exclude{_exclusion_digest(job.excluded)[:12]}"
    base = f"manifests/{tag}"
    manifest = _manifest_template(job)
    writer = SubsetWriter(budget.root, base, manifest, budget)
    if writer.path.exists():
        previous = json.loads(writer.path.read_text())
        if previous.get("schema") != 1 or any(
            previous.get(k) != manifest[k]
            for k in ("dataset", "version", "split", "role", "seed", "requested_images", "exclusion_sha256")
        ):
            raise ValueError(f"Existing manifest has another recipe; choose a different root: {writer.path}")
    writer.write()
    try:
        FETCHERS[job.dataset](job, writer)
        writer.complete()
    except (ValueError, OSError, KeyError, zipfile.BadZipFile, tarfile.TarError) as error:
        writer.fail(error)
        raise
    finally:
        writer.write()
    print(f"Complete: {len(manifest['samples'])} images → {writer.path}")


@dataclass(frozen=True)
class FetchConfig:
    root: Path
    jobs: tuple[FetchJob, ...]
    transfer_limit: int
    storage_limit: int
    reserve: int
    accept_terms: bool


def fetch(config: FetchConfig) -> int:
    """Fetch every selected job under one write lock and one shared budget."""
    root = config.root.expanduser().resolve()
    if not config.accept_terms:
        raise ValueError("Review `omni data list` source terms, then pass --accept-terms.")
    root.mkdir(parents=True, exist_ok=True)
    with write_lock(root):
        budget = Budget(root, config.transfer_limit, config.storage_limit, config.reserve)
        for job in config.jobs:
            fetch_one(job, budget)
        print(
            f"Transferred this command: {budget.transferred / GB:.3f} GB; "
            f"root storage: {budget.stored / GB:.3f} GB"
        )
    return 0
