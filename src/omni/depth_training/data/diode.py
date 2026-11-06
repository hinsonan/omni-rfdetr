"""DIODE validation inventory and selection."""

from __future__ import annotations

import json
import re
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

from omni.depth_training.core.storage import extract_stream, safe_path
from omni.depth_training.data.catalog import record_source
from omni.depth_training.data.sources import DATASETS, DIODE, DIODE_INDEX
from omni.depth_training.data.subset import FetchJob, SubsetWriter, sample_rows
from omni.depth_training.data.transfer import download


def diode_archive_rows(path: Path, root: Path) -> list[dict[str, Any]]:
    """Enumerate all native triples; the devkit index omits 159 validation images."""
    entries: dict[str, set[str]] = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            key = str(PurePosixPath(member.name))
            for suffix, role in (("_depth_mask.npy", "valid_mask"), ("_depth.npy", "depth"), (".png", "rgb")):
                if not key.endswith(suffix):
                    continue
                safe_path(root, key)
                if not member.isfile():
                    raise ValueError(f"DIODE asset is not a regular file: {key}")
                prefix = key[: -len(suffix)]
                parts = PurePosixPath(prefix).parts
                if (
                    len(parts) != 5
                    or parts[0] != "val"
                    or parts[1] not in {"indoors", "outdoor"}
                    or not re.fullmatch(r"scene_\d+", parts[2])
                    or not re.fullmatch(r"scan_\d+", parts[3])
                ):
                    raise ValueError(f"Unexpected native DIODE asset path: {key}")
                roles = entries.setdefault(prefix, set())
                if role in roles:
                    raise ValueError(f"Duplicate DIODE archive asset: {key}")
                roles.add(role)
                break
    if not entries or any(roles != {"rgb", "depth", "valid_mask"} for roles in entries.values()):
        raise ValueError("DIODE archive has empty/incomplete RGB/depth/mask triples.")
    return [
        {
            "id": key,
            "image_key": f"diode:{key}",
            "domain": PurePosixPath(key).parts[1],
            "scene": PurePosixPath(key).parts[2],
            "assets": [],
        }
        for key in sorted(entries)
    ]


def fetch_diode(job: FetchJob, writer: SubsetWriter) -> None:
    version, raw = _raw_location()
    index = download(DIODE_INDEX, f"{raw}/{DIODE_INDEX.filename}", writer.budget)
    writer.manifest["sources"].append(index)
    record_source(writer.budget.root, "diode", version, index)
    metadata = json.loads(safe_path(writer.budget.root, index["path"]).read_text())
    rows = _diode_index_rows(metadata)
    indexed_keys = {row["id"] for row in rows}
    archive_record = None
    if job.count is None:
        rows, archive_record = _diode_full_inventory(job, writer, indexed_keys)
    writer.manifest["benchmark"] = _diode_benchmark(job, indexed_keys, rows)
    writer.manifest["samples"] = _diode_samples(job, metadata, rows)
    writer.write()
    needed = _diode_needed(writer.manifest["samples"])
    archive_record = archive_record or download(DIODE, f"{raw}/{DIODE.filename}", writer.budget)
    writer.manifest["sources"].append(archive_record)
    record_source(writer.budget.root, "diode", version, archive_record)
    _extract_diode(writer, archive_record, needed)


def _raw_location() -> tuple[str, str]:
    """Return DIODE's short raw version and relative raw prefix.

    Returns:
        A tuple of the short raw version and the ``raw/diode/<version>`` prefix
        used for downloads and extracted assets.
    """
    spec = DATASETS["diode"]
    version = spec.raw_version or spec.version
    return version, f"raw/diode/{version}"


def _diode_index_rows(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten the devkit index into sample rows.

    Args:
        metadata: Parsed devkit ``val`` document.

    Returns:
        One row per indexed image, ordered by domain, scene, scan and image id.
    """
    rows = []
    for domain, scenes in metadata["val"].items():
        for scene, scans in scenes.items():
            for scan, ids in scans.items():
                for image_id in ids:
                    prefix = f"val/{domain}/{scene}/{scan}/{image_id}"
                    rows.append(
                        {"id": prefix, "image_key": f"diode:{prefix}", "domain": domain, "scene": scene, "assets": []}
                    )
    return rows


def _diode_full_inventory(
    job: FetchJob, writer: SubsetWriter, indexed_keys: set[str]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enumerate the complete archive and check it against the official release.

    Args:
        job: Unused; kept for the shared per-dataset helper signature.
        writer: Subset writer supplying the data root and budget.
        indexed_keys: Image ids the devkit index references, all of which must exist.

    Returns:
        A tuple of:
            rows: Sample rows for all 771 validation images.
            archive_record: Source record for the downloaded archive.

    Raises:
        ValueError: If the archive is not the official 325/446 split or lacks indexed ids.
    """
    _, raw = _raw_location()
    archive_record = download(DIODE, f"{raw}/{DIODE.filename}", writer.budget)
    print("Indexing complete DIODE archive (the devkit index is incomplete).", flush=True)
    rows = diode_archive_rows(safe_path(writer.budget.root, archive_record["path"]), writer.budget.root)
    counts = {domain: sum(row["domain"] == domain for row in rows) for domain in ("indoors", "outdoor")}
    if len(rows) != 771 or counts != {"indoors": 325, "outdoor": 446}:
        raise ValueError("Expected the official 771-image DIODE validation archive (325 indoor, 446 outdoor).")
    if not indexed_keys <= {row["id"] for row in rows}:
        raise ValueError("DIODE devkit references assets absent from the archive.")
    return rows, archive_record


def _diode_benchmark(job: FetchJob, indexed_keys: set[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe the pinned DIODE validation benchmark.

    Args:
        job: Fetch job; ``count`` decides which selection source is recorded.
        indexed_keys: Image ids present in the devkit index.
        rows: Candidate rows, used to count images the index omits.

    Returns:
        The benchmark descriptor stored in the manifest.
    """
    return {
        "name": "DIODE official validation",
        "full_count": 771,
        "units": "meters",
        "domains": {"indoors": 325, "outdoor": 446},
        "devkit_index_count": len(indexed_keys),
        "selection_source": "complete native archive" if job.count is None else "legacy devkit subset index",
        "unindexed_archive_images": len({row["id"] for row in rows} - indexed_keys) if job.count is None else None,
        "validity": "native depth_mask >0; evaluator applies the chosen range; no depth conversion",
    }


def _diode_samples(
    job: FetchJob, metadata: dict[str, Any], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Interleave the domains so a small subset still spans indoors and outdoor.

    Args:
        job: Fetch job supplying ``count``, ``seed`` and ``excluded``.
        metadata: Parsed devkit ``val`` document, whose keys name the domains.
        rows: Candidate rows for the current selection mode.

    Returns:
        The ordered sample rows, truncated to ``count`` when it is set.

    Raises:
        ValueError: If more images are requested than are eligible.
    """
    groups = [
        sample_rows([row for row in rows if row["domain"] == domain], None, job.seed, job.excluded)
        for domain in sorted(metadata["val"])
    ]
    ordered = [group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)]
    if job.count is not None and job.count > len(ordered):
        raise ValueError(f"Requested {job.count} DIODE images, only {len(ordered)} eligible.")
    return ordered if job.count is None else ordered[: job.count]


def _diode_needed(samples: list[dict[str, Any]]) -> dict[str, tuple[dict[str, Any], str]]:
    """Map the archive members of the selected samples to their role.

    Args:
        samples: Selected sample rows.

    Returns:
        Archive member name -> (owning sample, asset role).
    """
    needed = {}
    for sample in samples:
        for suffix, role in ((".png", "rgb"), ("_depth.npy", "depth"), ("_depth_mask.npy", "valid_mask")):
            needed[sample["id"] + suffix] = (sample, role)
    return needed


def _extract_diode(
    writer: SubsetWriter, archive_record: dict[str, Any], needed: dict[str, tuple[dict[str, Any], str]]
) -> None:
    """Stream the selected members out of the archive onto their samples.

    Args:
        writer: Subset writer supplying the data root and budget.
        archive_record: Source record locating the downloaded archive.
        needed: Member name -> (sample, role); matched entries are removed in place.

    Raises:
        ValueError: If a selected member is not a regular file, has no payload,
            or is missing from the archive.
    """
    with tarfile.open(safe_path(writer.budget.root, archive_record["path"]), "r|gz") as archive:
        for member in archive:
            key = str(PurePosixPath(member.name))
            if key not in needed:
                continue
            if not member.isfile():
                raise ValueError(f"Selected DIODE member is not a regular file: {key}")
            sample, role = needed.pop(key)
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"DIODE archive member has no payload: {key}")
            with stream:
                asset = extract_stream(
                    stream,
                    member.size,
                    f"{_raw_location()[1]}/{key}",
                    f"{DIODE.url}#{key}",
                    writer.budget,
                )
            sample["assets"].append({**asset, "role": role})
            if len(sample["assets"]) == 3:
                sample["status"] = "complete"
    if needed:
        raise ValueError(f"DIODE archive lacks {len(needed)} selected files; subset is incomplete.")
