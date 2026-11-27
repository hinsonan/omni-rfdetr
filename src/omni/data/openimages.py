"""Open Images V7 fetching: RGB images plus the raw boxable annotation files.

Only RGB is used for depth supervision; the teacher supplies every depth label.
The image list, box CSV and class CSV are downloaded once into ``raw/`` so the
detection pipeline can extract its own labels later without a second download.
The per-image licence is recorded, never filtered.

Reading order: ``fetch_openimages`` downloads the metadata, optionally filters
the image list by required classes, resolves the per-image URLs, then downloads
pixels.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from omni.core.storage import safe_path
from omni.data.catalog import record_source
from omni.data.sources import (
    DATASETS,
    OPENIMAGES_BOXES,
    OPENIMAGES_CLASSES,
    OPENIMAGES_HOST,
    Source,
    raw_location,
)
from omni.data.subset import (
    FetchJob,
    SubsetWriter,
    fetch_images,
    sample_rows,
)
from omni.data.transfer import download

#: Rotations, in degrees, that leave stored pixels and box coordinates in one frame.
UPRIGHT_DEGREES = 0.0


def fetch_openimages(job: FetchJob, writer: SubsetWriter) -> None:
    """Fetch the selected RGB images plus the raw annotation files.

    Args:
        job: Dataset, split, count, seed, role, excluded image keys and any
            required class MIDs or display names.
        writer: Manifest writer for this selection.

    Raises:
        ValueError: If the image list yields no eligible rows or a metadata file
            cannot be reused.
        OSError: If a transfer fails.
    """
    images = _download(DATASETS[job.dataset].sources[job.split], writer)
    boxes = _download(OPENIMAGES_BOXES, writer)
    classes = _download(OPENIMAGES_CLASSES, writer)
    with safe_path(writer.budget.root, images["path"]).open(newline="") as stream:
        rows = openimages_rows(csv.DictReader(stream), job.split)
    if job.required_classes:
        rows = _class_filtered_rows(
            rows,
            safe_path(writer.budget.root, boxes["path"]),
            safe_path(writer.budget.root, classes["path"]),
            job.required_classes,
        )
        writer.manifest["selection_filter"] = {"required_classes": sorted(job.required_classes)}
    writer.manifest["samples"] = sample_rows(rows, job.count, job.seed, job.excluded)
    writer.manifest["licenses"] = _license_counts(writer.manifest["samples"])
    writer.write()
    raw = raw_location(job.dataset)[1]
    for sample in writer.manifest["samples"]:
        sample["url"] = f"{OPENIMAGES_HOST}/{job.split}/{sample['id']}.jpg"
        sample["path"] = f"{raw}/{job.split}/{sample['id']}.jpg"
    fetch_images(writer, workers=job.download_workers, checkpoint_every=job.checkpoint_every)


def _is_upright(rotation: str) -> bool:
    """Decide whether stored pixels and box coordinates share one orientation.

    The image list spells rotation as a float string (``0.0``, ``90.0``) and
    leaves it blank when the source carried no EXIF orientation tag. Blank and
    ``nan`` mean "unrotated"; any other angle means the stored JPEG and the
    recorded boxes disagree.

    Args:
        rotation: Raw ``Rotation`` field from the image list.

    Returns:
        True when the row can be used without rotating the pixels.
    """
    value = rotation.strip()
    if not value or value.lower() == "nan":
        return True
    try:
        return float(value) == UPRIGHT_DEGREES
    except ValueError:
        return False


def openimages_rows(records: Iterable[dict[str, str]], split: str) -> list[dict[str, Any]]:
    """Keep upright rows for one split, in image-list order; every licence is kept.

    Args:
        records: Parsed rows of the Open Images image list.
        split: Subset to keep, normally ``"train"``.

    Returns:
        One sample per eligible image, carrying its recorded licence and rotation.
    """
    return [
        {
            "id": record["ImageID"],
            "image_key": f"openimages-v7:{record['ImageID']}",
            "image": {
                "id": record["ImageID"],
                "license": record["License"],
                "original_url": record["OriginalURL"],
                "original_md5": record["OriginalMD5"],
                "original_bytes": int(record["OriginalSize"]),
                "rotation": record["Rotation"],
            },
        }
        for record in records
        if record["Subset"] == split and _is_upright(record["Rotation"])
    ]


def _download(source: Source, writer: SubsetWriter) -> dict[str, Any]:
    """Download one metadata file into ``raw/`` and record it in the catalog.

    Args:
        source: Official archive or metadata file to fetch.
        writer: Manifest writer owning the budget and source list.

    Returns:
        The stored-file receipt.
    """
    version, raw = raw_location("openimages")
    record = download(source, f"{raw}/{source.filename}", writer.budget)
    writer.manifest["sources"].append(record)
    record_source(writer.budget.root, "openimages", version, record)
    return record


def _class_filtered_rows(
    rows: list[dict[str, Any]],
    boxes_path: Path,
    classes_path: Path,
    required: frozenset[str],
) -> list[dict[str, Any]]:
    """Keep image rows whose boxes include a required class MID or display name.

    Args:
        rows: Candidate image rows for the split.
        boxes_path: Downloaded box CSV.
        classes_path: Downloaded class-description CSV.
        required: Class MIDs or display names requested by the job.

    Returns:
        Rows whose image has at least one box of a required class.
    """
    mids = _required_mids(classes_path, required)
    allowed = _image_ids_with_mids(boxes_path, mids)
    return [row for row in rows if row["id"] in allowed]


def _required_mids(path: Path, required: frozenset[str]) -> set[str]:
    """Resolve requested class MIDs or case-insensitive display names to MIDs.

    Args:
        path: Downloaded class-description CSV.
        required: Exact MIDs or case-insensitive display names.

    Returns:
        LabelName MIDs matching at least one requested class.

    Raises:
        ValueError: If any requested class name or MID matches zero entries.
    """
    by_mid: dict[str, str] = {}
    by_name: dict[str, set[str]] = {}
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            mid = record["LabelName"]
            by_mid[mid] = mid
            by_name.setdefault(record["DisplayName"].casefold(), set()).add(mid)
    mids: set[str] = set()
    missing: list[str] = []
    for item in sorted(required):
        matched = False
        if item in by_mid:
            mids.add(by_mid[item])
            matched = True
        if item.casefold() in by_name:
            mids.update(by_name[item.casefold()])
            matched = True
        if not matched:
            missing.append(item)
    if missing:
        raise ValueError(f"Unknown Open Images class(es) in {path.name}: {missing}")
    return mids


def _image_ids_with_mids(path: Path, mids: set[str]) -> set[str]:
    """Collect image ids whose box rows use one of the given class MIDs.

    Args:
        path: Downloaded box CSV.
        mids: LabelName MIDs that qualify an image.

    Returns:
        ImageID values with at least one qualifying box.
    """
    selected = set()
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["LabelName"] in mids:
                selected.add(record["ImageID"])
    return selected


def _license_counts(samples: list[dict[str, Any]]) -> dict[str, int]:
    """Count the selected images per recorded licence URL.

    Args:
        samples: Selected samples produced by ``sample_rows``.

    Returns:
        Licence URL to image count, sorted by licence for a stable manifest.
    """
    counts: dict[str, int] = {}
    for sample in samples:
        license_url = sample["image"]["license"]
        counts[license_url] = counts.get(license_url, 0) + 1
    return dict(sorted(counts.items()))
