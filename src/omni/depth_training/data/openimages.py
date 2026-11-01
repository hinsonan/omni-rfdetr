"""Open Images V7 fetching: RGB images plus the boxable annotation subset.

Only RGB is used for depth supervision; the teacher supplies every depth label.
Boxes and class names are downloaded and subset in the same pass so the corpus is
ready for detector work without a second download, but nothing here joins them
into a collection. The per-image licence is recorded, never filtered.

Reading order: ``fetch_openimages`` selects rows from the image list, resolves the
per-image URLs, then subsets boxes and downloads pixels.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from omni.depth_training.core.storage import safe_path
from omni.depth_training.data.sources import (
    DATASETS,
    OPENIMAGES_BOXES,
    OPENIMAGES_CLASSES,
    OPENIMAGES_HOST,
    Source,
)
from omni.depth_training.data.subset import (
    FetchJob,
    SubsetWriter,
    fetch_images,
    generated_json,
    generated_jsonl,
    sample_rows,
)
from omni.depth_training.data.transfer import download

#: Rotations, in degrees, that leave stored pixels and box coordinates in one frame.
UPRIGHT_DEGREES = 0.0


def fetch_openimages(job: FetchJob, writer: SubsetWriter) -> None:
    """Fetch the selected RGB images plus the boxable annotation subset.

    Args:
        job: Dataset, split, count, seed, role and excluded image keys.
        writer: Manifest writer for this selection.

    Raises:
        ValueError: If the image list yields no eligible rows or a metadata file
            cannot be reused.
        OSError: If a transfer fails.
    """
    images = _download(DATASETS[job.dataset].sources[job.split], writer)
    with safe_path(writer.budget.root, images["path"]).open(newline="") as stream:
        rows = openimages_rows(csv.DictReader(stream), job.split)
    writer.manifest["samples"] = sample_rows(rows, job.count, job.seed, job.excluded)
    writer.manifest["licenses"] = _license_counts(writer.manifest["samples"])
    writer.write()
    for sample in writer.manifest["samples"]:
        sample["url"] = f"{OPENIMAGES_HOST}/{job.split}/{sample['id']}.jpg"
        sample["path"] = f"images/openimages-v7/{job.split}/{sample['id']}.jpg"
    _subset_annotations(writer)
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
    """Download one metadata file and record it in the manifest's sources.

    Args:
        source: Official archive or metadata file to fetch.
        writer: Manifest writer owning the budget and source list.

    Returns:
        The stored-file receipt.
    """
    record = download(source, f"downloads/{source.filename}", writer.budget)
    writer.manifest["sources"].append(record)
    return record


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


def _subset_annotations(writer: SubsetWriter) -> None:
    """Write the selected images' boxes and the class names they use.

    The full box CSV is transient: only rows whose ``ImageID`` was selected reach
    the manifest, mirroring how ``fetch_coco`` subsets COCO annotations.

    Args:
        writer: Manifest writer whose selection is already final.

    Raises:
        ValueError: If an existing subset differs or a metadata file cannot be reused.
    """
    boxes = _download(OPENIMAGES_BOXES, writer)
    classes = _download(OPENIMAGES_CLASSES, writer)
    selected = {sample["id"] for sample in writer.manifest["samples"]}
    with safe_path(writer.budget.root, boxes["path"]).open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["ImageID"] in selected]
    writer.manifest["annotations"].append(
        generated_jsonl(f"{writer.base}/boxes.jsonl", rows, writer.budget)
    )
    writer.manifest["annotations"].append(
        generated_json(
            f"{writer.base}/classes.json",
            _class_map(safe_path(writer.budget.root, classes["path"]), rows),
            writer.budget,
        )
    )


def _class_map(path: Path, rows: list[dict[str, str]]) -> dict[str, str]:
    """Map only the class MIDs this selection actually uses to display names.

    Args:
        path: Downloaded class-description CSV.
        rows: Subset box rows whose ``LabelName`` values are required.

    Returns:
        MID to display name for the used classes, sorted by MID.
    """
    used = {row["LabelName"] for row in rows}
    with path.open(newline="") as stream:
        names = {
            record["LabelName"]: record["DisplayName"]
            for record in csv.DictReader(stream)
            if record["LabelName"] in used
        }
    return dict(sorted(names.items()))
