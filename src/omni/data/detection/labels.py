"""Extract per-selection detection boxes from raw Open Images or COCO annotations.

Labels are derived once per selection and published under
``labels/detection/<dataset>-<version>-<selection>/``. Open Images boxes are
subset from the downloaded box CSV to the selected ImageIDs; COCO instances are
read from the selection's generated ``annotations.json``. Both normalize to one
row shape so the dataset builder never branches on the source again.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omni.core.storage import Budget, verify_record
from omni.data.detection.taxonomy import DEFAULT_SYNONYMS, canonical_name
from omni.data.sources import OPENIMAGES_BOXES, OPENIMAGES_CLASSES
from omni.data.subset import generated_json, generated_jsonl, read_manifest


@dataclass(frozen=True)
class DetectionConfig:
    """Fully resolved ``omni data prepare --kind detection`` flags."""

    root: Path
    name: str
    protocol: str
    base_manifest: Path
    novel_manifest: Path | None
    class_split: Path | None = None
    min_instances: int = 20
    shots: int = 5
    episodes: int | None = None
    seed: int = 42
    dry_run: bool = False
    val_manifest: Path | None = None
    val_fraction: float | None = None
    storage: str = "symlink"
    held_out: Path | None = None



def detection_labels(
    root: Path,
    selection_manifest: Path,
    budget: Budget | None = None,
    *,
    write: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract one selection's normalized detection boxes and class counts.

    Args:
        root: Data root holding the selection and raw annotation files.
        selection_manifest: Completed selection ``manifest.json`` to label.
        budget: Shared storage budget for generated files.
        write: Publish ``boxes.jsonl`` and ``classes.json`` when true; a dry
            run passes false to build the same rows without writing.

    Returns:
        A tuple of:
            rows: Normalized box rows, sorted by image, class and position.
            classes: The schema-1 classes document with names, source ids and
                per-class box counts.

    Raises:
        ValueError: If the selection is incomplete, names an unsupported
            dataset, or references a missing raw annotation file.
    """
    manifest, _ = read_manifest(root, selection_manifest)
    dataset = manifest["dataset"]
    if dataset == "openimages":
        rows, classes = _openimages_labels(root, manifest)
    elif dataset == "coco":
        rows, classes = _coco_labels(root, manifest)
    else:
        raise ValueError(f"Detection labels support COCO and Open Images selections, not {dataset!r}.")
    if write:
        if budget is None:
            raise ValueError("budget is required when write=True.")
        relative = detection_label_set(selection_manifest)
        generated_jsonl(f"{relative}/boxes.jsonl", rows, budget)
        generated_json(f"{relative}/classes.json", classes, budget)
    return rows, classes


def detection_label_set(selection_manifest: Path) -> str:
    """Return the relative ``labels/detection`` directory for one selection.

    Args:
        selection_manifest: Selection ``manifest.json`` the labels belong to.

    Returns:
        The relative directory holding ``boxes.jsonl`` and ``classes.json``.
    """
    path = selection_manifest.expanduser().resolve()
    manifest: dict[str, Any] = json.loads(path.read_text())
    return f"labels/detection/{_selection_name(path, manifest)}"


def _selection_name(selection_manifest: Path, manifest: dict[str, Any]) -> str:
    """Build the readable label directory name for one selection.

    Args:
        selection_manifest: Selection ``manifest.json`` path.
        manifest: Parsed selection manifest supplying dataset and version.

    Returns:
        ``<dataset>-<version>-<selection-directory-name>``.
    """
    return f"{manifest['dataset']}-{manifest['version']}-{selection_manifest.parent.name}"


def _openimages_labels(
    root: Path, manifest: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Subset an Open Images box CSV to the selection and normalize its rows.

    Args:
        root: Data root holding the raw CSVs.
        manifest: Parsed Open Images selection manifest.

    Returns:
        Normalized box rows and their classes document.

    Raises:
        ValueError: If a raw CSV is missing, empty, or names an unknown label.
    """
    boxes_path = verify_record(root, _source_record(manifest, OPENIMAGES_BOXES.filename), {})
    classes_path = verify_record(root, _source_record(manifest, OPENIMAGES_CLASSES.filename), {})
    class_names = _class_map(classes_path)
    selected = {str(sample["id"]) for sample in manifest["samples"]}
    rows = _subset_boxes(boxes_path, selected, class_names)
    return rows, _classes_document(rows)


def _coco_labels(
    root: Path, manifest: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize a COCO selection's instances to the Open Images row shape.

    Args:
        root: Data root holding the generated COCO annotations.
        manifest: Parsed COCO selection manifest.

    Returns:
        Normalized box rows and their classes document.

    Raises:
        ValueError: If the annotation asset is missing or an image has no
            usable geometry.
    """
    path = verify_record(root, _annotation_record(manifest, "annotations.json"), {})
    document: dict[str, Any] = json.loads(path.read_text())
    categories = {category["id"]: category["name"] for category in document["categories"]}
    images = {image["id"]: image for image in document["images"]}
    selected = {str(sample["id"]) for sample in manifest["samples"]}
    rows: list[dict[str, Any]] = []
    for annotation in document["annotations"]:
        image_id = str(annotation["image_id"])
        if image_id not in selected:
            continue
        image = images[annotation["image_id"]]
        width, height = int(image["width"]), int(image["height"])
        if width <= 0 or height <= 0:
            raise ValueError(f"COCO annotation names an image with no usable geometry: {image_id}")
        x, y, box_w, box_h = (float(value) for value in annotation["bbox"])
        name = categories[annotation["category_id"]]
        rows.append(
            {
                "ImageID": image_id,
                "LabelName": str(annotation["category_id"]),
                "class_name": name,
                "canonical_name": canonical_name(name, DEFAULT_SYNONYMS),
                "Confidence": 1.0,
                "XMin": x / width,
                "XMax": (x + box_w) / width,
                "YMin": y / height,
                "YMax": (y + box_h) / height,
                "IsOccluded": False,
                "IsTruncated": False,
                "IsGroupOf": bool(annotation.get("iscrowd", 0)),
                "IsDepiction": False,
                "IsInside": False,
                "source_annotation": annotation,
            }
        )
    rows.sort(key=lambda row: (row["ImageID"], row["LabelName"], row["XMin"], row["YMin"]))
    return rows, _classes_document(rows)


def _source_record(manifest: dict[str, Any], filename: str) -> dict[str, Any]:
    """Find the single recorded raw source with one file name.

    Args:
        manifest: Parsed selection manifest with a ``sources`` list.
        filename: Expected file name, such as the Open Images box CSV.

    Returns:
        The matching source receipt.

    Raises:
        ValueError: If no source or more than one source matches.
    """
    matches = [record for record in manifest["sources"] if Path(record["path"]).name == filename]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {filename} source in the selection manifest.")
    record: dict[str, Any] = matches[0]
    return record


def _annotation_record(manifest: dict[str, Any], filename: str) -> dict[str, Any]:
    """Find the single recorded annotation asset with one file name.

    Args:
        manifest: Parsed selection manifest with an ``annotations`` list.
        filename: Expected file name, such as ``annotations.json``.

    Returns:
        The matching annotation receipt.

    Raises:
        ValueError: If no annotation or more than one annotation matches.
    """
    matches = [record for record in manifest["annotations"] if Path(record["path"]).name == filename]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {filename} annotation in the selection manifest.")
    record: dict[str, Any] = matches[0]
    return record


def _class_map(path: Path) -> dict[str, str]:
    """Read the Open Images class-description CSV as MID to display name.

    Args:
        path: Verified class-description CSV.

    Returns:
        LabelName MID to display name.

    Raises:
        ValueError: If the CSV names no classes.
    """
    mapping: dict[str, str] = {}
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            mapping[record["LabelName"]] = record["DisplayName"]
    if not mapping:
        raise ValueError(f"Open Images class descriptions are empty: {path}")
    return mapping


def _subset_boxes(
    path: Path, selected: set[str], class_names: dict[str, str]
) -> list[dict[str, Any]]:
    """Keep box rows for selected images and normalize their fields.

    Args:
        path: Verified Open Images box CSV.
        selected: ImageIDs present in the selection.
        class_names: LabelName MID to display name.

    Returns:
        Normalized rows sorted by image, label and position.

    Raises:
        ValueError: If a box names a label absent from the class descriptions.
    """
    rows: list[dict[str, Any]] = []
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            if record["ImageID"] not in selected:
                continue
            label = record["LabelName"]
            if label not in class_names:
                raise ValueError(f"Box label {label!r} is missing from the class descriptions.")
            name = class_names[label]
            rows.append(
                {
                    "ImageID": record["ImageID"],
                    "LabelName": label,
                    "class_name": name,
                    "canonical_name": canonical_name(name, DEFAULT_SYNONYMS),
                    "Confidence": float(record["Confidence"]),
                    "XMin": float(record["XMin"]),
                    "XMax": float(record["XMax"]),
                    "YMin": float(record["YMin"]),
                    "YMax": float(record["YMax"]),
                    "IsOccluded": _flag(record["IsOccluded"]),
                    "IsTruncated": _flag(record["IsTruncated"]),
                    "IsGroupOf": _flag(record["IsGroupOf"]),
                    "IsDepiction": _flag(record["IsDepiction"]),
                    "IsInside": _flag(record["IsInside"]),
                }
            )
    rows.sort(key=lambda row: (row["ImageID"], row["LabelName"], row["XMin"], row["YMin"]))
    return rows


def _flag(value: str) -> bool:
    """Read an Open Images boolean column written as ``0`` or ``1``.

    Args:
        value: Raw CSV field.

    Returns:
        True for any value other than empty, ``0`` or ``false``.
    """
    return value.strip().casefold() not in {"", "0", "false"}


def _classes_document(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize one selection's classes and per-class box counts.

    Args:
        rows: Normalized detection rows.

    Returns:
        A schema-1 document with sorted ``classes`` and ``counts`` maps.
    """
    classes: dict[str, str] = {}
    counts: dict[str, int] = {}
    for row in rows:
        classes[row["class_name"]] = row["LabelName"]
        counts[row["class_name"]] = counts.get(row["class_name"], 0) + 1
    return {
        "schema": 1,
        "classes": dict(sorted(classes.items())),
        "counts": dict(sorted(counts.items())),
    }
