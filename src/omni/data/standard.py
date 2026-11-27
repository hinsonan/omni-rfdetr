"""Build supervised RF-DETR datasets from completed COCO/Open Images selections.

COCO instance annotations, including masks and truly empty images, are retained.
Open Images box annotations are partial, have no masks, and do not establish
image-level negatives: images with no boxes are excluded, not called negatives.
Class names are matched case-insensitively across sources; no synonym expansion
or hierarchy inference is performed. Seeded fractions apply to the single train
selection and are rounded down; train and validation must both remain nonempty.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from omni.core.paths import resolve_selection
from omni.core.storage import json_bytes, verify_record
from omni.data.collection_rows import read_manifest
from omni.data.layout import publish_layout
from omni.data.sources import OPENIMAGES_BOXES, OPENIMAGES_CLASSES


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add supervised selection and split options to the standard parser."""
    parser.add_argument("--train-selection", required=True, help="COCO or Open Images selection")
    parser.add_argument("--val-selection", help="Separate validation selection")
    parser.add_argument("--test-selection", help="Optional separate test selection")
    parser.add_argument("--val-fraction", type=float, help="Fraction of train selection assigned to validation")
    parser.add_argument("--test-fraction", type=float, help="Fraction of train selection assigned to test")
    parser.add_argument("--seed", type=int, default=42)


def run_prepare(args: argparse.Namespace) -> int:
    """Validate selections and publish a standard dataset, or perform a write-free dry run."""
    root = Path(args.root).expanduser().resolve()
    name = args.name
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError("Dataset name must be a single safe path component.")
    recipe = _split_recipe(args)
    selected: dict[str, list[dict[str, Any]]] = {}
    provenance = []
    categories: dict[str, str] = {}
    skipped_degenerate_boxes = 0
    for split, reference in (
        ("train", args.train_selection),
        ("valid", args.val_selection),
        ("test", args.test_selection),
    ):
        if reference is None:
            continue
        path = resolve_selection(root, reference)
        manifest, record = read_manifest(root, path)
        rows, skipped = _selection(root, manifest, categories)
        skipped_degenerate_boxes += skipped
        selected[split] = rows
        provenance.append({"split": split, **record, "dataset": manifest["dataset"]})
    splits = _assign_splits(selected, recipe)
    from omni.data.datacard import standard_datacard

    files, metadata = _build(
        splits, categories, provenance, recipe, args.storage, skipped_degenerate_boxes=skipped_degenerate_boxes
    )
    files["dataset.json"] = json_bytes(metadata)
    files["DATACARD.md"] = standard_datacard(name, metadata, categories=len(categories))
    destination = root / "datasets" / "standard" / name
    size = publish_layout(root, destination, files, storage=args.storage, dry_run=args.dry_run)
    print(f"{'Would publish' if args.dry_run else 'Published'} {destination} ({size} payload bytes)")
    print("Splits: " + ", ".join(f"{split}={len(rows)}" for split, rows in splits.items()))
    if "test" not in splits:
        print("Test split unavailable.")
    return 0


def _split_recipe(args: argparse.Namespace) -> dict[str, Any]:
    """Validate explicit versus seeded partition options."""
    val, test = args.val_fraction, args.test_fraction
    if args.val_selection and val is not None or args.test_selection and test is not None:
        raise ValueError("A split cannot use both an explicit selection and a fraction.")
    if not args.val_selection and val is None:
        raise ValueError("Provide --val-selection or --val-fraction.")
    for fraction in (val, test):
        if fraction is not None and (not math.isfinite(fraction) or not 0 < fraction < 1):
            raise ValueError("Split fractions must be strictly between zero and one.")
    if (val or 0) + (test or 0) >= 1:
        raise ValueError("Split fractions must sum to less than one.")
    return {"seed": args.seed, "val_fraction": val, "test_fraction": test}


def _selection(
    root: Path, manifest: dict[str, Any], categories: dict[str, str]
) -> tuple[list[dict[str, Any]], int]:
    """Read and validate one source selection and its annotation data.

    Args:
        root: Data root holding selection assets.
        manifest: Parsed selection manifest.
        categories: Shared casefolded category name -> display name mapping.

    Returns:
        A tuple of:
            rows: Validated image rows with converted annotations.
            skipped: Count of degenerate bounding boxes skipped.
    """
    dataset = manifest["dataset"]
    if dataset not in {"coco", "openimages"}:
        raise ValueError(f"Unsupported standard selection: {dataset}")
    samples = manifest["samples"]
    ids = [str(sample["id"]) for sample in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate image IDs in selection.")
    skipped = 0
    if dataset == "coco":
        images, annotations, skipped = _coco(root, manifest, categories, set(ids))
    else:
        images = {}
        annotations = _openimages(root, manifest, categories, set(ids))
    rows = []
    for sample in samples:
        image_id = str(sample["id"])
        assets = [a for a in sample["assets"] if a.get("role", "image") in {"image", "rgb"}]
        if len(assets) != 1:
            raise ValueError(f"Expected exactly one RGB asset: {sample['image_key']}")
        asset = assets[0]
        path = verify_record(root, asset, {})
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions: {path}")
        source_image = images.get(image_id, {})
        if dataset == "coco" and (source_image.get("width"), source_image.get("height")) != (width, height):
            raise ValueError(f"COCO image dimensions disagree: {sample['image_key']}")
        boxes = annotations.get(image_id, [])
        if dataset == "openimages":
            converted = []
            for box in boxes:
                parsed = _oi_box(box, width, height)
                if parsed is None:
                    skipped += 1
                else:
                    converted.append(parsed)
            boxes = converted
            if not boxes:
                continue
        rows.append(
            {
                "key": sample["image_key"],
                "source_id": image_id,
                "source": dataset,
                "path": path,
                "asset": asset,
                "width": width,
                "height": height,
                "annotations": boxes,
            }
        )
    return rows, skipped


def _record(root: Path, manifest: dict[str, Any], field: str, filename: str) -> Path:
    """Resolve and verify one uniquely named selection metadata asset."""
    records = [r for r in manifest[field] if Path(r["path"]).name == filename]
    if len(records) != 1:
        raise ValueError(f"Expected exactly one {filename} in {field}.")
    return verify_record(root, records[0], {})


def _category(categories: dict[str, str], name: str) -> str:
    """Register a case-insensitive class name and reject ambiguous spelling."""
    name = name.strip()
    if not name:
        raise ValueError("Empty category name.")
    key = name.casefold()
    categories.setdefault(key, name)
    return key


def _clamp_edge(value: float, limit: float, eps: float = 1e-3) -> float:
    """Clamp a pixel coordinate within ``eps`` of ``[0, limit]`` onto the boundary.

    Args:
        value: Coordinate in pixels.
        limit: Upper image extent (width or height).
        eps: Boundary tolerance in pixels.

    Returns:
        The clamped coordinate when within ``eps`` of an edge, else ``value``.
    """
    if -eps <= value < 0.0:
        return 0.0
    if limit < value <= limit + eps:
        return limit
    return value


def _coco(
    root: Path, manifest: dict[str, Any], categories: dict[str, str], selected: set[str]
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], int]:
    """Load complete COCO instances without discarding source annotation fields.

    Args:
        root: Data root holding selection annotations.
        manifest: Parsed COCO selection manifest.
        categories: Shared category registry updated in place.
        selected: String image IDs included in the selection.

    Returns:
        A tuple of ``(images, annotations, skipped_degenerate_boxes)``.
    """
    document = json.loads(_record(root, manifest, "annotations", "annotations.json").read_text())
    images = {str(image["id"]): image for image in document["images"]}
    if len(images) != len(document["images"]) or set(images) != selected:
        raise ValueError("COCO image IDs must exactly match selection without duplicates.")
    mapping = {c["id"]: _category(categories, c["name"]) for c in document["categories"]}
    if len(mapping) != len(document["categories"]) or len(set(mapping.values())) != len(mapping):
        raise ValueError("Duplicate COCO category IDs or names.")
    annotations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen = set()
    skipped = 0
    for annotation in document["annotations"]:
        image_id = str(annotation["image_id"])
        if annotation["id"] in seen or image_id not in selected or annotation["category_id"] not in mapping:
            raise ValueError("Invalid or duplicate COCO annotation identity.")
        seen.add(annotation["id"])
        annotation = dict(annotation)
        annotation["category_key"] = mapping[annotation["category_id"]]
        if not _clamp_coco_box(annotation, images[image_id]):
            skipped += 1
            continue
        _validate_box(annotation)
        _validate_segmentation(annotation.get("segmentation"), images[image_id])
        annotations[image_id].append(annotation)
    return images, annotations, skipped


def _clamp_coco_box(annotation: dict[str, Any], image: dict[str, Any]) -> bool:
    """Clamp COCO box coordinates within ``1e-3`` of image bounds; return False if degenerate.

    Args:
        annotation: COCO annotation dict updated in place when clamped.
        image: COCO image dict supplying ``width`` and ``height``.

    Returns:
        True when the resulting box has positive width and height, False if degenerate.

    Raises:
        ValueError: If ``bbox`` does not have four finite numbers.
    """
    box = annotation["bbox"]
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        raise ValueError("Invalid COCO bounding box.")
    width, height = float(image["width"]), float(image["height"])
    x1 = _clamp_edge(float(box[0]), width)
    y1 = _clamp_edge(float(box[1]), height)
    x2 = _clamp_edge(float(box[0]) + float(box[2]), width)
    y2 = _clamp_edge(float(box[1]) + float(box[3]), height)
    box_w, box_h = x2 - x1, y2 - y1
    if box_w <= 0 or box_h <= 0:
        return False
    annotation["bbox"] = [x1, y1, box_w, box_h]
    return True


def _openimages(
    root: Path, manifest: dict[str, Any], categories: dict[str, str], selected: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """Read selected Open Images boxes and their official class descriptions."""
    classes = _record(root, manifest, "sources", OPENIMAGES_CLASSES.filename)
    boxes = _record(root, manifest, "sources", OPENIMAGES_BOXES.filename)
    with classes.open(newline="") as stream:
        names = {row["LabelName"]: row["DisplayName"] for row in csv.DictReader(stream)}
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with boxes.open(newline="") as stream:
        for box in csv.DictReader(stream):
            if box["ImageID"] not in selected:
                continue
            if box["LabelName"] not in names:
                raise ValueError(f"Unknown Open Images class: {box['LabelName']}")
            box["category_key"] = _category(categories, names[box["LabelName"]])
            rows[box["ImageID"]].append(box)
    return rows


def _oi_box(box: dict[str, Any], width: int, height: int) -> dict[str, Any] | None:
    """Convert a normalized Open Images box to a COCO annotation.

    Boundary coordinates within ``1e-3`` pixels are clamped. Degenerate boxes
    with non-positive width or height return ``None`` so callers can skip and
    count them.

    Args:
        box: Raw Open Images CSV row dict with ``category_key``.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        A COCO-format annotation dict, or ``None`` if the box is degenerate.

    Raises:
        ValueError: If coordinates are non-finite or outside image bounds beyond ``1e-3``.
    """
    raw = (float(box["XMin"]), float(box["XMax"]), float(box["YMin"]), float(box["YMax"]))
    if not all(math.isfinite(value) for value in raw):
        raise ValueError("Invalid Open Images bounding box.")
    x1 = _clamp_edge(raw[0] * width, float(width))
    x2 = _clamp_edge(raw[1] * width, float(width))
    y1 = _clamp_edge(raw[2] * height, float(height))
    y2 = _clamp_edge(raw[3] * height, float(height))
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        raise ValueError("Open Images box is outside image bounds.")
    box_w, box_h = x2 - x1, y2 - y1
    if box_w <= 0 or box_h <= 0:
        return None
    result = {
        "bbox": [x1, y1, box_w, box_h],
        "area": box_w * box_h,
        "iscrowd": int(box.get("IsGroupOf", "0") == "1"),
        "category_key": box["category_key"],
        "openimages": {k: v for k, v in box.items() if k != "category_key"},
    }
    _validate_box(result)
    return result


def _validate_box(annotation: dict[str, Any]) -> None:
    """Reject non-finite or non-positive COCO box geometry and area."""
    box = annotation["bbox"]
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box) or float(box[2]) <= 0 or float(box[3]) <= 0:
        raise ValueError("Invalid COCO bounding box.")
    if not math.isfinite(float(annotation["area"])) or float(annotation["area"]) <= 0:
        raise ValueError("Invalid COCO annotation area.")
    if annotation["iscrowd"] not in (0, 1):
        raise ValueError("Invalid COCO crowd flag.")


def _validate_segmentation(segmentation: Any, image: dict[str, Any]) -> None:
    """Validate polygon and RLE structure while retaining the original mask."""
    if segmentation is None:
        return
    if isinstance(segmentation, list):
        for polygon in segmentation:
            if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                raise ValueError("Invalid COCO polygon.")
            if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in polygon):
                raise ValueError("Invalid COCO polygon coordinates.")
        return
    if not isinstance(segmentation, dict) or segmentation.get("size") != [image["height"], image["width"]]:
        raise ValueError("Invalid COCO RLE dimensions.")
    counts = segmentation.get("counts")
    if isinstance(counts, str) and counts:
        return
    if isinstance(counts, list) and all(isinstance(value, int) and value >= 0 for value in counts):
        if sum(counts) == image["height"] * image["width"]:
            return
    raise ValueError("Invalid COCO RLE counts.")


def _assign_splits(
    selected: dict[str, list[dict[str, Any]]], recipe: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """Assign seeded fractions and reject identity or content duplication."""
    all_rows = [row for rows in selected.values() for row in rows]
    keys, identities, hashes = set(), set(), set()
    for row in all_rows:
        identity = (row["source"], row["source_id"])
        if row["key"] in keys or identity in identities or row["asset"]["sha256"] in hashes:
            raise ValueError(f"Duplicate image identity or bytes: {row['key']}")
        keys.add(row["key"])
        identities.add(identity)
        hashes.add(row["asset"]["sha256"])
    train = sorted(
        selected["train"], key=lambda row: hashlib.sha256(f"{recipe['seed']}:{row['key']}".encode()).digest()
    )
    val_count = int(len(train) * (recipe["val_fraction"] or 0))
    test_count = int(len(train) * (recipe["test_fraction"] or 0))
    if recipe["val_fraction"] is not None:
        selected["valid"] = train[:val_count]
    if recipe["test_fraction"] is not None:
        selected["test"] = train[val_count : val_count + test_count]
    selected["train"] = train[val_count + test_count :]
    if not selected.get("train") or not selected.get("valid"):
        raise ValueError("Train and validation splits must be nonempty.")
    if "test" in selected and not selected["test"]:
        raise ValueError("Requested test split is empty.")
    return {split: sorted(rows, key=lambda row: row["key"]) for split, rows in selected.items()}


def _build(
    splits: dict[str, list[dict[str, Any]]],
    categories: dict[str, str],
    provenance: list[dict[str, Any]],
    recipe: dict[str, Any],
    storage: str,
    *,
    skipped_degenerate_boxes: int = 0,
) -> tuple[dict[str, bytes | Path], dict[str, Any]]:
    """Generate consistent COCO documents and verification metadata for each split."""
    category_ids = {key: i for i, key in enumerate(sorted(categories), 1)}
    category_list = [
        {"id": category_ids[key], "name": categories[key], "supercategory": ""} for key in sorted(categories)
    ]
    if not category_list:
        raise ValueError("No detection categories are available.")
    files: dict[str, bytes | Path] = {"classes.json": json_bytes({"categories": category_list})}
    split_metadata = {}
    image_id = annotation_id = 0
    for split, rows in splits.items():
        images, annotations, assets = [], [], []
        for row in rows:
            image_id += 1
            suffix = row["path"].suffix.lower() or ".jpg"
            filename = hashlib.sha256(row["key"].encode()).hexdigest() + suffix
            relative = f"{split}/{filename}"
            files[relative] = row["path"]
            images.append({"id": image_id, "file_name": filename, "width": row["width"], "height": row["height"]})
            assets.append(
                {
                    "path": relative,
                    "sha256": row["asset"]["sha256"],
                    "bytes": row["asset"]["bytes"],
                    "image_key": row["key"],
                    "source": row["source"],
                    "source_id": row["source_id"],
                }
            )
            for source in row["annotations"]:
                annotation_id += 1
                annotation = dict(source)
                annotation["id"] = annotation_id
                annotation["image_id"] = image_id
                annotation["category_id"] = category_ids[annotation.pop("category_key")]
                annotations.append(annotation)
        files[f"{split}/_annotations.coco.json"] = json_bytes(
            {"images": images, "annotations": annotations, "categories": category_list}
        )
        split_metadata[split] = {"images": len(images), "annotations": len(annotations), "assets": assets}
    metadata = {
        "schema": 1,
        "task": "standard",
        "protocol": "supervised",
        "storage": storage,
        "split_recipe": recipe,
        "selections": provenance,
        "splits": split_metadata,
        "verification": {
            "image_hash": "sha256",
            "unique_identity_and_bytes": True,
            "skipped_degenerate_boxes": skipped_degenerate_boxes,
        },
        "limitations": [
            "Open Images boxes are partial, have no masks, and unboxed images are excluded; "
            "they are not known negatives.",
            "Classes are merged by case-insensitive name only.",
        ],
    }
    return files, metadata
