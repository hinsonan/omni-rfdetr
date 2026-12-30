"""Build immutable OV-LVIS v1 zero-shot detection datasets with federated metadata.

LVIS v1 train supplies the 866 base categories (``frequent`` + ``common``) for
training and a deterministic held-out ``valid`` split for checkpoint selection.
LVIS v1 val supplies the ``test`` split with all images retained (including
images with zero rare boxes, which act as explicit negatives in LVIS AP) and
filtered official annotation assets for federated evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from omni.core.paths import resolve_selection
from omni.core.storage import json_bytes, safe_path, verify_record
from omni.data.datacard import detection_datacard
from omni.data.detection.leakage import load_held_out
from omni.data.detection.standard import clamp_edge
from omni.data.layout import publish_layout
from omni.data.sources import TEST, TRAIN, VALID
from omni.data.subset import read_manifest

#: LVIS v1 official category frequencies that form the OV-LVIS base split.
BASE_FREQUENCIES = frozenset({"frequent", "common"})
#: LVIS v1 official category frequency that forms the OV-LVIS novel split.
NOVEL_FREQUENCIES = frozenset({"rare"})
#: All valid LVIS v1 category frequencies.
VALID_FREQUENCIES = BASE_FREQUENCIES | NOVEL_FREQUENCIES


@dataclass(frozen=True)
class LvisConfig:
    """Resolved recipe for ``omni data prepare lvis``."""

    root: Path
    name: str
    train_manifest: Path
    eval_manifest: Path
    val_manifest: Path | None = None
    val_fraction: float | None = None
    seed: int = 42
    storage: str = "symlink"
    generalized: bool = False
    held_out: Path | None = None
    dry_run: bool = False


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register LVIS-specific flags on ``omni data prepare lvis``."""
    parser.add_argument("--train-selection", required=True, help="LVIS v1 train selection (name or manifest path)")
    parser.add_argument("--eval-selection", required=True, help="LVIS v1 val selection (name or manifest path)")
    parser.add_argument("--val-selection", help="Optional explicit LVIS base validation selection")
    parser.add_argument(
        "--val-fraction",
        type=float,
        help="Fraction of base-positive train images held out for valid (default: 0.1)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generalized", action="store_true", help="Keep base boxes alongside rare boxes in test")
    parser.add_argument("--held-out", type=Path, help="Optional held-out registry JSON to audit against")


def run_prepare(args: argparse.Namespace) -> int:
    """Execute ``omni data prepare lvis`` and return a process exit status."""
    root = args.root.expanduser().resolve()
    config = LvisConfig(
        root=root,
        name=args.name,
        train_manifest=resolve_selection(root, args.train_selection),
        eval_manifest=resolve_selection(root, args.eval_selection),
        val_manifest=resolve_selection(root, args.val_selection) if args.val_selection else None,
        val_fraction=args.val_fraction,
        seed=args.seed,
        storage=args.storage,
        generalized=args.generalized,
        held_out=args.held_out.expanduser().resolve() if args.held_out else None,
        dry_run=args.dry_run,
    )
    destination = prepare_lvis(config)
    print(f"Dry run OK: {destination}" if config.dry_run else f"Prepared LVIS dataset: {destination}")
    return 0


def build_lvis_classes(categories: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive the OV-LVIS base/novel class document from official LVIS categories.

    Args:
        categories: ``categories`` list from an LVIS v1 annotation JSON.

    Returns:
        Class-split document with ``base`` (frequent + common), ``novel`` (rare),
        ``frequency``, ``definitions``, ``synonyms``, dense ``category_ids``, and
        original ``source_category_ids``.

    Raises:
        ValueError: If categories are missing, malformed, lack valid frequencies,
            or have duplicate names or IDs.
    """
    if not categories:
        raise ValueError("LVIS annotations contain no categories.")
    base: list[str] = []
    novel: list[str] = []
    frequency: dict[str, str] = {}
    definitions: dict[str, str] = {}
    synonyms: dict[str, str] = {}
    source_category_ids: dict[str, int] = {}
    seen_ids: set[int] = set()
    for category in sorted(categories, key=lambda item: int(item["id"])):
        name = str(category["name"]).strip()
        source_id = int(category["id"])
        raw_freq = str(category.get("frequency", "")).strip().lower()
        freq = {"f": "frequent", "c": "common", "r": "rare"}.get(raw_freq, raw_freq)
        if not name or name in source_category_ids:
            raise ValueError(f"Duplicate or empty LVIS category name: {name!r}")
        if source_id in seen_ids:
            raise ValueError(f"Duplicate LVIS category id: {source_id}")
        if freq not in VALID_FREQUENCIES:
            raise ValueError(f"LVIS category {name!r} has invalid frequency {freq!r}")
        seen_ids.add(source_id)
        source_category_ids[name] = source_id
        frequency[name] = freq
        if category.get("def"):
            definitions[name] = str(category["def"])
        for syn in category.get("synonyms") or ():
            phrase = str(syn).strip()
            if phrase and phrase != name and phrase not in synonyms:
                synonyms[phrase] = name
        if freq in BASE_FREQUENCIES:
            base.append(name)
        else:
            novel.append(name)
    if not base or not novel:
        raise ValueError(f"LVIS categories must contain both base and novel classes (got {len(base)}/{len(novel)}).")
    ordered = base + novel
    return {
        "schema": 1,
        "base": base,
        "novel": novel,
        "frequency": frequency,
        "definitions": definitions,
        "synonyms": synonyms,
        "category_ids": {name: index + 1 for index, name in enumerate(ordered)},
        "source_category_ids": source_category_ids,
        "excluded": [],
        "counts": {
            "base": len(base),
            "novel": len(novel),
            "frequent": sum(1 for freq in frequency.values() if freq == "frequent"),
            "common": sum(1 for freq in frequency.values() if freq == "common"),
            "rare": sum(1 for freq in frequency.values() if freq == "rare"),
        },
    }


def filter_lvis_annotations(
    source: dict[str, Any],
    image_ids: set[int],
    allowed_category_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Filter an official LVIS annotation document to selected images and categories.

    Preserves original ``image_id``, ``category_id``, ``bbox``, ``segmentation``,
    ``neg_category_ids``, and ``not_exhaustive_category_ids`` for official LVIS
    evaluation.

    Args:
        source: Parsed LVIS v1 annotation JSON.
        image_ids: Source LVIS image IDs to retain.
        allowed_category_ids: Optional set of source LVIS category IDs to keep
            in ``annotations``; ``None`` keeps all annotations for ``image_ids``.

    Returns:
        Filtered LVIS annotation document ready to serialize as JSON.
    """
    images = [dict(img) for img in source.get("images", []) if int(img["id"]) in image_ids]
    annotations = [
        dict(ann)
        for ann in source.get("annotations", [])
        if int(ann["image_id"]) in image_ids
        and (allowed_category_ids is None or int(ann["category_id"]) in allowed_category_ids)
    ]
    document = {
        key: value
        for key, value in source.items()
        if key not in {"images", "annotations"}
    }
    document["images"] = images
    document["annotations"] = annotations
    return document


def prepare_lvis(config: LvisConfig) -> Path:
    """Validate LVIS selections and publish an immutable OV-LVIS dataset.

    Args:
        config: Resolved LVIS dataset preparation configuration.

    Returns:
        Published destination directory under ``<root>/datasets/detection/<name>``.

    Raises:
        ValueError: If selections are not LVIS, splits overlap, or inputs are invalid.
    """
    _validate_config(config)
    root = config.root.expanduser().resolve()
    destination = safe_path(root, f"datasets/detection/{config.name}")
    if destination.exists():
        raise ValueError(f"Dataset already exists: {destination}")

    checked: dict[str, str] = {}
    train_manifest, train_receipt, train_ann = _load_lvis_selection(root, config.train_manifest, checked)
    eval_manifest, eval_receipt, eval_ann = _load_lvis_selection(root, config.eval_manifest, checked)
    val_source = (
        _load_lvis_selection(root, config.val_manifest, checked)
        if config.val_manifest is not None
        else None
    )

    classes = build_lvis_classes(train_ann.get("categories", []))
    eval_classes = build_lvis_classes(eval_ann.get("categories", []))
    if classes["source_category_ids"] != eval_classes["source_category_ids"]:
        raise ValueError("Train and eval LVIS selections disagree on category IDs.")

    base_set = set(classes["base"])
    novel_set = set(classes["novel"])
    class_index = {name: idx for idx, name in enumerate(classes["base"] + classes["novel"])}

    train_rows, train_rare_in_base, train_skipped = _build_rows(
        root,
        train_manifest,
        train_receipt,
        train_ann,
        partition=TRAIN,
        allowed_classes=base_set,
        class_index=class_index,
        checked=checked,
        keep_empty=False,
        novel_set=novel_set,
    )
    if not train_rows:
        raise ValueError("LVIS train selection has no images with base-class boxes.")

    if val_source is not None:
        val_manifest, val_receipt, val_ann = val_source
        valid_rows, val_rare_in_base, val_skipped = _build_rows(
            root,
            val_manifest,
            val_receipt,
            val_ann,
            partition=VALID,
            allowed_classes=base_set,
            class_index=class_index,
            checked=checked,
            keep_empty=False,
            novel_set=novel_set,
        )
        valid_ann_source = val_ann
    else:
        fraction = 0.1 if config.val_fraction is None else config.val_fraction
        train_rows, valid_rows = _split_train_valid(train_rows, fraction, config.seed)
        val_rare_in_base = 0
        val_skipped = 0
        valid_ann_source = train_ann

    if not valid_rows:
        raise ValueError("LVIS valid split must not be empty.")

    test_allowed = base_set | novel_set if config.generalized else novel_set
    test_rows, _, test_skipped = _build_rows(
        root,
        eval_manifest,
        eval_receipt,
        eval_ann,
        partition=TEST,
        allowed_classes=test_allowed,
        class_index=class_index,
        checked=checked,
        keep_empty=True,
        novel_set=novel_set,
    )
    if not test_rows:
        raise ValueError("LVIS eval selection has no images.")

    test_digests = {row["image"]["sha256"] for row in test_rows}
    train_rows = [row for row in train_rows if row["image"]["sha256"] not in test_digests]
    valid_rows = [row for row in valid_rows if row["image"]["sha256"] not in test_digests]
    if not train_rows or not valid_rows:
        raise ValueError("LVIS train/valid split is empty after removing test-duplicate image bytes.")

    partitions = {TRAIN: train_rows, VALID: valid_rows, TEST: test_rows}
    _check_leakage(partitions, novel_set, config.held_out)

    if config.dry_run:
        return destination

    base_source_ids = {classes["source_category_ids"][name] for name in classes["base"]}
    valid_image_ids = {int(row["source"]["image_id"]) for row in valid_rows}
    test_image_ids = {int(row["source"]["image_id"]) for row in test_rows}
    valid_official = filter_lvis_annotations(valid_ann_source, valid_image_ids, base_source_ids)
    test_official = filter_lvis_annotations(eval_ann, test_image_ids, None)

    sources_meta = {
        TRAIN: {
            "selection": _selection_name(root, config.train_manifest),
            "manifest_sha256": train_receipt["sha256"],
            "dataset": "lvis",
        },
        TEST: {
            "selection": _selection_name(root, config.eval_manifest),
            "manifest_sha256": eval_receipt["sha256"],
            "dataset": "lvis",
        },
    }
    if config.val_manifest is not None and val_source is not None:
        sources_meta[VALID] = {
            "selection": _selection_name(root, config.val_manifest),
            "manifest_sha256": val_source[1]["sha256"],
            "dataset": "lvis",
        }

    files = _serialize_outputs(
        root,
        config,
        partitions,
        classes,
        sources_meta,
        checked,
        valid_official=valid_official,
        test_official=test_official,
        known_novel_in_base=train_rare_in_base + val_rare_in_base,
        skipped_boxes=train_skipped + val_skipped + test_skipped,
    )
    publish_layout(root, destination, files, storage=config.storage, dry_run=False, digests=checked)
    return destination


def _validate_config(config: LvisConfig) -> None:
    """Validate LVIS prepare arguments before reading manifests."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", config.name):
        raise ValueError(f"Unsafe dataset name: {config.name!r}")
    if config.storage not in {"symlink", "copy"}:
        raise ValueError(f"Unsupported storage mode: {config.storage!r}")
    if config.val_manifest is not None and config.val_fraction is not None:
        raise ValueError("Pass either --val-selection or --val-fraction, not both.")
    if config.val_fraction is not None and not (0.0 < config.val_fraction < 1.0):
        raise ValueError("--val-fraction must be strictly between 0 and 1.")


def _load_lvis_selection(
    root: Path, manifest_path: Path, checked: dict[str, str]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load one LVIS selection manifest and its verified annotation JSON."""
    manifest, receipt = read_manifest(root, manifest_path)
    if manifest.get("dataset") != "lvis":
        raise ValueError(f"Expected an LVIS selection manifest, got {manifest.get('dataset')!r}: {manifest_path}")
    annotations_field = manifest.get("annotations")
    if isinstance(annotations_field, list):
        annotation_record = next(
            (
                item
                for item in annotations_field
                if isinstance(item, dict) and str(item.get("path", "")).endswith("annotations.json")
            ),
            annotations_field[0] if annotations_field and isinstance(annotations_field[0], dict) else None,
        )
    elif isinstance(annotations_field, dict):
        annotation_record = annotations_field
    else:
        annotation_record = None
    if not isinstance(annotation_record, dict):
        raise ValueError(f"LVIS selection manifest is missing annotations record: {manifest_path}")
    annotation_path = verify_record(root, annotation_record, checked)
    annotation_doc = json.loads(annotation_path.read_text(encoding="utf-8"))
    return manifest, receipt, annotation_doc


def _build_rows(
    root: Path,
    manifest: dict[str, Any],
    manifest_receipt: dict[str, Any],
    annotation_doc: dict[str, Any],
    *,
    partition: str,
    allowed_classes: set[str],
    class_index: dict[str, int],
    checked: dict[str, str],
    keep_empty: bool,
    novel_set: set[str],
) -> tuple[list[dict[str, Any]], int, int]:
    """Assemble Omni detection rows with LVIS federated metadata for one selection."""
    cat_names = {int(cat["id"]): str(cat["name"]).strip() for cat in annotation_doc.get("categories", [])}
    images_by_id = {int(img["id"]): img for img in annotation_doc.get("images", [])}
    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in annotation_doc.get("annotations", []):
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    rows: list[dict[str, Any]] = []
    known_novel_boxes = 0
    skipped = 0
    for sample in manifest["samples"]:
        raw_id = sample.get("image_id", sample.get("id"))
        if raw_id is None:
            raise ValueError(f"Sample is missing id/image_id: {sample.get('image_key')!r}")
        image_id = int(raw_id)
        image_meta = images_by_id.get(image_id)
        if image_meta is None:
            raise ValueError(f"Sample image_id {image_id} missing from LVIS annotations.")
        assets = sample["assets"]
        if isinstance(assets, dict):
            rgb_record = assets["rgb"]
        else:
            rgb_record = next(
                (item for item in assets if isinstance(item, dict) and item.get("kind") == "rgb"),
                assets[0],
            )
        rgb_path = verify_record(root, rgb_record, checked)
        with Image.open(rgb_path) as image:
            width, height = image.size

        boxes: list[dict[str, Any]] = []
        for ann in anns_by_image.get(image_id, []):
            cat_id = int(ann["category_id"])
            name = cat_names.get(cat_id)
            if name is None:
                continue
            if name in novel_set:
                known_novel_boxes += 1
            if name not in allowed_classes:
                continue
            x, y, w, h = (float(v) for v in ann["bbox"])
            x0, x1 = clamp_edge(x, width), clamp_edge(x + w, width)
            y0, y1 = clamp_edge(y, height), clamp_edge(y + h, height)
            if x1 - x0 <= 0 or y1 - y0 <= 0:
                skipped += 1
                continue
            boxes.append(
                {
                    "class": name,
                    "class_id": class_index[name],
                    "source_category_id": cat_id,
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "iscrowd": bool(ann.get("iscrowd", 0)),
                    "source_annotation": ann,
                }
            )
        if not boxes and not keep_empty:
            continue
        rows.append(
            {
                "sample_id": str(sample["image_key"]),
                "partition": partition,
                "source": {
                    "dataset": "lvis",
                    "version": str(manifest.get("version", "v1")),
                    "split": str(manifest.get("split", "")),
                    "image_id": image_id,
                    "manifest": manifest_receipt["path"],
                },
                "image": {
                    "path": rgb_record["path"],
                    "sha256": rgb_record["sha256"],
                    "bytes": rgb_record["bytes"],
                    "width": width,
                    "height": height,
                },
                "targets": {"detection": {"boxes": boxes}},
                "federated": {
                    "negative_category_ids": [int(cid) for cid in image_meta.get("neg_category_ids", [])],
                    "not_exhaustive_category_ids": [
                        int(cid) for cid in image_meta.get("not_exhaustive_category_ids", [])
                    ],
                },
            }
        )
    return rows, known_novel_boxes, skipped


def _split_train_valid(
    rows: list[dict[str, Any]], fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically partition base-positive rows into train and valid grouped by image bytes."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row["image"]["sha256"]), []).append(row)
    ordered_digests = sorted(groups, key=lambda digest: hashlib.sha256(f"{seed}:{digest}".encode()).digest())
    target_val = max(1, round(len(rows) * fraction))
    valid: list[dict[str, Any]] = []
    train: list[dict[str, Any]] = []
    for digest in ordered_digests:
        bucket = valid if len(valid) < target_val else train
        partition = VALID if bucket is valid else TRAIN
        bucket.extend({**row, "partition": partition} for row in groups[digest])
    if not train or not valid:
        raise ValueError(f"Validation fraction {fraction} leaves an empty split from {len(rows)} rows.")
    return train, valid


def _check_leakage(
    partitions: dict[str, list[dict[str, Any]]],
    novel_set: set[str],
    held_out_path: Path | None,
) -> None:
    """Enforce split disjointness and base-split novel-box exclusion."""
    seen_keys: dict[str, str] = {}
    seen_digests: dict[str, str] = {}
    for split, rows in partitions.items():
        for row in rows:
            key = row["sample_id"]
            digest = row["image"]["sha256"]
            if key in seen_keys:
                raise ValueError(f"Image key {key!r} appears in both {seen_keys[key]} and {split}.")
            if digest in seen_digests and seen_digests[digest] != split:
                raise ValueError(f"Image bytes {digest[:12]} appear in both {seen_digests[digest]} and {split}.")
            seen_keys[key] = split
            seen_digests.setdefault(digest, split)
            if split in {TRAIN, VALID}:
                for box in row["targets"]["detection"]["boxes"]:
                    if box["class"] in novel_set:
                        raise ValueError(f"Novel class {box['class']!r} leaked into {split}: {key}")
    if held_out_path is not None:
        held = load_held_out(held_out_path)
        for split in (TRAIN, VALID):
            for row in partitions[split]:
                if ("lvis", str(row["source"]["image_id"])) in held.ids or row["image"]["sha256"] in held.digests:
                    raise ValueError(f"Held-out image leaked into {split}: {row['sample_id']}")


def _serialize_outputs(
    root: Path,
    config: LvisConfig,
    partitions: dict[str, list[dict[str, Any]]],
    classes: dict[str, Any],
    sources_meta: dict[str, Any],
    checked: dict[str, str],
    *,
    valid_official: dict[str, Any],
    test_official: dict[str, Any],
    known_novel_in_base: int,
    skipped_boxes: int,
) -> dict[str, bytes | Path]:
    """Serialize JSONL indexes, split COCO files, official LVIS annotations, and metadata."""
    files: dict[str, bytes | Path] = {}
    image_id = annotation_id = 0
    class_ids = classes["category_ids"]
    for split, rows in partitions.items():
        images, annotations = [], []
        for row in rows:
            image_id += 1
            rgb = row["image"]
            source = verify_record(root, rgb, checked)
            filename = hashlib.sha256(row["sample_id"].encode()).hexdigest() + source.suffix.lower()
            relative = f"{split}/{filename}"
            files[relative] = source
            row["partition"] = split
            row["image"] = {**rgb, "path": relative, "id": image_id}
            images.append({"id": image_id, "file_name": filename, "width": rgb["width"], "height": rgb["height"]})
            for box in row["targets"]["detection"]["boxes"]:
                annotation_id += 1
                box["annotation_id"] = annotation_id
                x, y, width, height = box["bbox"]
                ann = dict(box.pop("source_annotation", {}))
                ann.update(
                    id=annotation_id,
                    image_id=image_id,
                    category_id=box["class_id"] + 1,
                    bbox=box["bbox"],
                    iscrowd=int(box["iscrowd"]),
                )
                ann.setdefault("area", width * height)
                annotations.append(ann)
        split_classes = classes["base"] if split in {TRAIN, VALID} else classes["base"] + classes["novel"]
        categories = [{"id": class_ids[name], "name": name} for name in split_classes]
        files[f"{split}/_annotations.coco.json"] = json_bytes(
            {"images": images, "annotations": annotations, "categories": categories}
        )
        files[f"{split}.jsonl"] = _jsonl_bytes(rows)

    files["annotations/lvis_v1_valid.json"] = json_bytes(valid_official)
    files["annotations/lvis_v1_test.json"] = json_bytes(test_official)
    files["classes.json"] = json_bytes(classes)

    counts = {name: len(rows) for name, rows in partitions.items()}
    document: dict[str, Any] = {
        "schema": 2,
        "kind": "omni-detection-dataset",
        "task": "detection",
        "name": config.name,
        "protocol": "zsd",
        "storage": config.storage,
        "seed": config.seed,
        "shots": None,
        "class_split": "classes.json",
        "counts": counts,
        "sources": sources_meta,
        "splits": {
            name: {"index": f"{name}.jsonl", "role": "novel-test" if name == TEST else f"base-{name}"}
            for name in partitions
        },
        "split_recipe": {
            "val_fraction": (
                None if config.val_manifest else (0.1 if config.val_fraction is None else config.val_fraction)
            ),
            "seed": config.seed,
        },
        "annotation_coverage": {
            "scheme": "lvis-federated",
            "federated_eval": True,
            "generalized_test": config.generalized,
            "annotation_assets": {
                VALID: "annotations/lvis_v1_valid.json",
                TEST: "annotations/lvis_v1_test.json",
            },
            "known_novel_boxes_in_base": known_novel_in_base,
            "skipped_degenerate_boxes": skipped_boxes,
            "federated_ignore": "not_exhaustive_category_ids",
            "official_vocabulary": classes["counts"]["base"] == 866 and classes["counts"]["novel"] == 337,
        },
        "conventions": {
            "boxes": "native pixels xywh",
            TEST: "full LVIS val images including images without rare boxes; never used for selection",
            "upstream_novel_eval": True,
        },
    }
    files["DATACARD.md"] = detection_datacard(document, classes)
    document["files"] = {
        name: {"path": name, "sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}
        if isinstance(value, bytes)
        else {
            "path": name,
            "sha256": checked[value.relative_to(root).as_posix()],
            "bytes": value.stat().st_size,
        }
        for name, value in files.items()
    }
    files["dataset.json"] = json_bytes(document)
    return files


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    """Serialize rows as deterministic UTF-8 JSONL bytes."""
    return "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def _selection_name(root: Path, manifest_path: Path) -> str:
    """Return a concise relative selection name under ``selections/`` when possible."""
    relative = manifest_path.expanduser().resolve().relative_to(root).as_posix()
    prefix = "selections/"
    suffix = "/manifest.json"
    if relative.startswith(prefix) and relative.endswith(suffix):
        return relative[len(prefix) : -len(suffix)]
    return relative
