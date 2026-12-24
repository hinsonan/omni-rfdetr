"""Build zero-shot and few-shot detection datasets from labeled selections.

``prepare_detection`` extracts native boxes for the base and novel selections,
resolves the class split, assembles base/novel rows, and for few-shot protocols
samples deterministic support images and a disjoint query set. Nothing is
written until every gate passes, and publication is one directory rename.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from PIL import Image

from omni.core.paths import resolve_selection
from omni.core.storage import (
    Budget,
    json_bytes,
    verify_record,
)
from omni.data.detection.labels import DetectionConfig, detection_labels
from omni.data.detection.leakage import load_held_out
from omni.data.detection.standard import clamp_edge
from omni.data.detection.taxonomy import DEFAULT_SYNONYMS, build_class_split, canonical_name
from omni.data.sources import TEST, TRAIN, VALID
from omni.data.subset import read_manifest

#: Detection datasets index metadata only; generated files never hit a real cap.
_UNLIMITED_STORAGE = 1 << 62


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register detection dataset preparation flags on a task parser."""
    parser.add_argument("--protocol", choices=("fsod",), default="fsod")
    parser.add_argument("--base-selection", required=True)
    parser.add_argument("--val-selection", help="Separate base validation selection")
    parser.add_argument("--novel-selection", help="Optional novel test selection")
    parser.add_argument("--val-fraction", type=float, help="Seeded base validation fraction (default 0.1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-split", type=Path)
    parser.add_argument("--min-instances", type=int, default=20)
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--episodes", type=int)
    parser.add_argument(
        "--held-out", type=Path,
        help="Registry of images that base train/valid selections must never contain",
    )


def run_prepare(args: argparse.Namespace) -> int:
    """Resolve selections and publish the requested detection layout."""
    root = Path(args.root).expanduser().resolve()
    return prepare_detection(DetectionConfig(
        root=root, name=args.name, protocol=args.protocol,
        base_manifest=resolve_selection(root, args.base_selection),
        val_manifest=resolve_selection(root, args.val_selection) if args.val_selection else None,
        novel_manifest=resolve_selection(root, args.novel_selection) if args.novel_selection else None,
        val_fraction=args.val_fraction, seed=args.seed, class_split=args.class_split,
        min_instances=args.min_instances, shots=args.shots, episodes=args.episodes,
        storage=args.storage, dry_run=args.dry_run,
        held_out=args.held_out.expanduser().resolve() if args.held_out else None,
    ))


def prepare_detection(config: DetectionConfig) -> int:
    """Validate and atomically publish one zero/few-shot detection dataset."""
    from omni.data.layout import publish_layout

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", config.name):
        raise ValueError("--name must be 1-80 letters/digits/hyphens/underscores.")
    if config.protocol != "fsod":
        raise ValueError(
            "Detection protocol must be fsod; use `omni data prepare lvis` for zero-shot detection."
        )
    if config.protocol == "fsod" and config.novel_manifest is None:
        raise ValueError("Few-shot preparation requires --novel-selection.")
    if config.val_manifest is not None and config.val_fraction is not None:
        raise ValueError("Choose --val-selection or --val-fraction, not both.")
    fraction = 0.1 if config.val_fraction is None else config.val_fraction
    if not 0 < fraction < 1:
        raise ValueError("--val-fraction must lie strictly between 0 and 1.")
    if config.episodes is not None and config.episodes < 1:
        raise ValueError("episodes must be positive.")
    root = config.root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Data root does not exist: {root}")
    budget = Budget(root, 0, _UNLIMITED_STORAGE, 0)
    builder = DetectionBuilder(config, root, budget)
    files = builder.build()
    destination = root / "datasets" / "detection" / config.name
    size = publish_layout(root, destination, files, storage=config.storage, dry_run=config.dry_run)
    print(f"{'Would prepare' if config.dry_run else 'Prepared'}: {destination} ({size} physical bytes)")
    print("Base train/valid available; " + ("novel test available" if config.novel_manifest else "no test split"))
    return 0


class DetectionBuilder:
    """Build authoritative base splits and optional novel test indexes."""

    def __init__(self, config: DetectionConfig, root: Path, budget: Budget) -> None:
        self.config, self.root, self.budget = config, root, budget
        self.checked: dict[str, str] = {}
        self.sources: dict[str, tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], Path]] = {}
        for role, path in (("base", config.base_manifest), (VALID, config.val_manifest),
                           ("novel", config.novel_manifest)):
            if path is not None:
                manifest, receipt = read_manifest(root, path)
                labels, _ = detection_labels(root, path, budget, write=False)
                self.sources[role] = (manifest, receipt, labels, path)
        self._check_sources()
        novel_labels = self.sources["novel"][2] if "novel" in self.sources else []
        self.split = _class_split(config, novel_labels)
        synonyms = {**DEFAULT_SYNONYMS, **self.split["synonyms"]}
        self.split["synonyms"] = synonyms
        for key in ("base", "novel"):
            self.split[key] = [canonical_name(name, synonyms) for name in self.split[key]]
        for _, _, labels, _ in self.sources.values():
            for label in labels:
                label["canonical_name"] = canonical_name(str(label["class_name"]), synonyms)
        self.base_classes = list(self.split["base"])
        self.novel_classes = list(self.split["novel"])
        normalized_base = [canonical_name(name, self.split["synonyms"]) for name in self.base_classes]
        normalized_novel = [canonical_name(name, self.split["synonyms"]) for name in self.novel_classes]
        if (not self.base_classes or any(not name for name in normalized_base + normalized_novel)
                or len(set(normalized_base)) != len(normalized_base)
                or len(set(normalized_novel)) != len(normalized_novel)
                or set(normalized_base) & set(normalized_novel)):
            raise ValueError("Base and novel classes must be unique and disjoint after canonicalization.")
        if "novel" in self.sources and not self.novel_classes:
            raise ValueError("Novel selection has no eligible novel classes.")
        self.ids = {name: index for index, name in enumerate(self.base_classes + self.novel_classes)}
        self.skipped_degenerate_boxes = 0

    def _check_sources(self) -> None:
        """Reject duplicate keys, content and held-out images across source selections."""
        held_out = load_held_out(self.config.held_out) if self.config.held_out else None
        keys: set[str] = set()
        digests: set[str] = set()
        source_ids: set[tuple[str, str, str, str]] = set()
        for role, (manifest, _, _, _) in self.sources.items():
            for sample in manifest["samples"]:
                key, source_id = str(sample["image_key"]), str(sample["id"])
                identity = (str(manifest["dataset"]), str(manifest["version"]), str(manifest["split"]), source_id)
                if key in keys or identity in source_ids:
                    raise ValueError(f"Duplicate/overlapping image key or source ID: {key}")
                source_ids.add(identity)
                keys.add(key)
                asset = _rgb_asset(sample)
                verify_record(self.root, asset, self.checked)
                digest = str(asset["sha256"])
                if digest in digests:
                    raise ValueError(f"Duplicate/overlapping image bytes: {key}")
                digests.add(digest)
                if held_out is not None and role in {"base", VALID} and held_out.contains(
                    str(manifest["dataset"]), source_id, digest
                ):
                    raise ValueError(f"Held-out image used for training or selection: {key}")

    def _rows(
        self, role: str, classes: list[str], *, exclude_classes: set[str] | None = None
    ) -> list[dict[str, Any]]:
        """Build rows from one source restricted to the supplied class namespace.

        Args:
            role: Source role key in ``self.sources``.
            classes: Allowed canonical class names.
            exclude_classes: Optional canonical classes whose presence excludes an entire image.

        Returns:
            Filtered detection rows for the partition.
        """
        manifest, receipt, labels, _ = self.sources[role]
        rows, skipped = _selection_rows(
            self.root,
            manifest,
            receipt,
            labels,
            role,
            classes,
            self.ids,
            self.checked,
            exclude_classes=exclude_classes,
        )
        self.skipped_degenerate_boxes += skipped
        return rows

    def build(self) -> dict[str, bytes | Path]:
        """Build split-local COCO, indexes and protocol metadata without writing."""
        novel_set = set(self.novel_classes)
        base = self._rows("base", self.base_classes, exclude_classes=novel_set)
        if VALID in self.sources:
            train, valid = base, self._rows(VALID, self.base_classes, exclude_classes=novel_set)
        else:
            fraction = 0.1 if self.config.val_fraction is None else self.config.val_fraction
            ordered = sorted(base, key=lambda row: hashlib.sha256(
                f"{self.config.seed}:{row['sample_id']}".encode()).digest())
            count = max(1, round(len(ordered) * fraction))
            valid, train = ordered[:count], ordered[count:]
        if not train or not valid:
            raise ValueError("Both base train and valid splits must contain annotated images.")
        if any(not any(row["targets"]["detection"]["boxes"] for row in rows) for rows in (train, valid)):
            raise ValueError("Both base train and valid splits require at least one positive image.")
        partitions = {TRAIN: train, VALID: valid}
        if "novel" in self.sources:
            # Keep base annotations on fully annotated COCO test images for generalized evaluation.
            source = self.sources["novel"][0]["dataset"]
            classes = self.base_classes + self.novel_classes if source == "coco" else self.novel_classes
            rows = self._rows("novel", classes)
            if source != "coco":
                rows = [row for row in rows if _row_classes(row) & novel_set]
            if not rows or not any(_row_classes(row) & novel_set for row in rows):
                raise ValueError("Novel test split contains no eligible annotated images.")
            partitions[TEST] = rows
        return self._outputs(partitions)

    def _outputs(self, partitions: dict[str, list[dict[str, Any]]]) -> dict[str, bytes | Path]:
        """Serialize split-local assets and matching COCO and Omni indexes."""
        files: dict[str, bytes | Path] = {}
        image_id = annotation_id = 0
        for split, rows in partitions.items():
            images, annotations = [], []
            for row in rows:
                image_id += 1
                rgb = row["image"]
                source = verify_record(self.root, rgb, self.checked)
                filename = hashlib.sha256(row["sample_id"].encode()).hexdigest() + source.suffix.lower()
                relative = f"{split}/{filename}"
                files[relative] = source
                row["partition"] = split
                row["image"] = {**rgb, "path": relative, "id": image_id}
                images.append({"id": image_id, "file_name": filename,
                               "width": rgb["width"], "height": rgb["height"]})
                for box in row["targets"]["detection"]["boxes"]:
                    annotation_id += 1
                    box["annotation_id"] = annotation_id
                    x, y, width, height = box["bbox"]
                    if (width <= 0 or height <= 0 or x < 0 or y < 0
                            or x + width > rgb["width"] + 1e-3 or y + height > rgb["height"] + 1e-3):
                        raise ValueError(f"Invalid bounding box in {row['sample_id']}")
                    annotation = dict(box.pop("source_annotation", {}))
                    annotation.update(id=annotation_id, image_id=image_id, category_id=box["class_id"] + 1,
                                      bbox=box["bbox"], iscrowd=int(box["iscrowd"]))
                    annotation.setdefault("area", width * height)
                    annotations.append(annotation)
            split_classes = (
                self.base_classes if split in {TRAIN, VALID} else self.base_classes + self.novel_classes
            )
            categories = [{"id": self.ids[name] + 1, "name": name} for name in split_classes]
            files[f"{split}/_annotations.coco.json"] = json_bytes(
                {"images": images, "annotations": annotations, "categories": categories})
            files[f"{split}.jsonl"] = _jsonl_bytes(rows)
        counts = {name: len(rows) for name, rows in partitions.items()}
        test_source = self.sources.get("novel")
        test_boxes = [box for row in partitions.get(TEST, []) for box in row["targets"]["detection"]["boxes"]]
        generalized = bool(
            test_source
            and test_source[0]["dataset"] == "coco"
            and any(box["class"] in self.base_classes for box in test_boxes)
        )
        if self.config.protocol == "fsod":
            novel = partitions[TEST]
            support = _sample_shots(novel, self.novel_classes, self.config.shots, self.config.seed)
            query = _query_rows(novel, support)
            _check_gates(support, query, self.novel_classes, self.config.shots, generalized=generalized)
            if not query:
                raise ValueError("Few-shot query split must not be empty.")
            for name, rows in (("support", support), ("query", query)):
                files[f"{name}.jsonl"] = _jsonl_bytes(rows)
                counts[name] = len(rows)
            if self.config.episodes:
                files["episodes.jsonl"] = _jsonl_bytes(_episodes(
                    novel, self.novel_classes, self.config.shots, self.config.episodes, self.config.seed))
        classes = _classes_document(self.split)
        classes["category_ids"] = {name: index + 1 for name, index in self.ids.items()}
        classes["source_ids"] = {role: sorted({(str(row["canonical_name"]), str(row["LabelName"]))
                                                for row in source[2]}) for role, source in self.sources.items()}
        files["classes.json"] = json_bytes(classes)
        source_info = {role: {"selection": _selection_name(self.root, source[3]),
                              "manifest_sha256": source[1]["sha256"], "dataset": source[0]["dataset"]}
                       for role, source in self.sources.items()}
        novel_in_base = sum(1 for role in ("base", VALID) if role in self.sources
                            for label in self.sources[role][2] if label["canonical_name"] in self.novel_classes)
        document = {"schema": 2, "kind": "omni-detection-dataset", "task": "detection", "name": self.config.name,
                    "protocol": self.config.protocol, "storage": self.config.storage,
                    "seed": self.config.seed, "shots": self.config.shots if self.config.protocol == "fsod" else None,
                    "class_split": "classes.json", "counts": counts, "sources": source_info,
                    "splits": {name: {"index": f"{name}.jsonl",
                                      "role": "novel-test" if name == TEST else "base-" + name}
                               for name in partitions},
                    "split_recipe": {"val_fraction": None if self.config.val_manifest else
                                     (0.1 if self.config.val_fraction is None else self.config.val_fraction),
                                     "seed": self.config.seed},
                    "annotation_coverage": {
                        "generalized_test": generalized,
                        "limitations": "Open Images boxes are partial, do not imply exhaustive negatives or masks; "
                                       "unknown novel objects may occur in base images.",
                        "known_novel_boxes_in_base": novel_in_base,
                        "skipped_degenerate_boxes": self.skipped_degenerate_boxes},
                    "conventions": {
                        "boxes": "native pixels xywh",
                        TEST: "novel test pool; COCO sources also keep base annotations and "
                                "unannotated images for generalized evaluation; never used for selection",
                        "upstream_novel_eval": False}}
        from omni.data.datacard import detection_datacard

        files["DATACARD.md"] = detection_datacard(
            document,
            classes,
            min_instances=self.config.min_instances,
            episodes=self.config.episodes,
        )
        document["files"] = {
            name: {"path": name, "sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}
            if isinstance(value, bytes) else
            {"path": name, "sha256": self.checked[value.relative_to(self.root).as_posix()],
             "bytes": value.stat().st_size}
            for name, value in files.items()
        }
        files["dataset.json"] = json_bytes(document)
        return files


def _selection_rows(
    root: Path,
    manifest: dict[str, Any],
    manifest_input: dict[str, Any],
    labels: list[dict[str, Any]],
    partition: str,
    classes: list[str],
    class_ids: dict[str, int],
    checked: dict[str, str],
    *,
    exclude_classes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Build one partition's rows from a selection and its detection labels.

    Args:
        root: Data root used to verify image assets.
        manifest: Parsed selection manifest.
        manifest_input: Integrity record of the selection manifest.
        labels: Normalized detection rows for the same selection.
        partition: Partition name written into each row.
        classes: Canonical classes this partition may carry.
        class_ids: Class name to contiguous id map.
        checked: Digest cache of already verified files, updated in place.
        exclude_classes: Optional canonical classes whose presence excludes the whole image.

    Returns:
        A tuple of:
            rows: Eligible detection rows for the partition.
            skipped: Number of degenerate bounding boxes filtered out.
    """
    allowed = set(classes)
    grouped = _index_boxes(labels)
    rows: list[dict[str, Any]] = []
    total_skipped = 0
    for sample in sorted(manifest["samples"], key=lambda item: item["image_key"]):
        all_boxes = grouped.get(str(sample["id"]), [])
        if exclude_classes and any(box["canonical_name"] in exclude_classes for box in all_boxes):
            continue
        boxes = [box for box in all_boxes if box["canonical_name"] in allowed]
        if not boxes and (manifest["dataset"] != "coco" or bool(all_boxes)):
            continue
        row, skipped = _row(
            root,
            sample,
            manifest,
            manifest_input,
            partition,
            boxes,
            class_ids,
            checked,
        )
        total_skipped += skipped
        if not row["targets"]["detection"]["boxes"] and (manifest["dataset"] != "coco" or bool(all_boxes)):
            continue
        rows.append(row)
    return rows, total_skipped


def _row(
    root: Path,
    sample: dict[str, Any],
    manifest: dict[str, Any],
    manifest_input: dict[str, Any],
    partition: str,
    boxes: list[dict[str, Any]],
    class_ids: dict[str, int],
    checked: dict[str, str],
) -> tuple[dict[str, Any], int]:
    """Assemble one detection index row with native-pixel boxes.

    Args:
        root: Data root used to verify the RGB asset.
        sample: Selection sample being indexed.
        manifest: Parsed selection manifest supplying source metadata.
        manifest_input: Integrity record of the selection manifest.
        partition: Partition name written into the row.
        boxes: Allowed normalized boxes for this image.
        class_ids: Class name to contiguous id map.
        checked: Digest cache of already verified files, updated in place.

    Returns:
        A tuple of:
            row: The row written to one JSONL partition.
            skipped: Count of degenerate boxes filtered from this image.

    Raises:
        ValueError: If the image has no usable geometry.
    """
    rgb = _rgb_asset(sample)
    path = verify_record(root, rgb, checked)
    with Image.open(path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Detection image has no usable geometry: {sample['image_key']}")
    targets: list[dict[str, Any]] = []
    skipped = 0
    for box in boxes:
        bbox = _native_box(box, width, height)
        if bbox is None:
            skipped += 1
            continue
        target: dict[str, Any] = {
            "class": box["canonical_name"],
            "class_id": class_ids[box["canonical_name"]],
            "bbox": bbox,
            "iscrowd": bool(box["IsGroupOf"]),
            "source_id": box["LabelName"],
            "source_annotation": box.get("source_annotation", {}),
        }
        if "IsDepiction" in box:
            target["is_depiction"] = bool(box["IsDepiction"])
        if "IsInside" in box:
            target["is_inside"] = bool(box["IsInside"])
        targets.append(target)
    return {
        "sample_id": sample["image_key"],
        "partition": partition,
        "source": {
            "dataset": manifest["dataset"],
            "version": manifest["version"],
            "split": manifest["split"],
            "image_id": sample["id"],
            "manifest": manifest_input["path"],
        },
        "image": {**rgb, "width": width, "height": height},
        "targets": {"detection": {"boxes": targets}},
    }, skipped


def _rgb_asset(sample: dict[str, Any]) -> dict[str, Any]:
    """Return the single RGB asset of one selection sample.

    Args:
        sample: Selection sample with an ``assets`` list.

    Returns:
        The RGB or generic image asset receipt.

    Raises:
        ValueError: If the sample has no single RGB asset.
    """
    assets = [
        asset
        for asset in sample["assets"]
        if asset.get("role", "image") in {"rgb", "image"}
    ]
    if len(assets) != 1:
        raise ValueError(f"Expected one RGB asset: {sample['image_key']}")
    asset: dict[str, Any] = assets[0]
    return asset


def _index_boxes(labels: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group normalized detection rows by source image id.

    Args:
        labels: Normalized detection rows.

    Returns:
        String ImageID to its box rows.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in labels:
        grouped.setdefault(str(row["ImageID"]), []).append(row)
    return grouped


def _native_box(box: dict[str, Any], width: int, height: int) -> list[float] | None:
    """Convert one normalized box to native pixels with top-left origin.

    Coordinates within ``1e-3`` pixels of the image boundary are clamped. Boxes
    that collapse to non-positive width or height return ``None`` so callers can
    filter and count them instead of aborting.

    Args:
        box: Normalized detection row.
        width: Source image width in pixels.
        height: Source image height in pixels.

    Returns:
        ``[x, y, w, h]`` in pixels rounded to four decimals, or ``None`` if degenerate.
    """
    x1 = clamp_edge(float(box["XMin"]) * width, float(width))
    x2 = clamp_edge(float(box["XMax"]) * width, float(width))
    y1 = clamp_edge(float(box["YMin"]) * height, float(height))
    y2 = clamp_edge(float(box["YMax"]) * height, float(height))
    if not all(math.isfinite(value) for value in (x1, x2, y1, y2)):
        return None
    x = round(x1, 4)
    y = round(y1, 4)
    box_w = round(x2 - x1, 4)
    box_h = round(y2 - y1, 4)
    if box_w <= 0 or box_h <= 0:
        return None
    if x + box_w > width and x + box_w <= width + 1e-3:
        box_w = round(width - x, 4)
    if y + box_h > height and y + box_h <= height + 1e-3:
        box_h = round(height - y, 4)
    if box_w <= 0 or box_h <= 0:
        return None
    return [x, y, box_w, box_h]


def support_order_key(*, seed: int, group: str, sample_id: str, episode: int | None = None) -> bytes:
    """Return the stable digest that orders one class's support candidates.

    The evaluation side reuses this key so that a k-shot selection is a prefix of
    the published order.

    Args:
        seed: Sampling seed.
        group: Novel class name the candidate is ranked for.
        sample_id: Candidate's sample identifier.
        episode: Optional episode index for independent episodes.

    Returns:
        SHA-256 digest bytes used as the sort key.
    """
    prefix = f"{seed}" if episode is None else f"{seed}:{episode}"
    return hashlib.sha256(f"{prefix}:{group}:{sample_id}".encode()).digest()


def _sample_shots(
    rows: list[dict[str, Any]],
    classes: list[str],
    shots: int,
    seed: int,
    *,
    episode: int | None = None,
) -> list[dict[str, Any]]:
    """Sample exactly ``shots`` non-crowd support images per novel class by stable hash.

    An image may be selected for more than one class; ``support_classes``
    records which classes designated it, so the per-class count stays exactly
    ``shots`` even when one image carries several novel classes.

    Args:
        rows: Novel-partition rows.
        classes: Novel class names.
        shots: Support images required per class.
        seed: Sampling seed mixed into the per-class/per-image hash.
        episode: Optional episode index mixed into the hash for independent episodes.

    Returns:
        The union of per-class support rows, ordered by image key.

    Raises:
        ValueError: If ``shots`` is not positive or a class has too few non-crowd images.
    """
    if shots <= 0:
        raise ValueError("shots must be positive.")
    by_id = {row["sample_id"]: row for row in rows}
    selected: dict[str, set[str]] = {}
    for name in classes:
        candidates = [row for row in rows if _has_non_crowd_class(row, name)]
        if len(candidates) < shots:
            raise ValueError(
                f"Not enough images for novel class {name!r}: {len(candidates)} < {shots}."
            )
        candidates.sort(
            key=lambda row: support_order_key(
                seed=seed, group=name, sample_id=row["sample_id"], episode=episode
            )
        )
        for row in candidates[:shots]:
            selected.setdefault(row["sample_id"], set()).add(name)
    return [
        {
            **by_id[key],
            "partition": "support",
            "support_classes": sorted(names),
        }
        for key, names in sorted(selected.items())
    ]


def _query_rows(
    rows: list[dict[str, Any]], support: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Keep novel images that share neither a key nor RGB bytes with support.

    Args:
        rows: Novel-partition rows.
        support: Selected support rows.

    Returns:
        Query rows with their partition set, in the original novel order.
    """
    keys = {row["sample_id"] for row in support}
    digests = {row["image"]["sha256"] for row in support}
    return [
        {**row, "partition": "query"}
        for row in rows
        if row["sample_id"] not in keys and row["image"]["sha256"] not in digests
    ]


def _check_gates(
    support: list[dict[str, Any]],
    query: list[dict[str, Any]],
    classes: list[str],
    shots: int,
    *,
    generalized: bool = False,
) -> None:
    """Enforce support/query counts, disjointness and non-crowd novel-box coverage.

    Args:
        support: Support rows.
        query: Query rows.
        classes: Novel class names.
        shots: Required non-crowd support images per class.
        generalized: Whether base-only rows are allowed in ``query``.

    Raises:
        ValueError: If a class lacks ``shots`` non-crowd support images, support
            and query overlap, a novel class has no non-crowd query image, or
            a non-generalized query row has no novel box.
    """
    counts = {name: 0 for name in classes}
    for row in support:
        assigned = set(row["support_classes"])
        present = _non_crowd_classes(row)
        if not assigned <= present:
            raise ValueError(f"Support row assigns a class it does not contain: {row['sample_id']}")
        for name in assigned:
            if name in counts:
                counts[name] += 1
    wrong = {name: count for name, count in counts.items() if count != shots}
    if wrong:
        raise ValueError(f"Support must hold exactly {shots} images per novel class: {wrong}")
    support_keys = {row["sample_id"] for row in support}
    query_keys = {row["sample_id"] for row in query}
    if support_keys & query_keys:
        raise ValueError("Support and query share image keys.")
    support_digests = {row["image"]["sha256"] for row in support}
    query_digests = {row["image"]["sha256"] for row in query}
    if support_digests & query_digests:
        raise ValueError("Support and query share RGB bytes under different keys.")
    missing_query = [name for name in classes if not any(_has_non_crowd_class(row, name) for row in query)]
    if missing_query:
        raise ValueError(f"Query split lacks non-crowd images for novel classes: {missing_query}")
    if not generalized:
        allowed = set(classes)
        for row in query:
            if not _row_classes(row) & allowed:
                raise ValueError(f"Query row has no novel-class box: {row['sample_id']}")


def _episodes(
    novel: list[dict[str, Any]],
    classes: list[str],
    shots: int,
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample independent deterministic N-way K-shot episodes from the full novel pool.

    Args:
        novel: Full novel-partition rows.
        classes: Novel class names, forming the N-way episode.
        shots: Support images per class in each episode.
        count: Number of episodes to write.
        seed: Sampling seed mixed into each episode's hash order.

    Returns:
        One record per episode naming its classes, shots, support ids and disjoint query ids.
    """
    episodes: list[dict[str, Any]] = []
    for index in range(count):
        ep_support = _sample_shots(novel, classes, shots, seed, episode=index)
        ep_query = _query_rows(novel, ep_support)
        episodes.append(
            {
                "episode": index,
                "classes": list(classes),
                "shots": shots,
                "support": [row["sample_id"] for row in ep_support],
                "query": [row["sample_id"] for row in ep_query],
            }
        )
    return episodes


def _row_classes(row: dict[str, Any]) -> set[str]:
    """Return the canonical classes present in one detection row.

    Args:
        row: Detection index row.

    Returns:
        The set of box class names.
    """
    return {box["class"] for box in row["targets"]["detection"]["boxes"]}


def _non_crowd_classes(row: dict[str, Any]) -> set[str]:
    """Return the canonical classes with at least one non-crowd box in one row.

    Args:
        row: Detection index row.

    Returns:
        The set of non-crowd box class names.
    """
    return {box["class"] for box in row["targets"]["detection"]["boxes"] if not box.get("iscrowd")}


def _has_non_crowd_class(row: dict[str, Any], name: str) -> bool:
    """Whether one detection row carries a non-crowd box of the given class.

    Args:
        row: Detection index row.
        name: Canonical class name to look for.

    Returns:
        True when at least one non-crowd box has that class.
    """
    return any(
        box["class"] == name and not box.get("iscrowd")
        for box in row["targets"]["detection"]["boxes"]
    )


def _class_split(
    config: DetectionConfig, novel_labels: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build a class split from the novel labels, or load an explicit one.

    Args:
        config: Detection recipe supplying ``class_split`` and
            ``min_instances``.
        novel_labels: Normalized detection rows of the novel selection.

    Returns:
        A class-split document with base, novel, synonyms, excluded and counts.

    Raises:
        ValueError: If an explicit split is malformed or the minimum is not
            positive.
    """
    if config.min_instances <= 0:
        raise ValueError("min_instances must be positive.")
    if config.class_split is None:
        return build_class_split(novel_labels, config.min_instances)
    path = config.class_split.expanduser()
    document: dict[str, Any] = json.loads(path.read_text())
    try:
        if not isinstance(document["base"], list) or not isinstance(document["novel"], list):
            raise TypeError("class lists must be arrays")
        base = [str(name) for name in document["base"]]
        novel = [str(name) for name in document["novel"]]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Class split needs 'base' and 'novel' lists: {path}") from error
    return {
        "base": base,
        "novel": novel,
        "synonyms": dict(document.get("synonyms", {})),
        "excluded": list(document.get("excluded", [])),
        "counts": {"base": len(base), "novel": len(novel)},
    }


def _classes_document(split: dict[str, Any]) -> dict[str, Any]:
    """Serialize the dataset's class split as ``classes.json``.

    Args:
        split: Class-split document.

    Returns:
        A schema-1 classes document with base, novel, synonyms and excluded
        lists plus their counts.
    """
    return {
        "schema": 1,
        "base": list(split["base"]),
        "novel": list(split["novel"]),
        "synonyms": dict(split["synonyms"]),
        "excluded": list(split["excluded"]),
        "counts": {"base": len(split["base"]), "novel": len(split["novel"])},
    }


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    """Encode one partition as newline-delimited JSON.

    Args:
        rows: JSON-serializable records.

    Returns:
        One sorted-key object per line.
    """
    return b"".join(
        (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode() for row in rows
    )


def _selection_name(root: Path, manifest_path: Path) -> str:
    """Name a selection relative to ``selections/`` for the dataset document.

    Args:
        root: Data root holding the selections.
        manifest_path: Selection ``manifest.json`` path.

    Returns:
        The selection name such as ``coco/train-train-3500-seed42``, or the
        path relative to the root when the manifest lives outside the layer.
    """
    path = manifest_path.expanduser().resolve()
    selections = (root / "selections").resolve()
    if path.is_relative_to(selections):
        return path.parent.relative_to(selections).as_posix()
    return path.relative_to(root).as_posix()
