"""Row-level construction for one collection partition.

Joins a COCO train-source manifest with its pseudo-depth labels, validates every
asset and geometry, and returns the index rows written to ``train.jsonl`` /
``val.jsonl``. Publication lives in ``collection_io``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from omni.depth_training.core.coco import index_annotations
from omni.depth_training.core.depth_arrays import read_depth_label, validate_depth_label
from omni.depth_training.core.storage import file_record, safe_path, verify_record

#: Below this fraction of valid depth pixels a row is reported, never dropped.
LOW_COVERAGE_FRACTION = 0.1


def read_manifest(root: Path, path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a completed manifest and its integrity record.

    Every input manifest must live under the data root so the relative asset
    paths it records stay meaningful.
    """
    path = path.expanduser().resolve()
    if not path.is_relative_to(root):
        raise ValueError("All input manifests must be inside --root.")
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != 1 or manifest.get("status") != "complete":
        raise ValueError(f"Expected a complete schema-1 manifest: {path}")
    if not manifest.get("samples") or any(s.get("status") != "complete" for s in manifest["samples"]):
        raise ValueError(f"Empty/incomplete source samples: {path}")
    return manifest, file_record(root, path)


def depth_geometry(root: Path, row: dict[str, Any], record: dict[str, Any], wh: list[int]) -> float:
    """Validate the stored label arrays against the source image geometry."""
    if row["original_wh"] != wh:
        raise ValueError(f"Depth original geometry disagrees: {record['path']}")
    label = read_depth_label(safe_path(root, record["path"]))
    return validate_depth_label(
        label,
        label_hw=row["label_hw"],
        original_wh=wh,
        teacher_hw=row["teacher_hw"],
        expected_fraction=row["valid_fraction"],
    )


@dataclass
class SplitData:
    """One COCO partition, indexed for row construction."""

    source: dict[str, Any]
    source_input: dict[str, Any]
    documents: dict[str, Any]
    taxonomy: dict[str, Any]
    images: dict[int, Any]
    instances: dict[int, list[Any]]
    pose_images: dict[int, Any]
    poses: dict[int, list[Any]]


def load_split(
    root: Path,
    source: dict[str, Any],
    source_input: dict[str, Any],
    split: str,
    checked: dict[str, str],
) -> tuple[SplitData, dict[str, Any]]:
    documents = {}
    annotation_sets: dict[str, Any] = {}
    for kind, filename in (("instances", "annotations.json"), ("pose", "person_keypoints.json")):
        matches = [a for a in source["annotations"] if Path(a["path"]).name == filename]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {filename} annotation asset.")
        asset = matches[0]
        documents[kind] = json.loads(verify_record(root, asset, checked).read_text())
        annotation_sets[f"coco_{split}_{kind}"] = asset
    taxonomy = {
        "namespace": "coco2017",
        "categories": documents["instances"]["categories"],
        "pose_categories": documents["pose"]["categories"],
        "category_id_to_contiguous": {
            str(c["id"]): i
            for i, c in enumerate(sorted(documents["instances"]["categories"], key=lambda c: c["id"]))
        },
    }
    pose_categories = documents["pose"]["categories"]
    if len(pose_categories) != 1 or pose_categories[0]["id"] != 1 or len(pose_categories[0]["keypoints"]) != 17:
        raise ValueError("Expected the COCO person category with 17 keypoints.")
    images, instances = index_annotations(documents["instances"])
    pose_images, poses = index_annotations(documents["pose"])
    expected_ids = {s["id"] for s in source["samples"]}
    if len(expected_ids) != len(source["samples"]) or set(images) != expected_ids or set(pose_images) != expected_ids:
        raise ValueError("Annotation image sets must exactly match their source selection.")
    split_data = SplitData(source, source_input, documents, taxonomy, images, instances, pose_images, poses)
    return split_data, annotation_sets


def split_rows(
    root: Path,
    split: str,
    role: str,
    data: SplitData,
    depth_rows: dict[str, Any],
    depth: dict[str, Any],
    checked: dict[str, str],
    used_keys: set[str],
) -> tuple[list[dict[str, Any]], set[str], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    hashes: set[str] = set()
    low_coverage: list[dict[str, Any]] = []
    for sample in sorted(data.source["samples"], key=lambda s: s["image_key"]):
        key = sample["image_key"]
        if key in used_keys:
            raise ValueError(f"Duplicate/overlapping train/val image key: {key}")
        used_keys.add(key)
        row = collection_row(root, split, role, sample, data, depth_rows, depth, checked)
        rows.append(row)
        hashes.add(row["image"]["sha256"])
        fraction = row["targets"]["depth"]["valid_fraction"]
        if fraction < LOW_COVERAGE_FRACTION:
            low_coverage.append({"sample_id": key, "valid_fraction": fraction})
    return rows, hashes, low_coverage


def collection_row(
    root: Path,
    split: str,
    role: str,
    sample: dict[str, Any],
    data: SplitData,
    depth_rows: dict[str, Any],
    depth: dict[str, Any],
    checked: dict[str, str],
) -> dict[str, Any]:
    key, image_id = sample["image_key"], sample["id"]
    rgb, wh = require_rgb(root, sample, data, checked, key, image_id)
    label, depth_asset, fraction = require_depth(
        root, depth_rows, depth, checked, key, image_id, role, rgb, data, wh
    )
    require_pose_identity(data, image_id, key)
    pose_count = sum(a["num_keypoints"] > 0 for a in data.poses[image_id])
    return row_payload(split, key, image_id, sample, data, rgb, wh, label, depth_asset, fraction, pose_count)


def require_rgb(
    root: Path,
    sample: dict[str, Any],
    data: SplitData,
    checked: dict[str, str],
    key: str,
    image_id: int,
) -> tuple[dict[str, Any], list[int]]:
    rgb_assets = [a for a in sample["assets"] if a.get("role", "image") in {"rgb", "image"}]
    if len(rgb_assets) != 1:
        raise ValueError(f"Expected one RGB asset: {key}")
    rgb = rgb_assets[0]
    rgb_path = verify_record(root, rgb, checked)
    image = data.images[image_id]
    wh = [image["width"], image["height"]]
    if min(wh) <= 0 or any(
        data.pose_images[image_id][field] != image[field] for field in ("width", "height", "file_name")
    ):
        raise ValueError(f"COCO instance/pose image geometry disagrees: {key}")
    with Image.open(rgb_path) as actual:
        if list(actual.size) != wh:
            raise ValueError(f"RGB dimensions disagree with annotations: {key}")
    return rgb, wh


def require_depth(
    root: Path,
    depth_rows: dict[str, Any],
    depth: dict[str, Any],
    checked: dict[str, str],
    key: str,
    image_id: int,
    role: str,
    rgb: dict[str, Any],
    data: SplitData,
    wh: list[int],
) -> tuple[dict[str, Any], dict[str, Any], float]:
    if key not in depth_rows:
        raise ValueError(f"Missing depth label: {key}")
    label = depth_rows[key]
    if (
        label["id"] != image_id
        or label["role"] != role
        or label["image"]["sha256"] != rgb["sha256"]
        or label["image"]["path"] != rgb["path"]
    ):
        raise ValueError(f"Depth source image/role disagrees: {key}")
    if label["input_manifest"] != data.source_input["path"]:
        raise ValueError(f"Depth label references another source selection: {key}")
    assets = [a for a in label["assets"] if a.get("role") == "pseudo_inverse_depth"]
    if len(assets) != 1:
        raise ValueError(f"Expected exactly one pseudo-depth asset: {key}")
    depth_asset = assets[0]
    verify_record(root, depth_asset, checked)
    fraction = depth_geometry(root, label, depth_asset, wh)
    label_size = depth["recipe"]["label_size"]
    if label["label_hw"] != [label_size, label_size]:
        raise ValueError(f"Depth dimensions disagree with the teacher recipe: {key}")
    return label, depth_asset, fraction


def row_payload(
    split: str,
    key: str,
    image_id: int,
    sample: dict[str, Any],
    data: SplitData,
    rgb: dict[str, Any],
    wh: list[int],
    label: dict[str, Any],
    depth_asset: dict[str, Any],
    fraction: float,
    pose_count: int,
) -> dict[str, Any]:
    return {
        "sample_id": key,
        "partition": split,
        "source": {
            "dataset": "coco",
            "version": data.source["version"],
            "split": "train2017",
            "image_id": image_id,
            "manifest": data.source_input["path"],
            "license_id": sample["image"].get("license"),
        },
        "image": {**rgb, "width": wh[0], "height": wh[1]},
        "targets": {
            "instances": {
                "annotation_set": f"coco_{split}_instances",
                "image_id": image_id,
                "state": "present" if data.instances[image_id] else "annotated_empty",
                "count": len(data.instances[image_id]),
            },
            "pose": {
                "annotation_set": f"coco_{split}_pose",
                "image_id": image_id,
                "state": "present" if pose_count else "no_labeled_keypoints",
                "labeled_people": pose_count,
            },
            "depth": {
                "asset": depth_asset,
                "kind": "relative_inverse_depth",
                "supervision": "pseudo",
                "valid_fraction": fraction,
                "label_hw": label["label_hw"],
                "teacher_hw": label["teacher_hw"],
            },
        },
    }


def require_pose_identity(data: SplitData, image_id: int, key: str) -> None:
    object_lookup = {a["id"]: a for a in data.instances[image_id]}
    for person in data.poses[image_id]:
        obj = object_lookup.get(person["id"])
        if obj is None or any(obj[field] != person[field] for field in ("category_id", "bbox", "iscrowd")):
            raise ValueError(f"Pose/instance identity disagrees: {key}/{person['id']}")
        if len(person["keypoints"]) != 51 or any(v not in (0, 1, 2) for v in person["keypoints"][2::3]):
            raise ValueError(f"Expected COCO 17-joint keypoints with visibility 0/1/2: {key}")
        if sum(v > 0 for v in person["keypoints"][2::3]) != person["num_keypoints"]:
            raise ValueError(f"Keypoint count disagrees: {key}")
        if not all(math.isfinite(value) for value in person["keypoints"]):
            raise ValueError(f"Non-finite keypoint coordinates: {key}")


def split_report(
    rows: list[dict[str, Any]], data: SplitData, low_coverage: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "images": len(rows),
        "instances": sum(len(v) for v in data.instances.values()),
        "people_with_labeled_keypoints": sum(
            a["num_keypoints"] > 0 for people in data.poses.values() for a in people
        ),
        "images_with_labeled_keypoints": sum(row["targets"]["pose"]["labeled_people"] > 0 for row in rows),
        "depth_labels": len(rows),
        # Key name is a frozen on-disk contract; it embeds the 0.1 threshold.
        "depth_valid_fraction_below_0_1": low_coverage,
    }
