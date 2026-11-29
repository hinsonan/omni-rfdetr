"""Row-level construction for one collection partition.

Joins a COCO train-source manifest with its pseudo-depth labels, validates every
asset and geometry, and returns the index rows written to ``train.jsonl`` /
``val.jsonl``. Publication lives in ``collection``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from omni.core.coco import index_annotations
from omni.core.storage import file_record, safe_path, verify_record
from omni.depth.core.depth_arrays import read_depth_label, validate_depth_label

#: Below this fraction of valid depth pixels a row is reported, never dropped.
LOW_COVERAGE_FRACTION = 0.1
#: Cap on the byte-identical source pairs listed in the collection report.
MAX_LISTED_EXACT_DUPLICATES = 100
#: Manifest status for an image the teacher found entirely sky/invalid.
SKIPPED_SUPERVISION = "skipped_empty_supervision"


def read_manifest(root: Path, path: Path, *, allow_skipped: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a completed manifest and its integrity record.

    Every input manifest must live under the data root so the relative asset
    paths it records stay meaningful.

    Args:
        root: Data root that must contain ``path``.
        path: Manifest file to read.
        allow_skipped: Accept ``skipped_empty_supervision`` samples, which depth
            labelling writes when the teacher finds no valid non-sky pixels. Such
            samples still have to be excluded from rows by the caller.

    Returns:
        A tuple of the parsed manifest and its on-disk record.

    Raises:
        ValueError: If the manifest is outside ``root``, is not a complete
            schema-1 manifest, has no samples, or holds a disallowed status.
    """
    path = path.expanduser().resolve()
    if not path.is_relative_to(root):
        raise ValueError("All input manifests must be inside --root.")
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema") != 1 or manifest.get("status") != "complete":
        raise ValueError(f"Expected a complete schema-1 manifest: {path}")
    allowed = {"complete", SKIPPED_SUPERVISION} if allow_skipped else {"complete"}
    if not manifest.get("samples") or any(s.get("status") not in allowed for s in manifest["samples"]):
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
        with verify_record(root, asset, checked).open("r", encoding="utf-8") as handle:
            documents[kind] = json.load(handle)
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
    *,
    skipped: Collection[str] = frozenset(),
    dedupe_exact: bool = False,
) -> tuple[
    list[dict[str, Any]], set[str], list[dict[str, Any]], list[str], list[dict[str, str]]
]:
    """Build index rows for one annotated partition, excluding all-sky labels.

    Args:
        root: Collection data root.
        split: Partition name written into every row.
        role: Source role the depth labels must record.
        data: Loaded COCO partition.
        depth_rows: Pseudo-depth samples indexed by image key.
        depth: Full pseudo-depth manifest, supplying the teacher recipe.
        checked: Digest cache of already verified files, updated in place.
        used_keys: Image keys already claimed; updated in place.
        skipped: Image keys whose labels carry no valid non-sky pixels.
        dedupe_exact: Drop later images with RGB bytes already published in this
            partition instead of failing. Samples are visited in image-key order,
            so the lowest key survives independently of manifest order.

    Returns:
        A tuple of rows, RGB digests, low-coverage reports, the skipped keys that
        actually occurred in this selection, and the dropped byte-identical pairs.

    Raises:
        ValueError: If an image key repeats, or if RGB bytes repeat while
            ``dedupe_exact`` is off.
    """
    rows: list[dict[str, Any]] = []
    hashes: set[str] = set()
    by_hash: dict[str, str] = {}
    low_coverage: list[dict[str, Any]] = []
    skipped_here: list[str] = []
    dropped: list[dict[str, str]] = []
    for sample in sorted(data.source["samples"], key=lambda s: s["image_key"]):
        key = sample["image_key"]
        if key in used_keys:
            raise ValueError(f"Duplicate/overlapping train/val image key: {key}")
        used_keys.add(key)
        if key in skipped:
            skipped_here.append(key)
            continue
        row = collection_row(root, split, role, sample, data, depth_rows, depth, checked)
        digest = row["image"]["sha256"]
        if digest in by_hash:
            if not dedupe_exact:
                raise ValueError(
                    f"Duplicate RGB bytes in {split}: {key} matches {by_hash[digest]}; "
                    "pass --dedupe-exact to drop the later image."
                )
            used_keys.discard(key)
            dropped.append({"kept": by_hash[digest], "dropped": key, "sha256": digest})
            continue
        by_hash[digest] = key
        hashes.add(digest)
        rows.append(row)
        fraction = row["targets"]["depth"]["valid_fraction"]
        if fraction < LOW_COVERAGE_FRACTION:
            low_coverage.append({"sample_id": key, "valid_fraction": fraction})
    return rows, hashes, low_coverage, skipped_here, dropped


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
        root, depth_rows, depth, checked, key, image_id, role, rgb, data.source_input["path"], wh
    )
    require_pose_identity(data, image_id, key)
    pose_count = sum(a["num_keypoints"] > 0 for a in data.poses[image_id])
    return row_payload(split, key, image_id, sample, data, rgb, wh, label, depth_asset, fraction, pose_count)


def extra_rows(
    root: Path,
    source: dict[str, Any],
    source_input: dict[str, Any],
    depth_rows: dict[str, Any],
    depth: dict[str, Any],
    checked: dict[str, str],
    used_keys: set[str],
    *,
    skipped: Collection[str] = frozenset(),
) -> tuple[list[dict[str, Any]], set[str], list[dict[str, Any]], list[str]]:
    """Build depth-only rows for a non-COCO RGB corpus.

    These rows carry no instance or pose targets: the corpus has no annotations in
    the collection's taxonomy, so joining one would fabricate a class namespace.

    Args:
        root: Collection data root.
        source: Source manifest of the extra corpus.
        source_input: Integrity record of that manifest.
        depth_rows: Pseudo-depth samples indexed by image key.
        depth: Full pseudo-depth manifest, supplying the teacher recipe.
        checked: Digest cache of already verified files, updated in place.
        used_keys: Image keys already claimed by other partitions; updated in place.
        skipped: Image keys whose labels carry no valid non-sky pixels.

    Returns:
        A tuple of:
            rows: Depth-only index rows for the extra partition.
            hashes: SHA256 of every RGB asset, for overlap checks.
            low_coverage: Samples below the low-coverage reporting threshold.
            skipped_here: Skipped keys that occurred in this selection.

    Raises:
        ValueError: If a key repeats, an asset is missing, or a depth label disagrees.
    """
    rows: list[dict[str, Any]] = []
    hashes: set[str] = set()
    low_coverage: list[dict[str, Any]] = []
    skipped_here: list[str] = []
    for sample in sorted(source["samples"], key=lambda s: s["image_key"]):
        key = sample["image_key"]
        if key in used_keys:
            raise ValueError(f"Duplicate/overlapping extra image key: {key}")
        used_keys.add(key)
        if key in skipped:
            skipped_here.append(key)
            continue
        rgb, wh = _extra_rgb(root, sample, checked, key)
        label, depth_asset, fraction = require_depth(
            root, depth_rows, depth, checked, key, sample["id"], source["role"], rgb, source_input["path"], wh
        )
        rows.append(_extra_row(key, source, source_input, sample, rgb, wh, label, depth_asset, fraction))
        if rgb["sha256"] in hashes:
            raise ValueError(f"Duplicate RGB bytes in extra: {key}")
        hashes.add(rgb["sha256"])
        if fraction < LOW_COVERAGE_FRACTION:
            low_coverage.append({"sample_id": key, "valid_fraction": fraction})
    return rows, hashes, low_coverage, skipped_here


def _extra_rgb(
    root: Path, sample: dict[str, Any], checked: dict[str, str], key: str
) -> tuple[dict[str, Any], list[int]]:
    """Verify a depth-only sample's single RGB asset and read its geometry.

    Args:
        root: Collection data root.
        sample: Source sample naming its assets.
        checked: Digest cache of already verified files, updated in place.
        key: Image key quoted in error messages.

    Returns:
        The RGB receipt and its ``[width, height]``.

    Raises:
        ValueError: If the sample has no single usable RGB asset.
    """
    assets = [a for a in sample["assets"] if a.get("role", "image") in {"rgb", "image"}]
    if len(assets) != 1:
        raise ValueError(f"Expected one RGB asset: {key}")
    rgb = assets[0]
    with Image.open(verify_record(root, rgb, checked)) as image:
        wh = [image.size[0], image.size[1]]
    if min(wh) <= 0:
        raise ValueError(f"RGB image has no usable geometry: {key}")
    return rgb, wh


def _extra_row(
    key: str,
    source: dict[str, Any],
    source_input: dict[str, Any],
    sample: dict[str, Any],
    rgb: dict[str, Any],
    wh: list[int],
    label: dict[str, Any],
    depth_asset: dict[str, Any],
    fraction: float,
) -> dict[str, Any]:
    """Assemble one depth-only index row for the extra partition.

    Args:
        key: Image key of the sample.
        source: Source manifest of the extra corpus.
        source_input: Integrity record of that manifest.
        sample: Source sample being indexed.
        rgb: Verified RGB receipt.
        wh: Source image ``[width, height]``.
        label: Pseudo-depth sample record.
        depth_asset: Verified pseudo-depth asset receipt.
        fraction: Share of the label grid carrying valid supervision.

    Returns:
        The row written to ``extra.jsonl``.
    """
    return {
        "sample_id": key,
        "partition": "extra",
        "source": {
            "dataset": source["dataset"],
            "version": source["version"],
            "split": source["split"],
            "image_id": sample["id"],
            "manifest": source_input["path"],
            "license": sample["image"].get("license"),
        },
        "image": {**rgb, "width": wh[0], "height": wh[1]},
        "targets": {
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


def extra_report(rows: list[dict[str, Any]], low_coverage: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize a depth-only partition for the collection report.

    Args:
        rows: Extra-partition index rows.
        low_coverage: Samples below the low-coverage reporting threshold.

    Returns:
        Image and depth-label counts plus the low-coverage sample list.
    """
    return {
        "images": len(rows),
        "depth_labels": len(rows),
        # Key name is a frozen on-disk contract; it embeds the 0.1 threshold.
        "depth_valid_fraction_below_0_1": low_coverage,
    }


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
    image_id: int | str,
    role: str,
    rgb: dict[str, Any],
    source_manifest: str,
    wh: list[int],
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Join one sample to its pseudo-depth label and validate the agreement.

    Args:
        root: Collection data root.
        depth_rows: Pseudo-depth samples indexed by image key.
        depth: Full pseudo-depth manifest, supplying the teacher recipe.
        checked: Digest cache of already verified files, updated in place.
        key: Image key of the sample.
        image_id: Source dataset id; compared opaquely, so int or string both work.
        role: Source role the label must have been generated for.
        rgb: Verified RGB receipt of the same image.
        source_manifest: Relative path of the source manifest the label must name.
        wh: Source image ``[width, height]``.

    Returns:
        A tuple of:
            label: The pseudo-depth sample record.
            depth_asset: Verified pseudo-depth asset receipt.
            fraction: Share of the label grid carrying valid supervision.

    Raises:
        ValueError: If the label is missing, names another selection, or disagrees
            with the recorded image or teacher geometry.
    """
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
    if label["input_manifest"] != source_manifest:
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


def split_report(rows: list[dict[str, Any]], low_coverage: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "images": len(rows),
        # Count only published rows so excluded all-sky images are not reported.
        "instances": sum(row["targets"]["instances"]["count"] for row in rows),
        "people_with_labeled_keypoints": sum(row["targets"]["pose"]["labeled_people"] for row in rows),
        "images_with_labeled_keypoints": sum(row["targets"]["pose"]["labeled_people"] > 0 for row in rows),
        "depth_labels": len(rows),
        # Key name is a frozen on-disk contract; it embeds the 0.1 threshold.
        "depth_valid_fraction_below_0_1": low_coverage,
    }
