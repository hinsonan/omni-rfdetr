"""Immutable, portable training indexes over existing COCO and pseudo-depth assets.

No images or annotations are copied. Preparation verifies checksums and geometry;
native evaluator annotations and immutable source manifests remain authoritative.
This module deliberately does not import torch or load a teacher.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from PIL import Image

from omni.depth_training.generate_data import download


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _file_record(root: Path, path: Path) -> dict[str, Any]:
    return {"path": path.relative_to(root).as_posix(), "sha256": download._hash(path), "bytes": path.stat().st_size}


def _verified(root: Path, record: dict[str, Any], checked: dict[str, str]) -> Path:
    path = download._path(root, record["path"])
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        raise ValueError(f"Missing or wrong-size asset: {path}")
    digest = checked.setdefault(record["path"], "")
    if not digest:
        digest = checked[record["path"]] = download._hash(path)
    if digest != record["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def _manifest(root: Path, path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    path = path.expanduser().resolve()
    if not path.is_relative_to(root):
        raise ValueError("All input manifests must be inside --root.")
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != 1 or manifest.get("status") != "complete":
        raise ValueError(f"Expected a complete schema-1 manifest: {path}")
    if not manifest.get("samples") or any(s.get("status") != "complete" for s in manifest["samples"]):
        raise ValueError(f"Empty/incomplete source samples: {path}")
    return manifest, _file_record(root, path)


def _coco_index(document: dict[str, Any]) -> tuple[dict[int, Any], dict[int, list[Any]]]:
    """Validate unique IDs and references without rewriting native annotations."""
    images = {image["id"]: image for image in document["images"]}
    categories = {category["id"] for category in document["categories"]}
    if len(images) != len(document["images"]) or len(categories) != len(document["categories"]):
        raise ValueError("Duplicate COCO image/category IDs.")
    annotations: dict[int, list[Any]] = defaultdict(list)
    seen = set()
    for annotation in document["annotations"]:
        if annotation["id"] in seen or annotation["image_id"] not in images:
            raise ValueError("Duplicate annotation ID or annotation referencing an unknown image.")
        if annotation["category_id"] not in categories:
            raise ValueError("Annotation references an unknown category.")
        bbox = annotation["bbox"]
        if (
            len(bbox) != 4
            or not all(math.isfinite(v) for v in bbox)
            or min(bbox[2:]) < 0
            or not math.isfinite(annotation["area"])
            or annotation["area"] < 0
            or annotation.get("iscrowd", 0) not in (0, 1)
            or not isinstance(annotation.get("segmentation"), (list, dict))
        ):
            raise ValueError("Invalid COCO box/area/crowd/segmentation metadata.")
        seen.add(annotation["id"])
        annotations[annotation["image_id"]].append(annotation)
    return images, annotations


def _depth_geometry(root: Path, row: dict[str, Any], record: dict[str, Any], wh: list[int]) -> float:
    import numpy as np

    with np.load(download._path(root, record["path"]), allow_pickle=False) as arrays:
        inverse, mask = arrays["inverse_depth"], arrays["valid_mask"]
        if (
            inverse.ndim != 2
            or inverse.dtype not in (np.dtype("float16"), np.dtype("float32"))
            or mask.dtype != bool
            or mask.shape != inverse.shape
            or list(inverse.shape) != row["label_hw"]
            or arrays["original_wh"].tolist() != wh
            or row["original_wh"] != wh
            or arrays["teacher_hw"].tolist() != row["teacher_hw"]
            or len(row["teacher_hw"]) != 2
            or min(row["teacher_hw"]) <= 0
            or not np.isfinite(inverse).all()
            or (inverse[~mask] != 0).any()
            or not mask.any()
            or (inverse[mask] <= 0).any()
        ):
            raise ValueError(f"Invalid depth arrays/geometry: {record['path']}")
        fraction = float(mask.mean())
        if abs(fraction - row["valid_fraction"]) > 1e-8:
            raise ValueError(f"Depth validity statistics disagree: {record['path']}")
        return fraction


def collection_records(root: Path, collection: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield the complete integrity inventory for `omni data verify`."""
    yield from collection["inputs"]
    yield from collection["files"].values()
    yield from collection["annotation_sets"].values()
    for split in ("train", "val"):
        path = _verified(root, collection["files"][split], {})
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                yield row["image"]
                yield row["targets"]["depth"]["asset"]
    if "evaluation" in collection["files"]:
        bundle_path = _verified(root, collection["files"]["evaluation"], {})
        for benchmark in json.loads(bundle_path.read_text())["benchmarks"].values():
            path = _verified(root, benchmark["manifest"], {})
            source = json.loads(path.read_text())
            yield from source["sources"]
            yield from source["annotations"]
            for row in source["samples"]:
                yield from row["assets"]


def prepare_collection(args: argparse.Namespace) -> int:
    """Validate and publish an all-or-nothing collection, never overwriting another recipe."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.name):
        raise ValueError("--name must be 1-80 letters/digits/hyphens/underscores, starting with a letter/digit.")
    root = args.root.expanduser().resolve()
    if args.dry_run:
        return _prepare(args, root)
    with download._lock(root):
        return _prepare(args, root)


def _prepare(args: argparse.Namespace, root: Path) -> int:
    depth, depth_input = _manifest(root, args.depth_manifest)
    if (
        depth.get("kind") != "depth-pseudo-labels"
        or depth.get("recipe", {}).get("teacher") != "depth-anything/DA3MONO-LARGE"
    ):
        raise ValueError("Expected a completed DA3MONO-LARGE pseudo-depth manifest.")
    depth_rows = {row["image_key"]: row for row in depth["samples"]}
    if len(depth_rows) != len(depth["samples"]):
        raise ValueError("Duplicate image keys in depth manifest.")
    checked: dict[str, str] = {}
    inputs = [depth_input]
    annotation_sets = {}
    partitions = {}
    taxonomy: dict[str, Any] | None = None
    used_keys: set[str] = set()
    split_hashes: dict[str, set[str]] = {}
    report: dict[str, Any] = {"partitions": {}, "warnings": [], "evaluation_policy": "native benchmarks excluded"}
    for split, manifest_path, role in (("train", args.train_manifest, "train"), ("val", args.val_manifest, "dev")):
        source, source_input = _manifest(root, manifest_path)
        inputs.append(source_input)
        if source.get("dataset") != "coco" or source.get("split") != "train" or source.get("role") != role:
            raise ValueError(f"{split} requires a COCO train-source manifest with role={role}; no benchmark inputs.")
        documents = {}
        for kind, filename in (("instances", "annotations.json"), ("pose", "person_keypoints.json")):
            matches = [a for a in source["annotations"] if Path(a["path"]).name == filename]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {filename} annotation asset.")
            asset = matches[0]
            path = _verified(root, asset, checked)
            documents[kind] = json.loads(path.read_text())
            annotation_sets[f"coco_{split}_{kind}"] = asset
        current_taxonomy = {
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
        if taxonomy is not None and current_taxonomy != taxonomy:
            raise ValueError("Train/val category or keypoint definitions disagree.")
        taxonomy = current_taxonomy
        images, instances = _coco_index(documents["instances"])
        pose_images, poses = _coco_index(documents["pose"])
        expected_ids = {s["id"] for s in source["samples"]}
        if (
            len(expected_ids) != len(source["samples"])
            or set(images) != expected_ids
            or set(pose_images) != expected_ids
        ):
            raise ValueError("Annotation image sets must exactly match their source selection.")
        rows = []
        low_coverage = []
        hashes = set()
        for sample in sorted(source["samples"], key=lambda s: s["image_key"]):
            key, image_id = sample["image_key"], sample["id"]
            if key in used_keys:
                raise ValueError(f"Duplicate/overlapping train/val image key: {key}")
            used_keys.add(key)
            rgb_assets = [a for a in sample["assets"] if a.get("role", "image") in {"rgb", "image"}]
            if len(rgb_assets) != 1:
                raise ValueError(f"Expected one RGB asset: {key}")
            rgb = rgb_assets[0]
            rgb_path = _verified(root, rgb, checked)
            hashes.add(rgb["sha256"])
            image = images[image_id]
            wh = [image["width"], image["height"]]
            if min(wh) <= 0 or any(
                pose_images[image_id][field] != image[field] for field in ("width", "height", "file_name")
            ):
                raise ValueError(f"COCO instance/pose image geometry disagrees: {key}")
            with Image.open(rgb_path) as actual:
                if list(actual.size) != wh:
                    raise ValueError(f"RGB dimensions disagree with annotations: {key}")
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
            if label["input_manifest"] != source_input["path"]:
                raise ValueError(f"Depth label references another source selection: {key}")
            assets = [a for a in label["assets"] if a.get("role") == "pseudo_inverse_depth"]
            if len(assets) != 1:
                raise ValueError(f"Expected exactly one pseudo-depth asset: {key}")
            _verified(root, assets[0], checked)
            fraction = _depth_geometry(root, label, assets[0], wh)
            if label["label_hw"] != [depth["recipe"]["label_size"]] * 2:
                raise ValueError(f"Depth dimensions disagree with the teacher recipe: {key}")
            if fraction < 0.1:
                low_coverage.append({"sample_id": key, "valid_fraction": fraction})
            object_lookup = {a["id"]: a for a in instances[image_id]}
            for person in poses[image_id]:
                obj = object_lookup.get(person["id"])
                if obj is None or any(obj[field] != person[field] for field in ("category_id", "bbox", "iscrowd")):
                    raise ValueError(f"Pose/instance identity disagrees: {key}/{person['id']}")
                if len(person["keypoints"]) != 51 or any(v not in (0, 1, 2) for v in person["keypoints"][2::3]):
                    raise ValueError(f"Expected COCO 17-joint keypoints with visibility 0/1/2: {key}")
                if sum(v > 0 for v in person["keypoints"][2::3]) != person["num_keypoints"]:
                    raise ValueError(f"Keypoint count disagrees: {key}")
                if not all(math.isfinite(value) for value in person["keypoints"]):
                    raise ValueError(f"Non-finite keypoint coordinates: {key}")
            pose_count = sum(a["num_keypoints"] > 0 for a in poses[image_id])
            rows.append(
                {
                    "sample_id": key,
                    "partition": split,
                    "source": {
                        "dataset": "coco",
                        "version": source["version"],
                        "split": "train2017",
                        "image_id": image_id,
                        "manifest": source_input["path"],
                        "license_id": sample["image"].get("license"),
                    },
                    "image": {**rgb, "width": wh[0], "height": wh[1]},
                    "targets": {
                        "instances": {
                            "annotation_set": f"coco_{split}_instances",
                            "image_id": image_id,
                            "state": "present" if instances[image_id] else "annotated_empty",
                            "count": len(instances[image_id]),
                        },
                        "pose": {
                            "annotation_set": f"coco_{split}_pose",
                            "image_id": image_id,
                            "state": "present" if pose_count else "no_labeled_keypoints",
                            "labeled_people": pose_count,
                        },
                        "depth": {
                            "asset": assets[0],
                            "kind": "relative_inverse_depth",
                            "supervision": "pseudo",
                            "valid_fraction": fraction,
                            "label_hw": label["label_hw"],
                            "teacher_hw": label["teacher_hw"],
                        },
                    },
                }
            )
        partitions[split] = rows
        split_hashes[split] = hashes
        report["partitions"][split] = {
            "images": len(rows),
            "instances": sum(len(v) for v in instances.values()),
            "people_with_labeled_keypoints": sum(a["num_keypoints"] > 0 for people in poses.values() for a in people),
            "images_with_labeled_keypoints": sum(row["targets"]["pose"]["labeled_people"] > 0 for row in rows),
            "depth_labels": len(rows),
            "depth_valid_fraction_below_0_1": low_coverage,
        }
        if low_coverage:
            report["warnings"].append(
                f"{split}: {len(low_coverage)} images have <10% valid depth; retained, not filtered."
            )
    if split_hashes["train"] & split_hashes["val"]:
        raise ValueError("Train/val contain identical image bytes under different keys.")
    report["train_val_overlap"] = 0
    report["unused_depth_labels"] = len(set(depth_rows) - used_keys)
    evaluation: dict[str, Any] | None = None
    if args.eval_manifest:
        from omni.depth_training.eval_depth import _preflight

        eval_sources = [_manifest(root, p)[0] for p in args.eval_manifest]
        names = [m["dataset"] for m in eval_sources]
        if len(set(names)) != len(names) or set(names) - {"da2k", "diode", "nyuv2", "kitti"}:
            raise ValueError("Pin at most one selection per supported depth benchmark.")
        kitti_split = next((m["split"] for m in eval_sources if m["dataset"] == "kitti"), "eigen_benchmark")
        selections = _preflight(
            argparse.Namespace(
                manifest=args.eval_manifest,
                benchmarks=names,
                max_images=None,
                kitti_split=kitti_split,
                kitti_crop="none" if kitti_split == "eigen_benchmark" else "garg",
                nyuv2_crop="standard",
            ),
            root,
        )
        evaluation = {"schema": 1, "kind": "omni-held-out-depth", "role": "eval", "benchmarks": {}}
        for selection, source in zip(selections, eval_sources, strict=True):
            if used_keys & {row["image_key"] for row in selection["rows"]}:
                raise ValueError("Held-out benchmark overlaps train/val image keys.")
            training_hashes = split_hashes["train"] | split_hashes["val"]
            if any(
                asset["sha256"] in training_hashes
                for row in selection["rows"]
                for asset in row["assets"]
                if asset.get("role", "rgb") == "rgb"
            ):
                raise ValueError("Held-out benchmark overlaps train/val RGB bytes under different image keys.")
            inputs.append(selection["manifest"])
            evaluation["benchmarks"][selection["name"]] = {
                "manifest": selection["manifest"],
                "split": source["split"],
                "images": len(selection["rows"]),
                "full_count": selection["benchmark_full_count"],
                "full_benchmark": len(selection["rows"]) == selection["benchmark_full_count"],
                "selection_sha256": selection["selection_sha256"],
            }
        report["evaluation"] = evaluation["benchmarks"]
    base = f"collections/{args.name}"
    payloads = {
        "taxonomy": _json_bytes(taxonomy),
        "report": _json_bytes(report),
        **{
            split: b"".join((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode() for row in rows)
            for split, rows in partitions.items()
        },
    }
    filenames = {"taxonomy": "taxonomy.json", "report": "report.json", "train": "train.jsonl", "val": "val.jsonl"}
    if evaluation is not None:
        payloads["evaluation"] = _json_bytes(evaluation)
        filenames["evaluation"] = "evaluation.json"
    collection = {
        "schema": 1,
        "kind": "omni-training-collection",
        "name": args.name,
        "builder_sha256": download._hash(Path(__file__)),
        "counts": {split: len(rows) for split, rows in partitions.items()},
        "inputs": inputs,
        "annotation_sets": annotation_sets,
        "depth_recipe": depth["recipe"],
        "teacher": depth["teacher"],
        "conventions": {
            "paths": "relative to data root",
            "boxes": "native COCO xywh pixels",
            "keypoints": "COCO xyv pixels; v=0 unlabeled,1 occluded,2 visible",
            "depth": "relative inverse depth, larger=nearer, not meters; square grid covers full image",
            "validation": "COCO train-source dev partition; depth is teacher agreement, not independent accuracy",
        },
        "files": {
            key: {
                "path": f"{base}/{filenames[key]}",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
            }
            for key, payload in payloads.items()
        },
    }
    outputs = {filenames[key]: payload for key, payload in payloads.items()}
    outputs["collection.json"] = _json_bytes(collection)
    print(
        f"Validated train={len(partitions['train'])}, val={len(partitions['val'])}; "
        "no overlap; all assets SHA256 checked."
    )
    for warning in report["warnings"]:
        print(f"Warning: {warning}")
    destination = download._path(root, base)
    if args.dry_run:
        print(f"Dry run: would write {destination}; no assets copied or outputs written.")
        return 0
    if destination.exists():
        if set(p.name for p in destination.iterdir()) != set(outputs) or any(
            not (destination / name).is_file() or (destination / name).read_bytes() != payload
            for name, payload in outputs.items()
        ):
            raise ValueError(f"Existing collection differs; choose another --name. Nothing overwritten: {destination}")
        print(f"Already prepared and verified: {destination}")
        return 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Staging is private to this operation; publication is a single directory rename.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as temporary:
        staging = Path(temporary) / args.name
        staging.mkdir()
        for name, payload in outputs.items():
            (staging / name).write_bytes(payload)
        staging.rename(destination)
    print(f"Prepared: {destination}")
    return 0
