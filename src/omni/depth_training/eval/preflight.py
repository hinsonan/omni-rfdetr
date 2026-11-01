"""Held-out benchmark manifest selection and validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from omni.depth_training.core.metrics import native_mask, pairwise_metrics
from omni.depth_training.core.storage import file_record, verify_record
from omni.depth_training.eval.assets import asset_for_role, load_ground_truth
from omni.depth_training.eval.config import EvalConfig
from omni.depth_training.eval.types import Selection

#: Benchmark name -> manifest split. KITTI's split also depends on ``--kitti-split``.
BENCHMARKS = {"da2k": "test", "diode": "val", "nyuv2": "test", "kitti": "eigen"}
#: Benchmark name -> official full-image count, for the default KITTI protocol.
FULL_COUNTS = {"da2k": 1033, "diode": 771, "nyuv2": 654, "kitti": 652}
#: Full-image count for the legacy raw Eigen-697 KITTI targets.
KITTI_RAW_FULL_COUNT = 697


def preflight(config: EvalConfig, root: Path) -> list[Selection]:
    candidates = _group_candidates(_manifest_paths(config, root), config, root)
    checked: dict[str, str] = {}
    selections: list[Selection] = []
    seen: set[str] = set()
    for name in config.benchmarks:
        path, manifest, full_count = _select_manifest(name, config, candidates[name])
        _validate_manifest(name, config, manifest, path)
        rows = _validated_rows(config, manifest, path)
        pairs, annotation_records, index_count = _prepare_extras(name, config, manifest, root, checked)
        _verify_samples(name, config, rows, pairs, root, checked, seen)
        selections.append(
            _selection(name, root, path, manifest, rows, pairs, annotation_records, full_count, index_count)
        )
        print(f"Validated {name}: {len(rows)}/{len(manifest['samples'])} manifest images; full benchmark={full_count}.")
    return selections


def _manifest_paths(config: EvalConfig, root: Path) -> list[Path]:
    return list(config.manifest) if config.manifest else sorted((root / "manifests").glob("*/manifest.json"))


def _group_candidates(
    paths: list[Path], config: EvalConfig, root: Path
) -> dict[str, list[tuple[Path, dict[str, Any]]]]:
    candidates: dict[str, list[tuple[Path, dict[str, Any]]]] = {name: [] for name in config.benchmarks}
    for path in paths:
        path = path.expanduser().resolve()
        if not path.is_relative_to(root):
            raise ValueError("Benchmark manifests must be inside --root.")
        manifest = json.loads(path.read_text())
        name = manifest.get("dataset")
        if name not in candidates:
            if config.manifest:
                raise ValueError(f"Explicit manifest is not a requested held-out benchmark: {path}")
            continue
        if name == "kitti" and manifest.get("split") != config.kitti_split:
            if config.manifest:
                raise ValueError(f"KITTI manifest does not match --kitti-split {config.kitti_split}: {path}")
            continue
        candidates[name].append((path, manifest))
    return candidates


def _select_manifest(
    name: str, config: EvalConfig, matches: list[tuple[Path, dict[str, Any]]]
) -> tuple[Path, dict[str, Any], int]:
    expected_full = _expected_full(name, config)
    if len(matches) > 1 and not config.manifest:
        full = [
            (path, manifest)
            for path, manifest in matches
            if manifest.get("status") == "complete"
            and manifest.get("requested_images") is None
            and len(manifest.get("samples", [])) == expected_full
        ]
        if len(full) == 1:
            matches = full
            print(f"Using complete full {name} manifest: {matches[0][0].parent.name}")
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} manifest, found {len(matches)}; use --manifest to select explicitly.")
    path, manifest = matches[0]
    return path, manifest, expected_full


def _expected_full(name: str, config: EvalConfig) -> int:
    if name == "kitti" and config.kitti_split != "eigen_benchmark":
        return KITTI_RAW_FULL_COUNT
    return FULL_COUNTS[name]


def _validate_manifest(name: str, config: EvalConfig, manifest: dict[str, Any], path: Path) -> None:
    expected_split = config.kitti_split if name == "kitti" else BENCHMARKS[name]
    if manifest.get("schema") != 1:
        raise ValueError(f"Expected a schema-1 manifest: {path}")
    if manifest.get("status") != "complete":
        raise ValueError(f"Expected a complete manifest: {path}")
    if manifest.get("role") != "eval":
        raise ValueError(f"Expected an eval-role manifest: {path}")
    if manifest.get("split") != expected_split:
        raise ValueError(f"Expected split {expected_split} for {name}: {path}")
    if not manifest.get("samples"):
        raise ValueError(f"Expected selected samples: {path}")
    if any(sample.get("status") != "complete" for sample in manifest["samples"]):
        raise ValueError(f"Expected complete selected samples: {path}")
    if name == "kitti":
        prefix = "eigen-benchmark-652-improved" if config.kitti_split == "eigen_benchmark" else "eigen-697-raw"
        if not manifest.get("version", "").startswith(prefix):
            raise ValueError(f"This KITTI protocol requires prepared {prefix} targets; no raw/improved substitution.")


def _validated_rows(config: EvalConfig, manifest: dict[str, Any], path: Path) -> list[dict[str, Any]]:
    rows = sorted(manifest["samples"], key=lambda sample: sample["image_key"])
    if len({row["image_key"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate image keys in {path}.")
    if config.max_images is not None:
        rows = rows[: config.max_images]
    return rows


def _prepare_extras(
    name: str,
    config: EvalConfig,
    manifest: dict[str, Any],
    root: Path,
    checked: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]], int | None]:
    pairs: dict[str, Any] = {}
    annotation_records: list[dict[str, Any]] = []
    index_count: int | None = None
    if name == "da2k":
        records = [a for a in manifest["annotations"] if Path(a["path"]).name == "annotations.json"]
        if len(records) != 1:
            raise ValueError("DA-2K needs one native annotations.json asset.")
        pairs = json.loads(verify_record(root, records[0], checked).read_text())
        if set(pairs) != {sample["id"] for sample in manifest["samples"]}:
            raise ValueError("DA-2K annotation/image selections disagree.")
        annotation_records = records
    if name == "diode":
        indexes = [a for a in manifest.get("sources", []) if Path(a["path"]).name == "diode_meta.json"]
        if len(indexes) == 1:
            metadata = json.loads(verify_record(root, indexes[0], checked).read_text())
            index_count = sum(
                len(ids) for scenes in metadata["val"].values() for scans in scenes.values() for ids in scans.values()
            )
            annotation_records.extend(indexes)
    return pairs, annotation_records, index_count


def _verify_samples(
    name: str,
    config: EvalConfig,
    rows: list[dict[str, Any]],
    pairs: dict[str, Any],
    root: Path,
    checked: dict[str, str],
    seen: set[str],
) -> None:
    for row in rows:
        if row["image_key"] in seen:
            raise ValueError("Duplicate image keys across benchmark inputs.")
        seen.add(row["image_key"])
        image_path = verify_record(root, asset_for_role(row, "rgb"), checked)
        with Image.open(image_path) as image:
            shape = (image.height, image.width)
        if name == "da2k":
            # The metric routine validates native coordinates and closer-point labels.
            pairwise_metrics(np.broadcast_to(np.float64(1), shape), pairs[row["id"]], shape)
            continue
        for role in ("depth", "valid_mask"):
            verify_record(root, asset_for_role(row, role), checked)
        gt, source_mask = load_ground_truth(root, row)
        if gt.shape != shape:
            raise ValueError(f"Native RGB and ground-truth dimensions disagree: {row['image_key']}")
        native_mask(name, gt, source_mask, kitti_crop=config.kitti_crop or "garg", nyuv2_crop=config.nyuv2_crop)


def _selection(
    name: str,
    root: Path,
    path: Path,
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
    pairs: dict[str, Any],
    annotation_records: list[dict[str, Any]],
    full_count: int,
    index_count: int | None,
) -> Selection:
    return Selection(
        name=name,
        manifest=file_record(root, path),
        rows=tuple(rows),
        pairs=pairs,
        annotation_records=tuple(annotation_records),
        manifest_images=len(manifest["samples"]),
        benchmark_full_count=full_count,
        source_index_count=index_count,
        benchmark_metadata=manifest.get("benchmark"),
        selection_sha256=hashlib.sha256(
            json.dumps([row["image_key"] for row in rows], separators=(",", ":")).encode()
        ).hexdigest(),
    )
