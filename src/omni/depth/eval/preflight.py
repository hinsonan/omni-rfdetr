"""Held-out benchmark manifest selection and validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from omni.core.storage import file_record, verify_record
from omni.depth.core.metrics import native_mask, pairwise_metrics
from omni.depth.eval.assets import asset_for_role, load_ground_truth
from omni.depth.eval.config import EvalConfig, Selection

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
    """List the candidate manifests, from ``--manifest`` or the data root.

    Args:
        config: Resolved evaluation config.
        root: Resolved data root holding ``selections/**/manifest.json``.

    Returns:
        The explicit manifests if given, else every discovered selection manifest.
    """
    return (
        list(config.manifest)
        if config.manifest
        else sorted((root / "selections").rglob("manifest.json"))
    )


def _group_candidates(
    paths: list[Path], config: EvalConfig, root: Path
) -> dict[str, list[tuple[Path, dict[str, Any]]]]:
    """Group manifests by requested benchmark, rejecting unusable candidates.

    A manifest outside ``--root``, of an unrequested benchmark, or for another
    KITTI split is an error when passed explicitly and silently skipped when
    discovered, so an unrelated manifest cannot break a normal run.

    Args:
        paths: Candidate manifest paths.
        config: Resolved evaluation config; supplies the benchmarks and KITTI split.
        root: Resolved data root every manifest must live under.

    Returns:
        Requested benchmark name -> matching ``(path, manifest)`` pairs.

    Raises:
        ValueError: If an explicit manifest is outside ``root``, unrequested, or the wrong split.
    """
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
    """Pick the single manifest to use for one benchmark.

    When several were discovered, exactly one complete full-size manifest is
    preferred over the ambiguity; anything else must be chosen with ``--manifest``.

    Args:
        name: Benchmark name being selected.
        config: Resolved evaluation config.
        matches: Candidate ``(path, manifest)`` pairs for ``name``.

    Returns:
        The chosen manifest path.
        The chosen manifest document.
        The official full-image count for the benchmark protocol.

    Raises:
        ValueError: If no single manifest can be chosen.
    """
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
    """Return the official full-image count for a benchmark's protocol.

    Args:
        name: Benchmark name.
        config: Resolved evaluation config; only KITTI's split changes the count.

    Returns:
        The number of images in the full benchmark for this protocol.
    """
    if name == "kitti" and config.kitti_split != "eigen_benchmark":
        return KITTI_RAW_FULL_COUNT
    return FULL_COUNTS[name]


def _validate_manifest(name: str, config: EvalConfig, manifest: dict[str, Any], path: Path) -> None:
    """Check a manifest's schema, role, split and selected samples.

    Args:
        name: Benchmark the manifest must belong to.
        config: Resolved evaluation config; supplies the expected KITTI split.
        manifest: Manifest document to check.
        path: Manifest path, used in error messages.

    Raises:
        ValueError: If the manifest is not a complete eval-role manifest for the
            expected split, has incomplete samples, or is the wrong KITTI version.
    """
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
    """Return the manifest samples in image-key order, honouring ``--max-images``.

    Args:
        config: Resolved evaluation config; ``max_images`` truncates the list.
        manifest: Validated manifest document.
        path: Manifest path, used in error messages.

    Returns:
        The selected samples, sorted by image key.

    Raises:
        ValueError: If two samples share an image key.
    """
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
    """Load the benchmark-specific side inputs a selection needs.

    DA-2K contributes native coordinate pairs and its annotation record; DIODE
    contributes its scene index and the resulting validation scan count.

    Args:
        name: Benchmark name.
        config: Resolved evaluation config; unused, kept for call symmetry.
        manifest: Validated manifest document.
        root: Resolved data root the assets are read from.
        checked: Verification cache, updated in place for every asset read.

    Returns:
        DA-2K image id -> native coordinate pairs; empty for other benchmarks.
        Extra source records to pin in the selection.
        DIODE validation scan count, or ``None`` when not derivable.

    Raises:
        ValueError: If DA-2K annotations are missing or disagree with its images.
    """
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
    """Verify every selected asset and that the frozen protocol accepts it.

    Each image is opened to read its native shape, ground truth must match that
    shape, and the crop mask must be constructible; DA-2K instead validates its
    native pairs. ``seen`` is updated so a key cannot repeat across benchmarks.

    Args:
        name: Benchmark name; selects the DA-2K branch.
        config: Resolved evaluation config; supplies the crop settings.
        rows: Selected manifest samples.
        pairs: DA-2K native coordinate pairs, keyed by image id.
        root: Resolved data root the assets are read from.
        checked: Verification cache, updated in place for every asset read.
        seen: Image keys already claimed by other benchmarks, updated in place.

    Raises:
        ValueError: If a key repeats, an asset is invalid, or shapes disagree.
    """
    kitti_crop = config.kitti_crop or ("none" if config.kitti_split == "eigen_benchmark" else "garg")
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
        native_mask(name, gt, source_mask, kitti_crop=kitti_crop, nyuv2_crop=config.nyuv2_crop)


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
    """Assemble the validated selection record for one benchmark.

    Args:
        name: Benchmark name.
        root: Resolved data root used to record the manifest asset.
        path: Chosen manifest path.
        manifest: Validated manifest document.
        rows: Selected samples, in evaluation order.
        pairs: DA-2K native coordinate pairs, empty for other benchmarks.
        annotation_records: Extra source records pinned by the selection.
        full_count: Official full-image count for the benchmark protocol.
        index_count: DIODE validation scan count, or ``None``.

    Returns:
        The selection, including a hash of its ordered image keys.
    """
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
