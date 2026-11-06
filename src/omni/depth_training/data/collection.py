"""Immutable, portable training indexes over existing COCO and pseudo-depth assets.

No images or annotations are copied. Preparation verifies checksums and geometry;
native evaluator annotations and immutable source manifests remain authoritative.
This module deliberately does not import torch or load a teacher.

Reading order: ``prepare_collection`` validates the recipe and hands it to
``CollectionBuilder``, which accumulates the splits and then publishes one
directory through ``publish_collection``. Nothing is written until every check
has passed, so a failed preparation leaves no partial collection behind.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from omni.depth_training.core.paths import resolve_label_set
from omni.depth_training.core.provenance import code_fingerprint
from omni.depth_training.core.storage import json_bytes, safe_path, verify_record, write_lock
from omni.depth_training.data.collection_rows import (
    LOW_COVERAGE_FRACTION,
    extra_report,
    extra_rows,
    load_split,
    read_manifest,
    split_report,
    split_rows,
)
from omni.depth_training.eval.config import EvalConfig
from omni.depth_training.eval.preflight import preflight
from omni.depth_training.eval.types import Selection

#: Logical artifact name -> file name inside ``datasets/depth/<name>/``.
FILENAMES = {
    "taxonomy": "taxonomy.json",
    "report": "report.json",
    "train": "train.jsonl",
    "val": "val.jsonl",
    "extra": "extra.jsonl",
    "evaluation": "evaluation.json",
}


@dataclass(frozen=True)
class CollectionConfig:
    """Resolved ``omni data prepare`` flags."""

    root: Path
    name: str
    train_manifest: Path
    val_manifest: Path
    depth_manifest: Path | None = None
    eval_manifests: tuple[Path, ...] = ()
    extra_manifests: tuple[Path, ...] = ()
    dry_run: bool = False
    label_set: str | None = None


def prepare_collection(config: CollectionConfig) -> int:
    """Validate and publish an all-or-nothing collection, never overwriting another recipe."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", config.name):
        raise ValueError("--name must be 1-80 letters/digits/hyphens/underscores, starting with a letter/digit.")
    root = config.root.expanduser().resolve()
    config = _resolved_config(config, root)
    # A dry run writes nothing, so it must not take the single-writer lock.
    with nullcontext() if config.dry_run else write_lock(root):
        return CollectionBuilder(config, root).build()


def _resolved_config(config: CollectionConfig, root: Path) -> CollectionConfig:
    """Resolve a label-set name to the depth manifest a collection joins.

    Args:
        config: Collection recipe; ``depth_manifest`` may be ``None``.
        root: Resolved data root holding the ``labels/depth/`` layer.

    Returns:
        The recipe with ``depth_manifest`` filled in.

    Raises:
        ValueError: If neither an explicit depth manifest nor a label-set name
            is available, or the named label set does not exist.
    """
    if config.depth_manifest is not None:
        return config
    label_set = config.label_set or config.name
    if not label_set:
        raise ValueError(
            "No depth labels: provide --depth-manifest, or a --label-set/--name that names labels/depth/<name>."
        )
    return replace(config, depth_manifest=resolve_label_set(root, label_set), label_set=label_set)


class CollectionBuilder:
    """Accumulate train/val splits and publish one immutable collection."""

    def __init__(self, config: CollectionConfig, root: Path) -> None:
        if config.depth_manifest is None:
            raise ValueError("Depth labels were not resolved; provide --depth-manifest or a label-set name.")
        self.config, self.root = config, root
        self.depth, self.depth_input, self.depth_rows = _load_depth(root, config.depth_manifest)
        self.checked: dict[str, str] = {}
        self.inputs = [self.depth_input]
        self.annotation_sets: dict[str, Any] = {}
        self.partitions: dict[str, list[dict[str, Any]]] = {}
        self.taxonomy: dict[str, Any] | None = None
        self.used_keys: set[str] = set()
        self.split_hashes: dict[str, set[str]] = {}
        self.report: dict[str, Any] = {
            "partitions": {},
            "warnings": [],
            "evaluation_policy": "native benchmarks excluded",
        }

    def add_split(self, split: str, manifest_path: Path, role: str) -> None:
        source, source_input = read_manifest(self.root, manifest_path)
        self.inputs.append(source_input)
        if source.get("dataset") != "coco" or source.get("split") != "train" or source.get("role") != role:
            raise ValueError(f"{split} requires a COCO train-source manifest with role={role}; no benchmark inputs.")
        data, annotation_sets = load_split(self.root, source, source_input, split, self.checked)
        self.annotation_sets.update(annotation_sets)
        if self.taxonomy is not None and data.taxonomy != self.taxonomy:
            raise ValueError("Train/val category or keypoint definitions disagree.")
        self.taxonomy = data.taxonomy
        rows, hashes, low_coverage = split_rows(
            self.root, split, role, data, self.depth_rows, self.depth, self.checked, self.used_keys
        )
        self.partitions[split] = rows
        self.split_hashes[split] = hashes
        self.report["partitions"][split] = split_report(rows, data, low_coverage)
        if low_coverage:
            self.report["warnings"].append(
                f"{split}: {len(low_coverage)} images have <{LOW_COVERAGE_FRACTION:.0%} "
                "valid depth; retained, not filtered."
            )

    def add_evaluation(self) -> dict[str, Any] | None:
        eval_sources = (
            [read_manifest(self.root, path)[0] for path in self.config.eval_manifests]
            if self.config.eval_manifests
            else []
        )
        return pin_evaluation(
            self.config,
            self.root,
            eval_sources,
            used_keys=self.used_keys,
            split_hashes=self.split_hashes,
            inputs=self.inputs,
            report=self.report,
        )

    def add_extra(self, manifest_path: Path) -> None:
        """Add one depth-only RGB corpus as the ``extra`` training partition.

        The corpus carries no annotations in this collection's taxonomy, so only
        depth targets are indexed. Its image keys and RGB bytes join the overlap
        checks, so a held-out or training duplicate still fails.

        Args:
            manifest_path: Completed source manifest of the extra corpus.

        Raises:
            ValueError: If the manifest is not an upright Open Images train selection,
                or an image key or RGB digest already belongs to another partition.
        """
        source, source_input = read_manifest(self.root, manifest_path)
        if (
            source.get("dataset") != "openimages"
            or source.get("split") != "train"
            or source.get("role") not in {"train", "dev"}
        ):
            raise ValueError("extra requires a completed Open Images train-source manifest; no benchmark inputs.")
        self.inputs.append(source_input)
        rows, hashes, low_coverage = extra_rows(
            self.root, source, source_input, self.depth_rows, self.depth, self.checked, self.used_keys
        )
        self.partitions["extra"] = rows
        self.split_hashes["extra"] = hashes
        self.report["partitions"]["extra"] = extra_report(rows, low_coverage)
        if low_coverage:
            self.report["warnings"].append(
                f"extra: {len(low_coverage)} images have <{LOW_COVERAGE_FRACTION:.0%} "
                "valid depth; retained, not filtered."
            )

    def build(self) -> int:
        self.add_split("train", self.config.train_manifest, "train")
        self.add_split("val", self.config.val_manifest, "dev")
        for manifest_path in self.config.extra_manifests:
            self.add_extra(manifest_path)
        training = self.split_hashes["train"] | self.split_hashes.get("extra", set())
        if training & self.split_hashes["val"]:
            raise ValueError("Train/extra and val contain identical image bytes under different keys.")
        self.report["train_val_overlap"] = 0
        self.report["unused_depth_labels"] = len(set(self.depth_rows) - self.used_keys)
        contents = CollectionContents(
            partitions=self.partitions,
            taxonomy=self.taxonomy,
            report=self.report,
            evaluation=self.add_evaluation(),
            inputs=self.inputs,
            annotation_sets=self.annotation_sets,
            depth=self.depth,
        )
        return publish_collection(self.config, self.root, contents)


def _load_depth(root: Path, manifest_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load the pseudo-depth manifest and index its rows by source image key.

    Args:
        root: Data root that contains the manifest.
        manifest_path: Completed pseudo-depth manifest to load; must live under ``root``.

    Returns:
        A tuple of:
            depth: Full manifest, including its ``samples`` and teacher recipe.
            depth_input: Integrity record of the manifest file.
            depth_rows: ``samples`` indexed by ``image_key``.

    Raises:
        ValueError: If the manifest is not a completed DA3MONO-LARGE pseudo-depth manifest,
            or if two samples share an image key.
    """
    depth, depth_input = read_manifest(root, manifest_path)
    if (
        depth.get("kind") != "depth-pseudo-labels"
        or depth.get("recipe", {}).get("teacher") != "depth-anything/DA3MONO-LARGE"
    ):
        raise ValueError("Expected a completed DA3MONO-LARGE pseudo-depth manifest.")
    depth_rows = {row["image_key"]: row for row in depth["samples"]}
    if len(depth_rows) != len(depth["samples"]):
        raise ValueError("Duplicate image keys in depth manifest.")
    return depth, depth_input, depth_rows


@dataclass(frozen=True)
class CollectionContents:
    """Everything a published collection records about the run that built it."""

    partitions: dict[str, list[dict[str, Any]]]
    taxonomy: dict[str, Any] | None
    report: dict[str, Any]
    evaluation: dict[str, Any] | None
    inputs: list[dict[str, Any]]
    annotation_sets: dict[str, Any]
    depth: dict[str, Any]


def publish_collection(config: CollectionConfig, root: Path, contents: CollectionContents) -> int:
    """Write one immutable collection directory, or verify an identical existing one."""
    base = f"datasets/depth/{config.name}"
    payloads = _payloads(contents)
    collection = _collection_document(config, base, contents, payloads)
    outputs = {FILENAMES[key]: payload for key, payload in payloads.items()}
    outputs["collection.json"] = json_bytes(collection)
    status = _write_destination(config, root, base, outputs)
    print(
        f"Validated train={len(contents.partitions['train'])}, "
        f"val={len(contents.partitions['val'])}"
        + (f", extra={len(contents.partitions['extra'])}" if "extra" in contents.partitions else "")
        + "; no overlap; all assets SHA256 checked."
    )
    for warning in contents.report["warnings"]:
        print(f"Warning: {warning}")
    return status


def pin_evaluation(
    config: CollectionConfig,
    root: Path,
    eval_sources: list[dict[str, Any]],
    *,
    used_keys: set[str],
    split_hashes: dict[str, set[str]],
    inputs: list[dict[str, Any]],
    report: dict[str, Any],
) -> dict[str, Any] | None:
    """Validate held-out manifests and append their records to ``inputs``/``report``.

    Mutating the two caller-owned collections keeps the collection document and
    its report in one pass; both are discarded if any check fails.
    """
    if not config.eval_manifests:
        return None
    names = [manifest["dataset"] for manifest in eval_sources]
    if len(set(names)) != len(names) or set(names) - {"da2k", "diode", "nyuv2", "kitti"}:
        raise ValueError("Pin at most one selection per supported depth benchmark.")
    kitti_split = next((m["split"] for m in eval_sources if m["dataset"] == "kitti"), "eigen_benchmark")
    selections = preflight(
        EvalConfig(
            root=root,
            output=root / "unused-eval-output",
            benchmarks=tuple(names),
            manifest=tuple(config.eval_manifests),
            max_images=None,
            kitti_split=kitti_split,
            kitti_crop="none" if kitti_split == "eigen_benchmark" else "garg",
            nyuv2_crop="standard",
        ),
        root,
    )
    evaluation: dict[str, Any] = {"schema": 1, "kind": "omni-held-out-depth", "role": "eval", "benchmarks": {}}
    for selection, source in zip(selections, eval_sources, strict=True):
        _check_selection(selection, used_keys, split_hashes)
        inputs.append(selection.manifest)
        evaluation["benchmarks"][selection.name] = _selection_entry(selection, source)
    report["evaluation"] = evaluation["benchmarks"]
    return evaluation


def _check_selection(
    selection: Selection, used_keys: set[str], split_hashes: dict[str, set[str]]
) -> None:
    """Reject a held-out selection that leaks into the train or val partition.

    Image keys and RGB bytes are both compared; the same image stored under a
    different key would otherwise pass a key-only check.

    Args:
        selection: Preflighted rows of one held-out benchmark.
        used_keys: Image keys already claimed by the train and val partitions.
        split_hashes: SHA256 digests per split, keyed ``train`` and ``val``.

    Raises:
        ValueError: If a benchmark image key or RGB digest overlaps training.
    """
    if used_keys & {row["image_key"] for row in selection.rows}:
        raise ValueError("Held-out benchmark overlaps train/val image keys.")
    training_hashes = split_hashes["train"] | split_hashes["val"]
    if any(
        asset["sha256"] in training_hashes
        for row in selection.rows
        for asset in row["assets"]
        if asset.get("role", "image") in {"rgb", "image"}
    ):
        raise ValueError("Held-out benchmark overlaps train/val RGB bytes under different image keys.")


def _selection_entry(selection: Selection, source: dict[str, Any]) -> dict[str, Any]:
    """Summarize one pinned benchmark for the collection's evaluation record.

    Args:
        selection: Preflighted rows of the benchmark.
        source: Eval manifest entry the benchmark was pinned from; only ``split`` is read.

    Returns:
        A JSON-ready entry with the manifest, split, counts and selection digest.
    """
    return {
        "manifest": selection.manifest,
        "split": source["split"],
        "images": len(selection.rows),
        "full_count": selection.benchmark_full_count,
        "full_benchmark": len(selection.rows) == selection.benchmark_full_count,
        "selection_sha256": selection.selection_sha256,
    }


def _payloads(contents: CollectionContents) -> dict[str, bytes]:
    """Serialize every collection artifact to its final bytes.

    Args:
        contents: Validated collection contents.

    Returns:
        Logical artifact name -> encoded payload, ready to be written or hashed.
    """
    payloads = {
        "taxonomy": json_bytes(contents.taxonomy),
        "report": json_bytes(contents.report),
        **{
            split: b"".join((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode() for row in rows)
            for split, rows in contents.partitions.items()
        },
    }
    if contents.evaluation is not None:
        payloads["evaluation"] = json_bytes(contents.evaluation)
    return payloads


def _collection_document(
    config: CollectionConfig, base: str, contents: CollectionContents, payloads: dict[str, bytes]
) -> dict[str, Any]:
    """Build ``collection.json``: counts, inputs, conventions and file digests.

    Args:
        config: Collection recipe supplying the name.
        base: Collection directory relative to the data root.
        contents: Validated collection contents.
        payloads: Serialized artifacts whose digests and sizes are recorded.

    Returns:
        The collection document.
    """
    return {
        "schema": 1,
        "kind": "omni-training-collection",
        "name": config.name,
        "builder_sha256": code_fingerprint([Path(__file__)]),
        "counts": {split: len(rows) for split, rows in contents.partitions.items()},
        "inputs": contents.inputs,
        "annotation_sets": contents.annotation_sets,
        "depth_recipe": contents.depth["recipe"],
        "teacher": contents.depth["teacher"],
        "conventions": {
            "paths": "relative to data root",
            "boxes": "native COCO xywh pixels",
            "keypoints": "COCO xyv pixels; v=0 unlabeled,1 occluded,2 visible",
            "depth": "relative inverse depth, larger=nearer, not meters; square grid covers full image",
            "validation": "COCO train-source dev partition; depth is teacher agreement, not independent accuracy",
        },
        "files": {
            key: {
                "path": f"{base}/{FILENAMES[key]}",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
            }
            for key, payload in payloads.items()
        },
    }


def _write_destination(config: CollectionConfig, root: Path, base: str, outputs: dict[str, bytes]) -> int:
    """Publish the collection directory atomically, or verify an identical one.

    Args:
        config: Collection recipe; ``dry_run`` stops before anything is written.
        root: Data root the collection is published under.
        base: Collection directory relative to ``root``.
        outputs: File name -> bytes to publish.

    Returns:
        Process exit status, always ``0``.

    Raises:
        ValueError: If an existing directory holds different or extra files.
    """
    destination = safe_path(root, base)
    if config.dry_run:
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
        staging = Path(temporary) / config.name
        staging.mkdir()
        for name, payload in outputs.items():
            (staging / name).write_bytes(payload)
        staging.rename(destination)
    print(f"Prepared: {destination}")
    return 0


def collection_records(root: Path, collection: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield the complete integrity inventory for `omni data verify`."""
    yield from collection["inputs"]
    yield from collection["files"].values()
    yield from collection["annotation_sets"].values()
    for split in ("train", "val", "extra"):
        if split not in collection["files"]:
            continue
        path = verify_record(root, collection["files"][split], {})
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                yield row["image"]
                yield row["targets"]["depth"]["asset"]
    if "evaluation" in collection["files"]:
        bundle_path = verify_record(root, collection["files"]["evaluation"], {})
        for benchmark in json.loads(bundle_path.read_text())["benchmarks"].values():
            path = verify_record(root, benchmark["manifest"], {})
            source = json.loads(path.read_text())
            yield from source["sources"]
            yield from source["annotations"]
            for row in source["samples"]:
                yield from row["assets"]
