"""Immutable, portable training indexes over existing COCO and pseudo-depth assets.

No images or annotations are copied. Preparation verifies checksums and geometry;
native evaluator annotations and immutable source manifests remain authoritative.
This module deliberately does not import torch or load a teacher.
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omni.depth_training.core.storage import write_lock
from omni.depth_training.data.collection_io import CollectionContents, pin_evaluation, publish_collection
from omni.depth_training.data.collection_rows import (
    LOW_COVERAGE_FRACTION,
    load_split,
    read_manifest,
    split_report,
    split_rows,
)


@dataclass(frozen=True)
class CollectionConfig:
    """Resolved ``omni data prepare`` flags."""

    root: Path
    name: str
    train_manifest: Path
    val_manifest: Path
    depth_manifest: Path
    eval_manifests: tuple[Path, ...] = ()
    dry_run: bool = False


def prepare_collection(config: CollectionConfig) -> int:
    """Validate and publish an all-or-nothing collection, never overwriting another recipe."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", config.name):
        raise ValueError("--name must be 1-80 letters/digits/hyphens/underscores, starting with a letter/digit.")
    root = config.root.expanduser().resolve()
    # A dry run writes nothing, so it must not take the single-writer lock.
    with nullcontext() if config.dry_run else write_lock(root):
        return CollectionBuilder(config, root).build()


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


class CollectionBuilder:
    """Accumulate train/val splits and publish one immutable collection."""

    def __init__(self, config: CollectionConfig, root: Path) -> None:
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

    def build(self) -> int:
        self.add_split("train", self.config.train_manifest, "train")
        self.add_split("val", self.config.val_manifest, "dev")
        if self.split_hashes["train"] & self.split_hashes["val"]:
            raise ValueError("Train/val contain identical image bytes under different keys.")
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
