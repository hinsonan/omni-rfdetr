"""Build immutable split-local depth datasets from verified source assets.

Preparation verifies checksums and geometry, then publishes generated indexes and
annotations alongside linked or copied RGB and pseudo-depth assets. Held-out
benchmark manifests remain separate. This module does not load a teacher.

Reading order: ``prepare_collection`` validates the recipe and hands it to
``CollectionBuilder``, which accumulates the splits and then publishes one
directory through ``publish_collection``. Nothing is written until every check
has passed, so a failed preparation leaves no partial collection behind.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from omni.core.paths import resolve_label_set
from omni.core.storage import json_bytes, safe_path, verify_record
from omni.data.depth.collection_rows import (
    LOW_COVERAGE_FRACTION,
    MAX_LISTED_EXACT_DUPLICATES,
    extra_report,
    extra_rows,
    load_split,
    read_manifest,
    split_report,
    split_rows,
)
from omni.depth.eval.config import EvalConfig, Selection
from omni.depth.eval.preflight import preflight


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
    test_manifest: Path | None = None
    storage: str = "symlink"
    val_fraction: float | None = None
    seed: int = 42
    dedupe_exact: bool = False


def prepare_collection(config: CollectionConfig) -> int:
    """Validate and publish an all-or-nothing collection, never overwriting another recipe."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", config.name):
        raise ValueError("--name must be 1-80 letters/digits/hyphens/underscores, starting with a letter/digit.")
    root = config.root.expanduser().resolve()
    config = _resolved_config(config, root)
    # Publication owns the write lock; a dry run takes no lock and writes nothing.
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
        self.depth, self.depth_input, self.depth_rows, self.skipped_depth = _load_depth(
            root, config.depth_manifest
        )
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
            "skipped_empty_supervision": [],
            "exact_duplicates": {"count": 0, "listed": [], "listed_limit": MAX_LISTED_EXACT_DUPLICATES},
        }

    def _note_skipped(self, split: str, skipped: list[str]) -> None:
        """Record images excluded because their labels had no valid supervision.

        Args:
            split: Partition the images belonged to.
            skipped: Skipped image keys found in that selection.
        """
        for key in skipped:
            self.report["skipped_empty_supervision"].append({"partition": split, "sample_id": key})
        if skipped:
            self.report["warnings"].append(
                f"{split}: {len(skipped)} images have no valid non-sky depth and were excluded."
            )

    def _note_duplicates(self, split: str, dropped: list[dict[str, str]]) -> None:
        """Record byte-identical source images dropped from one partition.

        Args:
            split: Partition the images belonged to.
            dropped: Pairs of kept and dropped image keys with their shared digest.
        """
        if not dropped:
            return
        record = self.report["exact_duplicates"]
        record["count"] += len(dropped)
        listed = record["listed"]
        room = max(0, MAX_LISTED_EXACT_DUPLICATES - len(listed))
        listed.extend(dropped[:room])
        self.report["warnings"].append(
            f"{split}: dropped {len(dropped)} byte-identical source images "
            f"(kept the lowest image key of each pair; see report.json)."
        )

    def _warn_low_coverage(self, split: str, report: dict[str, Any]) -> None:
        """Warn when a partition retains images below the coverage threshold.

        Args:
            split: Partition name quoted in the warning.
            report: Partition report carrying the low-coverage sample list.
        """
        low = report.get("depth_valid_fraction_below_0_1") or []
        if low:
            self.report["warnings"].append(
                f"{split}: {len(low)} images have <{LOW_COVERAGE_FRACTION:.0%} valid depth; retained, not filtered."
            )

    def add_split(self, split: str, manifest_path: Path, role: str, *, warn: bool = True) -> None:
        source, source_input = read_manifest(self.root, manifest_path)
        self.inputs.append(source_input)
        if (
            source.get("dataset") not in {"coco", "openimages"} or source.get("split") != "train"
            or source.get("role") not in {"train", "dev"}
        ):
            raise ValueError(f"{split} requires a COCO/Open Images train-source selection; no benchmark inputs.")
        role = source["role"]
        if source["dataset"] == "openimages":
            rows, hashes, low_coverage, skipped = extra_rows(
                self.root,
                source,
                source_input,
                self.depth_rows,
                self.depth,
                self.checked,
                self.used_keys,
                skipped=self.skipped_depth,
            )
            self._note_skipped(split, skipped)
            if not rows:
                raise ValueError(f"{split}: no image remains after excluding labels without valid supervision.")
            for row in rows:
                row["partition"] = split
            self.partitions[split] = rows
            self.split_hashes[split] = hashes
            self.report["partitions"][split] = extra_report(rows, low_coverage)
            self.report["warnings"].append(f"{split}: Open Images depth-only; no COCO detection annotations.")
            if warn:
                self._warn_low_coverage(split, self.report["partitions"][split])
            return
        data, annotation_sets = load_split(self.root, source, source_input, split, self.checked)
        self.annotation_sets.update(annotation_sets)
        if self.taxonomy is not None and data.taxonomy != self.taxonomy:
            raise ValueError("Train/val category or keypoint definitions disagree.")
        self.taxonomy = data.taxonomy
        rows, hashes, low_coverage, skipped, dropped = split_rows(
            self.root,
            split,
            role,
            data,
            self.depth_rows,
            self.depth,
            self.checked,
            self.used_keys,
            skipped=self.skipped_depth,
            dedupe_exact=self.config.dedupe_exact,
        )
        self._note_skipped(split, skipped)
        self._note_duplicates(split, dropped)
        if not rows:
            raise ValueError(f"{split}: no image remains after excluding labels without valid supervision.")
        self.partitions[split] = rows
        self.split_hashes[split] = hashes
        self.report["partitions"][split] = split_report(rows, low_coverage)
        if warn:
            self._warn_low_coverage(split, self.report["partitions"][split])

    def add_extra(self, manifest_path: Path) -> None:
        """Add one depth-only RGB corpus for the published training split.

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
        rows, hashes, low_coverage, skipped = extra_rows(
            self.root,
            source,
            source_input,
            self.depth_rows,
            self.depth,
            self.checked,
            self.used_keys,
            skipped=self.skipped_depth,
        )
        self._note_skipped("extra", skipped)
        if not rows:
            raise ValueError("extra: no image remains after excluding labels without valid supervision.")
        if hashes & self.split_hashes.get("extra", set()):
            raise ValueError("Duplicate RGB bytes across extra selections.")
        self.partitions.setdefault("extra", []).extend(rows)
        self.split_hashes.setdefault("extra", set()).update(hashes)
        report = extra_report(rows, low_coverage)
        self.report["partitions"].setdefault("extra", []).append(report)
        self._warn_low_coverage("extra", report)

    def build(self) -> int:
        self.add_split("train", self.config.train_manifest, "train", warn=self.config.val_fraction is None)
        if self.config.val_fraction is not None:
            fraction = self.config.val_fraction
            if not 0 < fraction < 1:
                raise ValueError("--val-fraction must be strictly between 0 and 1.")
            rows = self.partitions["train"]
            ordered = sorted(
                rows,
                key=lambda row: hashlib.sha256(f"{self.config.seed}:{row['sample_id']}".encode()).digest(),
            )
            count = round(len(rows) * fraction)
            if count < 1 or count >= len(rows):
                raise ValueError("Fraction split must leave nonempty train and valid splits.")
            selected = {row["sample_id"] for row in ordered[:count]}
            self.partitions["val"] = [row for row in rows if row["sample_id"] in selected]
            self.partitions["train"] = [row for row in rows if row["sample_id"] not in selected]
            for row in self.partitions["val"]:
                row["partition"] = "val"
            self.split_hashes["val"] = {row["image"]["sha256"] for row in self.partitions["val"]}
            self.split_hashes["train"] = {row["image"]["sha256"] for row in self.partitions["train"]}
            for kind in ("instances", "pose"):
                if f"coco_train_{kind}" in self.annotation_sets:
                    self.annotation_sets[f"coco_val_{kind}"] = self.annotation_sets[f"coco_train_{kind}"]
            for row in self.partitions["val"]:
                for kind in ("instances", "pose"):
                    if kind in row["targets"]:
                        row["targets"][kind]["annotation_set"] = f"coco_val_{kind}"
            self.report["partitions"]["train"] = _partition_report(self.partitions["train"])
            self.report["partitions"]["val"] = _partition_report(self.partitions["val"])
            self._warn_low_coverage("train", self.report["partitions"]["train"])
            self._warn_low_coverage("val", self.report["partitions"]["val"])
        else:
            self.add_split("val", self.config.val_manifest, "dev")
        if self.config.test_manifest is not None:
            self.add_split("test", self.config.test_manifest, "dev")
        for manifest_path in self.config.extra_manifests:
            self.add_extra(manifest_path)
        seen_hashes: set[str] = set()
        for split, hashes in self.split_hashes.items():
            if seen_hashes & hashes:
                raise ValueError(f"Duplicate image bytes across splits: {split}.")
            seen_hashes.update(hashes)
        self.report["train_val_overlap"] = 0
        self.report["unused_depth_labels"] = len(set(self.depth_rows) - self.used_keys)
        eval_sources = (
            [read_manifest(self.root, path)[0] for path in self.config.eval_manifests]
            if self.config.eval_manifests
            else []
        )
        evaluation = pin_evaluation(
            self.config,
            self.root,
            eval_sources,
            used_keys=self.used_keys,
            split_hashes=self.split_hashes,
            inputs=self.inputs,
            report=self.report,
        )
        contents = CollectionContents(
            partitions=self.partitions,
            taxonomy=self.taxonomy,
            report=self.report,
            evaluation=evaluation,
            inputs=self.inputs,
            annotation_sets=self.annotation_sets,
            depth=self.depth,
        )
        return publish_collection(self.config, self.root, contents, digests=self.checked)


def _partition_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute a partition's summary report from its rows after splitting.

    Args:
        rows: Index rows belonging to one partition (COCO or depth-only).

    Returns:
        Summary dictionary matching ``split_report`` or ``extra_report``.
    """
    low_coverage = [
        {"sample_id": row["sample_id"], "valid_fraction": row["targets"]["depth"]["valid_fraction"]}
        for row in rows
        if row["targets"]["depth"]["valid_fraction"] < LOW_COVERAGE_FRACTION
    ]
    if rows and "instances" in rows[0]["targets"]:
        return split_report(rows, low_coverage)
    return extra_report(rows, low_coverage)


def _load_depth(
    root: Path, manifest_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], set[str]]:
    """Load the pseudo-depth manifest and index its rows by source image key.

    Args:
        root: Data root that contains the manifest.
        manifest_path: Completed pseudo-depth manifest to load; must live under ``root``.

    Returns:
        A tuple of:
            depth: Full manifest, including its ``samples`` and teacher recipe.
            depth_input: Integrity record of the manifest file.
            depth_rows: Complete ``samples`` indexed by ``image_key``.
            skipped: Image keys whose labels carry no valid non-sky supervision.

    Raises:
        ValueError: If the manifest is not a completed DA3MONO-LARGE pseudo-depth manifest,
            or if two samples share an image key.
    """
    depth, depth_input = read_manifest(root, manifest_path, allow_skipped=True)
    if (
        depth.get("kind") != "depth-pseudo-labels"
        or depth.get("recipe", {}).get("teacher") != "depth-anything/DA3MONO-LARGE"
    ):
        raise ValueError("Expected a completed DA3MONO-LARGE pseudo-depth manifest.")
    complete = [row for row in depth["samples"] if row.get("status") == "complete"]
    skipped = {row["image_key"] for row in depth["samples"] if row.get("status") != "complete"}
    depth_rows = {row["image_key"]: row for row in complete}
    if len(depth_rows) != len(complete) or skipped & depth_rows.keys():
        raise ValueError("Duplicate image keys in depth manifest.")
    return depth, depth_input, depth_rows, skipped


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


def publish_collection(
    config: CollectionConfig,
    root: Path,
    contents: CollectionContents,
    *,
    digests: Mapping[str, str] | None = None,
) -> int:
    """Publish a split-local, portable depth dataset atomically.

    Every asset is streamed into the staging directory while its digest is
    computed, and the COCO annotations and per-split indexes are produced on
    demand, so publishing a dataset does not hold its payloads in memory.

    Args:
        config: Resolved collection recipe naming the destination.
        root: Data root that contains the source assets.
        contents: Partitions, metadata and held-out evaluation to publish.
        digests: Verified SHA-256 per root-relative source path. Reusing the
            digests confirmed while building the rows avoids hashing every asset
            a second time.

    Returns:
        The payload byte count reported by the publication.
    """
    from omni.data.datacard import depth_datacard
    from omni.data.layout import Deferred, Generated, Source, publish_layout

    destination = root / "datasets" / "depth" / config.name
    checked = dict(digests or {})
    metadata: dict[str, Any] = {
        "schema": 1, "kind": "omni-depth-dataset", "name": config.name,
        "storage": config.storage, "counts": {}, "files": {}, "annotation_sets": {},
        "inputs": contents.inputs, "depth_recipe": contents.depth["recipe"],
        "teacher": contents.depth["teacher"],
        "split_recipe": {
            "val_fraction": config.val_fraction,
            "seed": config.seed,
            "dedupe_exact": config.dedupe_exact,
        },
        "detection_coverage": "Only source-annotated images appear in COCO; extra depth-only images are excluded.",
    }
    payloads: list[tuple[str, bytes]] = []
    if contents.evaluation is not None:
        payloads.append(("evaluation.json", json_bytes(contents.evaluation)))
        metadata["files"]["evaluation"] = _bytes_record("evaluation.json", payloads[-1][1])
    payloads.append(("taxonomy.json", json_bytes(contents.taxonomy)))
    metadata["files"]["taxonomy"] = _bytes_record("taxonomy.json", payloads[-1][1])
    payloads.append(("report.json", json_bytes(contents.report)))
    metadata["files"]["report"] = _bytes_record("report.json", payloads[-1][1])

    splits: list[tuple[str, list[dict[str, Any]]]] = []
    indexes: list[tuple[str, str]] = []
    annotations: list[tuple[str, str, list[dict[str, Any]], str]] = []
    for old_split in ("train", "val", "test"):
        if old_split not in contents.partitions:
            continue
        split = "valid" if old_split == "val" else old_split
        rows = list(contents.partitions[old_split])
        if old_split == "train":
            rows.extend(contents.partitions.get("extra", []))
        metadata["counts"][split] = len(rows)
        splits.append((split, rows))
        indexes.append((split, f"{split}/depth.jsonl"))
        for kind in ("instances", "pose"):
            name = f"coco_{old_split}_{kind}"
            if name not in contents.annotation_sets:
                continue
            filename = "_annotations.coco.json" if kind == "instances" else "_pose.coco.json"
            annotations.append((name, f"{split}/{filename}", rows, kind))

    def plan() -> Iterator[tuple[str, Any]]:
        for name, data in payloads:
            yield name, data
        published_by_split: dict[str, list[dict[str, Any]]] = {}
        for split, rows in splits:
            published_rows: list[dict[str, Any]] = []
            for row in rows:
                stem = hashlib.sha256(row["sample_id"].encode()).hexdigest()
                image = row["image"]
                depth = row["targets"]["depth"]["asset"]
                image_path = f"{split}/{stem}{Path(image['path']).suffix.lower()}"
                depth_path = f"{split}/depth/{stem}.npz"
                source_image = safe_path(root, image["path"])
                source_depth = safe_path(root, depth["path"])
                published_row = {
                    **row,
                    "partition": split,
                    "image": {**image, "path": image_path},
                    "targets": {
                        **row["targets"],
                        "depth": {**row["targets"]["depth"], "asset": {**depth, "path": depth_path}},
                    },
                }
                published_rows.append(published_row)
                yield image_path, Source(source_image)
                yield depth_path, Source(source_depth)
            published_by_split[split] = published_rows
            yield f"{split}/depth.jsonl", Generated(_write_index(published_rows))
        for name, path, rows, kind in annotations:
            source = verify_record(root, contents.annotation_sets[name], checked)
            split_key = path.split("/", 1)[0]
            yield path, Generated(_write_annotation_document(source, published_by_split.get(split_key, rows), kind))
        yield "DATACARD.md", depth_datacard(
            metadata,
            contents.report,
            contents.evaluation,
            selections=_datacard_selections(config, root),
        )
        yield "dataset.json", Deferred(_write_metadata(metadata, indexes, annotations))

    size = publish_layout(root, destination, plan, storage=config.storage, dry_run=config.dry_run, digests=checked)
    print(f"{'Would publish' if config.dry_run else 'Published'} {destination}; physical bytes={size}.")
    print(
        f"Validated train={len(contents.partitions['train'])}, "
        f"val={len(contents.partitions['val'])}"
        + (f", extra={len(contents.partitions['extra'])}" if "extra" in contents.partitions else "")
        + "; no overlap; all assets SHA256 checked."
    )
    for warning in contents.report["warnings"]:
        print(f"Warning: {warning}")
    return 0


def _write_index(rows: list[dict[str, Any]]) -> Any:
    """Return a producer that streams one split's ``depth.jsonl``.

    Args:
        rows: Rows of the split, in publication order.

    Returns:
        A callable writing each row as one JSON line.
    """

    def write(stream: Any) -> None:
        for row in rows:
            stream.write((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())

    return write


def _write_annotation_document(source: Path, rows: list[dict[str, Any]], kind: str) -> Any:
    """Return a producer that streams one filtered COCO annotation document.

    Args:
        source: Completed source annotation JSON for the split.
        rows: Published rows of the split, with their final asset paths.
        kind: ``instances`` or ``pose``; only rows carrying it are published.

    Returns:
        A callable writing the filtered document.
    """
    from omni.data.annotation_export import write_filtered_coco

    by_id = {row["source"]["image_id"]: row for row in rows if kind in row["targets"]}

    def map_image(image: dict[str, Any]) -> dict[str, Any] | None:
        """Rewrite ``file_name`` for a published image, or drop it."""
        row = by_id.get(image["id"])
        if row is None:
            return None
        return {**image, "file_name": Path(row["image"]["path"]).name}

    def keep_annotation(annotation: dict[str, Any]) -> bool:
        """Whether an annotation belongs to a published image."""
        return annotation["image_id"] in by_id

    def write(stream: Any) -> None:
        write_filtered_coco(source, stream, map_image=map_image, keep_annotation=keep_annotation)

    return write


def _write_metadata(
    metadata: dict[str, Any],
    indexes: list[tuple[str, str]],
    annotations: list[tuple[str, str, list[dict[str, Any]], str]],
) -> Any:
    """Return a deferred producer for ``dataset.json``.

    The index records the digest and size of every payload generated beside it,
    which are known only once those files have been written.

    Args:
        metadata: Dataset document, filled in when the producer runs.
        indexes: ``(split, path)`` of each generated ``depth.jsonl``.
        annotations: ``(name, path, rows, kind)`` of each generated document.

    Returns:
        A callable taking the stream and the receipt of earlier files.
    """

    def write(stream: Any, receipt: Mapping[str, dict[str, str | int]]) -> None:
        for split, path in indexes:
            metadata["files"][split] = _receipt_record(path, receipt)
        for name, path, _rows, _kind in annotations:
            metadata["annotation_sets"][name] = _receipt_record(path, receipt)
        stream.write(json_bytes(metadata))

    return write


def _receipt_record(path: str, receipt: Mapping[str, dict[str, str | int]]) -> dict[str, Any]:
    """Describe one generated file from its publication receipt.

    Args:
        path: Dataset-relative file name.
        receipt: Records of every file written before the caller.

    Returns:
        A mapping with the file's path, digest and size.
    """
    record = receipt[path]
    return {"path": path, "sha256": record["sha256"], "bytes": record["bytes"]}


def _bytes_record(path: str, payload: bytes) -> dict[str, Any]:
    """Build a dataset-relative integrity receipt for generated bytes."""
    return {"path": path, "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}


def _datacard_selections(config: CollectionConfig, root: Path) -> dict[str, str]:
    """Resolve CLI selection names from a collection config for datacard rendering."""
    resolved: dict[str, str] = {}
    for key, value in (
        ("train", config.train_manifest),
        ("val", config.val_manifest),
        ("test", config.test_manifest),
    ):
        if value is not None:
            resolved[key] = _selection_rel(root, value)
    if config.extra_manifests:
        resolved["extras"] = " ".join(_selection_rel(root, m) for m in config.extra_manifests)
    if config.depth_manifest is not None:
        parts = config.depth_manifest.expanduser().resolve().relative_to(root).parts
        if len(parts) >= 3 and parts[0] == "labels" and parts[1] == "depth":
            resolved["label_set"] = parts[2]
    return resolved


def _selection_rel(root: Path, manifest: Path) -> str:
    """Return ``<dataset>/<selection>`` for a manifest under ``root/selections``."""
    parts = manifest.expanduser().resolve().relative_to(root).parts
    if len(parts) >= 3 and parts[0] == "selections":
        return f"{parts[1]}/{parts[2]}"
    return manifest.as_posix()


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
    selections = preflight(
        EvalConfig(
            root=root,
            output=root / "unused-eval-output",
            benchmarks=tuple(names),
            manifest=tuple(config.eval_manifests),
            max_images=None,
            kitti_crop="none",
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
    """Reject a held-out selection that leaks into any dataset split.

    Image keys and RGB bytes are both compared; the same image stored under a
    different key would otherwise pass a key-only check.

    Args:
        selection: Preflighted rows of one held-out benchmark.
        used_keys: Image keys already claimed by the dataset partitions.
        split_hashes: SHA256 digests for every dataset partition.

    Raises:
        ValueError: If a benchmark image key or RGB digest overlaps training.
    """
    if used_keys & {row["image_key"] for row in selection.rows}:
        raise ValueError("Held-out benchmark overlaps train/val image keys.")
    training_hashes = set().union(*split_hashes.values())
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
