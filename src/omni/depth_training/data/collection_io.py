"""Collection publication and held-out bundle pinning."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omni.depth_training.core.provenance import code_fingerprint
from omni.depth_training.core.storage import json_bytes, safe_path, verify_record
from omni.depth_training.eval.config import EvalConfig
from omni.depth_training.eval.preflight import preflight
from omni.depth_training.eval.types import Selection

if TYPE_CHECKING:
    from omni.depth_training.data.collection import CollectionConfig

#: Logical artifact name -> file name inside ``collections/<name>/``.
FILENAMES = {
    "taxonomy": "taxonomy.json",
    "report": "report.json",
    "train": "train.jsonl",
    "val": "val.jsonl",
    "evaluation": "evaluation.json",
}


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


def publish_collection(config: CollectionConfig, root: Path, contents: CollectionContents) -> int:
    """Write one immutable collection directory, or verify an identical existing one."""
    base = f"collections/{config.name}"
    payloads = _payloads(contents)
    collection = _collection_document(config, base, contents, payloads)
    outputs = {FILENAMES[key]: payload for key, payload in payloads.items()}
    outputs["collection.json"] = json_bytes(collection)
    status = _write_destination(config, root, base, outputs)
    print(
        f"Validated train={len(contents.partitions['train'])}, "
        f"val={len(contents.partitions['val'])}; no overlap; all assets SHA256 checked."
    )
    for warning in contents.report["warnings"]:
        print(f"Warning: {warning}")
    return status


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
    for split in ("train", "val"):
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

