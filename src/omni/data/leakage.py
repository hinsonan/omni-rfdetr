"""Leakage audit for zero/few-shot detection datasets.

Every check is recomputed from the published split indexes and image files, so
the audit does not trust the builder's in-memory state.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

SPLITS = ("train", "valid", "test")
#: Hamming distance on 64-bit difference hashes below which images are reported as near-duplicates.
NEAR_DUPLICATE_BITS = 5
MAX_LISTED = 50


@dataclass(frozen=True)
class HeldOut:
    """Images that training and selection must never use, keyed by dataset and image id."""

    ids: frozenset[tuple[str, str]]
    digests: frozenset[str]

    def contains(self, dataset: str, image_id: object, sha256: str) -> bool:
        """Return whether an image matches a registry entry by id or file digest."""
        return (dataset, str(image_id)) in self.ids or sha256 in self.digests


def load_held_out(path: Path) -> HeldOut:
    """Read a held-out registry of ``{"entries": [{"dataset", "image_id", "sha256"?}]}``.

    Args:
        path: JSON registry file.

    Returns:
        The parsed registry.

    Raises:
        ValueError: If the registry has no entry list or an entry lacks its key.
    """
    document = json.loads(path.read_text())
    entries = document.get("entries") if isinstance(document, dict) else None
    if not isinstance(entries, list):
        raise ValueError(f"Held-out registry needs an 'entries' list: {path}")
    try:
        ids = frozenset((str(item["dataset"]), str(item["image_id"])) for item in entries)
    except (KeyError, TypeError) as error:
        raise ValueError(f"Held-out entries need 'dataset' and 'image_id': {path}") from error
    digests = frozenset(str(item["sha256"]) for item in entries if item.get("sha256"))
    return HeldOut(ids=ids, digests=digests)


def audit_detection(dataset: Path, held_out: HeldOut | None) -> dict[str, Any]:
    """Recompute identity, pixel, held-out, box and near-duplicate checks.

    Args:
        dataset: Published detection dataset directory.
        held_out: Optional registry that training and validation must not contain.

    Returns:
        A report with ``passed``, per-check counts, ``violations`` and the
        near-duplicate pairs, which are reported but never fail the audit.

    Raises:
        ValueError: If the dataset lacks its train or valid index.
    """
    if not (dataset / "train.jsonl").exists() or not (dataset / "valid.jsonl").exists():
        raise ValueError(f"Dataset needs train.jsonl and valid.jsonl: {dataset}")
    classes = json.loads((dataset / "classes.json").read_text())
    document = json.loads((dataset / "dataset.json").read_text())
    novel = set(classes["novel"])
    generalized = bool(document["annotation_coverage"]["generalized_test"])
    dropped = int(document["annotation_coverage"].get("known_novel_boxes_in_base", 0))
    facts = {
        name: [_facts(dataset, name, row) for row in _read_index(dataset / f"{name}.jsonl")]
        for name in SPLITS
        if (dataset / f"{name}.jsonl").exists()
    }
    violations: list[str] = []
    identity = _cross_split(
        facts, lambda item: (item["dataset"], item["version"], item["image_split"], item["image_id"])
    )
    pixels = _cross_split(facts, lambda item: item["pixel_sha256"])
    violations += [f"source image shared across splits: {key}" for key in identity]
    violations += [f"identical pixels shared across splits: {key}" for key in pixels]
    hits = []
    if held_out is not None:
        for name in ("train", "valid"):
            hits += [
                f"{name}: held-out image {item['dataset']}/{item['image_id']}"
                for item in facts.get(name, [])
                if held_out.contains(item["dataset"], item["image_id"], item["file_sha256"])
            ]
    violations += hits
    novel_in_training = [
        f"{name}: novel-class box in {item['sample_id']}"
        for name in ("train", "valid")
        for item in facts.get(name, [])
        if item["classes"] & novel
    ]
    violations += novel_in_training
    base_in_test = (
        []
        if generalized
        else [
            f"test: base-class box in {item['sample_id']}" for item in facts.get("test", []) if item["classes"] - novel
        ]
    )
    violations += base_in_test
    near = _near_duplicates(facts)
    return {
        "dataset": str(dataset),
        "passed": not violations,
        "counts": {name: len(items) for name, items in facts.items()},
        "checks": {
            "source_identity_overlaps": len(identity),
            "pixel_overlaps": len(pixels),
            "held_out_hits": len(hits),
            "novel_boxes_in_training": len(novel_in_training),
            "base_boxes_in_test": len(base_in_test),
        },
        "dropped_novel_boxes": dropped,
        "generalized_test": generalized,
        "violations": violations,
        "near_duplicates": {"bits": NEAR_DUPLICATE_BITS, "count": len(near), "pairs": near[:MAX_LISTED]},
    }


def run_audit(root: Path, name: str, held_out_path: Path | None) -> int:
    """Audit one detection dataset, write its JSON report and print a summary.

    Args:
        root: Data root holding ``datasets/detection``.
        name: Published detection dataset name.
        held_out_path: Optional held-out registry file.

    Returns:
        ``0`` when the audit passes, ``1`` otherwise.
    """
    dataset = root / "datasets" / "detection" / name
    if not dataset.is_dir():
        raise ValueError(f"No detection dataset named {name!r} under {root}")
    held_out = load_held_out(held_out_path) if held_out_path else None
    report = audit_detection(dataset.resolve(), held_out)
    destination = root / "reports" / "leakage" / f"{name}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    status = "PASS" if report["passed"] else "FAIL"
    print(f"{status}: {name} ({report['counts']}); report: {destination}")
    print(f"near-duplicate pairs (report only, <= {NEAR_DUPLICATE_BITS} bits): {report['near_duplicates']['count']}")
    print(f"dropped novel boxes from training: {report['dropped_novel_boxes']}")
    for line in report["violations"][:MAX_LISTED]:
        print(f"  - {line}")
    return 0 if report["passed"] else 1


def _read_index(path: Path) -> list[dict[str, Any]]:
    """Read one JSONL split index.

    Args:
        path: JSONL file with one row per image.

    Returns:
        The parsed rows in file order.
    """
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _facts(dataset: Path, split: str, row: dict[str, Any]) -> dict[str, Any]:
    """Recompute one image's identity, digests and class set from disk.

    Args:
        dataset: Published dataset directory.
        split: Split the row was read from.
        row: One parsed index row.

    Returns:
        Source identity, file and pixel digests, difference hash and box classes.
    """
    source = row["source"]
    path = dataset / row["image"]["path"]
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        pixel = hashlib.sha256(rgb.tobytes()).hexdigest()
        difference = _difference_hash(rgb)
    return {
        "sample_id": row["sample_id"],
        "split": split,
        "dataset": str(source["dataset"]),
        "version": str(source["version"]),
        "image_split": str(source["split"]),
        "image_id": str(source["image_id"]),
        "file_sha256": str(row["image"]["sha256"]),
        "pixel_sha256": pixel,
        "difference": difference,
        "classes": {str(box["class"]) for box in row["targets"]["detection"]["boxes"]},
    }


def _difference_hash(image: Image.Image) -> int:
    """Compute a 64-bit horizontal-gradient hash of a grayscale thumbnail.

    Args:
        image: RGB image to fingerprint.

    Returns:
        The 64-bit hash as an integer.
    """
    pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes())
    bits = 0
    for row in range(8):
        for column in range(8):
            bits = (bits << 1) | int(pixels[row * 9 + column] > pixels[row * 9 + column + 1])
    return bits


def _cross_split(facts: dict[str, list[dict[str, Any]]], key: Any) -> list[str]:
    """Return keys that occur in more than one split.

    Args:
        facts: Per-split image facts.
        key: Function selecting the identity value from one image's facts.

    Returns:
        Sorted identity keys that appear in two or more splits.
    """
    seen: dict[Any, set[str]] = {}
    for name, items in facts.items():
        for item in items:
            seen.setdefault(key(item), set()).add(name)
    return sorted(str(value) for value, splits in seen.items() if len(splits) > 1)


def _near_duplicates(facts: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """List cross-split image pairs whose difference hashes are nearly equal.

    Args:
        facts: Per-split image facts.

    Returns:
        Pairs with their split names, sample IDs and Hamming distance.
    """
    pairs: list[dict[str, Any]] = []
    names = list(facts)
    for position, left_name in enumerate(names):
        for right_name in names[position + 1 :]:
            for left in facts[left_name]:
                for right in facts[right_name]:
                    distance = (left["difference"] ^ right["difference"]).bit_count()
                    if distance <= NEAR_DUPLICATE_BITS:
                        pairs.append(
                            {
                                "splits": [left_name, right_name],
                                "samples": [left["sample_id"], right["sample_id"]],
                                "hamming": distance,
                            }
                        )
    return pairs
