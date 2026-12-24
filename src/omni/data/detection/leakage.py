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

from omni.data.sources import SPLITS, TEST, TRAIN, VALID

FSOD_SPLITS = ("support", "query")
#: Hamming distance on 64-bit difference hashes below which images are reported as near-duplicates.
NEAR_DUPLICATE_BITS = 5
#: Six disjoint bit-ranges partitioning 64 bits; pigeonhole guarantees >=1 exact band match when Hamming <= 5.
_BAND_SLICES: tuple[tuple[int, int], ...] = ((0, 11), (11, 22), (22, 33), (33, 44), (44, 54), (54, 64))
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
        name: [_facts(dataset, name, row) for row in read_jsonl(dataset / f"{name}.jsonl")]
        for name in SPLITS
        if (dataset / f"{name}.jsonl").exists()
    }
    fsod_facts = {
        name: [_facts(dataset, name, row) for row in read_jsonl(dataset / f"{name}.jsonl")]
        for name in FSOD_SPLITS
        if (dataset / f"{name}.jsonl").exists()
    }
    violations: list[str] = []
    identity = _cross_split(
        facts, lambda item: (item["dataset"], item["version"], item["image_split"], item["image_id"])
    )
    pixels = _cross_split(facts, lambda item: item["pixel_sha256"])
    # Support/query are drawn from the test pool, so that overlap is expected.
    # Compare them with train and valid, where any shared image is a leak.
    audited = {name: items for name, items in (*facts.items(), *fsod_facts.items()) if name != TEST and items}
    reported_identity, reported_pixels = set(identity), set(pixels)
    held_out_identity = [
        key
        for key in _cross_split(
            audited, lambda item: (item["dataset"], item["version"], item["image_split"], item["image_id"])
        )
        if key not in reported_identity
    ]
    held_out_pixels = [
        key for key in _cross_split(audited, lambda item: item["pixel_sha256"]) if key not in reported_pixels
    ]
    violations += [f"source image shared across splits: {key}" for key in identity]
    violations += [f"identical pixels shared across splits: {key}" for key in pixels]
    violations += [f"source image shared by train/valid and support/query: {key}" for key in held_out_identity]
    violations += [f"identical pixels shared by train/valid and support/query: {key}" for key in held_out_pixels]
    hits = []
    if held_out is not None:
        for name, items in (
            (TRAIN, facts.get(TRAIN, [])),
            (VALID, facts.get(VALID, [])),
            ("support", fsod_facts.get("support", [])),
        ):
            hits += [
                f"{name}: held-out image {item['dataset']}/{item['image_id']}"
                for item in items
                if held_out.contains(item["dataset"], item["image_id"], item["file_sha256"])
            ]
    violations += hits
    novel_in_training = [
        f"{name}: novel-class box in {item['sample_id']}"
        for name in (TRAIN, VALID)
        for item in facts.get(name, [])
        if item["classes"] & novel
    ]
    violations += novel_in_training
    base_in_test = (
        []
        if generalized
        else [
            f"test: base-class box in {item['sample_id']}" for item in facts.get(TEST, []) if item["classes"] - novel
        ]
    )
    violations += base_in_test
    near = _near_duplicates(facts) + _near_duplicates(fsod_facts)
    counts = {name: len(items) for name, items in facts.items()}
    counts.update({name: len(items) for name, items in fsod_facts.items()})
    return {
        "dataset": str(dataset),
        "passed": not violations,
        "counts": counts,
        "checks": {
            "source_identity_overlaps": len(identity) + len(held_out_identity),
            "pixel_overlaps": len(pixels) + len(held_out_pixels),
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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSONL file as object rows, preserving file order.

    Args:
        path: JSONL file to read.

    Returns:
        Parsed rows.

    Raises:
        ValueError: If a line is not a JSON object.
    """
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Row is not an object: {path}")
            rows.append(value)
    return rows


def _facts(dataset: Path, split: str, row: dict[str, Any]) -> dict[str, Any]:
    """Recompute one image's identity, digests and class set from disk.

    Args:
        dataset: Published dataset directory.
        split: Split the row was read from.
        row: One parsed index row.

    Returns:
        Source identity, file and pixel digests, original and flipped difference
        hashes, and box classes.
    """
    source = row["source"]
    path = dataset / row["image"]["path"]
    file_digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else str(row["image"]["sha256"])
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        pixel = hashlib.sha256(rgb.tobytes()).hexdigest()
        difference = _difference_hash(rgb)
        difference_flipped = _difference_hash(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    return {
        "sample_id": row["sample_id"],
        "split": split,
        "dataset": str(source["dataset"]),
        "version": str(source["version"]),
        "image_split": str(source["split"]),
        "image_id": str(source["image_id"]),
        "file_sha256": file_digest,
        "pixel_sha256": pixel,
        "difference": difference,
        "difference_flipped": difference_flipped,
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


def _hash_bands(value: int) -> list[tuple[int, int]]:
    """Slice a 64-bit difference hash into disjoint band keys for multi-index lookup.

    Args:
        value: 64-bit integer difference hash.

    Returns:
        List of ``(band_index, band_bits)`` pairs covering all 64 bits.
    """
    return [
        (band, (value >> start) & ((1 << (end - start)) - 1))
        for band, (start, end) in enumerate(_BAND_SLICES)
    ]


def _near_duplicates(facts: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """List cross-split image pairs whose original or flipped dHashes are nearly equal.

    Uses multi-index banding over six disjoint bit-ranges so every pair with
    Hamming distance at most ``NEAR_DUPLICATE_BITS`` shares at least one bucket,
    avoiding quadratic scans across large splits.

    Args:
        facts: Per-split image facts.

    Returns:
        Pairs with their split names, sample IDs and minimum Hamming distance.
    """
    names = list(facts)
    if len(names) < 2:
        return []
    split_order = {name: index for index, name in enumerate(names)}
    buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for split_index, name in enumerate(names):
        for item_index, item in enumerate(facts[name]):
            for band_key in _hash_bands(item["difference"]):
                buckets.setdefault(band_key, []).append((split_index, item_index))
    pairs: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for left_name in names:
        left_split = split_order[left_name]
        for left_index, left in enumerate(facts[left_name]):
            candidates: set[tuple[int, int]] = set()
            for probe in (left["difference"], left["difference_flipped"]):
                for band_key in _hash_bands(probe):
                    for right_split, right_index in buckets.get(band_key, ()):
                        if right_split != left_split:
                            candidates.add((right_split, right_index))
            for right_split, right_index in sorted(candidates):
                a, b = ((left_split, left_index), (right_split, right_index))
                if a[0] > b[0]:
                    a, b = b, a
                pair_key = (a[0], a[1], b[0], b[1])
                if pair_key in seen:
                    continue
                seen.add(pair_key)
                first = facts[names[a[0]]][a[1]]
                second = facts[names[b[0]]][b[1]]
                # Compare every orientation pair so the reported distance does not
                # depend on which item's flipped hash produced the bucket hit.
                distance = min(
                    (left ^ right).bit_count()
                    for left in (first["difference"], first["difference_flipped"])
                    for right in (second["difference"], second["difference_flipped"])
                )
                if distance <= NEAR_DUPLICATE_BITS:
                    pairs.append(
                        {
                            "splits": [names[a[0]], names[b[0]]],
                            "samples": [first["sample_id"], second["sample_id"]],
                            "hamming": distance,
                        }
                    )
    return pairs
