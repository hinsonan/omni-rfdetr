"""Build zero-shot and few-shot detection datasets from labeled selections.

``prepare_detection`` extracts native boxes for the base and novel selections,
resolves the class split, assembles base/novel rows, and for few-shot protocols
samples deterministic support images and a disjoint query set. Nothing is
written until every gate passes, and publication is one directory rename.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from omni.depth_training.core.storage import (
    Budget,
    json_bytes,
    safe_path,
    verify_record,
    write_lock,
)
from omni.depth_training.data.collection_rows import read_manifest
from omni.depth_training.data.detection import detection_label_set, detection_labels
from omni.depth_training.data.detection_config import DetectionConfig
from omni.depth_training.data.taxonomy import build_class_split

#: Detection datasets index metadata only; generated files never hit a real cap.
_UNLIMITED_STORAGE = 1 << 62


def prepare_detection(config: DetectionConfig) -> int:
    """Validate and publish one zero/few-shot detection dataset.

    Args:
        config: Fully resolved ``omni data prepare --kind detection`` recipe.

    Returns:
        Zero after publishing, or after printing the dry-run plan.

    Raises:
        ValueError: If the name is invalid, the protocol is unknown, the data
            root is missing, a selection is unusable, or a gate fails.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", config.name):
        raise ValueError("--name must be 1-80 letters/digits/hyphens/underscores, starting with a letter/digit.")
    if config.protocol not in {"standard", "zsd", "fsod"}:
        raise ValueError(f"Unknown detection protocol: {config.protocol!r}")
    root = config.root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Data root does not exist: {root}")
    # A dry run writes nothing, so it must not take the single-writer lock.
    with nullcontext() if config.dry_run else write_lock(root):
        budget = Budget(root, 0, _UNLIMITED_STORAGE, 0)
        return DetectionBuilder(config, root, budget).build()


class DetectionBuilder:
    """Accumulate base, novel, support and query rows and publish one dataset."""

    def __init__(self, config: DetectionConfig, root: Path, budget: Budget) -> None:
        self.config, self.root, self.budget = config, root, budget
        self.base_manifest, self.base_input = read_manifest(root, config.base_manifest)
        self.novel_manifest, self.novel_input = read_manifest(root, config.novel_manifest)
        self.checked: dict[str, str] = {}
        self.base_labels, _ = detection_labels(
            root, config.base_manifest, budget, write=not config.dry_run
        )
        self.novel_labels, _ = detection_labels(
            root, config.novel_manifest, budget, write=not config.dry_run
        )
        self.base_annotation_set = detection_label_set(config.base_manifest)
        self.novel_annotation_set = detection_label_set(config.novel_manifest)
        self.split = _class_split(config, self.novel_labels)
        self.base_classes = list(self.split["base"])
        self.novel_classes = list(self.split["novel"])
        self.base_ids = {name: index for index, name in enumerate(self.base_classes)}
        self.novel_ids = {name: index for index, name in enumerate(self.novel_classes)}
        self.base_rows: list[dict[str, Any]] = []
        self.novel_rows: list[dict[str, Any]] = []
        self.support_rows: list[dict[str, Any]] = []
        self.query_rows: list[dict[str, Any]] = []
        self.episodes: list[dict[str, Any]] = []

    def add_base(self) -> None:
        """Build base-partition rows, restricted to base-class boxes."""
        self.base_rows = _selection_rows(
            self.root,
            self.base_manifest,
            self.base_input,
            self.base_labels,
            self.base_annotation_set,
            "base",
            self.base_classes,
            self.base_ids,
            self.checked,
        )

    def add_novel(self) -> None:
        """Build novel-partition rows, restricted to novel-class boxes."""
        self.novel_rows = _selection_rows(
            self.root,
            self.novel_manifest,
            self.novel_input,
            self.novel_labels,
            self.novel_annotation_set,
            "novel",
            self.novel_classes,
            self.novel_ids,
            self.checked,
        )

    def build(self) -> int:
        """Assemble every partition, enforce the gates and publish the dataset.

        Returns:
            Zero after publishing or printing the dry-run plan.

        Raises:
            ValueError: If a partition carries the wrong classes, a novel class
                lacks enough support images, or support and query overlap.
        """
        self.add_base()
        self.add_novel()
        _require_classes(self.base_rows, set(self.base_classes), "base")
        _require_classes(self.novel_rows, set(self.novel_classes), "novel")
        if self.config.protocol == "fsod":
            self.support_rows = _sample_shots(
                self.novel_rows, self.novel_classes, self.config.shots, self.config.seed
            )
            self.query_rows = _query_rows(self.novel_rows, self.support_rows)
            _check_gates(
                self.support_rows, self.query_rows, self.novel_classes, self.config.shots
            )
            if self.config.episodes:
                self.episodes = _episodes(
                    self.support_rows,
                    self.novel_classes,
                    self.config.shots,
                    self.config.episodes,
                    self.config.seed,
                )
        return _publish(self.config, self.root, self._outputs())

    def _outputs(self) -> dict[str, bytes]:
        """Serialize every dataset artifact to its final bytes.

        Returns:
            File name to payload, including ``dataset.json`` and every JSONL
            partition that this protocol publishes.
        """
        base = f"datasets/detection/{self.config.name}"
        partitions = {"base": self.base_rows, "novel": self.novel_rows}
        if self.config.protocol == "fsod":
            partitions["support"] = self.support_rows
            partitions["query"] = self.query_rows
            if self.episodes:
                partitions["episodes"] = self.episodes
        payloads = {
            f"{name}.jsonl": _jsonl_bytes(rows) for name, rows in partitions.items()
        }
        payloads["classes.json"] = json_bytes(_classes_document(self.split))
        records = {
            name: _file_record(base, name, payload) for name, payload in payloads.items()
        }
        counts: dict[str, int] = {
            "base": len(self.base_rows),
            "novel": len(self.novel_rows),
        }
        if self.config.protocol == "fsod":
            counts["support"] = len(self.support_rows)
            counts["query"] = len(self.query_rows)
        document = {
            "schema": 1,
            "kind": "omni-detection-dataset",
            "name": self.config.name,
            "protocol": self.config.protocol,
            "shots": self.config.shots if self.config.protocol == "fsod" else None,
            "seed": self.config.seed,
            "class_split": "classes.json",
            "base": {
                "selection": _selection_name(self.root, self.config.base_manifest),
                "classes": len(self.base_classes),
                "images": len(self.base_rows),
            },
            "novel": {
                "selection": _selection_name(self.root, self.config.novel_manifest),
                "classes": len(self.novel_classes),
                "images": len(self.novel_rows),
            },
            "counts": counts,
            "files": records,
            "conventions": {
                "boxes": "native pixels, xywh, top-left origin",
                "classes": "canonical names; see classes.json",
                "support_query_disjoint": self.config.protocol == "fsod",
            },
            "created_utc": _utc_now(),
        }
        payloads["dataset.json"] = json_bytes(document)
        return payloads


def _selection_rows(
    root: Path,
    manifest: dict[str, Any],
    manifest_input: dict[str, Any],
    labels: list[dict[str, Any]],
    annotation_set: str,
    partition: str,
    classes: list[str],
    class_ids: dict[str, int],
    checked: dict[str, str],
) -> list[dict[str, Any]]:
    """Build one partition's rows from a selection and its detection labels.

    Args:
        root: Data root used to verify image assets.
        manifest: Parsed selection manifest.
        manifest_input: Integrity record of the selection manifest.
        labels: Normalized detection rows for the same selection.
        annotation_set: Relative ``labels/detection`` directory to record.
        partition: Partition name written into each row.
        classes: Canonical classes this partition may carry.
        class_ids: Class name to contiguous id map.
        checked: Digest cache of already verified files, updated in place.

    Returns:
        One row per image carrying at least one allowed-class box.
    """
    allowed = set(classes)
    grouped = _index_boxes(labels)
    rows: list[dict[str, Any]] = []
    for sample in sorted(manifest["samples"], key=lambda item: item["image_key"]):
        boxes = [
            box
            for box in grouped.get(str(sample["id"]), [])
            if box["canonical_name"] in allowed
        ]
        if not boxes:
            continue
        rows.append(
            _row(
                root,
                sample,
                manifest,
                manifest_input,
                annotation_set,
                partition,
                boxes,
                class_ids,
                checked,
            )
        )
    return rows


def _row(
    root: Path,
    sample: dict[str, Any],
    manifest: dict[str, Any],
    manifest_input: dict[str, Any],
    annotation_set: str,
    partition: str,
    boxes: list[dict[str, Any]],
    class_ids: dict[str, int],
    checked: dict[str, str],
) -> dict[str, Any]:
    """Assemble one detection index row with native-pixel boxes.

    Args:
        root: Data root used to verify the RGB asset.
        sample: Selection sample being indexed.
        manifest: Parsed selection manifest supplying source metadata.
        manifest_input: Integrity record of the selection manifest.
        annotation_set: Relative ``labels/detection`` directory.
        partition: Partition name written into the row.
        boxes: Allowed normalized boxes for this image.
        class_ids: Class name to contiguous id map.
        checked: Digest cache of already verified files, updated in place.

    Returns:
        The row written to one JSONL partition.

    Raises:
        ValueError: If the image has no usable geometry.
    """
    rgb = _rgb_asset(sample)
    path = verify_record(root, rgb, checked)
    with Image.open(path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Detection image has no usable geometry: {sample['image_key']}")
    targets = [
        {
            "class": box["canonical_name"],
            "class_id": class_ids[box["canonical_name"]],
            "bbox": _native_box(box, width, height),
            "iscrowd": bool(box["IsGroupOf"]),
        }
        for box in boxes
    ]
    return {
        "sample_id": sample["image_key"],
        "partition": partition,
        "source": {
            "dataset": manifest["dataset"],
            "version": manifest["version"],
            "split": manifest["split"],
            "image_id": sample["id"],
            "manifest": manifest_input["path"],
        },
        "image": {**rgb, "width": width, "height": height},
        "targets": {"detection": {"annotation_set": annotation_set, "boxes": targets}},
    }


def _rgb_asset(sample: dict[str, Any]) -> dict[str, Any]:
    """Return the single RGB asset of one selection sample.

    Args:
        sample: Selection sample with an ``assets`` list.

    Returns:
        The RGB or generic image asset receipt.

    Raises:
        ValueError: If the sample has no single RGB asset.
    """
    assets = [
        asset
        for asset in sample["assets"]
        if asset.get("role", "image") in {"rgb", "image"}
    ]
    if len(assets) != 1:
        raise ValueError(f"Expected one RGB asset: {sample['image_key']}")
    asset: dict[str, Any] = assets[0]
    return asset


def _index_boxes(labels: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group normalized detection rows by source image id.

    Args:
        labels: Normalized detection rows.

    Returns:
        String ImageID to its box rows.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in labels:
        grouped.setdefault(str(row["ImageID"]), []).append(row)
    return grouped


def _native_box(box: dict[str, Any], width: int, height: int) -> list[float]:
    """Convert one normalized box to native pixels with top-left origin.

    Args:
        box: Normalized detection row.
        width: Source image width in pixels.
        height: Source image height in pixels.

    Returns:
        ``[x, y, w, h]`` in pixels, rounded to four decimals.
    """
    x_min = float(box["XMin"])
    x_max = float(box["XMax"])
    y_min = float(box["YMin"])
    y_max = float(box["YMax"])
    return [
        round(x_min * width, 4),
        round(y_min * height, 4),
        round((x_max - x_min) * width, 4),
        round((y_max - y_min) * height, 4),
    ]


def _sample_shots(
    rows: list[dict[str, Any]], classes: list[str], shots: int, seed: int
) -> list[dict[str, Any]]:
    """Sample exactly ``shots`` support images per novel class by stable hash.

    An image may be selected for more than one class; ``support_classes``
    records which classes designated it, so the per-class count stays exactly
    ``shots`` even when one image carries several novel classes.

    Args:
        rows: Novel-partition rows.
        classes: Novel class names.
        shots: Support images required per class.
        seed: Sampling seed mixed into the per-image hash.

    Returns:
        The union of per-class support rows, ordered by image key.

    Raises:
        ValueError: If ``shots`` is not positive or a class has too few images.
    """
    if shots <= 0:
        raise ValueError("shots must be positive.")
    by_id = {row["sample_id"]: row for row in rows}
    selected: dict[str, set[str]] = {}
    for name in classes:
        candidates = [row for row in rows if _has_class(row, name)]
        if len(candidates) < shots:
            raise ValueError(
                f"Not enough images for novel class {name!r}: {len(candidates)} < {shots}."
            )
        candidates.sort(
            key=lambda row: hashlib.sha256(f"{seed}:{row['sample_id']}".encode()).digest()
        )
        for row in candidates[:shots]:
            selected.setdefault(row["sample_id"], set()).add(name)
    return [
        {
            **by_id[key],
            "partition": "support",
            "support_classes": sorted(names),
        }
        for key, names in sorted(selected.items())
    ]


def _query_rows(
    rows: list[dict[str, Any]], support: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Keep novel images that share neither a key nor RGB bytes with support.

    Args:
        rows: Novel-partition rows.
        support: Selected support rows.

    Returns:
        Query rows with their partition set, in the original novel order.
    """
    keys = {row["sample_id"] for row in support}
    digests = {row["image"]["sha256"] for row in support}
    return [
        {**row, "partition": "query"}
        for row in rows
        if row["sample_id"] not in keys and row["image"]["sha256"] not in digests
    ]


def _check_gates(
    support: list[dict[str, Any]],
    query: list[dict[str, Any]],
    classes: list[str],
    shots: int,
) -> None:
    """Enforce support/query counts, disjointness and novel-box presence.

    Args:
        support: Support rows.
        query: Query rows.
        classes: Novel class names.
        shots: Required support images per class.

    Raises:
        ValueError: If a class lacks exactly ``shots`` support images, support
            and query overlap, or a query row has no novel box.
    """
    counts = {name: 0 for name in classes}
    for row in support:
        assigned = set(row["support_classes"])
        present = _row_classes(row)
        if not assigned <= present:
            raise ValueError(f"Support row assigns a class it does not contain: {row['sample_id']}")
        for name in assigned:
            if name in counts:
                counts[name] += 1
    wrong = {name: count for name, count in counts.items() if count != shots}
    if wrong:
        raise ValueError(f"Support must hold exactly {shots} images per novel class: {wrong}")
    support_keys = {row["sample_id"] for row in support}
    query_keys = {row["sample_id"] for row in query}
    if support_keys & query_keys:
        raise ValueError("Support and query share image keys.")
    support_digests = {row["image"]["sha256"] for row in support}
    query_digests = {row["image"]["sha256"] for row in query}
    if support_digests & query_digests:
        raise ValueError("Support and query share RGB bytes under different keys.")
    allowed = set(classes)
    for row in query:
        if not _row_classes(row) & allowed:
            raise ValueError(f"Query row has no novel-class box: {row['sample_id']}")


def _require_classes(
    rows: list[dict[str, Any]], allowed: set[str], partition: str
) -> None:
    """Reject a partition row that carries a box outside its allowed classes.

    Args:
        rows: Partition rows.
        allowed: Canonical classes the partition may carry.
        partition: Partition name used in the error message.

    Raises:
        ValueError: If any box class is not in ``allowed``.
    """
    for row in rows:
        for box in row["targets"]["detection"]["boxes"]:
            if box["class"] not in allowed:
                raise ValueError(
                    f"{partition} row {row['sample_id']} carries non-{partition} class "
                    f"{box['class']!r}."
                )


def _episodes(
    support: list[dict[str, Any]],
    classes: list[str],
    shots: int,
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample deterministic N-way K-shot episodes from the support rows.

    Args:
        support: Support rows.
        classes: Novel class names, forming the N-way episode.
        shots: Support images per class in each episode.
        count: Number of episodes to write.
        seed: Sampling seed mixed into each episode's hash order.

    Returns:
        One record per episode naming its classes, shots and support ids.
    """
    episodes: list[dict[str, Any]] = []
    for index in range(count):
        members: list[str] = []
        for name in classes:
            candidates = [
                row for row in support if name in row.get("support_classes", ())
            ]
            candidates.sort(
                key=lambda row: hashlib.sha256(
                    f"{seed}:{index}:{name}:{row['sample_id']}".encode()
                ).digest()
            )
            members.extend(row["sample_id"] for row in candidates[:shots])
        episodes.append(
            {
                "episode": index,
                "classes": list(classes),
                "shots": shots,
                "support": sorted(set(members)),
            }
        )
    return episodes


def _row_classes(row: dict[str, Any]) -> set[str]:
    """Return the canonical classes present in one detection row.

    Args:
        row: Detection index row.

    Returns:
        The set of box class names.
    """
    return {box["class"] for box in row["targets"]["detection"]["boxes"]}


def _has_class(row: dict[str, Any], name: str) -> bool:
    """Whether one detection row carries a box of the given class.

    Args:
        row: Detection index row.
        name: Canonical class name to look for.

    Returns:
        True when at least one box has that class.
    """
    return any(box["class"] == name for box in row["targets"]["detection"]["boxes"])


def _class_split(
    config: DetectionConfig, novel_labels: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build a class split from the novel labels, or load an explicit one.

    Args:
        config: Detection recipe supplying ``class_split`` and
            ``min_instances``.
        novel_labels: Normalized detection rows of the novel selection.

    Returns:
        A class-split document with base, novel, synonyms, excluded and counts.

    Raises:
        ValueError: If an explicit split is malformed or the minimum is not
            positive.
    """
    if config.min_instances <= 0:
        raise ValueError("min_instances must be positive.")
    if config.class_split is None:
        return build_class_split(novel_labels, config.min_instances)
    path = config.class_split.expanduser()
    document: dict[str, Any] = json.loads(path.read_text())
    try:
        base = [str(name) for name in document["base"]]
        novel = [str(name) for name in document["novel"]]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Class split needs 'base' and 'novel' lists: {path}") from error
    return {
        "base": base,
        "novel": novel,
        "synonyms": dict(document.get("synonyms", {})),
        "excluded": list(document.get("excluded", [])),
        "counts": {"base": len(base), "novel": len(novel)},
    }


def _classes_document(split: dict[str, Any]) -> dict[str, Any]:
    """Serialize the dataset's class split as ``classes.json``.

    Args:
        split: Class-split document.

    Returns:
        A schema-1 classes document with base, novel, synonyms and excluded
        lists plus their counts.
    """
    return {
        "schema": 1,
        "base": list(split["base"]),
        "novel": list(split["novel"]),
        "synonyms": dict(split["synonyms"]),
        "excluded": list(split["excluded"]),
        "counts": {"base": len(split["base"]), "novel": len(split["novel"])},
    }


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    """Encode one partition as newline-delimited JSON.

    Args:
        rows: JSON-serializable records.

    Returns:
        One sorted-key object per line.
    """
    return b"".join(
        (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode() for row in rows
    )


def _file_record(base: str, name: str, payload: bytes) -> dict[str, Any]:
    """Record one published file's relative path, digest and size.

    Args:
        base: Dataset directory relative to the data root.
        name: File name inside the dataset directory.
        payload: Exact published bytes.

    Returns:
        A receipt-style record.
    """
    return {
        "path": f"{base}/{name}",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }


def _selection_name(root: Path, manifest_path: Path) -> str:
    """Name a selection relative to ``selections/`` for the dataset document.

    Args:
        root: Data root holding the selections.
        manifest_path: Selection ``manifest.json`` path.

    Returns:
        The selection name such as ``coco/train-train-3500-seed42``, or the
        path relative to the root when the manifest lives outside the layer.
    """
    path = manifest_path.expanduser().resolve()
    selections = (root / "selections").resolve()
    if path.is_relative_to(selections):
        return path.parent.relative_to(selections).as_posix()
    return path.relative_to(root).as_posix()


def _publish(config: DetectionConfig, root: Path, outputs: dict[str, bytes]) -> int:
    """Publish one dataset directory atomically, or verify an identical one.

    Args:
        config: Detection recipe; ``dry_run`` stops before anything is written.
        root: Data root the dataset is published under.
        outputs: File name to bytes to publish.

    Returns:
        Process exit status, always ``0``.

    Raises:
        ValueError: If an existing directory holds different or extra files.
    """
    destination = safe_path(root, f"datasets/detection/{config.name}")
    if config.dry_run:
        print(f"Dry run: would write {destination}; no assets copied or outputs written.")
        return 0
    if destination.exists():
        if set(path.name for path in destination.iterdir()) != set(outputs):
            raise ValueError(
                f"Existing detection dataset differs; choose another --name. "
                f"Nothing overwritten: {destination}"
            )
        for name, payload in outputs.items():
            existing = (destination / name).read_bytes()
            if not _same_payload(name, existing, payload):
                raise ValueError(
                    f"Existing detection dataset differs; choose another --name. "
                    f"Nothing overwritten: {destination}"
                )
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


def _same_payload(name: str, existing: bytes, payload: bytes) -> bool:
    """Compare an existing published file with the freshly built bytes.

    ``dataset.json`` embeds a creation timestamp, so it is compared as JSON
    with that field removed; every other file must match byte for byte.

    Args:
        name: File name being compared.
        existing: Bytes already on disk.
        payload: Bytes this run would publish.

    Returns:
        True when the files describe the same dataset.
    """
    if name != "dataset.json":
        return existing == payload
    try:
        left: dict[str, Any] = json.loads(existing)
        right: dict[str, Any] = json.loads(payload)
    except json.JSONDecodeError:
        return False
    left.pop("created_utc", None)
    right.pop("created_utc", None)
    return left == right


def _utc_now() -> str:
    """Return the current UTC time in ISO 8601 form.

    Returns:
        An ISO 8601 timestamp.
    """
    return datetime.now(timezone.utc).isoformat()
