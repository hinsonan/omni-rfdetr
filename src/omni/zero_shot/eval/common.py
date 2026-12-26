"""Helpers and the frozen configuration shared by the zero-shot and few-shot evaluators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image


@dataclass(frozen=True)
class ZeroShotEvalConfig:
    """Fully resolved ``omni eval detect`` flags.

    Built once by the CLI so no evaluation module sees an ``argparse`` object.
    ``dataset``, ``checkpoint``, ``output`` and ``base_weights`` are absolute
    paths after ``omni.zero_shot.eval.eval._validated_config`` has resolved them.

    ``mode`` selects the protocol: ``zsd`` scores novel images with a novel text
    bank, ``fsod`` delegates to the few-shot evaluator, and ``standard`` scores
    base images with the base text bank. ``alpha`` blends text and visual scores
    only when both banks are supplied.
    """

    root: Path
    dataset: Path
    checkpoint: Path
    output: Path
    mode: str = "zsd"
    variant: str = "seg-nano"
    base_weights: Path | None = None
    resolution: int | None = None
    device: str = "auto"
    precision: str = "auto"
    template: str | None = None
    generalized: bool = False
    base_bias: float = 0.0
    alpha: float = 0.5
    shots: tuple[int, ...] | None = None
    support_aggregate: str = "per_image"
    visual_space: Literal["siglip2", "raw"] = "siglip2"
    threshold: float = 0.001
    nms_iou: float = 0.5
    top_k: int = 100
    previews: int = 24
    limit_samples: int | None = None
    dry_run: bool = False


def sample_id(row: dict[str, Any]) -> str:
    """Return the stable sample identity recorded for one partition row.

    Args:
        row: Detection partition row.

    Returns:
        The ``sample_id`` when present, otherwise the relative image path.
    """
    sample_id = row.get("sample_id")
    return str(sample_id) if sample_id else str(row["image"]["path"])


def benchmark_block(metrics: dict[str, Any]) -> dict[str, Any]:
    """Select the documented metric keys for one summary benchmark block.

    Args:
        metrics: Raw output of ``detection_metrics``.

    Returns:
        The schema-1 benchmark block.
    """
    return {
        "mAP50": float(metrics["mAP50"]),
        "mAP50_95": float(metrics["mAP50_95"]),
        "per_class_ap50": metrics["per_class_ap50"],
        "num_images": int(metrics["num_images"]),
        "num_gt": int(metrics["num_gt"]),
        "num_detections": int(metrics["num_detections"]),
    }


def write_preview(
    path: Path,
    image_path: Path,
    ground_truth: dict[str, Any],
    detection: dict[str, Any],
) -> None:
    """Draw ground truth in green and detections in red, then save a JPEG.

    Args:
        path: Destination JPEG path; parent directories are created.
        image_path: Source RGB image.
        ground_truth: Mapping with absolute xyxy ``boxes`` and ``labels``.
        detection: Mapping with absolute xyxy ``boxes``, ``scores`` and
            class-name ``labels``.
    """
    from PIL import ImageDraw

    with Image.open(image_path) as source:
        canvas = source.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for box, label in zip(ground_truth["boxes"].tolist(), ground_truth["labels"], strict=True):
        draw.rectangle(box, outline=(0, 200, 0), width=2)
        draw.text((box[0] + 2, box[1] + 2), str(label), fill=(0, 200, 0))
    for box, score, label in zip(
        detection["boxes"].tolist(),
        detection["scores"].tolist(),
        detection["labels"],
        strict=True,
    ):
        draw.rectangle(box, outline=(220, 0, 0), width=2)
        draw.text((box[0] + 2, box[1] + 2), f"{label} {score:.2f}", fill=(220, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="JPEG")


def dataset_name(dataset: Path, document: dict[str, Any]) -> str:
    """Return the dataset name, falling back to the directory name.

    Args:
        dataset: Path to ``dataset.json``.
        document: Parsed ``dataset.json``.

    Returns:
        The recorded name, or the containing directory name.
    """
    name = document.get("name")
    return str(name) if name else dataset.parent.name


def classes_path(dataset: Path, document: dict[str, Any]) -> Path:
    """Return the class-split document referenced by ``dataset.json``.

    Args:
        dataset: Path to ``dataset.json``.
        document: Parsed ``dataset.json``.

    Returns:
        Absolute path to ``classes.json``.
    """
    return dataset.parent / str(document.get("class_split", "classes.json"))


def limited_rows(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """Apply the optional deterministic row cap.

    Args:
        rows: Partition rows in their published order.
        limit: Maximum rows to keep, or ``None`` for every row.

    Returns:
        The first ``limit`` rows, or every row when no cap is set.
    """
    return rows[:limit] if limit is not None else rows


def configuration_document(config: ZeroShotEvalConfig) -> dict[str, Any]:
    """Return a JSON-safe copy of every config field.

    Args:
        config: Validated evaluation config.

    Returns:
        Field values with ``Path`` objects converted to strings.
    """
    return {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()}


def row_ground_truth(
    row: dict[str, Any],
    torch_module: Any,
    *,
    keep: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert one row's native xywh boxes to absolute xyxy ground truth.

    Crowd regions and annotations outside ``keep`` are omitted, so AP is computed
    over the class bank the detections actually target.

    Args:
        row: Detection partition row.
        torch_module: Imported torch module used to build the box tensor.
        keep: Optional class bank; annotations outside it are omitted.

    Returns:
        A mapping with ``[M,4]`` absolute xyxy ``boxes`` and class-name
        ``labels`` in annotation order.
    """
    allowed = set(keep) if keep is not None else None
    boxes: list[list[float]] = []
    labels: list[str] = []
    for target in row["targets"]["detection"]["boxes"]:
        name = str(target["class"])
        if target.get("iscrowd") or (allowed is not None and name not in allowed):
            continue
        x, y, width, height = (float(value) for value in target["bbox"])
        boxes.append([x, y, x + width, y + height])
        labels.append(name)
    tensor = torch_module.tensor(boxes, dtype=torch_module.float32).reshape(-1, 4)
    return {"boxes": tensor, "labels": labels}


def image_record(row: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Build the compact per-image record streamed to ``per_image.jsonl``.

    Args:
        row: Detection partition row.
        result: Output of ``decode_query_scores`` or ``detect_open_vocab``.

    Returns:
        The sample id, detection count and score-ordered detections.
    """
    detections = [
        {"class": str(name), "score": float(score), "box": [float(value) for value in box]}
        for name, score, box in zip(
            result["label_names"], result["scores"].tolist(), result["boxes"].tolist(), strict=True
        )
    ]
    return {"sample_id": sample_id(row), "num_detections": len(detections), "detections": detections}
