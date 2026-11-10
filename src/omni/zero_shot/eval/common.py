"""Helpers shared by the zero-shot benchmark and few-shot evaluators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image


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
