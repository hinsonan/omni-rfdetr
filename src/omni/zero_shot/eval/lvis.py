"""Official LVIS federated box evaluation helpers (``max_dets=300``).

Requires the optional ``lvis`` package (``pip install lvis``) to run official
federated AP. Converting predictions to LVIS result records is pure Python and
works without ``lvis`` installed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

#: Official LVIS maximum detections per image.
LVIS_MAX_DETS = 300


def to_lvis_results(
    predictions: Sequence[Mapping[str, Any]],
    *,
    class_names: Sequence[str],
    source_category_ids: Mapping[str, int],
    max_dets: int = LVIS_MAX_DETS,
) -> list[dict[str, Any]]:
    """Convert per-image Omni predictions to official LVIS result records.

    Args:
        predictions: Sequence of dicts with ``image_id`` (source LVIS int ID),
            ``boxes`` (pixel ``[x0, y0, x1, y1]``), ``scores``, and ``labels``
            (0-based indices into ``class_names``).
        class_names: Ordered class names corresponding to ``labels``.
        source_category_ids: Mapping from class name to official LVIS category ID.
        max_dets: Maximum detections retained per image (default 300).

    Returns:
        Flat list of ``{"image_id", "category_id", "bbox": [x, y, w, h], "score"}``
        records ready for ``lvis.LVISResults``.
    """
    results: list[dict[str, Any]] = []
    for pred in predictions:
        image_id = int(pred["image_id"])
        boxes = pred.get("boxes", ())
        scores = pred.get("scores", ())
        labels = pred.get("labels", ())
        per_image: list[dict[str, Any]] = []
        for box, score, label in zip(boxes, scores, labels, strict=True):
            name = class_names[int(label)]
            category_id = source_category_ids.get(name)
            if category_id is None:
                continue
            x0, y0, x1, y1 = (float(v) for v in box)
            w, h = x1 - x0, y1 - y0
            if w <= 0 or h <= 0:
                continue
            per_image.append(
                {
                    "image_id": image_id,
                    "category_id": int(category_id),
                    "bbox": [x0, y0, w, h],
                    "score": float(score),
                }
            )
        per_image.sort(key=lambda item: item["score"], reverse=True)
        results.extend(per_image[:max_dets])
    return results


def evaluate_lvis_boxes(
    annotation_path: Path,
    results: Sequence[Mapping[str, Any]],
    *,
    max_dets: int = LVIS_MAX_DETS,
) -> dict[str, float]:
    """Run official LVIS federated box evaluation and return summary metrics.

    Args:
        annotation_path: Path to the filtered official LVIS annotation JSON
            (for example ``annotations/lvis_v1_test.json``).
        results: Flat LVIS prediction records from :func:`to_lvis_results`.
        max_dets: Maximum detections per image (default 300).

    Returns:
        Dictionary with ``AP``, ``AP50``, ``AP75``, ``APr``, ``APc``, ``APf``.

    Raises:
        ImportError: If the optional ``lvis`` package is not installed.
    """
    try:
        from lvis import LVIS, LVISEval, LVISResults  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("Official LVIS evaluation requires the optional 'lvis' package (pip install lvis).") from exc

    gt = LVIS(str(annotation_path))
    dt = LVISResults(gt, [dict(item) for item in results], max_dets=max_dets)
    evaluator = LVISEval(gt, dt, iou_type="bbox")
    evaluator.run()
    metrics = evaluator.get_results()
    return {
        "AP": float(metrics.get("AP", float("nan"))),
        "AP50": float(metrics.get("AP50", float("nan"))),
        "AP75": float(metrics.get("AP75", float("nan"))),
        "APr": float(metrics.get("APr", float("nan"))),
        "APc": float(metrics.get("APc", float("nan"))),
        "APf": float(metrics.get("APf", float("nan"))),
    }
