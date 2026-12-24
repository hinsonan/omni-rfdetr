"""Local implementation of LVIS federated box AP (``max_dets=300``)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy.typing as npt

#: Official LVIS maximum detections per image.
LVIS_MAX_DETS = 300
LVIS_BOX_METRICS = ("AP", "AP50", "AP75", "APr", "APc", "APf")
_ALL_AREA_MAX = 1e10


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
    results: Iterable[Mapping[str, Any]],
    *,
    max_dets: int = LVIS_MAX_DETS,
    image_ids: Sequence[int] | None = None,
    category_ids: Sequence[int] | None = None,
) -> dict[str, float]:
    """Score boxes with the LVIS federated protocol using local annotations.

    Args:
        annotation_path: Path to the filtered official LVIS annotation JSON
            (for example ``annotations/lvis_v1_test.json``).
        results: Flat LVIS prediction records from :func:`to_lvis_results`.
            Streaming inputs must keep all detections for each image together.
        max_dets: Maximum detections per image (default 300).
        image_ids: Optional subset of official image IDs to score.
        category_ids: Optional subset of official category IDs to score.

    Returns:
        Dictionary with ``AP``, ``AP50``, ``AP75``, ``APr``, ``APc``, ``APf``.

    """
    with annotation_path.open() as stream:
        document = json.load(stream)
    image_meta = {image["id"]: image for image in document["images"]}
    frequencies = {category["id"]: category["frequency"] for category in document["categories"]}
    images = set(image_meta) if image_ids is None else set(image_ids)
    cats = set(frequencies) if category_ids is None else set(category_ids)
    if not images <= image_meta.keys() or not cats <= frequencies.keys():
        raise ValueError("Evaluation image or category IDs are missing from the official LVIS annotations.")
    truth: dict[int, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for ann in document["annotations"]:
        image_id, category_id = ann["image_id"], ann["category_id"]
        if image_id in images and category_id in cats and 0 < ann["area"] < float("inf"):
            ann.pop("segmentation", None)
            truth[category_id][image_id].append(ann)
    del document

    predictions: dict[int, dict[int, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for image_id, detections in _image_results(results):
        if image_id not in images:
            raise ValueError(f"LVIS detection references an image outside the scored split: {image_id}")
        negative = set(image_meta[image_id]["neg_category_ids"])
        ranked = sorted(detections, key=lambda det: det["score"], reverse=True)
        for det in ranked[:max_dets] if max_dets >= 0 else ranked:
            category_id = int(det["category_id"])
            if category_id in truth and (image_id in truth[category_id] or category_id in negative):
                predictions[category_id][image_id].append(det)

    values: dict[str, list[float]] = {key: [] for key in LVIS_BOX_METRICS}
    for category_id, category_truth in sorted(truth.items()):
        ap = _category_ap(category_id, category_truth, predictions[category_id], image_meta)
        if ap:
            mean = sum(ap) / len(ap)
            values["AP"].append(mean)
            values["AP50"].append(ap[0])
            values["AP75"].append(ap[5])
            values[f"AP{frequencies[category_id]}"].append(mean)
    return {key: sum(scores) / len(scores) if scores else -1.0 for key, scores in values.items()}


def _image_results(
    results: Iterable[Mapping[str, Any]],
) -> Iterable[tuple[int, Iterable[Mapping[str, Any]]]]:
    """Group prediction records by image, without materializing streamed inputs."""
    if isinstance(results, Sequence):
        results = sorted(results, key=lambda det: int(det["image_id"]))
    seen: set[int] = set()
    for image_id, detections in groupby(results, key=lambda det: int(det["image_id"])):
        if image_id in seen:
            raise ValueError(f"Streamed LVIS detections must be grouped by image: {image_id}")
        seen.add(image_id)
        yield image_id, detections


def _category_ap(
    category_id: int,
    truth: dict[int, list[dict[str, Any]]],
    predictions: dict[int, list[Mapping[str, Any]]],
    image_meta: dict[int, dict[str, Any]],
) -> list[float]:
    """Compute per-IoU AP for a category after federated filtering and matching."""
    import numpy as np
    import torch

    from omni.zero_shot.core.metrics import average_precision

    num_gt = sum(not _ignored_truth(ann) for annotations in truth.values() for ann in annotations)
    if not num_gt:
        return []
    thresholds = np.linspace(0.5, 0.95, 10).tolist()
    scores: list[float] = []
    matches = []
    # LVIS breaks ties across images in official image-ID order.
    for image_id, detections in sorted(predictions.items()):
        scores.extend(float(det["score"]) for det in detections)
        nonexhaustive = category_id in image_meta[image_id]["not_exhaustive_category_ids"]
        matches.append(_match_image(detections, truth.get(image_id, []), nonexhaustive, thresholds))
    if not matches:
        return [0.0] * len(thresholds)
    score_tensor = torch.tensor(scores, dtype=torch.float64)
    recall_levels = torch.from_numpy(np.linspace(0.0, 1.0, 101))
    ap = []
    for threshold, flags in zip(thresholds, np.concatenate(matches, axis=1), strict=True):
        evaluated = flags >= 0
        hits = torch.from_numpy(flags[evaluated] == 1)
        ap.append(average_precision(score_tensor[evaluated], hits, num_gt, threshold, recall_levels=recall_levels))
    return ap


def _match_image(
    detections: list[Mapping[str, Any]],
    annotations: list[dict[str, Any]],
    nonexhaustive: bool,
    thresholds: Sequence[float],
) -> npt.NDArray[Any]:
    """Assign score-ordered detections to ground truth independently at each IoU."""
    import numpy as np

    ignored_det = np.array([nonexhaustive or det["bbox"][2] * det["bbox"][3] > _ALL_AREA_MAX for det in detections])
    flags = np.tile(np.where(ignored_det, -1, 0), (len(thresholds), 1))
    if not annotations:
        return flags
    ignored_gt = np.array([_ignored_truth(ann) for ann in annotations])
    ious = _box_ious(detections, annotations)
    for threshold_idx, threshold in enumerate(thresholds):
        claimed = np.zeros(len(annotations), dtype=bool)
        for det_idx, overlaps in enumerate(ious):
            candidates = np.flatnonzero((overlaps >= threshold) & ~claimed)
            if len(candidates):
                regular = candidates[~ignored_gt[candidates]]
                if len(regular):
                    candidates = regular
                # The reference matcher chooses the last box on equal IoU.
                best = candidates[::-1][np.argmax(overlaps[candidates[::-1]])]
                claimed[best] = True
                flags[threshold_idx, det_idx] = -1 if ignored_gt[best] else 1
    return flags


def _ignored_truth(annotation: Mapping[str, Any]) -> bool:
    """Exclude flagged ground truth or boxes outside the LVIS all-area range."""
    return bool(annotation.get("ignore") or annotation["area"] > _ALL_AREA_MAX)


def _box_ious(
    detections: list[Mapping[str, Any]], annotations: list[dict[str, Any]]
) -> npt.NDArray[Any]:
    """Compute double-precision IoUs of LVIS xywh boxes."""
    import numpy as np

    dt = np.asarray([det["bbox"] for det in detections], dtype=np.float64)
    gt = np.asarray([ann["bbox"] for ann in annotations], dtype=np.float64)
    start = np.maximum(dt[:, None, :2], gt[None, :, :2])
    end = np.minimum((dt[:, :2] + dt[:, 2:])[:, None], (gt[:, :2] + gt[:, 2:])[None])
    area = np.maximum(end - start, 0.0).prod(axis=-1)
    union = dt[:, 2:].prod(axis=-1)[:, None] + gt[:, 2:].prod(axis=-1)[None] - area
    ious: npt.NDArray[Any] = np.zeros_like(area)
    np.divide(area, union, out=ious, where=union > 0)
    return ious
