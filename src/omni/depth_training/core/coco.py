"""COCO/LVIS annotation indexing and validation without rewriting native data."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any


def index_annotations(document: dict[str, Any]) -> tuple[dict[int, Any], dict[int, list[Any]]]:
    """Validate unique IDs and references, then group annotations by image."""
    images = {image["id"]: image for image in document["images"]}
    categories = {category["id"] for category in document["categories"]}
    if len(images) != len(document["images"]) or len(categories) != len(document["categories"]):
        raise ValueError("Duplicate COCO image/category IDs.")
    annotations: dict[int, list[Any]] = defaultdict(list)
    seen = set()
    for annotation in document["annotations"]:
        if annotation["id"] in seen or annotation["image_id"] not in images:
            raise ValueError("Duplicate annotation ID or annotation referencing an unknown image.")
        if annotation["category_id"] not in categories:
            raise ValueError("Annotation references an unknown category.")
        bbox = annotation["bbox"]
        if (
            len(bbox) != 4
            or not all(math.isfinite(v) for v in bbox)
            or min(bbox[2:]) < 0
            or not math.isfinite(annotation["area"])
            or annotation["area"] < 0
            or annotation.get("iscrowd", 0) not in (0, 1)
            or not isinstance(annotation.get("segmentation"), (list, dict))
        ):
            raise ValueError("Invalid COCO box/area/crowd/segmentation metadata.")
        seen.add(annotation["id"])
        annotations[annotation["image_id"]].append(annotation)
    return images, annotations
