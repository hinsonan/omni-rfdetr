"""Verify local LVIS federated box metrics."""

import json
from pathlib import Path

import pytest

from omni.zero_shot.eval.lvis import evaluate_lvis_boxes


@pytest.fixture
def lvis_boxes(tmp_path: Path) -> tuple[Path, list[dict]]:
    """Create LVIS boxes with unknown, verified-negative and non-exhaustive cases."""
    path = tmp_path / "lvis.json"
    box = [10, 10, 20, 30]
    path.write_text(json.dumps({
        "images": [
            {"id": 1, "neg_category_ids": [], "not_exhaustive_category_ids": []},
            {"id": 2, "neg_category_ids": [17], "not_exhaustive_category_ids": [42]},
            {"id": 3, "neg_category_ids": [], "not_exhaustive_category_ids": []},
        ],
        "categories": [{"id": 17, "frequency": "f"}, {"id": 42, "frequency": "r"}],
        "annotations": [
            {"id": index, "image_id": image, "category_id": category, "bbox": box, "area": 600}
            for index, (image, category) in enumerate([(1, 17), (2, 42), (3, 42)], start=1)
        ],
    }))
    results = [
        {"image_id": image, "category_id": category, "bbox": bbox, "score": score}
        for image, category, bbox, score in [
            (1, 17, box, 0.8), (1, 42, box, 0.9),  # Unverified rare prediction.
            (2, 17, box, 0.9), (2, 42, [55, 55, 5, 5], 0.85), (2, 42, box, 0.8),
        ]
    ]
    return path, results


def test_local_lvis_filters_by_image_and_class(lvis_boxes: tuple[Path, list[dict]]) -> None:
    path, results = lvis_boxes
    subset = evaluate_lvis_boxes(path, results, image_ids=[1, 2], category_ids=[42])
    assert subset["APr"] == pytest.approx(1.0)
    assert subset["APf"] == -1.0
    assert evaluate_lvis_boxes(path, [], image_ids=[2], category_ids=[42])["APr"] == 0.0
    # The joint cap applies before filtering a category's ignored detections.
    assert evaluate_lvis_boxes(path, iter(results), max_dets=2)["APr"] == 0.0
