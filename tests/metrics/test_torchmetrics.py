"""torchmetrics wrappers: parity with the reference metrics and the zero-shot/depth history fields."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from factories import (
    ProbeModel,
    ZeroShotProbeModel,
    probe_recipe,
    sample,
    zero_shot_recipe,
    zero_shot_sample,
    zero_shot_text_bank,
)

from omni.depth.core.diagnostics import DiagnosticSample, pseudo_label_diagnostics
from omni.depth.training.train import train_depth
from omni.metrics.depth import DepthDiagnostics, depth_diagnostics
from omni.metrics.detection import COCO_MAX_DETECTIONS, detection_map
from omni.zero_shot.core.metrics import detection_metrics
from omni.zero_shot.training.train import train_zero_shot

CPU = torch.device("cpu")
CLASSES = ["cat", "dog", "bird"]


def _random_depth_samples(count: int, seed: int) -> list[DiagnosticSample]:
    rng = np.random.default_rng(seed)
    return [
        DiagnosticSample(
            prediction=rng.uniform(0.1, 1.0, (32, 32)),
            target=rng.uniform(0.1, 1.0, (32, 32)),
            valid=rng.uniform(size=(32, 32)) > 0.1,
        )
        for _ in range(count)
    ]


def _scene(seed: int, images: int, max_objects: int, extra: int = 0) -> tuple[list[dict], list[dict]]:
    generator = torch.Generator().manual_seed(seed)
    detections: list[dict] = []
    ground_truth: list[dict] = []
    for _ in range(images):
        count = int(torch.randint(0, max_objects + 1, (1,), generator=generator))
        boxes = torch.rand(max(count, 1), 4, generator=generator)
        boxes[:, 2:] = boxes[:, :2] + 0.2 + 0.3 * torch.rand(max(count, 1), 2, generator=generator)
        gt_boxes = boxes[:count] + 0.02 * torch.randn(count, 4, generator=generator)
        gt_boxes[:, 2:] = torch.maximum(gt_boxes[:, 2:], gt_boxes[:, :2] + 0.05)
        gt_labels = [CLASSES[int(value)] for value in torch.randint(0, 3, (count,), generator=generator)]
        pred_count = boxes.shape[0] + extra
        pred_boxes = torch.cat([boxes, torch.rand(extra, 4, generator=generator) * 0.5])
        pred_labels = [CLASSES[int(value)] for value in torch.randint(0, 3, (pred_count,), generator=generator)]
        detections.append(
            {"boxes": pred_boxes, "scores": torch.rand(pred_count, generator=generator), "labels": pred_labels}
        )
        ground_truth.append({"boxes": gt_boxes, "labels": gt_labels})
    return detections, ground_truth


def _top_hundred(image: dict) -> dict:
    order = torch.argsort(image["scores"], descending=True)[:COCO_MAX_DETECTIONS]
    return {
        "boxes": image["boxes"][order],
        "scores": image["scores"][order],
        "labels": [image["labels"][position] for position in order.tolist()],
    }


class DepthMetricTest(unittest.TestCase):
    def test_torchmetrics_depth_matches_reference_diagnostics(self) -> None:
        samples = _random_depth_samples(6, seed=0)
        reference = pseudo_label_diagnostics(samples)
        result = depth_diagnostics(samples)
        self.assertEqual(sorted(reference), sorted(result))
        for key in reference:
            self.assertAlmostEqual(reference[key], result[key], places=9, msg=key)

    def test_empty_and_fully_failed_inputs(self) -> None:
        self.assertEqual(depth_diagnostics([]), {})
        empty_mask = [DiagnosticSample(np.ones((8, 8)), np.ones((8, 8)), np.zeros((8, 8), dtype=bool))]
        self.assertEqual(depth_diagnostics(empty_mask), {"images": 0.0, "failures": 1.0})

    def test_metric_accumulates_across_updates(self) -> None:
        samples = _random_depth_samples(4, seed=3)
        metric = DepthDiagnostics()
        for item in samples:
            metric.update(item)
        values = {key: float(value) for key, value in metric.compute().items()}
        reference = pseudo_label_diagnostics(samples)
        self.assertEqual(values["images"], reference["images"])
        self.assertEqual(values["failures"], reference["failures"])
        self.assertAlmostEqual(values["abs_rel"], reference["abs_rel"], places=9)


class DetectionMetricTest(unittest.TestCase):
    def test_matches_custom_ap_within_the_coco_cap(self) -> None:
        detections, ground_truth = _scene(seed=0, images=20, max_objects=5)
        custom = detection_metrics(detections, ground_truth, CLASSES)
        torchmetric = detection_map(detections, ground_truth, CLASSES)
        self.assertAlmostEqual(custom["mAP50"], torchmetric["mAP50"], places=6)
        self.assertAlmostEqual(custom["mAP50_95"], torchmetric["mAP50_95"], places=6)

    def test_images_above_the_cap_follow_the_coco_top_100_rule(self) -> None:
        detections, ground_truth = _scene(seed=1, images=4, max_objects=3, extra=150)
        top_only = [_top_hundred(image) for image in detections]
        self.assertAlmostEqual(
            detection_map(detections, ground_truth, CLASSES)["mAP50"],
            detection_map(top_only, ground_truth, CLASSES)["mAP50"],
            places=6,
        )

    def test_missing_ground_truth_maps_to_zero(self) -> None:
        empty = [{"boxes": torch.zeros(0, 4), "scores": torch.zeros(0), "labels": []}]
        no_truth = [{"boxes": torch.zeros(0, 4), "labels": []}]
        self.assertEqual(detection_map(empty, no_truth, CLASSES), {"mAP50": 0.0, "mAP50_95": 0.0})

    def test_length_mismatch_is_rejected(self) -> None:
        detections, ground_truth = _scene(seed=2, images=2, max_objects=2)
        with self.assertRaises(ValueError):
            detection_map(detections, ground_truth[:1], CLASSES)


class HistoryFieldsTest(unittest.TestCase):
    def test_zero_shot_history_records_torchmetrics_map_and_parity_gap(self) -> None:
        data = [zero_shot_sample(0), zero_shot_sample(1)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            train_zero_shot(
                ZeroShotProbeModel(), data, data, zero_shot_text_bank(("cat", "dog")),
                zero_shot_recipe(batch_size=1, epochs=1),
                output, device=CPU, report=False,
            )
            row = json.loads((output / "history.jsonl").read_text().splitlines()[0])
            self.assertIn("val_map50", row)
            self.assertNotIn("val_tm_map50", row)
            self.assertNotIn("map50_parity_gap", row)

    def test_depth_history_keeps_its_diagnostics_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            train_depth(
                ProbeModel(), [sample(i) for i in range(4)], [sample(i) for i in range(2)],
                probe_recipe(epochs=1), output, device=CPU, report=False,
            )
            row = json.loads((output / "history.jsonl").read_text().splitlines()[0])
            self.assertTrue({"images", "failures"} <= set(row["diagnostics"]))


if __name__ == "__main__":
    unittest.main()
