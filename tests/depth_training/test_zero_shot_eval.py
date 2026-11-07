"""Zero-shot detection evaluation: scoring, blending, metrics and dry-run preflight."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch.nn import functional as F  # noqa: N812

from omni.depth_training.eval.zero_shot import (
    detect_open_vocab,
    evaluate_detection,
    score_rows,
    summarize,
)
from omni.depth_training.eval.zero_shot_config import ZeroShotEvalConfig
from omni.prompts import SIGLIP_MODEL, PromptSupport

DIM = 768
HALF = DIM // 2
FEATURE_KEY = "seg-nano:312:test"
METRIC_KEYS = {"mAP50", "mAP50_95", "per_class_ap50", "num_images", "num_gt", "num_detections"}


class _RepeatingHead:
    """Map 384-d pooled regions to 768-d vectors by repeating them."""

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        return torch.cat((features, features), dim=-1)


class _StubModel:
    """Deterministic stand-in for the frozen detector and prompt adapter."""

    def __init__(self, boxes: torch.Tensor, pooled: torch.Tensor) -> None:
        self._boxes = boxes
        self._pooled = pooled
        self.prompt_head = _RepeatingHead()

    def prepare_image(self, image: Image.Image | str | Path) -> tuple[Image.Image, torch.Tensor]:
        """Return a fixed RGB image and a placeholder normalized tensor."""
        del image
        return Image.new("RGB", (100, 50)), torch.zeros(3, 8, 8)

    def encode_queries(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the fixed normalized boxes and pooled regions."""
        del images
        return self._boxes.unsqueeze(0), self._pooled


def _one_hot(index: int) -> torch.Tensor:
    """Return a 384-d unit vector with a single nonzero position."""
    vector = torch.zeros(HALF)
    vector[index] = 1.0
    return vector


def _class_vector(index: int) -> torch.Tensor:
    """Return the normalized 768-d vector produced by a one-hot pooled region."""
    vector = torch.zeros(DIM)
    vector[index] = 1.0
    vector[index + HALF] = 1.0
    return F.normalize(vector, dim=-1)


def _support(labels: tuple[str, ...], indices: tuple[int, ...]) -> PromptSupport:
    """Build a CPU prompt bank from class-vector positions."""
    embeddings = torch.stack([_class_vector(index) for index in indices])
    return PromptSupport(labels, embeddings, "siglip2", FEATURE_KEY, source=SIGLIP_MODEL)


def _model() -> _StubModel:
    """Build a model whose four queries cover cat, dog, a duplicate and nothing."""
    boxes = torch.tensor(
        [
            [0.0, 0.0, 0.2, 0.2],
            [0.5, 0.5, 0.7, 0.7],
            [0.0, 0.0, 0.2, 0.2],
            [0.8, 0.8, 0.9, 0.9],
        ]
    )
    pooled = torch.stack([_one_hot(0), _one_hot(1), _one_hot(0), _one_hot(2)])
    return _StubModel(boxes, pooled)


class DetectOpenVocabTest(unittest.TestCase):
    def test_highest_cosine_wins_and_threshold_filters(self) -> None:
        result = detect_open_vocab(
            _model(),
            Image.new("RGB", (100, 50)),
            {"text": _support(("cat", "dog"), (0, 1))},
            alpha=0.5,
            threshold=0.5,
            nms_iou=0.5,
            top_k=100,
        )
        self.assertEqual(sorted(result["label_names"]), ["cat", "dog"])
        self.assertEqual(sorted(result["labels"].tolist()), [0, 1])
        self.assertEqual(len(result["scores"]), 2)
        boxes = sorted(tuple(round(float(value), 3) for value in box) for box in result["boxes"].tolist())
        self.assertEqual(boxes, [(0.0, 0.0, 20.0, 10.0), (50.0, 25.0, 70.0, 35.0)])

    def test_threshold_removes_low_scores(self) -> None:
        model, bank = _model(), _support(("cat", "dog"), (0, 1))
        loose = detect_open_vocab(
            model, Image.new("RGB", (100, 50)), {"text": bank}, alpha=1.0, threshold=-1.0, nms_iou=1.0, top_k=100
        )
        strict = detect_open_vocab(
            model, Image.new("RGB", (100, 50)), {"text": bank}, alpha=1.0, threshold=0.5, nms_iou=1.0, top_k=100
        )
        self.assertEqual(len(loose["scores"]), 4)
        self.assertEqual(len(strict["scores"]), 3)
        self.assertNotIn(0.0, strict["scores"].tolist())

    def test_nms_suppresses_duplicate_boxes(self) -> None:
        model, bank = _model(), _support(("cat", "dog"), (0, 1))
        without = detect_open_vocab(
            model, Image.new("RGB", (100, 50)), {"text": bank}, alpha=1.0, threshold=0.5, nms_iou=1.0, top_k=100
        )
        with_nms = detect_open_vocab(
            model, Image.new("RGB", (100, 50)), {"text": bank}, alpha=1.0, threshold=0.5, nms_iou=0.5, top_k=100
        )
        self.assertEqual(len(without["scores"]), 3)
        self.assertEqual(len(with_nms["scores"]), 2)


class BlendingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _StubModel(torch.tensor([[0.0, 0.0, 0.5, 0.5]]), torch.stack([_one_hot(0)]))
        self.text = _support(("cat", "dog"), (0, 1))
        self.visual = _support(("cat", "dog"), (1, 0))

    def test_alpha_weights_text_against_visual(self) -> None:
        text_heavy = detect_open_vocab(
            self.model,
            Image.new("RGB", (100, 50)),
            {"text": self.text, "visual": self.visual},
            alpha=0.75,
            threshold=0.0,
            nms_iou=0.5,
            top_k=10,
        )
        visual_heavy = detect_open_vocab(
            self.model,
            Image.new("RGB", (100, 50)),
            {"text": self.text, "visual": self.visual},
            alpha=0.25,
            threshold=0.0,
            nms_iou=0.5,
            top_k=10,
        )
        self.assertEqual(text_heavy["label_names"], ["cat"])
        self.assertAlmostEqual(float(text_heavy["scores"][0]), 0.75, places=6)
        self.assertEqual(visual_heavy["label_names"], ["dog"])
        self.assertAlmostEqual(float(visual_heavy["scores"][0]), 0.75, places=6)

    def test_mismatched_label_order_is_rejected(self) -> None:
        other = _support(("dog", "cat"), (0, 1))
        with self.assertRaises(ValueError):
            detect_open_vocab(
                self.model,
                Image.new("RGB", (100, 50)),
                {"text": self.text, "visual": other},
                alpha=0.5,
                threshold=0.0,
                nms_iou=0.5,
                top_k=10,
            )


class SummarizeTest(unittest.TestCase):
    def test_documented_keys_and_perfect_score(self) -> None:
        detections = [
            {"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "scores": torch.tensor([0.9]), "labels": ["cat"]}
        ]
        ground_truth = [{"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "labels": ["cat"]}]
        metrics = summarize(detections, ground_truth, ["cat"])
        self.assertEqual(set(metrics), METRIC_KEYS)
        self.assertEqual(metrics["mAP50"], 1.0)
        self.assertEqual(metrics["num_images"], 1)
        self.assertEqual(metrics["num_gt"], 1)
        self.assertEqual(metrics["num_detections"], 1)


class ScoreRowsTest(unittest.TestCase):
    def test_ground_truth_xywh_becomes_absolute_xyxy(self) -> None:
        model = _StubModel(torch.tensor([[0.0, 0.0, 0.2, 0.2]]), torch.stack([_one_hot(0)]))
        bank = _support(("cat", "dog"), (0, 1))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "raw/demo/1.png"
            image_path.parent.mkdir(parents=True)
            Image.new("RGB", (100, 50)).save(image_path)
            row = {
                "sample_id": "demo:1",
                "image": {"path": "raw/demo/1.png", "width": 100, "height": 50},
                "targets": {"detection": {"boxes": [{"class": "cat", "bbox": [10, 5, 20, 10]}]}},
            }
            detections, ground_truth, records = score_rows(
                model,
                [row],
                {"text": bank},
                alpha=1.0,
                threshold=0.5,
                nms_iou=0.5,
                top_k=100,
                root=root,
            )
        self.assertEqual(len(detections), 1)
        self.assertEqual(len(ground_truth), 1)
        self.assertEqual(len(records), 1)
        self.assertEqual(ground_truth[0]["labels"], ["cat"])
        self.assertEqual(ground_truth[0]["boxes"].tolist(), [[10.0, 5.0, 30.0, 15.0]])
        self.assertEqual(detections[0]["boxes"].tolist(), [[0.0, 0.0, 20.0, 10.0]])
        self.assertEqual(detections[0]["labels"], ["cat"])
        self.assertEqual(records[0]["sample_id"], "demo:1")
        self.assertEqual(records[0]["detections"][0]["class"], "cat")


class _Bank:
    """Stand-in text bank exposing the support wrapper used by evaluation."""

    def __init__(self, names: tuple[str, ...], indices: tuple[int, ...]) -> None:
        self.names = names
        self.indices = indices

    def support(self, model: object) -> PromptSupport:
        """Return one deterministic prompt vector per class."""
        del model
        return _support(self.names, self.indices)


def _fake_build_text_bank(
    names: tuple[str, ...],
    template: str = "a photo of a {class}",
    **kwargs: object,
) -> _Bank:
    """Build a deterministic bank without loading SigLIP."""
    del template, kwargs
    labels = tuple(str(name) for name in names)
    return _Bank(labels, tuple(range(len(labels))))


class EvaluateDetectionTest(unittest.TestCase):
    def test_run_writes_summary_with_documented_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = root / "datasets/detection/demo"
            dataset_dir.mkdir(parents=True)
            row = {
                "sample_id": "demo:1",
                "partition": "novel",
                "image": {"path": "raw/demo/1.png", "width": 100, "height": 50},
                "targets": {"detection": {"boxes": [{"class": "cat", "bbox": [0, 0, 20, 10]}]}},
            }
            (dataset_dir / "novel.jsonl").write_text(json.dumps(row) + "\n")
            (dataset_dir / "classes.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "base": ["person"],
                        "novel": ["cat"],
                        "synonyms": {},
                        "excluded": [],
                        "counts": {"base": 1, "novel": 1},
                    }
                )
            )
            (dataset_dir / "dataset.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "kind": "omni-detection-dataset",
                        "name": "demo",
                        "protocol": "zsd",
                        "class_split": "classes.json",
                        "counts": {"novel": 1},
                        "files": {
                            "novel.jsonl": {
                                "path": "datasets/detection/demo/novel.jsonl",
                                "sha256": "0" * 64,
                                "bytes": 1,
                            }
                        },
                    }
                )
            )
            checkpoint = root / "detection_head.pt"
            checkpoint.write_bytes(b"")
            output = root / "runs/eval/demo"
            config = ZeroShotEvalConfig(
                root=root,
                dataset=dataset_dir / "dataset.json",
                checkpoint=checkpoint,
                output=output,
                device="cpu",
                precision="fp32",
                previews=0,
            )
            model = _StubModel(torch.tensor([[0.0, 0.0, 0.2, 0.2]]), torch.stack([_one_hot(0)]))
            payload = {
                "checkpoint": str(checkpoint),
                "sha256": "a" * 64,
                "training_status": "trained",
                "base_fingerprint": "b" * 64,
                "logit_scale": 2.0,
                "text": {"model": SIGLIP_MODEL, "template": "a photo of a {class}", "dim": DIM},
                "metadata": {},
            }
            with patch("omni.model.OmniRFDETR", return_value=model), patch(
                "omni.depth_training.eval.zero_shot.load_zero_shot_head", return_value=payload
            ), patch(
                "omni.depth_training.training.zero_shot.text.build_text_bank",
                new=_fake_build_text_bank,
            ):
                self.assertEqual(evaluate_detection(config), 0)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["schema"], 1)
            self.assertEqual(summary["kind"], "omni-zero-shot-eval")
            self.assertEqual(summary["dataset"], "demo")
            self.assertEqual(summary["mode"], "zsd")
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(set(summary["benchmarks"]["novel"]), METRIC_KEYS)
            self.assertEqual(summary["benchmarks"]["novel"]["mAP50"], 1.0)
            for name in ("protocol.json", "run.json", "per_image.jsonl", "failures.json"):
                self.assertTrue((output / name).is_file(), name)
            self.assertEqual(json.loads((output / "failures.json").read_text()), [])
            protocol = json.loads((output / "protocol.json").read_text())
            self.assertEqual(protocol["mode"], "zsd")
            self.assertEqual(protocol["checkpoint_sha256"], "a" * 64)
            self.assertIn("iou_thresholds", protocol)


class DryRunTest(unittest.TestCase):
    def test_dry_run_verifies_paths_without_creating_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = root / "datasets/detection/demo"
            dataset_dir.mkdir(parents=True)
            image_path = root / "raw/demo/1.png"
            image_path.parent.mkdir(parents=True)
            Image.new("RGB", (100, 50)).save(image_path)
            row = {
                "sample_id": "demo:1",
                "partition": "novel",
                "image": {"path": "raw/demo/1.png", "width": 100, "height": 50},
                "targets": {"detection": {"boxes": [{"class": "cat", "bbox": [10, 5, 20, 10]}]}},
            }
            (dataset_dir / "novel.jsonl").write_text(json.dumps(row) + "\n")
            (dataset_dir / "classes.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "base": ["person"],
                        "novel": ["cat"],
                        "synonyms": {},
                        "excluded": [],
                        "counts": {"base": 1, "novel": 1},
                    }
                )
            )
            (dataset_dir / "dataset.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "kind": "omni-detection-dataset",
                        "name": "demo",
                        "protocol": "zsd",
                        "class_split": "classes.json",
                        "counts": {"novel": 1},
                        "files": {
                            "novel.jsonl": {
                                "path": "datasets/detection/demo/novel.jsonl",
                                "sha256": "0" * 64,
                                "bytes": 1,
                            }
                        },
                    }
                )
            )
            checkpoint = root / "detection_head.pt"
            checkpoint.write_bytes(b"")
            output = root / "runs/eval/demo"
            config = ZeroShotEvalConfig(
                root=root,
                dataset=dataset_dir / "dataset.json",
                checkpoint=checkpoint,
                output=output,
                dry_run=True,
            )
            self.assertEqual(evaluate_detection(config), 0)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
