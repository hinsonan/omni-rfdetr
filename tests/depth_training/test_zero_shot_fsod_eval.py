"""Few-shot evaluation: nested support selection, prototype ordering and blending."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from PIL import Image

from omni.depth_training.eval.fsod import (
    _check_disjoint,
    evaluate_fsod,
    nested_support_rows,
    support_prototypes,
)
from omni.depth_training.eval.zero_shot import detect_open_vocab
from omni.depth_training.eval.zero_shot_config import ZeroShotEvalConfig
from omni.prompts import SIGLIP_MODEL, PromptSupport

FEATURE_KEY = "seg-nano:312:test"
METRIC_KEYS = {"mAP50", "mAP50_95", "per_class_ap50", "num_images", "num_gt", "num_detections"}


class _IdentityHead:
    """Return pooled regions unchanged as already-normalized embeddings."""

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        return features


class _StubModel:
    """Deterministic stand-in for the frozen detector and adapted support encoder."""

    feature_key = FEATURE_KEY

    def __init__(self, vectors: dict[str, torch.Tensor] | None = None) -> None:
        self.prompt_head = _IdentityHead()
        self._vectors = vectors or {"cat": torch.tensor([1.0, 0.0]), "dog": torch.tensor([0.0, 1.0])}
        self.calls: list[dict[str, Any]] = []

    def prepare_image(self, image: Image.Image | str | Path) -> tuple[Image.Image, torch.Tensor]:
        """Return a fixed RGB image and a placeholder normalized tensor."""
        del image
        return Image.new("RGB", (100, 50)), torch.zeros(3, 8, 8)

    def encode_queries(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one query box and the fixed pooled region."""
        del images
        return torch.tensor([[[0.0, 0.0, 0.5, 0.5]]]), torch.tensor([[1.0, 0.0]])

    def encode_support(
        self,
        images: list[str],
        boxes: list[list[list[float]]],
        labels: list[list[str]],
        *,
        space: str = "raw",
        aggregate: str = "per_box",
    ) -> PromptSupport:
        """Return prototypes in reversed first-appearance order."""
        self.calls.append(
            {"images": list(images), "boxes": boxes, "labels": labels, "space": space, "aggregate": aggregate}
        )
        names = list(dict.fromkeys(label for row in labels for label in row))
        ordered = list(reversed(names))
        return PromptSupport(
            tuple(ordered),
            torch.stack([self._vectors[name] for name in ordered]),
            "siglip2",
            FEATURE_KEY,
            "stub-adapter",
            "visual",
        )


def _row(
    sample_id: str,
    classes: tuple[str, ...],
    boxes: tuple[tuple[float, float, float, float], ...],
) -> dict[str, Any]:
    """Build one support row with native xywh boxes."""
    targets = [{"class": name, "bbox": list(box)} for name, box in zip(classes, boxes, strict=True)]
    return {
        "sample_id": sample_id,
        "support_classes": list(classes),
        "image": {"path": f"raw/{sample_id}.png"},
        "targets": {"detection": {"boxes": targets}},
    }


class NestedSupportRowsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [_row(f"cat-{index}", ("cat",), ((0.0, 0.0, 10.0, 10.0),)) for index in range(6)]
        self.rows += [_row(f"dog-{index}", ("dog",), ((0.0, 0.0, 10.0, 10.0),)) for index in range(4)]

    def test_selection_is_deterministic_and_nested(self) -> None:
        narrow = nested_support_rows(self.rows, ("cat", "dog"), 2, 42)
        again = nested_support_rows(self.rows, ("cat", "dog"), 2, 42)
        wide = nested_support_rows(self.rows, ("cat", "dog"), 4, 42)
        narrow_ids = {name: [row["sample_id"] for row in chosen] for name, chosen in narrow.items()}
        wide_ids = {name: [row["sample_id"] for row in chosen] for name, chosen in wide.items()}
        self.assertEqual(narrow_ids, {name: [row["sample_id"] for row in chosen] for name, chosen in again.items()})
        self.assertEqual(wide_ids["cat"][:2], narrow_ids["cat"])
        self.assertEqual(wide_ids["dog"][:2], narrow_ids["dog"])
        self.assertEqual(len(wide_ids["dog"]), 4)
        expected = sorted(
            (row["sample_id"] for row in self.rows if "cat" in row["support_classes"]),
            key=lambda sample_id: hashlib.sha256(f"42:{sample_id}".encode()).hexdigest(),
        )[:2]
        self.assertEqual(narrow_ids["cat"], expected)

    def test_too_few_candidates_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "Not enough support images for 'dog': 4 < 5"):
            nested_support_rows(self.rows, ("dog",), 5, 42)


class SupportPrototypesTest(unittest.TestCase):
    def test_reorders_reversed_classes_and_converts_boxes(self) -> None:
        model = _StubModel()
        rows = [
            _row("cat-image", ("cat",), ((10.0, 20.0, 30.0, 40.0),)),
            _row("dog-image", ("dog",), ((1.0, 2.0, 3.0, 4.0),)),
        ]
        prototypes = support_prototypes(model, rows, ("cat", "dog"), 1, 42)
        self.assertEqual(prototypes.labels, ("cat", "dog"))
        self.assertEqual(prototypes.embeddings.tolist(), [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(prototypes.space, "siglip2")
        self.assertEqual(prototypes.feature_key, FEATURE_KEY)
        self.assertEqual(prototypes.adapter_key, "stub-adapter")
        self.assertEqual(prototypes.source, "visual")
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(model.calls[0]["labels"], [["cat"], ["dog"]])
        self.assertEqual(model.calls[0]["boxes"], [[[10.0, 20.0, 40.0, 60.0]], [[1.0, 2.0, 4.0, 6.0]]])
        self.assertEqual(model.calls[0]["space"], "siglip2")
        self.assertEqual(model.calls[0]["aggregate"], "per_image")

    def test_row_without_the_designated_box_is_rejected(self) -> None:
        rows = [_row("cat-image", ("cat",), ((1.0, 1.0, 2.0, 2.0),))]
        rows[0]["targets"]["detection"]["boxes"][0]["class"] = "dog"
        with self.assertRaisesRegex(ValueError, "has no 'cat' box"):
            support_prototypes(_StubModel(), rows, ("cat",), 1, 42)


class EvaluateFsodLeakTest(unittest.TestCase):
    def test_shared_sample_id_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = root / "datasets/detection/demo"
            dataset_dir.mkdir(parents=True)
            shared = _row("demo:1", ("cat",), ((0.0, 0.0, 10.0, 10.0),))
            (dataset_dir / "support.jsonl").write_text(json.dumps(shared) + "\n")
            (dataset_dir / "query.jsonl").write_text(json.dumps(shared) + "\n")
            (dataset_dir / "classes.json").write_text(json.dumps({"schema": 1, "base": [], "novel": ["cat"]}))
            (dataset_dir / "dataset.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "name": "demo",
                        "protocol": "fsod",
                        "shots": 1,
                        "seed": 42,
                        "class_split": "classes.json",
                        "counts": {"support": 1, "query": 1},
                    }
                )
            )
            output = root / "runs/eval/demo"
            config = ZeroShotEvalConfig(
                root=root,
                dataset=dataset_dir / "dataset.json",
                checkpoint=root / "head.pt",
                output=output,
                mode="fsod",
                shots=(1,),
                device="cpu",
                precision="fp32",
            )
            with self.assertRaisesRegex(ValueError, "share"):
                _check_disjoint([shared], [shared])
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(evaluate_fsod(config), 1)
            self.assertIn("share", stderr.getvalue())
            self.assertFalse(output.exists())


class _Bank:
    """Stand-in text bank exposing the support wrapper used by evaluation."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names

    def support(self, model: object) -> PromptSupport:
        """Return one deterministic prompt vector per class."""
        del model
        return PromptSupport(
            self.names,
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            "siglip2",
            FEATURE_KEY,
            source=SIGLIP_MODEL,
        )


def _fake_build_text_bank(names: tuple[str, ...], template: str = "a photo of a {class}", **kwargs: object) -> _Bank:
    """Build a deterministic bank without loading SigLIP."""
    del template, kwargs
    return _Bank(tuple(str(name) for name in names))


class EvaluateFsodArtifactsTest(unittest.TestCase):
    def test_run_writes_nested_shot_blocks_and_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = root / "datasets/detection/demo"
            dataset_dir.mkdir(parents=True)
            support = [
                _row("cat-image", ("cat",), ((0.0, 0.0, 10.0, 10.0),)),
                _row("dog-image", ("dog",), ((0.0, 0.0, 10.0, 10.0),)),
            ]
            query = {
                "sample_id": "query-1",
                "image": {"path": "raw/query.png", "width": 100, "height": 50},
                "targets": {"detection": {"boxes": [{"class": "cat", "bbox": [0.0, 0.0, 50.0, 25.0]}]}},
            }
            (dataset_dir / "support.jsonl").write_text("".join(json.dumps(row) + "\n" for row in support))
            (dataset_dir / "query.jsonl").write_text(json.dumps(query) + "\n")
            (dataset_dir / "classes.json").write_text(
                json.dumps({"schema": 1, "base": [], "novel": ["cat", "dog"]})
            )
            (dataset_dir / "dataset.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "name": "demo",
                        "protocol": "fsod",
                        "shots": 1,
                        "seed": 42,
                        "class_split": "classes.json",
                        "counts": {"support": 2, "query": 1},
                    }
                )
            )
            output = root / "runs/eval/demo"
            config = ZeroShotEvalConfig(
                root=root,
                dataset=dataset_dir / "dataset.json",
                checkpoint=root / "head.pt",
                output=output,
                mode="fsod",
                shots=(1,),
                alpha=0.75,
                device="cpu",
                precision="fp32",
                previews=0,
            )
            model = _StubModel({"cat": torch.tensor([0.0, 1.0]), "dog": torch.tensor([1.0, 0.0])})
            with patch(
                "omni.depth_training.training.zero_shot.text.build_text_bank",
                new=_fake_build_text_bank,
            ):
                self.assertEqual(evaluate_fsod(config, model), 0)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["kind"], "omni-fsod-eval")
            self.assertEqual(summary["mode"], "fsod")
            self.assertEqual(summary["status"], "complete")
            block = summary["benchmarks"]["fsod-1shot"]
            self.assertEqual(set(block), METRIC_KEYS | {"shots", "support_images"})
            self.assertEqual(block["shots"], 1)
            self.assertEqual(block["support_images"], 2)
            self.assertEqual(block["mAP50"], 1.0)
            protocol = json.loads((output / "protocol.json").read_text())
            self.assertEqual(protocol["shots"], [1])
            self.assertEqual(protocol["dataset_shots"], 1)
            self.assertEqual(protocol["alpha"], 0.75)
            self.assertEqual(protocol["support_aggregate"], "per_image")
            self.assertEqual(json.loads((output / "failures.json").read_text()), [])
            records = (output / "per_image.jsonl").read_text().splitlines()
            self.assertEqual(len(records), 1)
            self.assertEqual(json.loads(records[0])["benchmark"], "fsod-1shot")
            for name in ("protocol.json", "run.json", "per_image.jsonl", "failures.json"):
                self.assertTrue((output / name).is_file(), name)


class AlphaBlendTest(unittest.TestCase):
    def test_alpha_blends_text_and_visual_with_one_label_order(self) -> None:
        model = _StubModel({"cat": torch.tensor([0.0, 1.0]), "dog": torch.tensor([1.0, 0.0])})
        rows = [
            _row("cat-image", ("cat",), ((1.0, 1.0, 2.0, 2.0),)),
            _row("dog-image", ("dog",), ((1.0, 1.0, 2.0, 2.0),)),
        ]
        visual = support_prototypes(model, rows, ("cat", "dog"), 1, 42)
        text = PromptSupport(
            ("cat", "dog"),
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            "siglip2",
            FEATURE_KEY,
            source=SIGLIP_MODEL,
        )
        self.assertEqual(text.labels, visual.labels)
        text_heavy = detect_open_vocab(
            model,
            Image.new("RGB", (100, 50)),
            {"text": text, "visual": visual},
            alpha=0.75,
            threshold=0.0,
            nms_iou=0.5,
            top_k=10,
        )
        visual_heavy = detect_open_vocab(
            model,
            Image.new("RGB", (100, 50)),
            {"text": text, "visual": visual},
            alpha=0.25,
            threshold=0.0,
            nms_iou=0.5,
            top_k=10,
        )
        self.assertEqual(text_heavy["label_names"], ["cat"])
        self.assertAlmostEqual(float(text_heavy["scores"][0]), 0.75, places=6)
        self.assertEqual(visual_heavy["label_names"], ["dog"])
        self.assertAlmostEqual(float(visual_heavy["scores"][0]), 0.75, places=6)


if __name__ == "__main__":
    unittest.main()
