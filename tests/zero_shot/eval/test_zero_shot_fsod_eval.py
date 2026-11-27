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

from omni.prompts import SIGLIP_MODEL, PromptSupport
from omni.zero_shot.eval.eval import detect_open_vocab
from omni.zero_shot.eval.eval_config import ZeroShotEvalConfig
from omni.zero_shot.eval.fsod import (
    _check_disjoint,
    evaluate_fsod,
    nested_support_rows,
    support_prototypes,
)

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


def _published_fsod(root: Path) -> Path:
    """Write a minimal explicit support/query dataset with real split-local images."""
    dataset = root / "datasets/detection/demo"
    dataset.mkdir(parents=True)
    rows = {
        "train": [_row("train", ("person",), ((0.0, 0.0, 10.0, 10.0),))],
        "valid": [_row("valid", ("person",), ((0.0, 0.0, 10.0, 10.0),))],
        "test": [_row("cat-image", ("cat",), ((0.0, 0.0, 10.0, 10.0),)),
                 _row("dog-image", ("dog",), ((0.0, 0.0, 10.0, 10.0),)),
                 _row("query-1", ("cat",), ((0.0, 0.0, 50.0, 25.0),))],
    }
    for index, (split, entries) in enumerate(rows.items()):
        for number, row in enumerate(entries):
            image = dataset / split / f"{number}.png"
            image.parent.mkdir(exist_ok=True)
            Image.new("RGB", (100, 50), (index * 40, number * 40, 0)).save(image)
            row["image"] = {"path": f"{split}/{number}.png", "width": 100, "height": 50,
                            "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}
            for box in row["targets"]["detection"]["boxes"]:
                box["class_id"] = {"person": 0, "cat": 1, "dog": 2}[box["class"]]
        (dataset / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in entries))
    (dataset / "support.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows["test"][:2]))
    (dataset / "query.jsonl").write_text(json.dumps(rows["test"][2]) + "\n")
    (dataset / "classes.json").write_text(json.dumps({"base": ["person"], "novel": ["cat", "dog"]}))
    files = {path.name: {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "bytes": path.stat().st_size} for path in dataset.iterdir() if path.is_file()}
    (dataset / "dataset.json").write_text(json.dumps({"schema": 2, "kind": "omni-detection-dataset", "name": "demo",
        "protocol": "fsod", "storage": "copy", "shots": 1, "seed": 42,
        "counts": {"train": 1, "valid": 1, "test": 3, "support": 2, "query": 1}, "files": files}))
    return dataset


class EvaluateFsodLeakTest(unittest.TestCase):
    def test_shared_sample_id_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = _published_fsod(root)
            shared = json.loads((dataset_dir / "support.jsonl").read_text().splitlines()[0])
            query_path = dataset_dir / "query.jsonl"
            query_path.write_text(json.dumps(shared) + "\n")
            document_path = dataset_dir / "dataset.json"
            document = json.loads(document_path.read_text())
            document["files"]["query.jsonl"].update(
                sha256=hashlib.sha256(query_path.read_bytes()).hexdigest(), bytes=query_path.stat().st_size
            )
            document_path.write_text(json.dumps(document))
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
            self.assertIn("overlapping", stderr.getvalue())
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
            dataset_dir = _published_fsod(root)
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
                "omni.zero_shot.core.text.build_text_bank",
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
        self.assertEqual(text_heavy["label_names"][0], "cat")
        self.assertAlmostEqual(float(text_heavy["scores"][0]), 0.75, places=6)
        self.assertEqual(visual_heavy["label_names"][0], "dog")
        self.assertAlmostEqual(float(visual_heavy["scores"][0]), 0.75, places=6)

    def test_support_prototypes_excludes_iscrowd_and_supports_raw_space(self) -> None:
        model = _StubModel()
        rows = [
            {
                "sample_id": "cat-image",
                "support_classes": ["cat"],
                "image": {"path": "raw/cat.png"},
                "targets": {
                    "detection": {
                        "boxes": [
                            {"class": "cat", "bbox": [1.0, 2.0, 3.0, 4.0], "iscrowd": 0},
                            {"class": "cat", "bbox": [5.0, 6.0, 7.0, 8.0], "iscrowd": 1},
                        ]
                    }
                },
            }
        ]
        prototypes = support_prototypes(model, rows, ("cat",), 1, 42, space="raw")
        self.assertEqual(prototypes.space, "raw")
        self.assertIsNone(prototypes.adapter_key)
        self.assertEqual(model.calls[0]["space"], "raw")
        self.assertEqual(model.calls[0]["boxes"], [[[1.0, 2.0, 4.0, 6.0]]])

    def test_query_features_cached_once_across_multiple_shots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_dir = _published_fsod(root)
            # Duplicate support rows with distinct ids so shots=2 is available.
            support_path = dataset_dir / "support.jsonl"
            existing = [json.loads(line) for line in support_path.read_text().splitlines()]
            extra = []
            for idx, row in enumerate(existing):
                copied = json.loads(json.dumps(row))
                copied["sample_id"] = row["sample_id"] + "-2"
                extra_img = dataset_dir / "test" / f"extra-{idx}.png"
                Image.new("RGB", (100, 50), (10, 200, idx * 80)).save(extra_img)
                copied["image"] = {
                    "path": f"test/extra-{idx}.png",
                    "width": 100,
                    "height": 50,
                    "sha256": hashlib.sha256(extra_img.read_bytes()).hexdigest(),
                }
                extra.append(copied)
            all_support = existing + extra
            support_path.write_text("".join(json.dumps(r) + "\n" for r in all_support))
            test_path = dataset_dir / "test.jsonl"
            existing_test = [json.loads(line) for line in test_path.read_text().splitlines()]
            all_test = existing_test + extra
            test_path.write_text("".join(json.dumps(r) + "\n" for r in all_test))
            doc_path = dataset_dir / "dataset.json"
            doc = json.loads(doc_path.read_text())
            doc["shots"] = 2
            doc["counts"]["support"] = len(all_support)
            doc["counts"]["test"] = len(all_test)
            doc["files"]["support.jsonl"].update(
                sha256=hashlib.sha256(support_path.read_bytes()).hexdigest(),
                bytes=support_path.stat().st_size,
            )
            doc["files"]["test.jsonl"].update(
                sha256=hashlib.sha256(test_path.read_bytes()).hexdigest(),
                bytes=test_path.stat().st_size,
            )
            doc_path.write_text(json.dumps(doc))
            output = root / "runs/eval/multi"
            config = ZeroShotEvalConfig(
                root=root,
                dataset=doc_path,
                checkpoint=root / "head.pt",
                output=output,
                mode="fsod",
                shots=(1, 2),
                alpha=0.75,
                device="cpu",
                precision="fp32",
                previews=0,
            )

            class _CountingModel(_StubModel):
                def __init__(self) -> None:
                    super().__init__({"cat": torch.tensor([0.0, 1.0]), "dog": torch.tensor([1.0, 0.0])})
                    self.query_calls = 0

                def encode_queries(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    self.query_calls += 1
                    return super().encode_queries(images)

            model = _CountingModel()
            with patch("omni.zero_shot.core.text.build_text_bank", new=_fake_build_text_bank):
                self.assertEqual(evaluate_fsod(config, model), 0)
            # 1 query image evaluated across 2 shot counts -> encode_queries called once!
            self.assertEqual(model.query_calls, 1)


if __name__ == "__main__":
    unittest.main()
