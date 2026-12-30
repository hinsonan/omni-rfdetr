"""Zero-shot detection evaluation: scoring, blending, metrics and dry-run preflight."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from torch.nn import functional as F  # noqa: N812

from omni.models.prompts import SIGLIP_MODEL, PromptSupport
from omni.zero_shot.eval.common import ZeroShotEvalConfig
from omni.zero_shot.eval.eval import (
    detect_open_vocab,
    evaluate_detection,
    score_rows,
    summarize,
)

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
    boxes = torch.tensor([[0.0, 0.0, 0.2, 0.2], [0.5, 0.5, 0.7, 0.7], [0.0, 0.0, 0.2, 0.2], [0.8, 0.8, 0.9, 0.9]])
    return _StubModel(boxes, torch.stack([_one_hot(0), _one_hot(1), _one_hot(0), _one_hot(2)]))


def _detect(
    model: _StubModel,
    banks: dict[str, PromptSupport],
    *,
    alpha: float = 0.5,
    threshold: float = 0.5,
    nms_iou: float = 0.5,
    top_k: int = 100,
    **kwargs: float,
) -> dict:
    """Run open-vocabulary detection on a blank 100x50 image."""
    image = Image.new("RGB", (100, 50))
    return detect_open_vocab(
        model, image, banks, alpha=alpha, threshold=threshold, nms_iou=nms_iou, top_k=top_k, **kwargs
    )


@pytest.fixture
def blend() -> tuple[_StubModel, dict[str, PromptSupport]]:
    """Return a one-query model with text and visual banks that prefer opposite classes."""
    model = _StubModel(torch.tensor([[0.0, 0.0, 0.5, 0.5]]), torch.stack([_one_hot(0)]))
    return model, {"text": _support(("cat", "dog"), (0, 1)), "visual": _support(("cat", "dog"), (1, 0))}


def test_highest_cosine_wins_and_threshold_filters() -> None:
    model, banks = _model(), {"text": _support(("cat", "dog"), (0, 1))}
    result = _detect(model, banks)
    assert sorted(result["label_names"]) == ["cat", "dog"]
    assert sorted(result["labels"].tolist()) == [0, 1]
    assert len(result["scores"]) == 2
    boxes = sorted(tuple(round(float(value), 3) for value in box) for box in result["boxes"].tolist())
    assert boxes == [(0.0, 0.0, 20.0, 10.0), (50.0, 25.0, 70.0, 35.0)]

    loose = _detect(model, banks, alpha=1.0, threshold=-1.0, nms_iou=1.0)
    strict = _detect(model, banks, alpha=1.0, threshold=0.5, nms_iou=1.0)
    assert len(loose["scores"]) == 8
    assert len(strict["scores"]) == 3
    assert 0.0 not in strict["scores"].tolist()


def test_calibrated_probabilities_and_multilabel_topk() -> None:
    # One query whose embedding aligns equally with both classes emits both classes.
    model = _StubModel(torch.tensor([[0.0, 0.0, 0.5, 0.5]]), torch.stack([_one_hot(0) + _one_hot(1)]))
    result = _detect(
        model,
        {"text": _support(("cat", "dog"), (0, 1))},
        alpha=1.0,
        threshold=0.001,
        top_k=10,
        logit_scale=2.0,
        logit_bias=-4.6,
    )
    assert sorted(result["label_names"]) == ["cat", "dog"]
    assert all(0.0 < float(score) < 1.0 for score in result["scores"])


def test_nms_suppresses_duplicate_boxes() -> None:
    model, banks = _model(), {"text": _support(("cat", "dog"), (0, 1))}
    assert len(_detect(model, banks, alpha=1.0, nms_iou=1.0)["scores"]) == 3
    assert len(_detect(model, banks, alpha=1.0, nms_iou=0.5)["scores"]) == 2


def test_alpha_weights_text_against_visual(blend: tuple[_StubModel, dict[str, PromptSupport]]) -> None:
    model, banks = blend
    text_heavy = _detect(model, banks, alpha=0.75, threshold=0.0, top_k=10)
    visual_heavy = _detect(model, banks, alpha=0.25, threshold=0.0, top_k=10)
    assert text_heavy["label_names"][0] == "cat"
    assert float(text_heavy["scores"][0]) == pytest.approx(0.75, abs=5e-7)
    assert visual_heavy["label_names"][0] == "dog"
    assert float(visual_heavy["scores"][0]) == pytest.approx(0.75, abs=5e-7)


def test_mismatched_label_order_is_rejected(blend: tuple[_StubModel, dict[str, PromptSupport]]) -> None:
    model, banks = blend
    with pytest.raises(ValueError):
        _detect(model, {"text": banks["text"], "visual": _support(("dog", "cat"), (0, 1))}, threshold=0.0, top_k=10)


def test_documented_keys_and_perfect_score() -> None:
    detections = [{"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "scores": torch.tensor([0.9]), "labels": ["cat"]}]
    ground_truth = [{"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "labels": ["cat"]}]
    metrics = summarize(detections, ground_truth, ["cat"])
    assert set(metrics) == METRIC_KEYS
    assert metrics["mAP50"] == 1.0
    assert metrics["num_images"] == metrics["num_gt"] == metrics["num_detections"] == 1


def test_ground_truth_xywh_becomes_absolute_xyxy(tmp_path: Path) -> None:
    model = _StubModel(torch.tensor([[0.0, 0.0, 0.2, 0.2]]), torch.stack([_one_hot(0)]))
    image_path = tmp_path / "raw/demo/1.png"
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
        {"text": _support(("cat", "dog"), (0, 1))},
        alpha=1.0,
        threshold=0.5,
        nms_iou=0.5,
        top_k=100,
        root=tmp_path,
    )
    assert len(detections) == len(ground_truth) == len(records) == 1
    assert ground_truth[0]["labels"] == ["cat"]
    assert ground_truth[0]["boxes"].tolist() == [[10.0, 5.0, 30.0, 15.0]]
    assert detections[0]["boxes"].tolist() == [[0.0, 0.0, 20.0, 10.0]]
    assert detections[0]["labels"] == ["cat"]
    assert records[0]["sample_id"] == "demo:1"
    assert records[0]["detections"][0]["class"] == "cat"


def _fake_build_text_bank(names: tuple[str, ...], template: str = "a photo of a {class}", **kwargs: object):
    """Build a deterministic bank without loading SigLIP."""
    del template, kwargs
    labels = tuple(str(name) for name in names)
    return SimpleNamespace(support=lambda _model: _support(labels, tuple(range(len(labels)))))


def _file_record(path: Path) -> dict:
    """Return the ``{path, sha256, bytes}`` record a published document stores for a file."""
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def _published_dataset(root: Path) -> Path:
    """Write a minimal explicit split dataset for evaluation tests."""
    dataset = root / "datasets/detection/demo"
    dataset.mkdir(parents=True)
    for index, name in enumerate(("train", "valid", "test")):
        image = dataset / name / "image.png"
        image.parent.mkdir()
        Image.new("RGB", (100, 50), (index * 40, 0, 0)).save(image)
        cls, class_id = ("cat", 1) if name == "test" else ("person", 0)
        row = {
            "sample_id": f"demo:{index}",
            "partition": name,
            "image": {
                "path": f"{name}/image.png",
                "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                "width": 100,
                "height": 50,
            },
            "targets": {"detection": {"boxes": [{"class": cls, "class_id": class_id, "bbox": [0, 0, 20, 10]}]}},
        }
        (dataset / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
    (dataset / "classes.json").write_text(json.dumps({"base": ["person"], "novel": ["cat"]}))
    files = {path.name: _file_record(path) for path in dataset.iterdir() if path.is_file()}
    document = {
        "schema": 2,
        "kind": "omni-detection-dataset",
        "name": "demo",
        "protocol": "zsd",
        "storage": "copy",
        "counts": {"train": 1, "valid": 1, "test": 1},
        "files": files,
    }
    (dataset / "dataset.json").write_text(json.dumps(document))
    return dataset


def _checkpoint(root: Path) -> Path:
    """Write an empty stand-in checkpoint file and return its path."""
    checkpoint = root / "detection_head.pt"
    checkpoint.write_bytes(b"")
    return checkpoint


def _payload(checkpoint: Path, template: str = "a photo of a {class}") -> dict:
    """Return the checkpoint payload that ``load_zero_shot_head`` yields for a trained head."""
    return {
        "checkpoint": str(checkpoint),
        "sha256": "a" * 64,
        "training_status": "trained",
        "base_fingerprint": "b" * 64,
        "logit_scale": 2.0,
        "logit_bias": -4.6,
        "text": {"model": SIGLIP_MODEL, "template": template, "dim": DIM},
        "metadata": {},
    }


def _config(root: Path, dataset: Path, output: Path, **changes: object) -> ZeroShotEvalConfig:
    """Build a CPU fp32 evaluation config over the published dataset with no previews."""
    options: dict[str, object] = {
        "root": root,
        "dataset": dataset,
        "checkpoint": _checkpoint(root),
        "output": output,
        "device": "cpu",
        "precision": "fp32",
        "previews": 0,
    }
    return ZeroShotEvalConfig(**{**options, **changes})


def _evaluate(config: ZeroShotEvalConfig, model: _StubModel, payload: dict, bank=_fake_build_text_bank) -> int:
    """Run ``evaluate_detection`` with the detector, checkpoint and text bank stubbed out."""
    with patch("omni.models.rfdetr.OmniRFDETR", return_value=model), patch(
        "omni.zero_shot.eval.eval.load_zero_shot_head", return_value=payload
    ), patch("omni.zero_shot.core.text.build_text_bank", new=bank):
        return evaluate_detection(config)


def test_run_writes_summary_with_documented_blocks(tmp_path: Path) -> None:
    dataset_dir = _published_dataset(tmp_path)
    config = _config(tmp_path, dataset_dir / "dataset.json", tmp_path / "runs/eval/demo")
    output = config.output
    model = _StubModel(torch.tensor([[0.0, 0.0, 0.2, 0.2]]), torch.stack([_one_hot(0)]))
    assert _evaluate(config, model, _payload(config.checkpoint)) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["schema"] == 1
    assert summary["kind"] == "omni-zero-shot-eval"
    assert summary["dataset"] == "demo"
    assert summary["mode"] == "zsd"
    assert summary["status"] == "complete"
    assert set(summary["benchmarks"]["novel"]) == METRIC_KEYS
    assert summary["benchmarks"]["novel"]["mAP50"] == 1.0
    for name in ("protocol.json", "run.json", "per_image.jsonl", "failures.json"):
        assert (output / name).is_file(), name
    assert json.loads((output / "failures.json").read_text()) == []
    protocol = json.loads((output / "protocol.json").read_text())
    assert protocol["mode"] == "zsd"
    assert protocol["checkpoint_sha256"] == "a" * 64
    assert "iou_thresholds" in protocol


def test_generalized_reports_base_novel_harmonic_mean_and_uses_checkpoint_template(tmp_path: Path) -> None:
    dataset_dir = _published_dataset(tmp_path)
    doc_path = dataset_dir / "dataset.json"
    doc = json.loads(doc_path.read_text())
    doc["annotation_coverage"] = {"generalized_test": True}
    doc_path.write_text(json.dumps(doc))
    config = _config(
        tmp_path, doc_path, tmp_path / "runs/eval/gzsd", generalized=True, base_bias=-0.5
    )
    model = _StubModel(torch.tensor([[0.0, 0.0, 0.2, 0.2]]), torch.stack([_one_hot(1)]))
    seen_templates: list[str] = []

    def recording_bank(names: tuple[str, ...], template: str = "a photo of a {class}", **kwargs: object):
        seen_templates.append(template)
        return _fake_build_text_bank(names, template, **kwargs)

    assert _evaluate(config, model, _payload(config.checkpoint, "a cropped {class}"), recording_bank) == 0
    gzsd = json.loads((config.output / "summary.json").read_text())["benchmarks"]["generalized"]
    assert {"base_mAP50", "novel_mAP50", "harmonic_mean_mAP50"} <= set(gzsd)
    assert seen_templates == ["a cropped {class}", "a cropped {class}"]
    protocol = json.loads((config.output / "protocol.json").read_text())
    assert protocol["template"] == "a cropped {class}"
    assert protocol["base_bias"] == -0.5


def test_lvis_zsd_scores_official_ids_with_joint_cap_and_scored_images(tmp_path: Path) -> None:
    dataset = _published_dataset(tmp_path)
    doc_path = dataset / "dataset.json"
    doc = json.loads(doc_path.read_text())
    doc["annotation_coverage"] = {
        "scheme": "lvis-federated",
        "generalized_test": True,
        "annotation_assets": {"test": "lvis.json"},
    }
    annotations = dataset / "lvis.json"
    annotations.write_text("{}")
    classes = dataset / "classes.json"
    classes.write_text(json.dumps({
        "base": ["person"], "novel": ["cat"], "source_category_ids": {"person": 17, "cat": 42},
    }))
    test = dataset / "test.jsonl"
    row = json.loads(test.read_text())
    row["source"] = {"image_id": 392}
    test.write_text(json.dumps(row) + "\n")
    for path in (classes, test):
        doc["files"][path.name] = _file_record(path)
    doc_path.write_text(json.dumps(doc))
    config = _config(tmp_path, doc_path, tmp_path / "runs/eval/lvis", generalized=True, limit_samples=1)
    model = _StubModel(torch.tensor([[0.0, 0.0, 0.2, 0.2]]), torch.stack([_one_hot(1)]))
    calls = []

    def official(path, results, *, image_ids, category_ids):
        """Record the LVIS scoring inputs and return distinguishable box metrics."""
        assert path == annotations
        calls.append((image_ids, category_ids, list(results)))
        return {"AP": 0.4, "AP50": 0.6, "AP75": 0.3, "APr": 0.5, "APc": 0.2, "APf": 0.4}

    with patch("omni.zero_shot.eval.eval.evaluate_lvis_boxes", official):
        assert _evaluate(config, model, _payload(config.checkpoint)) == 0

    assert [(images, cats) for images, cats, _ in calls] == [([392], [42]), ([392], [17, 42])]
    assert calls[1][2][0] == {
        "image_id": 392, "category_id": 42, "bbox": [0.0, 0.0, 20.0, 10.0], "score": pytest.approx(0.942, abs=0.001),
    }
    summary = json.loads((config.output / "summary.json").read_text())
    assert summary["protocol"]["metric"] == "lvis-federated-bbox"
    assert summary["protocol"]["top_k"] == 300
    assert summary["benchmarks"]["generalized"]["APr"] == 0.5
    assert summary["benchmarks"]["generalized"]["mAP50"] == 0.6


def test_dry_run_verifies_paths_without_creating_output(tmp_path: Path) -> None:
    dataset_dir = _published_dataset(tmp_path)
    config = _config(tmp_path, dataset_dir / "dataset.json", tmp_path / "runs/eval/demo", dry_run=True)
    assert evaluate_detection(config) == 0
    assert not config.output.exists()
