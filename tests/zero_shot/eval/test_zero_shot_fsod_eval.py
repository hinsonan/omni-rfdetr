"""Few-shot evaluation: nested support selection, prototype ordering and blending."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
from factories import FEW_SHOT_FEATURE_KEY, StubFewShotModel, fake_build_text_bank
from PIL import Image

from omni.data.fsod import support_order_key
from omni.zero_shot.eval.common import ZeroShotEvalConfig
from omni.zero_shot.eval.fsod import (
    _check_disjoint,
    evaluate_fsod,
    nested_support_rows,
    support_prototypes,
)

METRIC_KEYS = {"mAP50", "mAP50_95", "per_class_ap50", "num_images", "num_gt", "num_detections"}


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


def _nested_rows() -> list[dict[str, Any]]:
    """Return six cat and four dog support rows sharing one box."""
    box = ((0.0, 0.0, 10.0, 10.0),)
    return [_row(f"cat-{index}", ("cat",), box) for index in range(6)] + [
        _row(f"dog-{index}", ("dog",), box) for index in range(4)
    ]


def test_selection_is_deterministic_and_nested() -> None:
    rows = _nested_rows()
    narrow = nested_support_rows(rows, ("cat", "dog"), 2, 42)
    again = nested_support_rows(rows, ("cat", "dog"), 2, 42)
    wide = nested_support_rows(rows, ("cat", "dog"), 4, 42)
    narrow_ids = {name: [row["sample_id"] for row in chosen] for name, chosen in narrow.items()}
    wide_ids = {name: [row["sample_id"] for row in chosen] for name, chosen in wide.items()}
    assert narrow_ids == {name: [row["sample_id"] for row in chosen] for name, chosen in again.items()}
    assert wide_ids["cat"][:2] == narrow_ids["cat"]
    assert wide_ids["dog"][:2] == narrow_ids["dog"]
    assert len(wide_ids["dog"]) == 4
    for name in ("cat", "dog"):
        expected = sorted(
            (row["sample_id"] for row in rows if name in row["support_classes"]),
            key=lambda sample_id: support_order_key(seed=42, group=name, sample_id=sample_id, episode=None),
        )
        assert wide_ids[name] == expected[:4]
        assert narrow_ids[name] == expected[:2]


def test_declared_shots_select_the_whole_published_set() -> None:
    box = ((0.0, 0.0, 10.0, 10.0),)
    rows = [_row(f"{name}-{index}", (name,), box) for name in ("cat", "dog") for index in range(2)]
    selected = nested_support_rows(rows, ("cat", "dog"), 2, 42)
    for name in ("cat", "dog"):
        assert sorted(row["sample_id"] for row in selected[name]) == [f"{name}-0", f"{name}-1"]


def test_too_few_candidates_raise() -> None:
    with pytest.raises(ValueError, match="Not enough support images for 'dog': 4 < 5"):
        nested_support_rows(_nested_rows(), ("dog",), 5, 42)


def test_reorders_reversed_classes_and_converts_boxes() -> None:
    model = StubFewShotModel()
    rows = [
        _row("cat-image", ("cat",), ((10.0, 20.0, 30.0, 40.0),)),
        _row("dog-image", ("dog",), ((1.0, 2.0, 3.0, 4.0),)),
    ]
    prototypes = support_prototypes(model, rows, ("cat", "dog"), 1, 42)
    assert prototypes.labels == ("cat", "dog")
    assert prototypes.embeddings.tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert prototypes.space == "siglip2"
    assert prototypes.feature_key == FEW_SHOT_FEATURE_KEY
    assert prototypes.adapter_key == "stub-adapter"
    assert prototypes.source == "visual"
    assert len(model.calls) == 1
    assert model.calls[0]["labels"] == [["cat"], ["dog"]]
    assert model.calls[0]["boxes"] == [[[10.0, 20.0, 40.0, 60.0]], [[1.0, 2.0, 4.0, 6.0]]]
    assert model.calls[0]["space"] == "siglip2"
    assert model.calls[0]["aggregate"] == "per_image"


def test_row_without_the_designated_box_is_rejected() -> None:
    rows = [_row("cat-image", ("cat",), ((1.0, 1.0, 2.0, 2.0),))]
    rows[0]["targets"]["detection"]["boxes"][0]["class"] = "dog"
    with pytest.raises(ValueError, match="has no 'cat' box"):
        support_prototypes(StubFewShotModel(), rows, ("cat",), 1, 42)


def test_support_prototypes_excludes_iscrowd_and_supports_raw_space() -> None:
    model = StubFewShotModel()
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
    assert prototypes.space == "raw"
    assert prototypes.adapter_key is None
    assert model.calls[0]["space"] == "raw"
    assert model.calls[0]["boxes"] == [[[1.0, 2.0, 4.0, 6.0]]]


def _file_record(path: Path) -> dict:
    """Return the ``{path, sha256, bytes}`` record a published document stores for a file."""
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def _write_rows(path: Path, rows: list[dict]) -> None:
    """Write one JSON object per line."""
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _published_fsod(root: Path) -> Path:
    """Write a minimal explicit support/query dataset with real split-local images."""
    dataset = root / "datasets/detection/demo"
    dataset.mkdir(parents=True)
    rows = {
        "train": [_row("train", ("person",), ((0.0, 0.0, 10.0, 10.0),))],
        "valid": [_row("valid", ("person",), ((0.0, 0.0, 10.0, 10.0),))],
        "test": [
            _row("cat-image", ("cat",), ((0.0, 0.0, 10.0, 10.0),)),
            _row("dog-image", ("dog",), ((0.0, 0.0, 10.0, 10.0),)),
            _row("query-1", ("cat",), ((0.0, 0.0, 50.0, 25.0),)),
        ],
    }
    for index, (split, entries) in enumerate(rows.items()):
        for number, row in enumerate(entries):
            image = dataset / split / f"{number}.png"
            image.parent.mkdir(exist_ok=True)
            Image.new("RGB", (100, 50), (index * 40, number * 40, 0)).save(image)
            row["image"] = {
                "path": f"{split}/{number}.png",
                "width": 100,
                "height": 50,
                "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            }
            for box in row["targets"]["detection"]["boxes"]:
                box["class_id"] = {"person": 0, "cat": 1, "dog": 2}[box["class"]]
        _write_rows(dataset / f"{split}.jsonl", entries)
    _write_rows(dataset / "support.jsonl", rows["test"][:2])
    _write_rows(dataset / "query.jsonl", rows["test"][2:])
    (dataset / "classes.json").write_text(json.dumps({"base": ["person"], "novel": ["cat", "dog"]}))
    files = {path.name: _file_record(path) for path in dataset.iterdir() if path.is_file()}
    document = {
        "schema": 2,
        "kind": "omni-detection-dataset",
        "name": "demo",
        "protocol": "fsod",
        "storage": "copy",
        "shots": 1,
        "seed": 42,
        "counts": {"train": 1, "valid": 1, "test": 3, "support": 2, "query": 1},
        "files": files,
    }
    (dataset / "dataset.json").write_text(json.dumps(document))
    return dataset


def test_shared_sample_id_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_dir = _published_fsod(tmp_path)
    shared = json.loads((dataset_dir / "support.jsonl").read_text().splitlines()[0])
    _write_rows(dataset_dir / "query.jsonl", [shared])
    document_path = dataset_dir / "dataset.json"
    document = json.loads(document_path.read_text())
    document["files"]["query.jsonl"] = _file_record(dataset_dir / "query.jsonl")
    document_path.write_text(json.dumps(document))
    output = tmp_path / "runs/eval/demo"
    config = ZeroShotEvalConfig(
        root=tmp_path,
        dataset=document_path,
        checkpoint=tmp_path / "head.pt",
        output=output,
        mode="fsod",
        shots=(1,),
        device="cpu",
        precision="fp32",
    )
    with pytest.raises(ValueError, match="share"):
        _check_disjoint([shared], [shared])
    assert evaluate_fsod(config) == 1
    assert "overlapping" in capsys.readouterr().err
    assert not output.exists()


def test_run_writes_nested_shot_blocks_and_protocol(tmp_path: Path) -> None:
    dataset_dir = _published_fsod(tmp_path)
    output = tmp_path / "runs/eval/demo"
    config = ZeroShotEvalConfig(
        root=tmp_path,
        dataset=dataset_dir / "dataset.json",
        checkpoint=tmp_path / "head.pt",
        output=output,
        mode="fsod",
        shots=(1,),
        alpha=0.75,
        device="cpu",
        precision="fp32",
        previews=0,
    )
    model = StubFewShotModel({"cat": torch.tensor([0.0, 1.0]), "dog": torch.tensor([1.0, 0.0])})
    with patch("omni.zero_shot.core.text.build_text_bank", new=fake_build_text_bank):
        assert evaluate_fsod(config, model) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["kind"] == "omni-fsod-eval"
    assert summary["mode"] == "fsod"
    assert summary["status"] == "complete"
    block = summary["benchmarks"]["fsod-1shot"]
    assert set(block) == METRIC_KEYS | {"shots", "support_images"}
    assert block["shots"] == 1
    assert block["support_images"] == 2
    assert block["mAP50"] == 1.0
    protocol = json.loads((output / "protocol.json").read_text())
    assert protocol["shots"] == [1]
    assert protocol["dataset_shots"] == 1
    assert protocol["alpha"] == 0.75
    assert protocol["support_aggregate"] == "per_image"
    assert json.loads((output / "failures.json").read_text()) == []
    records = (output / "per_image.jsonl").read_text().splitlines()
    assert len(records) == 1
    assert json.loads(records[0])["benchmark"] == "fsod-1shot"
    for name in ("protocol.json", "run.json", "per_image.jsonl", "failures.json"):
        assert (output / name).is_file(), name


def test_query_features_cached_once_across_multiple_shots(tmp_path: Path) -> None:
    dataset_dir = _published_fsod(tmp_path)
    # Duplicate each support and query row under a new id and image so shots=2 is available.
    support_path, test_path = dataset_dir / "support.jsonl", dataset_dir / "test.jsonl"
    support = [json.loads(line) for line in support_path.read_text().splitlines()]
    test = [json.loads(line) for line in test_path.read_text().splitlines()]
    extra = []
    for idx, row in enumerate(support):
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
    _write_rows(support_path, support + extra)
    _write_rows(test_path, test + extra)
    doc_path = dataset_dir / "dataset.json"
    doc = json.loads(doc_path.read_text())
    doc["shots"] = 2
    doc["counts"]["support"] = len(support) + len(extra)
    doc["counts"]["test"] = len(test) + len(extra)
    doc["files"]["support.jsonl"] = _file_record(support_path)
    doc["files"]["test.jsonl"] = _file_record(test_path)
    doc_path.write_text(json.dumps(doc))
    config = ZeroShotEvalConfig(
        root=tmp_path,
        dataset=doc_path,
        checkpoint=tmp_path / "head.pt",
        output=tmp_path / "runs/eval/multi",
        mode="fsod",
        shots=(1, 2),
        alpha=0.75,
        device="cpu",
        precision="fp32",
        previews=0,
    )

    class _CountingModel(StubFewShotModel):
        def __init__(self) -> None:
            super().__init__({"cat": torch.tensor([0.0, 1.0]), "dog": torch.tensor([1.0, 0.0])})
            self.query_calls = 0

        def encode_queries(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            self.query_calls += 1
            return super().encode_queries(images)

    model = _CountingModel()
    with patch("omni.zero_shot.core.text.build_text_bank", new=fake_build_text_bank):
        assert evaluate_fsod(config, model) == 0
    # 1 query image evaluated across 2 shot counts -> encode_queries called once!
    assert model.query_calls == 1
