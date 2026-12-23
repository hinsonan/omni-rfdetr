"""Published zero/few-shot layout regressions using synthetic selections."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from factories import (
    DetectionSelections,
    StubFewShotModel,
    ZeroShotProbeModel,
    fake_build_text_bank,
    zero_shot_recipe,
    zero_shot_text_bank,
)

from omni.data.detection.zeroshot import prepare_detection
from omni.zero_shot.cli import _detect_inputs
from omni.zero_shot.eval.common import ZeroShotEvalConfig
from omni.zero_shot.eval.eval import evaluate_detection


@pytest.fixture
def selections(tmp_path: Path) -> DetectionSelections:
    fixture = DetectionSelections()
    fixture.populate(tmp_path / "source")
    return fixture


def test_published_fsod_is_standalone_and_indexes_agree(
    selections: DetectionSelections, tmp_path: Path
) -> None:
    config = replace(selections.config("layout", "fsod", shots=1), storage="copy")
    assert prepare_detection(config) == 0
    source = selections.root / "datasets/detection/layout"
    destination = tmp_path / "moved"
    shutil.copytree(source, destination)
    document, classes, train, valid = _detect_inputs(destination / "dataset.json")
    assert len(train) == len(valid) == 1
    assert classes["novel"] == ["telescope", "wheelchair"]
    for split in ("train", "valid", "test"):
        rows = selections.rows(destination / f"{split}.jsonl")
        coco = json.loads((destination / split / "_annotations.coco.json").read_text())
        assert {row["image"]["id"] for row in rows} == {image["id"] for image in coco["images"]}
        assert {box["annotation_id"] for row in rows for box in row["targets"]["detection"]["boxes"]} == {
            annotation["id"] for annotation in coco["annotations"]
        }
        assert all((destination / row["image"]["path"]).is_file() for row in rows)
    support = selections.rows(destination / "support.jsonl")
    query = selections.rows(destination / "query.jsonl")
    assert {row["image"]["id"] for row in support}.isdisjoint(row["image"]["id"] for row in query)
    assert {row["image"]["sha256"] for row in support}.isdisjoint(row["image"]["sha256"] for row in query)
    assert all(row["image"]["path"].startswith("test/") for row in support + query)
    assert document["files"]["train.jsonl"]["path"] == "train.jsonl"
    assert not document["annotation_coverage"]["generalized_test"]
    checkpoint = tmp_path / "head.pt"
    checkpoint.write_bytes(b"stub")
    eval_config = ZeroShotEvalConfig(root=tmp_path, dataset=destination, checkpoint=checkpoint,
                                    output=tmp_path / "result", mode="fsod", dry_run=True)
    assert evaluate_detection(eval_config) == 0
    assert evaluate_detection(replace(eval_config, mode="zsd", generalized=True)) == 1
    assert not eval_config.output.exists()


def test_split_determinism_symlinks_and_dry_run(selections: DetectionSelections) -> None:
    config = selections.config("first", "zsd")
    assert prepare_detection(replace(config, name="dry", dry_run=True)) == 0
    assert not (selections.root / "datasets").exists()
    assert prepare_detection(config) == 0
    assert prepare_detection(replace(config, name="second")) == 0
    first = selections.root / "datasets/detection/first"
    second = selections.root / "datasets/detection/second"
    assert (first / "train.jsonl").read_bytes() == (second / "train.jsonl").read_bytes()
    assert (first / "valid.jsonl").read_bytes() == (second / "valid.jsonl").read_bytes()
    row = selections.rows(first / "train.jsonl")[0]
    image = first / row["image"]["path"]
    assert image.is_symlink() and image.is_file()
    with pytest.raises(ValueError, match="already exists"):
        prepare_detection(config)


def test_reject_class_overlap_and_duplicate_bytes(selections: DetectionSelections) -> None:
    split = selections.root / "classes.json"
    split.write_text(json.dumps({"base": ["car"], "novel": ["Automobile"]}))
    with pytest.raises(ValueError, match="disjoint"):
        prepare_detection(replace(selections.config("classes", "zsd"), class_split=split))
    manifest = json.loads(selections.novel_manifest.read_text())
    base = json.loads(selections.base_manifest.read_text())
    manifest["samples"][0]["assets"] = base["samples"][0]["assets"]
    selections.novel_manifest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="bytes"):
        prepare_detection(selections.config("bytes", "zsd"))


def test_optional_novel_and_explicit_validation(selections: DetectionSelections) -> None:
    manifest = json.loads(selections.base_manifest.read_text())
    base = selections.base_manifest.parent / "train-manifest.json"
    valid = selections.base_manifest.parent / "valid-manifest.json"
    base.write_text(json.dumps({**manifest, "samples": manifest["samples"][:1]}))
    valid.write_text(json.dumps({**manifest, "samples": manifest["samples"][1:]}))
    config = replace(selections.config("explicit", "zsd"), base_manifest=base, val_manifest=valid,
                     novel_manifest=None)
    assert prepare_detection(config) == 0
    output = selections.root / "datasets/detection/explicit"
    document, _, train, validation = _detect_inputs(output / "dataset.json")
    assert len(train) == len(validation) == 1
    assert set(document["splits"]) == {"train", "valid"}
    assert not (output / "test").exists()
    with pytest.raises(ValueError, match="or --val-fraction"):
        prepare_detection(replace(config, name="invalid", val_fraction=0.2))


def test_published_layout_one_epoch_and_few_shot_evaluation(
    selections: DetectionSelections, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omni.zero_shot.core.dataset import DetectionDataset
    from omni.zero_shot.eval.fsod import evaluate_fsod
    from omni.zero_shot.training.train import train_zero_shot

    assert prepare_detection(replace(selections.config("fit", "fsod", shots=1), storage="copy")) == 0
    dataset = selections.root / "datasets/detection/fit"
    _, classes, train, valid = _detect_inputs(dataset / "dataset.json")
    model = ZeroShotProbeModel()
    names = tuple(classes["base"])
    train_data = DetectionDataset(train, names, 32, model.means, model.stds, root=dataset)
    valid_data = DetectionDataset(valid, names, 32, model.means, model.stds, root=dataset)
    result = train_zero_shot(model, train_data, valid_data, zero_shot_text_bank(names),
                             zero_shot_recipe(batch_size=1), tmp_path / "run",
                             device=torch.device("cpu"))
    assert result["base_unchanged"]
    assert (tmp_path / "run/checkpoints/best_model/best_model.pt").is_file()
    checkpoint = tmp_path / "run/checkpoints/best_model/best_model.pt"
    config = ZeroShotEvalConfig(root=tmp_path, dataset=dataset, checkpoint=checkpoint,
                                output=tmp_path / "eval", mode="fsod", shots=(1,), previews=0,
                                device="cpu", precision="fp32")
    vectors = {"telescope": torch.tensor([1.0, 0.0]), "wheelchair": torch.tensor([0.0, 1.0])}
    fake = StubFewShotModel(vectors)
    monkeypatch.setattr("omni.zero_shot.core.text.build_text_bank", fake_build_text_bank)
    assert evaluate_fsod(config, fake) == 0
    summary = json.loads((config.output / "summary.json").read_text())
    assert summary["benchmarks"]["fsod-1shot"]["num_images"] == len(
        selections.rows(dataset / "query.jsonl")
    )
