"""Zero/few-shot detection dataset assembly tests; synthetic CPU fixtures only."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from factories import BOX_HEADER, BOX_ROWS, DetectionSelections, manifest_asset_record, write_json
from PIL import Image

from omni import main
from omni.data.detection.zeroshot import prepare_detection
from omni.zero_shot.eval.fsod import nested_support_rows


@pytest.fixture
def sel(tmp_path: Path) -> DetectionSelections:
    """Populate the synthetic COCO base and Open Images novel selections."""
    selections = DetectionSelections()
    selections.populate(tmp_path)
    return selections


def _coco_selection(
    root: Path,
    name: str,
    split: str,
    images: dict[int, tuple[int, int, int]],
    records: list[dict[str, Any]],
    categories: list[dict[str, Any]],
    role: str,
) -> Path:
    """Write an 8x6 COCO selection named ``name`` for ``images`` (id -> colour) and return its manifest."""
    folder = f"{split}2017"
    directory = root / "selections/coco" / name
    directory.mkdir(parents=True)
    assets = {}
    for image_id, color in images.items():
        path = root / f"raw/coco/2017/{folder}/{image_id}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 6), color).save(path)
        assets[image_id] = manifest_asset_record(root, path)
    annotations = directory / "annotations.json"
    image_docs = [{"id": i, "file_name": f"{i}.png", "width": 8, "height": 6} for i in images]
    write_json(annotations, {"images": image_docs, "annotations": records, "categories": categories})
    manifest = directory / "manifest.json"
    write_json(
        manifest,
        {
            "schema": 1,
            "status": "complete",
            "dataset": "coco",
            "version": "2017",
            "split": split,
            "role": role,
            "samples": [
                {
                    "id": i,
                    "image_key": f"coco2017:{folder}/{i}.png",
                    "status": "complete",
                    "image": {"id": i},
                    "assets": [assets[i]],
                }
                for i in images
            ],
            "sources": [],
            "annotations": [manifest_asset_record(root, annotations)],
        },
    )
    return manifest


def test_zsd_writes_base_novel_classes_and_dataset(sel: DetectionSelections) -> None:
    assert prepare_detection(sel.config("zsd", "zsd")) == 0
    output = sel.root / "datasets/detection/zsd"
    assert {path.name for path in output.iterdir()} == {
        "dataset.json", "classes.json", "DATACARD.md", "train.jsonl", "valid.jsonl", "test.jsonl",
        "train", "valid", "test", "_omni_assets.json",
    }
    dataset = json.loads((output / "dataset.json").read_text())
    assert dataset["protocol"] == "zsd"
    assert dataset["counts"] == {"train": 1, "valid": 1, "test": 5}
    assert dataset["sources"]["base"]["selection"] == "coco/base"
    assert dataset["sources"]["novel"]["selection"] == "openimages/novel"
    assert "classes.json" in dataset["files"]

    classes = json.loads((output / "classes.json").read_text())
    assert classes["novel"] == ["telescope", "wheelchair"]
    assert "furniture" in classes["excluded"]
    assert "car" in classes["base"]

    base_rows = sel.rows(output / "train.jsonl") + sel.rows(output / "valid.jsonl")
    novel_rows = sel.rows(output / "test.jsonl")
    assert len(base_rows) == 2
    assert len(novel_rows) == 5
    assert {row["partition"] for row in base_rows} == {"train", "valid"}
    assert {row["partition"] for row in novel_rows} == {"test"}
    assert all(box["class"] in classes["base"] for row in base_rows for box in row["targets"]["detection"]["boxes"])
    assert all(box["class"] in classes["novel"] for row in novel_rows for box in row["targets"]["detection"]["boxes"])
    assert base_rows[0]["image"]["width"] == 8
    assert base_rows[0]["image"]["height"] == 6
    person = next(row for row in base_rows if row["source"]["image_id"] == 1)
    assert person["targets"]["detection"]["boxes"][0]["bbox"] == [1.0, 1.0, 3.0, 4.0]
    # The same zsd layout must pass the data verifier once published.
    assert main(["data", "verify", "--root", str(sel.root)]) == 0


def test_fsod_samples_exact_shots_and_disjoint_query(sel: DetectionSelections) -> None:
    assert prepare_detection(sel.config("fsod", "fsod", shots=2)) == 0
    output = sel.root / "datasets/detection/fsod"
    assert {path.name for path in output.iterdir()} == {
        "dataset.json", "classes.json", "DATACARD.md", "train.jsonl", "valid.jsonl", "test.jsonl",
        "support.jsonl", "query.jsonl", "train", "valid", "test", "_omni_assets.json",
    }
    dataset = json.loads((output / "dataset.json").read_text())
    support = sel.rows(output / "support.jsonl")
    query = sel.rows(output / "query.jsonl")
    assert dataset["counts"]["support"] == len(support)
    assert dataset["counts"]["query"] == len(query)
    assert dataset["counts"]["train"] + dataset["counts"]["valid"] == 2
    assert dataset["counts"]["test"] == 5
    assert {row["partition"] for row in support} == {"support"}
    assert {row["partition"] for row in query} == {"query"}

    counts = {name: 0 for name in ("telescope", "wheelchair")}
    for row in support:
        for name in row["support_classes"]:
            counts[name] += 1
        assert set(row["support_classes"]) <= {box["class"] for box in row["targets"]["detection"]["boxes"]}
    assert counts == {"telescope": 2, "wheelchair": 2}

    support_keys = {row["sample_id"] for row in support}
    query_keys = {row["sample_id"] for row in query}
    assert not support_keys & query_keys
    assert not {row["image"]["sha256"] for row in support} & {row["image"]["sha256"] for row in query}
    assert all(row["targets"]["detection"]["boxes"] for row in query)
    assert support_keys | query_keys == {row["sample_id"] for row in sel.rows(output / "test.jsonl")}


def test_fsod_episodes_are_optional_and_deterministic(sel: DetectionSelections) -> None:
    assert prepare_detection(sel.config("episodes", "fsod", shots=2, episodes=4)) == 0
    output = sel.root / "datasets/detection/episodes"
    episodes = sel.rows(output / "episodes.jsonl")
    assert [row["episode"] for row in episodes] == [0, 1, 2, 3]
    assert all(row["classes"] == ["telescope", "wheelchair"] for row in episodes)
    assert all(row["shots"] == 2 for row in episodes)
    all_novel = {row["sample_id"] for row in sel.rows(output / "test.jsonl")}
    for ep in episodes:
        assert not set(ep["support"]) & set(ep["query"])
        assert set(ep["support"]) | set(ep["query"]) == all_novel
    assert len({tuple(ep["support"]) for ep in episodes}) > 1
    # Deterministic across runs with the same seed.
    assert prepare_detection(sel.config("episodes-2", "fsod", shots=2, episodes=4)) == 0
    assert (output / "episodes.jsonl").read_bytes() == (
        sel.root / "datasets/detection/episodes-2/episodes.jsonl"
    ).read_bytes()


def test_eval_k_shot_support_is_a_prefix_of_the_published_order() -> None:
    """Evaluating a 10-shot support set at k shots matches a direct k-shot build."""
    from omni.data.detection.zeroshot import _sample_shots

    classes = ["telescope", "wheelchair"]
    pool = []
    for index in range(20):
        names = [classes[index % 2]]
        if index % 3 == 0:
            names.append(classes[1 - index % 2])
        boxes = [{"class": name, "bbox": [0, 0, 1, 1], "iscrowd": 0} for name in names]
        pool.append({"sample_id": f"img-{index:02d}", "image": {"path": f"img-{index:02d}.png"},
                     "targets": {"detection": {"boxes": boxes}}})
    published = _sample_shots(pool, classes, 10, 42)
    full = {name: {row["sample_id"] for row in published if name in row["support_classes"]} for name in classes}
    for shots in (1, 2, 5, 10):
        direct = _sample_shots(pool, classes, shots, 42)
        selected = nested_support_rows(published, classes, shots, 42)
        for name in classes:
            expected = {row["sample_id"] for row in direct if name in row["support_classes"]}
            assert {row["sample_id"] for row in selected[name]} == expected, f"{name} k={shots}"
            if shots == 10:
                assert {row["sample_id"] for row in selected[name]} == full[name], f"{name} at declared shots"


def test_dry_run_writes_nothing_and_repeat_verifies(sel: DetectionSelections) -> None:
    config = sel.config("repeat", "fsod", shots=2)
    assert prepare_detection(config) == 0
    output = sel.root / "datasets/detection/repeat"
    before = (output / "dataset.json").read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        prepare_detection(config)
    assert (output / "dataset.json").read_bytes() == before

    assert prepare_detection(sel.config("dry", "fsod", shots=2, dry_run=True)) == 0
    assert not (sel.root / "datasets/detection/dry").exists()


def test_insufficient_shots_and_name_conflict_are_errors(sel: DetectionSelections) -> None:
    with pytest.raises(ValueError, match="Not enough images"):
        prepare_detection(sel.config("too-few", "fsod", shots=5))
    assert prepare_detection(sel.config("same", "zsd")) == 0
    with pytest.raises(ValueError, match="already exists"):
        prepare_detection(sel.config("same", "fsod", shots=2))


def test_cli_dispatches_detection_prepare(sel: DetectionSelections) -> None:
    assert main([
        "data", "prepare", "detection", "--root", str(sel.root), "--protocol", "zsd", "--name", "cli-zsd",
        "--base-selection", "coco/base", "--novel-selection", "openimages/novel", "--min-instances", "2",
    ]) == 0
    assert (sel.root / "datasets/detection/cli-zsd/dataset.json").is_file()


def test_train_valid_categories_exclude_novel_and_preserve_oi_flags_and_clamp_boxes(sel: DetectionSelections) -> None:
    boxes_path = sel.root / "raw/openimages/v7/oidv6-train-annotations-bbox.csv"
    # Add a depiction/inside box, a boundary-epsilon box, and a degenerate box (XMin == XMax).
    extra = (
        "aaa,xclick,/m/01,1,-0.00005,0.5,0.1,1.00005,0,0,0,1,1\n"
        "bbb,xclick,/m/01,1,0.3,0.3,0.1,0.4,0,0,0,0,0\n"
    )
    boxes_path.write_text(BOX_HEADER + BOX_ROWS + extra)
    # Re-record sha256/bytes of boxes CSV in novel manifest.
    manifest = json.loads(sel.novel_manifest.read_text())
    manifest["sources"][0] = manifest_asset_record(sel.root, boxes_path)
    sel.novel_manifest.write_text(json.dumps(manifest))

    assert prepare_detection(sel.config("flags-clamp", "zsd")) == 0
    output = sel.root / "datasets/detection/flags-clamp"
    classes = json.loads((output / "classes.json").read_text())
    for split in ("train", "valid"):
        coco = json.loads((output / f"{split}/_annotations.coco.json").read_text())
        assert [cat["name"] for cat in coco["categories"]] == classes["base"]
    test_coco = json.loads((output / "test/_annotations.coco.json").read_text())
    assert [cat["name"] for cat in test_coco["categories"]] == classes["base"] + classes["novel"]

    dataset = json.loads((output / "dataset.json").read_text())
    assert dataset["annotation_coverage"]["skipped_degenerate_boxes"] == 1
    aaa = next(row for row in sel.rows(output / "test.jsonl") if row["source"]["image_id"] == "aaa")
    depiction_boxes = [box for box in aaa["targets"]["detection"]["boxes"] if box.get("is_depiction")]
    assert len(depiction_boxes) == 1
    assert depiction_boxes[0]["is_inside"]
    assert depiction_boxes[0]["bbox"][0] == 0.0


def test_strict_zsd_excludes_base_images_with_novel_boxes(sel: DetectionSelections) -> None:
    # Image 13 carries a novel 'wheelchair' box and must not be a base sample.
    base_manifest = _coco_selection(
        sel.root, "base-with-novel", "train", {11: (11, 21, 31), 12: (41, 51, 61), 13: (71, 81, 91)},
        [
            {"id": 100, "image_id": 11, "category_id": 1, "bbox": [1, 1, 3, 4], "iscrowd": 0},
            {"id": 101, "image_id": 12, "category_id": 2, "bbox": [0, 0, 4, 3], "iscrowd": 0},
            {"id": 102, "image_id": 13, "category_id": 99, "bbox": [1, 1, 2, 2], "iscrowd": 0},
        ],
        [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}, {"id": 99, "name": "wheelchair"}],
        role="train",
    )
    config = replace(
        sel.config("strict-zsd", "zsd", shots=5), base_manifest=base_manifest, novel_manifest=sel.novel_manifest
    )
    assert prepare_detection(config) == 0
    output = sel.root / "datasets/detection/strict-zsd"
    base_ids = {
        row["source"]["image_id"] for split in ("train", "valid") for row in sel.rows(output / f"{split}.jsonl")
    }
    assert base_ids == {11, 12}


def test_coco_generalized_keeps_base_only_and_iscrowd_and_crowd_excluded_from_shots(sel: DetectionSelections) -> None:
    novel_manifest = _coco_selection(
        sel.root, "novel-gen", "val", {21: (21, 1, 1), 22: (22, 2, 2), 23: (23, 3, 3), 24: (24, 4, 4)},
        [
            {"id": 201, "image_id": 21, "category_id": 1, "bbox": [1, 1, 3, 3], "iscrowd": 1},
            {"id": 202, "image_id": 22, "category_id": 99, "bbox": [1, 1, 3, 3], "iscrowd": 0},
            {"id": 203, "image_id": 23, "category_id": 99, "bbox": [1, 1, 3, 3], "iscrowd": 0},
            {"id": 204, "image_id": 24, "category_id": 99, "bbox": [1, 1, 3, 3], "iscrowd": 1},
        ],
        [{"id": 1, "name": "person"}, {"id": 99, "name": "wheelchair"}],
        role="eval",
    )
    config = replace(
        sel.config("coco-gen", "fsod", shots=1), base_manifest=sel.base_manifest, novel_manifest=novel_manifest
    )
    assert prepare_detection(config) == 0
    output = sel.root / "datasets/detection/coco-gen"
    dataset = json.loads((output / "dataset.json").read_text())
    assert dataset["annotation_coverage"]["generalized_test"]
    assert 21 in {row["source"]["image_id"] for row in sel.rows(output / "test.jsonl")}
    # Crowd-only novel image (24) must not be selected into support.
    support_ids = {row["source"]["image_id"] for row in sel.rows(output / "support.jsonl")}
    assert 24 not in support_ids
    # Asking for shots=2 leaves 0 non-crowd query images for wheelchair and must fail gate.
    with pytest.raises(ValueError, match="non-crowd"):
        prepare_detection(replace(config, name="coco-gen-fail", shots=2))


if __name__ == "__main__":
    pytest.main([__file__])
