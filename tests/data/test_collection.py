"""CPU-only collection/loader regression tests; no downloads or model weights."""

from __future__ import annotations

import copy
import importlib.util
import json
import pickle
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from factories import (
    CollectionFixture,
    FakeTeacher,
    add_duplicate_train_sample,
    add_openimages,
    fake_prepare,
    make_collection_root,
    manifest_asset_record,
    write_json,
)
from PIL import Image
from torch.utils.data import DataLoader

from omni import main
from omni.core.storage import json_bytes
from omni.data.depth.collection import CollectionConfig, prepare_collection
from omni.depth.training.dataset import OmniDataset

requires_pycocotools = pytest.mark.skipif(
    importlib.util.find_spec("pycocotools") is None, reason="optional pycocotools not installed"
)


@pytest.fixture
def fx(tmp_path: Path) -> CollectionFixture:
    """Build the synthetic COCO + pseudo-depth collection root."""
    return make_collection_root(tmp_path)


def _config(f: CollectionFixture, **changes: Any) -> CollectionConfig:
    """Return the fixture's collection config with ``changes`` applied."""
    config = CollectionConfig(
        root=f.root,
        name="fixture",
        train_manifest=f.paths["train"],
        val_manifest=f.paths["val"],
        depth_manifest=f.paths["depth"],
    )
    return replace(config, **changes)


def _prepare(f: CollectionFixture, **changes: Any) -> None:
    """Publish the fixture collection and assert it succeeds."""
    assert prepare_collection(_config(f, **changes)) == 0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSONL index into a list of rows."""
    return [json.loads(line) for line in path.read_text().splitlines()]


@contextmanager
def _fake_labelling() -> Iterator[None]:
    """Swap the DA3 teacher and image preparation for CPU fakes."""
    with (
        patch("omni.data.depth.label_session.Teacher", FakeTeacher),
        patch("omni.data.depth.label_session._prepare_row", fake_prepare),
    ):
        yield


def test_published_records_match_the_integrity_receipt(fx: CollectionFixture) -> None:
    """``dataset.json`` quotes the digest and size the receipt recorded."""
    _prepare(fx)
    dataset = json.loads((fx.output / "dataset.json").read_text())
    receipt = json.loads((fx.output / "_omni_assets.json").read_text())["files"]
    records = list(dataset["files"].values()) + list(dataset["annotation_sets"].values())
    assert records
    for record in records:
        assert receipt[record["path"]]["sha256"] == record["sha256"]
        assert receipt[record["path"]]["bytes"] == record["bytes"]


def test_streamed_annotations_match_the_canonical_encoder(fx: CollectionFixture) -> None:
    """A streamed annotation document equals what ``json_bytes`` would produce."""
    _prepare(fx)
    documents = sorted((fx.output / "train").glob("*.coco.json"))
    assert documents
    for path in documents:
        published = path.read_bytes()
        assert published == json_bytes(json.loads(published))


def test_published_index_has_one_line_per_row(fx: CollectionFixture) -> None:
    """The index is streamed row by row with the final dataset-relative paths."""
    _prepare(fx)
    rows = _read_jsonl(fx.output / "train/depth.jsonl")
    assert len(rows) == 2
    for row in rows:
        assert row["partition"] == "train"
        assert row["image"]["path"].startswith("train/")
        assert row["targets"]["depth"]["asset"]["path"].startswith("train/depth/")


def test_extra_partition_trains_beyond_coco(fx: CollectionFixture) -> None:
    from omni.data.depth.pseudo_labels import LabelConfig, generate_labels
    from omni.depth.training.build import build_datasets, verify_datasets

    extra = add_openimages(fx.root, fx.paths["depth"])
    assert generate_labels(LabelConfig(root=fx.root, manifests=(extra,), dry_run=True)) == 0
    _prepare(fx, extra_manifests=(extra,))
    assert json.loads((fx.output / "dataset.json").read_text())["counts"]["train"] == 4
    rows = _read_jsonl(fx.output / "train/depth.jsonl")
    extra_rows = [row for row in rows if row["source"]["dataset"] == "openimages"]
    assert len(extra_rows) == 2
    assert all(row["partition"] == "train" for row in extra_rows)
    assert all(set(row["targets"]) == {"depth"} for row in extra_rows)
    coco = json.loads((fx.output / "train/_annotations.coco.json").read_text())
    assert len(coco["images"]) == 2
    train, val = build_datasets(fx.output, image_size=8, horizontal_flip=1.0, seed=3)
    assert (len(train), len(val)) == (4, 1)
    assert verify_datasets(train, val)["train"]["images"] == 4


def test_depth_training_dataset_and_preparation_api(fx: CollectionFixture) -> None:
    from omni.data.depth.pseudo_labels import LabelConfig, generate_labels
    from omni.depth.training.build import build_datasets, verify_datasets

    labels = LabelConfig(root=fx.root, manifests=(fx.paths["train"], fx.paths["val"]), dry_run=True)
    assert generate_labels(labels) == 0
    with pytest.raises(ValueError):
        generate_labels(LabelConfig(root=fx.root, manifests=(), dry_run=True))
    assert prepare_collection(_config(fx, dry_run=True)) == 0
    assert not fx.output.exists()
    _prepare(fx)
    train, val = build_datasets(fx.output, image_size=8, horizontal_flip=1.0, seed=3)
    assert (len(train), len(val)) == (2, 1)
    assert train.tasks == frozenset({"depth"})
    assert train[0]["geometry"]["horizontal_flip"]
    assert not val[0]["geometry"]["horizontal_flip"]
    assert tuple(train[0]["targets"]["depth"]["inverse_depth"].shape) == (8, 8)
    report = verify_datasets(train, val)
    assert report["train"]["images"] == 2
    assert report["val"]["images"] == 1
    asset = train.rows[0]["targets"]["depth"]["asset"]
    (fx.output / asset["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        verify_datasets(train, val)


def test_prepare_resolves_a_named_label_set(fx: CollectionFixture) -> None:
    labels = fx.root / "labels/depth/fixture"
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "manifest.json").write_text(fx.paths["depth"].read_text())
    config = replace(_config(fx), name="named", depth_manifest=None, label_set="fixture")
    assert prepare_collection(config) == 0
    assert (fx.root / "datasets/depth/named/dataset.json").is_file()


def test_auto_label_prepare_builds_and_reuses_a_complete_label_set(fx: CollectionFixture) -> None:
    from omni.data.depth.label_config import LabelConfig
    from omni.data.depth.prepare import prepare_depth

    command = [
        "data", "prepare", "depth", "--root", str(fx.root), "--name", "auto",
        "--train-selection", str(fx.paths["train"]),
        "--val-selection", str(fx.paths["val"]),
        "--auto-label", "--label-size", "4", "--process-res", "28",
    ]
    with _fake_labelling():
        assert main(command) == 0
    output = fx.root / "datasets/depth/auto"
    labels = fx.root / "labels/depth/auto"
    assert (output / "dataset.json").is_file()
    assert (labels / "manifest.json").is_file()
    assert (labels / "recipe.json").is_file()
    assert json.loads((labels / "manifest.json").read_text())["status"] == "complete"
    cache_before = {path.name: path.read_bytes() for path in (labels / "manifest.json", labels / "recipe.json")}
    with patch(
        "omni.data.depth.label_session.Teacher",
        side_effect=AssertionError("a complete label set must be reused"),
    ):
        assert main([
            "data", "prepare", "depth", "--root", str(fx.root), "--name", "reuse",
            "--train-selection", str(fx.paths["train"]), "--val-selection", str(fx.paths["val"]),
            "--label-set", "auto",
        ]) == 0
        config = replace(_config(fx), name="auto-reuse", depth_manifest=None, label_set="auto")
        options = LabelConfig(root=fx.root, manifests=(), label_size=4, process_res=28)
        assert prepare_depth(config, auto_label=True, label_options=options) == 0
        with pytest.raises(ValueError, match="stale"):
            prepare_depth(
                replace(config, name="stale"), auto_label=True,
                label_options=replace(options, sky_threshold=0.4),
            )
    assert cache_before == {path.name: path.read_bytes() for path in (labels / "manifest.json", labels / "recipe.json")}
    assert (fx.root / "datasets/depth/reuse/dataset.json").is_file()
    assert (fx.root / "datasets/depth/auto-reuse/dataset.json").is_file()
    assert not (fx.root / "datasets/depth/stale").exists()


def test_task_routing_empty_targets_and_validation_augmentation(fx: CollectionFixture) -> None:
    from omni.depth.training.build import DepthDataset

    _prepare(fx)
    depth = OmniDataset(fx.output, tasks=("depth",), image_size=4)
    assert depth.annotations == {}
    sample = depth[0]
    assert set(sample["targets"]) == {"depth"}
    assert sample["image"].shape == (3, 4, 4)
    assert sample["targets"]["depth"]["inverse_depth"].dtype == torch.float32
    assert float(sample["targets"]["depth"]["inverse_depth"][0, 0]) == 0
    assert not bool(sample["targets"]["depth"]["valid_mask"][0, 0])
    boxes = OmniDataset(fx.output, tasks=("boxes", "pose"))
    assert boxes[1]["targets"]["instances"]["boxes"].shape == (0, 4)
    assert boxes[1]["targets"]["pose"]["keypoints"].shape == (0, 17, 3)
    with pytest.raises(ValueError):
        OmniDataset(fx.output, split="valid", horizontal_flip=0.5)
    with pytest.raises(ValueError):
        DepthDataset(fx.output, "valid", horizontal_flip=0.5)
    with pytest.raises(ValueError):
        OmniDataset(fx.output, tasks=("unknown",))


@requires_pycocotools
def test_resize_flip_and_worker_loading(fx: CollectionFixture) -> None:
    _prepare(fx)
    tasks = ("boxes", "masks", "pose", "depth")
    normal = OmniDataset(fx.output, tasks=tasks, image_size=(12, 16))
    flipped = OmniDataset(fx.output, tasks=tasks, image_size=(12, 16), horizontal_flip=1)
    a, b = normal[0], flipped[0]
    torch.testing.assert_close(b["image"], a["image"].flip(-1))
    torch.testing.assert_close(a["targets"]["instances"]["boxes"], torch.tensor([[2.0, 2.0, 8.0, 10.0]]))
    torch.testing.assert_close(b["targets"]["instances"]["boxes"], torch.tensor([[8.0, 2.0, 14.0, 10.0]]))
    for key in ("inverse_depth", "valid_mask"):
        torch.testing.assert_close(b["targets"]["depth"][key], a["targets"]["depth"][key].flip(-1))
    torch.testing.assert_close(b["targets"]["instances"]["masks"], a["targets"]["instances"]["masks"].flip(-1))
    torch.testing.assert_close(b["targets"]["pose"]["keypoints"][0, 1], torch.tensor([10.0, 4.0, 1.0]))
    torch.testing.assert_close(b["targets"]["pose"]["keypoints"][0, 2], torch.tensor([12.0, 4.0, 2.0]))
    assert bool((b["targets"]["pose"]["keypoints"][0, 0] == 0).all())
    assert normal[1]["targets"]["instances"]["masks"].shape == (0, 12, 16)
    # A dataset containing masks must remain pickleable under spawn workers.
    restored = pickle.loads(pickle.dumps(flipped))
    torch.testing.assert_close(restored[0]["image"], b["image"])
    loader = DataLoader(
        flipped, batch_size=2, num_workers=1, multiprocessing_context="spawn", collate_fn=OmniDataset.collate_fn
    )
    batch = next(iter(loader))
    assert len(batch) == 2
    torch.testing.assert_close(batch[0]["image"], b["image"])


@requires_pycocotools
def test_compressed_and_uncompressed_rle(fx: CollectionFixture) -> None:
    from pycocotools import mask as mask_api

    expected = np.zeros((6, 8), dtype=np.uint8)
    expected[1:5, 1:4] = 1
    compressed = mask_api.encode(np.asfortranarray(expected))
    compressed["counts"] = compressed["counts"].decode("ascii")
    counts = []
    previous, run = 0, 0
    for value in expected.ravel(order="F"):
        if value != previous:
            counts.append(run)
            run, previous = 0, int(value)
        run += 1
    counts.append(run)
    uncompressed = {"size": [6, 8], "counts": counts}
    for name, segmentation in (("compressed", compressed), ("uncompressed", uncompressed)):
        path = fx.root / fx.manifests["train"]["annotations"][0]["path"]
        document = json.loads(path.read_text())
        document["annotations"][0]["segmentation"] = segmentation
        write_json(path, document)
        fx.manifests["train"]["annotations"][0] = manifest_asset_record(fx.root, path)
        write_json(fx.paths["train"], fx.manifests["train"])
        _prepare(fx, name=name)
        sample = OmniDataset(fx.root / f"datasets/depth/{name}", tasks=("masks",))[0]
        torch.testing.assert_close(sample["targets"]["instances"]["masks"][0], torch.from_numpy(expected).bool())
        assert bool(sample["targets"]["instances"]["valid_masks"][0])


def test_low_depth_coverage_retained_and_unsafe_path_rejected(fx: CollectionFixture) -> None:
    row = fx.depth["samples"][0]
    path = fx.root / row["assets"][1]["path"]
    with np.load(path, allow_pickle=False) as arrays:
        contents = {key: arrays[key] for key in arrays.files}
    contents["valid_mask"][:] = False
    contents["valid_mask"][1, 1] = True
    contents["inverse_depth"][~contents["valid_mask"]] = 0
    np.savez(path, **contents)
    row["valid_fraction"] = 1 / 16
    row["assets"][1] = {**manifest_asset_record(fx.root, path), "role": "pseudo_inverse_depth"}
    write_json(fx.paths["depth"], fx.depth)
    _prepare(fx)
    report = json.loads((fx.output / "report.json").read_text())
    assert report["partitions"]["train"]["images"] == 2
    assert len(report["partitions"]["train"]["depth_valid_fraction_below_0_1"]) == 1
    row["assets"][1]["path"] = "../outside.npz"
    write_json(fx.paths["depth"], fx.depth)
    with pytest.raises(ValueError):
        prepare_collection(_config(fx, name="unsafe"))


def _set_val_role(f: CollectionFixture) -> None:
    """Mark the validation manifest as a benchmark so the collection must refuse it."""
    f.manifests["val"]["role"] = "eval"
    write_json(f.paths["val"], f.manifests["val"])


def _drop_depth_label(f: CollectionFixture) -> None:
    """Remove one depth sample so a training image has no label."""
    f.depth["samples"].pop()
    write_json(f.paths["depth"], f.depth)


def _duplicate_depth_sample(f: CollectionFixture) -> None:
    """Repeat a depth sample so one image has two labels."""
    f.depth["samples"].append(copy.deepcopy(f.depth["samples"][0]))
    write_json(f.paths["depth"], f.depth)


def _wrong_geometry(f: CollectionFixture) -> None:
    """Give a depth sample an original size that disagrees with its image."""
    f.depth["samples"][0]["original_wh"] = [7, 6]
    write_json(f.paths["depth"], f.depth)


def _leak_val_image(f: CollectionFixture) -> None:
    """Copy a training image's bytes into the validation split under a new key."""
    source = f.root / f.manifests["train"]["samples"][0]["assets"][0]["path"]
    sample = f.manifests["val"]["samples"][0]
    target = f.root / sample["assets"][0]["path"]
    target.write_bytes(source.read_bytes())
    leaked = manifest_asset_record(f.root, target)
    sample["assets"] = [leaked]
    write_json(f.paths["val"], f.manifests["val"])
    f.depth["samples"][-1]["image"] = leaked
    write_json(f.paths["depth"], f.depth)


@pytest.mark.parametrize(
    "mutate",
    [_set_val_role, _drop_depth_label, _duplicate_depth_sample, _wrong_geometry, _leak_val_image],
    ids=["benchmark-role", "missing-label", "duplicate-depth", "wrong-geometry", "image-byte-leak"],
)
def test_rejected_manifest_edits_publish_nothing(
    fx: CollectionFixture, mutate: Callable[[CollectionFixture], None]
) -> None:
    mutate(fx)
    with pytest.raises(ValueError):
        prepare_collection(_config(fx))
    assert not fx.output.exists()


def test_reject_changed_assets_and_pose_identity(fx: CollectionFixture) -> None:
    path = fx.root / fx.manifests["train"]["annotations"][1]["path"]
    document = json.loads(path.read_text())
    document["annotations"][0]["bbox"][0] += 1
    write_json(path, document)
    with pytest.raises(ValueError):  # Checksum mismatch.
        prepare_collection(_config(fx))
    fx.manifests["train"]["annotations"][1] = manifest_asset_record(fx.root, path)
    write_json(fx.paths["train"], fx.manifests["train"])
    with pytest.raises(ValueError):  # Checksum now valid, identity is not.
        prepare_collection(_config(fx))


def test_depth_verification_rejects_duplicate_rgb_across_splits(fx: CollectionFixture) -> None:
    from omni.depth.training.build import build_datasets, verify_datasets

    _prepare(fx)
    train, val = build_datasets(fx.output, image_size=8)
    val.rows[0]["image"] = copy.deepcopy(train.rows[0]["image"])
    with pytest.raises(ValueError, match="overlap"):
        verify_datasets(train, val)


def test_exact_duplicate_train_image_needs_dedupe_and_is_recorded(fx: CollectionFixture) -> None:
    # Appended last but lowest id: the kept representative must follow image-key
    # order, not manifest order.
    add_duplicate_train_sample(fx.root, fx.paths["train"], fx.paths["depth"], new_id=0)
    with pytest.raises(ValueError, match="Duplicate RGB bytes"):
        prepare_collection(_config(fx))
    assert not fx.output.exists()
    _prepare(fx, dedupe_exact=True)
    metadata = json.loads((fx.output / "dataset.json").read_text())
    assert metadata["counts"] == {"train": 2, "valid": 1}
    assert metadata["split_recipe"]["dedupe_exact"]
    report = json.loads((fx.output / "report.json").read_text())
    assert report["exact_duplicates"]["count"] == 1
    assert [(item["kept"], item["dropped"]) for item in report["exact_duplicates"]["listed"]] == [
        ("coco2017:train2017/000000000000.png", "coco2017:train2017/000000000001.png"),
    ]
    assert report["unused_depth_labels"] == 1
    assert any("byte-identical" in warning for warning in report["warnings"])
    coco = json.loads((fx.output / "train/_annotations.coco.json").read_text())
    assert sorted(image["id"] for image in coco["images"]) == [0, 2]
    assert "Exact duplicates" in (fx.output / "DATACARD.md").read_text()


def test_prepare_dry_run_matches_the_dedupe_decision(fx: CollectionFixture) -> None:
    add_duplicate_train_sample(fx.root, fx.paths["train"], fx.paths["depth"], new_id=0)
    command = [
        "data", "prepare", "depth", "--root", str(fx.root), "--name", "dedupe-preflight",
        "--train-selection", "coco/train", "--val-selection", "coco/val",
        "--auto-label", "--label-size", "4", "--process-res", "28", "--dry-run",
    ]
    assert main(command) == 1
    assert main([*command, "--dedupe-exact"]) == 0
    assert not (fx.root / "datasets/depth/dedupe-preflight").exists()


def test_prepare_dry_run_reject_existing_and_verify(fx: CollectionFixture) -> None:
    before = {p.relative_to(fx.root): p.read_bytes() for p in fx.root.rglob("*") if p.is_file()}
    assert prepare_collection(_config(fx, dry_run=True)) == 0
    assert not (fx.root / "datasets").exists()
    _prepare(fx)
    assert json.loads((fx.output / "dataset.json").read_text())["counts"] == {"train": 2, "valid": 1}
    rows = _read_jsonl(fx.output / "train/depth.jsonl")
    assert rows[1]["targets"]["instances"]["state"] == "annotated_empty"
    assert rows[1]["targets"]["pose"]["state"] == "no_labeled_keypoints"
    mtimes = {p: p.stat().st_mtime_ns for p in fx.output.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="exists"):
        prepare_collection(_config(fx))
    assert mtimes == {p: p.stat().st_mtime_ns for p in fx.output.rglob("*") if p.is_file()}
    for relative, payload in before.items():
        assert (fx.root / relative).read_bytes() == payload
    assert main(["data", "verify", "--root", str(fx.root)]) == 0
    (fx.output / "train/depth.jsonl").write_text("modified")
    with pytest.raises(ValueError):
        OmniDataset(fx.output)
    assert main(["data", "verify", "--root", str(fx.root)]) == 1


def test_reproducible_flips_and_portable_paths(fx: CollectionFixture) -> None:
    _prepare(fx)
    a = OmniDataset(fx.output, horizontal_flip=0.5, seed=7)
    b = OmniDataset(fx.output, horizontal_flip=0.5, seed=7)
    for epoch in range(5):
        a.set_epoch(epoch)
        b.set_epoch(epoch)
        assert a[0]["geometry"] == b[0]["geometry"]
    relocated = fx.root.parent / (fx.root.name + "-moved")
    fx.root.rename(relocated)
    try:
        moved = OmniDataset(relocated / "datasets/depth/fixture", split="valid", tasks=("depth",))
        assert len(moved) == 1
        assert moved[0]["image"].shape == (3, 6, 8)
    finally:
        relocated.rename(fx.root)


def test_pinned_held_out_bundle_stays_out_of_training(fx: CollectionFixture) -> None:
    from omni.data.depth.pseudo_labels import LabelConfig, generate_labels

    image_path = fx.root / "raw/da2k/528f83c/image.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (8, 6), (7, 18, 29)).save(image_path)
    path = fx.root / "selections/da2k/da2k-test-eval/manifest.json"
    annotations = path.with_name("annotations.json")
    image_id = "images/outdoor/image.png"
    write_json(annotations, {image_id: [{"point1": [0, 0], "point2": [5, 7], "closer_point": "point1"}]})
    benchmark = {
        "schema": 1,
        "dataset": "da2k",
        "version": "fixture",
        "status": "complete",
        "split": "test",
        "role": "eval",
        "samples": [
            {
                "id": image_id,
                "image_key": f"da2k:{image_id}",
                "status": "complete",
                "assets": [{**manifest_asset_record(fx.root, image_path), "role": "rgb"}],
            }
        ],
        "sources": [],
        "annotations": [manifest_asset_record(fx.root, annotations)],
    }
    write_json(path, benchmark)
    label_config = LabelConfig(
        root=fx.root, name="pinned", manifests=(fx.paths["train"], fx.paths["val"]), label_size=4, process_res=28,
    )
    with _fake_labelling():
        assert generate_labels(label_config) == 0
    label_manifest = json.loads((fx.root / "labels/depth/pinned/manifest.json").read_text())
    assert f"da2k:{image_id}" not in {row["image_key"] for row in label_manifest["samples"]}
    command = [
        "data", "prepare", "depth", "--root", str(fx.root), "--name", "fixture",
        "--train-selection", str(fx.paths["train"]), "--val-selection", str(fx.paths["val"]),
        "--label-set", "pinned", "--eval-selection", str(path),
    ]
    assert main(command) == 0
    bundle = json.loads((fx.output / "evaluation.json").read_text())
    assert bundle["role"] == "eval"
    assert bundle["benchmarks"]["da2k"]["images"] == 1
    assert not bundle["benchmarks"]["da2k"]["full_benchmark"]
    assert len(OmniDataset(fx.output, tasks=("depth",))) == 2
    with patch(
        "omni.depth.eval.predictors.load_predictor", side_effect=AssertionError("No model during dry-run")
    ):
        assert main([
            "eval", "depth", "--root", str(fx.root), "--collection", str(fx.output),
            "--benchmarks", "da2k", "--model", "da3", "--output", str(fx.root / "results"), "--dry-run",
        ]) == 0
    assert main(["data", "verify", "--root", str(fx.root)]) == 0
    # A renamed copy of a training image must not become a hidden held-out example.
    image_path.write_bytes((fx.root / fx.manifests["train"]["samples"][0]["assets"][0]["path"]).read_bytes())
    benchmark["samples"][0]["assets"] = [{**manifest_asset_record(fx.root, image_path), "role": "rgb"}]
    write_json(path, benchmark)
    assert main([*command, "--name", "leaked"]) == 1


if __name__ == "__main__":
    pytest.main([__file__])
