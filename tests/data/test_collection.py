"""CPU-only collection/loader regression tests; no downloads or model weights."""

from __future__ import annotations

import copy
import importlib.util
import json
import pickle
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from factories import (
    add_duplicate_train_sample,
    add_openimages,
    make_collection_root,
    manifest_asset_record,
    write_json,
)
from PIL import Image
from torch.utils.data import DataLoader

from omni import main
from omni.core.storage import json_bytes
from omni.data.collection import CollectionConfig, prepare_collection
from omni.data.teacher import PreparedImage
from omni.depth.training.dataset import OmniDataset


class FakeTeacher:
    """Constant fully valid teacher used by auto-label tests."""

    def __init__(self, device: object, precision: str) -> None:
        self.provenance = {"model": "fixture", "license": "Apache-2.0"}

    def predict(self, batch: list[object], label_size: int, sky_threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ones for inverse depth and an all-true validity mask."""
        del sky_threshold
        shape = (len(batch), label_size, label_size)
        return torch.ones(shape), torch.ones(shape, dtype=torch.bool)


def fake_prepare(row: dict[str, object], root: Path, resolution: int) -> PreparedImage:
    """Prepare a label row without decoding a real image."""
    del root, resolution
    return PreparedImage(row=row, tensor=torch.zeros(3, 28, 28), original_wh=(8, 6))


class CollectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-collection-")
        self.addCleanup(self.temporary.cleanup)
        fixture = make_collection_root(Path(self.temporary.name))
        self.root = fixture.root
        self.manifests = fixture.manifests
        self.paths = fixture.paths
        self.depth = fixture.depth
        self.output = fixture.output
        self.config = CollectionConfig(
            root=self.root,
            name="fixture",
            train_manifest=self.paths["train"],
            val_manifest=self.paths["val"],
            depth_manifest=self.paths["depth"],
        )

    def prepare(self) -> None:
        self.assertEqual(prepare_collection(self.config), 0)

    def test_published_records_match_the_integrity_receipt(self) -> None:
        """``dataset.json`` quotes the digest and size the receipt recorded."""
        self.prepare()
        dataset = json.loads((self.output / "dataset.json").read_text())
        receipt = json.loads((self.output / "_omni_assets.json").read_text())["files"]
        records = list(dataset["files"].values()) + list(dataset["annotation_sets"].values())
        self.assertTrue(records)
        for record in records:
            self.assertEqual(receipt[record["path"]]["sha256"], record["sha256"])
            self.assertEqual(receipt[record["path"]]["bytes"], record["bytes"])

    def test_streamed_annotations_match_the_canonical_encoder(self) -> None:
        """A streamed annotation document equals what ``json_bytes`` would produce."""
        self.prepare()
        documents = sorted((self.output / "train").glob("*.coco.json"))
        self.assertTrue(documents)
        for path in documents:
            published = path.read_bytes()
            self.assertEqual(published, json_bytes(json.loads(published)))

    def test_published_index_has_one_line_per_row(self) -> None:
        """The index is streamed row by row with the final dataset-relative paths."""
        self.prepare()
        lines = (self.output / "train/depth.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 2)
        for line in lines:
            row = json.loads(line)
            self.assertEqual(row["partition"], "train")
            self.assertTrue(row["image"]["path"].startswith("train/"))
            self.assertTrue(row["targets"]["depth"]["asset"]["path"].startswith("train/depth/"))

    def test_extra_partition_trains_beyond_coco(self) -> None:
        from omni.data.pseudo_labels import LabelConfig, generate_labels
        from omni.depth.training.build import build_datasets, verify_datasets

        extra = add_openimages(self.root, self.paths["depth"])
        self.assertEqual(generate_labels(LabelConfig(root=self.root, manifests=(extra,), dry_run=True)), 0)
        self.assertEqual(prepare_collection(replace(self.config, extra_manifests=(extra,))), 0)
        collection = json.loads((self.output / "dataset.json").read_text())
        self.assertEqual(collection["counts"]["train"], 4)
        rows = [json.loads(line) for line in (self.output / "train/depth.jsonl").read_text().splitlines()]
        extra_rows = [row for row in rows if row["source"]["dataset"] == "openimages"]
        self.assertEqual(len(extra_rows), 2)
        self.assertTrue(all(row["partition"] == "train" for row in extra_rows))
        self.assertTrue(all(set(row["targets"]) == {"depth"} for row in extra_rows))
        coco = json.loads((self.output / "train/_annotations.coco.json").read_text())
        self.assertEqual(len(coco["images"]), 2)
        train, val = build_datasets(self.output, image_size=8, horizontal_flip=1.0, seed=3)
        self.assertEqual((len(train), len(val)), (4, 1))
        self.assertEqual(verify_datasets(train, val)["train"]["images"], 4)

    def test_depth_training_dataset_and_preparation_api(self) -> None:
        from omni.data.pseudo_labels import LabelConfig, generate_labels
        from omni.depth.training.build import build_datasets, verify_datasets

        labels = LabelConfig(root=self.root, manifests=(self.paths["train"], self.paths["val"]), dry_run=True)
        self.assertEqual(generate_labels(labels), 0)
        with self.assertRaises(ValueError):
            generate_labels(LabelConfig(root=self.root, manifests=(), dry_run=True))
        config = CollectionConfig(
            root=self.root,
            name="fixture",
            train_manifest=self.paths["train"],
            val_manifest=self.paths["val"],
            depth_manifest=self.paths["depth"],
        )
        self.assertEqual(prepare_collection(replace(config, dry_run=True)), 0)
        self.assertFalse(self.output.exists())
        self.assertEqual(prepare_collection(config), 0)
        train, val = build_datasets(self.output, image_size=8, horizontal_flip=1.0, seed=3)
        self.assertEqual((len(train), len(val)), (2, 1))
        self.assertEqual(train.tasks, frozenset({"depth"}))
        self.assertTrue(train[0]["geometry"]["horizontal_flip"])
        self.assertFalse(val[0]["geometry"]["horizontal_flip"])
        self.assertEqual(tuple(train[0]["targets"]["depth"]["inverse_depth"].shape), (8, 8))
        report = verify_datasets(train, val)
        self.assertEqual(report["train"]["images"], 2)
        self.assertEqual(report["val"]["images"], 1)
        asset = train.rows[0]["targets"]["depth"]["asset"]
        (self.output / asset["path"]).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            verify_datasets(train, val)

    def test_prepare_resolves_a_named_label_set(self) -> None:
        labels = self.root / "labels/depth/fixture"
        labels.mkdir(parents=True, exist_ok=True)
        (labels / "manifest.json").write_text(self.paths["depth"].read_text())
        config = CollectionConfig(
            root=self.root,
            name="named",
            train_manifest=self.paths["train"],
            val_manifest=self.paths["val"],
            label_set="fixture",
        )
        self.assertEqual(prepare_collection(config), 0)
        self.assertTrue((self.root / "datasets/depth/named/dataset.json").is_file())

    def test_auto_label_prepare_builds_and_reuses_a_complete_label_set(self) -> None:
        from omni.data.label_config import LabelConfig
        from omni.data.prepare import prepare_depth

        command = [
            "data", "prepare", "depth", "--root", str(self.root), "--name", "auto",
            "--train-selection", str(self.paths["train"]),
            "--val-selection", str(self.paths["val"]),
            "--auto-label", "--label-size", "4", "--process-res", "28",
        ]
        with (
            patch("omni.data.label_session.Teacher", FakeTeacher),
            patch("omni.data.label_session._prepare_row", fake_prepare),
        ):
            self.assertEqual(main(command), 0)
        output = self.root / "datasets/depth/auto"
        labels = self.root / "labels/depth/auto"
        self.assertTrue((output / "dataset.json").is_file())
        self.assertTrue((labels / "manifest.json").is_file())
        self.assertTrue((labels / "recipe.json").is_file())
        self.assertEqual(json.loads((labels / "manifest.json").read_text())["status"], "complete")
        cache_before = {path.name: path.read_bytes() for path in (labels / "manifest.json", labels / "recipe.json")}
        with patch(
            "omni.data.label_session.Teacher",
            side_effect=AssertionError("a complete label set must be reused"),
        ):
            self.assertEqual(main([
                "data", "prepare", "depth", "--root", str(self.root), "--name", "reuse",
                "--train-selection", str(self.paths["train"]), "--val-selection", str(self.paths["val"]),
                "--label-set", "auto",
            ]), 0)
            config = replace(self.config, name="auto-reuse", depth_manifest=None, label_set="auto")
            options = LabelConfig(root=self.root, manifests=(), label_size=4, process_res=28)
            self.assertEqual(prepare_depth(config, auto_label=True, label_options=options), 0)
            with self.assertRaisesRegex(ValueError, "stale"):
                prepare_depth(
                    replace(config, name="stale"), auto_label=True,
                    label_options=replace(options, sky_threshold=0.4),
                )
        self.assertEqual(cache_before, {path.name: path.read_bytes() for path in (
            labels / "manifest.json", labels / "recipe.json"
        )})
        self.assertTrue((self.root / "datasets/depth/reuse/dataset.json").is_file())
        self.assertTrue((self.root / "datasets/depth/auto-reuse/dataset.json").is_file())
        self.assertFalse((self.root / "datasets/depth/stale").exists())

    def test_depth_dataset_rejects_validation_augmentation(self) -> None:
        from omni.depth.training.build import DepthDataset

        self.prepare()
        with self.assertRaises(ValueError):
            DepthDataset(self.output, "valid", horizontal_flip=0.5)

    def test_depth_verification_rejects_duplicate_rgb_across_splits(self) -> None:
        from omni.depth.training.build import build_datasets, verify_datasets

        self.prepare()
        train, val = build_datasets(self.output, image_size=8)
        val.rows[0]["image"] = copy.deepcopy(train.rows[0]["image"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            verify_datasets(train, val)

    def test_exact_duplicate_train_image_needs_dedupe_and_is_recorded(self) -> None:
        # Appended last but lowest id: the kept representative must follow image-key
        # order, not manifest order.
        add_duplicate_train_sample(self.root, self.paths["train"], self.paths["depth"], new_id=0)
        with self.assertRaisesRegex(ValueError, "Duplicate RGB bytes"):
            prepare_collection(self.config)
        self.assertFalse(self.output.exists())
        self.assertEqual(prepare_collection(replace(self.config, dedupe_exact=True)), 0)
        metadata = json.loads((self.output / "dataset.json").read_text())
        self.assertEqual(metadata["counts"], {"train": 2, "valid": 1})
        self.assertTrue(metadata["split_recipe"]["dedupe_exact"])
        report = json.loads((self.output / "report.json").read_text())
        self.assertEqual(report["exact_duplicates"]["count"], 1)
        self.assertEqual(
            [(item["kept"], item["dropped"]) for item in report["exact_duplicates"]["listed"]],
            [
                ("coco2017:train2017/000000000000.png", "coco2017:train2017/000000000001.png"),
            ],
        )
        self.assertEqual(report["unused_depth_labels"], 1)
        self.assertTrue(any("byte-identical" in warning for warning in report["warnings"]))
        coco = json.loads((self.output / "train/_annotations.coco.json").read_text())
        self.assertEqual(sorted(image["id"] for image in coco["images"]), [0, 2])
        self.assertIn("Exact duplicates", (self.output / "DATACARD.md").read_text())

    def test_prepare_dry_run_matches_the_dedupe_decision(self) -> None:
        add_duplicate_train_sample(self.root, self.paths["train"], self.paths["depth"], new_id=0)
        command = [
            "data", "prepare", "depth", "--root", str(self.root), "--name", "dedupe-preflight",
            "--train-selection", "coco/train", "--val-selection", "coco/val",
            "--auto-label", "--label-size", "4", "--process-res", "28", "--dry-run",
        ]
        self.assertEqual(main(command), 1)
        self.assertEqual(main([*command, "--dedupe-exact"]), 0)
        self.assertFalse((self.root / "datasets/depth/dedupe-preflight").exists())

    def test_prepare_dry_run_reject_existing_and_verify(self) -> None:
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(prepare_collection(replace(self.config, dry_run=True)), 0)
        self.assertFalse((self.root / "datasets").exists())
        self.prepare()
        metadata = json.loads((self.output / "dataset.json").read_text())
        self.assertEqual(metadata["counts"], {"train": 2, "valid": 1})
        rows = [json.loads(line) for line in (self.output / "train/depth.jsonl").read_text().splitlines()]
        self.assertEqual(rows[1]["targets"]["instances"]["state"], "annotated_empty")
        self.assertEqual(rows[1]["targets"]["pose"]["state"], "no_labeled_keypoints")
        mtimes = {p: p.stat().st_mtime_ns for p in self.output.rglob("*") if p.is_file()}
        with self.assertRaisesRegex(ValueError, "exists"):
            prepare_collection(self.config)
        self.assertEqual(mtimes, {p: p.stat().st_mtime_ns for p in self.output.rglob("*") if p.is_file()})
        for relative, payload in before.items():
            self.assertEqual((self.root / relative).read_bytes(), payload)
        self.assertEqual(main(["data", "verify", "--root", str(self.root)]), 0)
        (self.output / "train/depth.jsonl").write_text("modified")
        with self.assertRaises(ValueError):
            OmniDataset(self.output)
        self.assertEqual(main(["data", "verify", "--root", str(self.root)]), 1)

    def test_task_routing_and_empty_targets(self) -> None:
        self.prepare()
        depth = OmniDataset(self.output, tasks=("depth",), image_size=4)
        self.assertEqual(depth.annotations, {})
        sample = depth[0]
        self.assertEqual(set(sample["targets"]), {"depth"})
        self.assertEqual(sample["image"].shape, (3, 4, 4))
        self.assertEqual(sample["targets"]["depth"]["inverse_depth"].dtype, torch.float32)
        self.assertEqual(float(sample["targets"]["depth"]["inverse_depth"][0, 0]), 0)
        self.assertFalse(bool(sample["targets"]["depth"]["valid_mask"][0, 0]))
        boxes = OmniDataset(self.output, tasks=("boxes", "pose"))
        self.assertEqual(boxes[1]["targets"]["instances"]["boxes"].shape, (0, 4))
        self.assertEqual(boxes[1]["targets"]["pose"]["keypoints"].shape, (0, 17, 3))
        with self.assertRaises(ValueError):
            OmniDataset(self.output, split="valid", horizontal_flip=0.5)
        with self.assertRaises(ValueError):
            OmniDataset(self.output, tasks=("unknown",))

    @unittest.skipUnless(importlib.util.find_spec("pycocotools"), "optional pycocotools not installed")
    def test_resize_flip_and_worker_loading(self) -> None:
        self.prepare()
        tasks = ("boxes", "masks", "pose", "depth")
        normal = OmniDataset(self.output, tasks=tasks, image_size=(12, 16))
        flipped = OmniDataset(self.output, tasks=tasks, image_size=(12, 16), horizontal_flip=1)
        a, b = normal[0], flipped[0]
        torch.testing.assert_close(b["image"], a["image"].flip(-1))
        torch.testing.assert_close(a["targets"]["instances"]["boxes"], torch.tensor([[2.0, 2.0, 8.0, 10.0]]))
        torch.testing.assert_close(b["targets"]["instances"]["boxes"], torch.tensor([[8.0, 2.0, 14.0, 10.0]]))
        for key in ("inverse_depth", "valid_mask"):
            torch.testing.assert_close(b["targets"]["depth"][key], a["targets"]["depth"][key].flip(-1))
        torch.testing.assert_close(b["targets"]["instances"]["masks"], a["targets"]["instances"]["masks"].flip(-1))
        torch.testing.assert_close(b["targets"]["pose"]["keypoints"][0, 1], torch.tensor([10.0, 4.0, 1.0]))
        torch.testing.assert_close(b["targets"]["pose"]["keypoints"][0, 2], torch.tensor([12.0, 4.0, 2.0]))
        self.assertTrue(bool((b["targets"]["pose"]["keypoints"][0, 0] == 0).all()))
        self.assertEqual(normal[1]["targets"]["instances"]["masks"].shape, (0, 12, 16))
        # A dataset containing masks must remain pickleable under spawn workers.
        restored = pickle.loads(pickle.dumps(flipped))
        torch.testing.assert_close(restored[0]["image"], b["image"])
        loader = DataLoader(
            flipped, batch_size=2, num_workers=1, multiprocessing_context="spawn", collate_fn=OmniDataset.collate_fn
        )
        batch = next(iter(loader))
        self.assertEqual(len(batch), 2)
        torch.testing.assert_close(batch[0]["image"], b["image"])

    @unittest.skipUnless(importlib.util.find_spec("pycocotools"), "optional pycocotools not installed")
    def test_compressed_and_uncompressed_rle(self) -> None:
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
            path = self.root / self.manifests["train"]["annotations"][0]["path"]
            document = json.loads(path.read_text())
            document["annotations"][0]["segmentation"] = segmentation
            write_json(path, document)
            self.manifests["train"]["annotations"][0] = manifest_asset_record(self.root, path)
            write_json(self.paths["train"], self.manifests["train"])
            self.assertEqual(prepare_collection(replace(self.config, name=name)), 0)
            dataset = OmniDataset(self.root / f"datasets/depth/{name}", tasks=("masks",))
            sample = dataset[0]
            torch.testing.assert_close(sample["targets"]["instances"]["masks"][0], torch.from_numpy(expected).bool())
            self.assertTrue(bool(sample["targets"]["instances"]["valid_masks"][0]))

    def test_low_depth_coverage_retained_and_unsafe_path_rejected(self) -> None:
        row = self.depth["samples"][0]
        path = self.root / row["assets"][1]["path"]
        with np.load(path, allow_pickle=False) as arrays:
            contents = {key: arrays[key] for key in arrays.files}
        contents["valid_mask"][:] = False
        contents["valid_mask"][1, 1] = True
        contents["inverse_depth"][~contents["valid_mask"]] = 0
        np.savez(path, **contents)
        row["valid_fraction"] = 1 / 16
        row["assets"][1] = {**manifest_asset_record(self.root, path), "role": "pseudo_inverse_depth"}
        write_json(self.paths["depth"], self.depth)
        self.prepare()
        report = json.loads((self.output / "report.json").read_text())
        self.assertEqual(report["partitions"]["train"]["images"], 2)
        self.assertEqual(len(report["partitions"]["train"]["depth_valid_fraction_below_0_1"]), 1)
        row["assets"][1]["path"] = "../outside.npz"
        write_json(self.paths["depth"], self.depth)
        with self.assertRaises(ValueError):
            prepare_collection(replace(self.config, name="unsafe"))

    def test_reject_benchmark_and_missing_label(self) -> None:
        manifest = self.manifests["val"]
        manifest["role"] = "eval"
        write_json(self.paths["val"], manifest)
        with self.assertRaises(ValueError):
            prepare_collection(self.config)
        manifest["role"] = "dev"
        write_json(self.paths["val"], manifest)
        self.depth["samples"].pop()
        write_json(self.paths["depth"], self.depth)
        with self.assertRaises(ValueError):
            prepare_collection(self.config)
        self.assertFalse(self.output.exists())

    def test_reject_duplicate_depth_and_wrong_geometry(self) -> None:
        self.depth["samples"].append(copy.deepcopy(self.depth["samples"][0]))
        write_json(self.paths["depth"], self.depth)
        with self.assertRaises(ValueError):
            prepare_collection(self.config)
        self.depth["samples"].pop()
        self.depth["samples"][0]["original_wh"] = [7, 6]
        write_json(self.paths["depth"], self.depth)
        with self.assertRaises(ValueError):
            prepare_collection(self.config)

    def test_reject_changed_assets_and_pose_identity(self) -> None:
        path = self.root / self.manifests["train"]["annotations"][1]["path"]
        document = json.loads(path.read_text())
        document["annotations"][0]["bbox"][0] += 1
        write_json(path, document)
        with self.assertRaises(ValueError):  # Checksum mismatch.
            prepare_collection(self.config)
        self.manifests["train"]["annotations"][1] = manifest_asset_record(self.root, path)
        write_json(self.paths["train"], self.manifests["train"])
        with self.assertRaises(ValueError):  # Checksum now valid, identity is not.
            prepare_collection(self.config)

    def test_reject_image_byte_leakage(self) -> None:
        source = self.root / self.manifests["train"]["samples"][0]["assets"][0]["path"]
        sample = self.manifests["val"]["samples"][0]
        target = self.root / sample["assets"][0]["path"]
        target.write_bytes(source.read_bytes())
        leaked = manifest_asset_record(self.root, target)
        sample["assets"] = [leaked]
        write_json(self.paths["val"], self.manifests["val"])
        self.depth["samples"][-1]["image"] = leaked
        write_json(self.paths["depth"], self.depth)
        with self.assertRaises(ValueError):
            prepare_collection(self.config)
        self.assertFalse(self.output.exists())

    def test_reproducible_flips_and_portable_paths(self) -> None:
        self.prepare()
        a = OmniDataset(self.output, horizontal_flip=0.5, seed=7)
        b = OmniDataset(self.output, horizontal_flip=0.5, seed=7)
        for epoch in range(5):
            a.set_epoch(epoch)
            b.set_epoch(epoch)
            self.assertEqual(a[0]["geometry"], b[0]["geometry"])
        relocated = self.root.parent / (self.root.name + "-moved")
        self.root.rename(relocated)
        try:
            moved = OmniDataset(relocated / "datasets/depth/fixture", split="valid", tasks=("depth",))
            self.assertEqual(len(moved), 1)
            self.assertEqual(moved[0]["image"].shape, (3, 6, 8))
        finally:
            relocated.rename(self.root)

    def test_pinned_held_out_bundle_stays_out_of_training(self) -> None:
        from omni.data.pseudo_labels import LabelConfig, generate_labels

        image_path = self.root / "raw/da2k/528f83c/image.png"
        image_path.parent.mkdir(parents=True)
        Image.new("RGB", (8, 6), (7, 18, 29)).save(image_path)
        path = self.root / "selections/da2k/da2k-test-eval/manifest.json"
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
                    "assets": [{**manifest_asset_record(self.root, image_path), "role": "rgb"}],
                }
            ],
            "sources": [],
            "annotations": [manifest_asset_record(self.root, annotations)],
        }
        write_json(path, benchmark)
        label_config = LabelConfig(
            root=self.root, name="pinned", manifests=(self.paths["train"], self.paths["val"]),
            label_size=4, process_res=28,
        )
        with (
            patch("omni.data.label_session.Teacher", FakeTeacher),
            patch("omni.data.label_session._prepare_row", fake_prepare),
        ):
            self.assertEqual(generate_labels(label_config), 0)
        label_manifest = json.loads((self.root / "labels/depth/pinned/manifest.json").read_text())
        self.assertNotIn(f"da2k:{image_id}", {row["image_key"] for row in label_manifest["samples"]})
        command = [
            "data", "prepare", "depth", "--root", str(self.root), "--name", "fixture",
            "--train-selection", str(self.paths["train"]), "--val-selection", str(self.paths["val"]),
            "--label-set", "pinned", "--eval-selection", str(path),
        ]
        self.assertEqual(main(command), 0)
        bundle = json.loads((self.output / "evaluation.json").read_text())
        self.assertEqual(bundle["role"], "eval")
        self.assertEqual(bundle["benchmarks"]["da2k"]["images"], 1)
        self.assertFalse(bundle["benchmarks"]["da2k"]["full_benchmark"])
        self.assertEqual(len(OmniDataset(self.output, tasks=("depth",))), 2)
        with patch(
            "omni.depth.eval.predictors.load_predictor", side_effect=AssertionError("No model during dry-run")
        ):
            self.assertEqual(
                main(
                    [
                        "eval",
                        "depth",
                        "--root",
                        str(self.root),
                        "--collection",
                        str(self.output),
                        "--benchmarks",
                        "da2k",
                        "--model",
                        "da3",
                        "--output",
                        str(self.root / "results"),
                        "--dry-run",
                    ]
                ),
                0,
            )
        self.assertEqual(main(["data", "verify", "--root", str(self.root)]), 0)
        # A renamed copy of a training image must not become a hidden held-out example.
        image_path.write_bytes((self.root / self.manifests["train"]["samples"][0]["assets"][0]["path"]).read_bytes())
        benchmark["samples"][0]["assets"] = [{**manifest_asset_record(self.root, image_path), "role": "rgb"}]
        write_json(path, benchmark)
        self.assertEqual(main([*command, "--name", "leaked"]), 1)


if __name__ == "__main__":
    unittest.main()
