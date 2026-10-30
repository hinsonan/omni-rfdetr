"""CPU-only collection/loader regression tests; no downloads or model weights."""

from __future__ import annotations

import copy
import importlib.util
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from omni import main
from omni.depth_training.generate_data import download as dl
from omni.depth_training.multitask_dataset import OmniDataset

JOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


class CollectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-collection-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manifests: dict[str, Any] = {}
        self.paths: dict[str, Path] = {}
        self.depth: dict[str, Any] = {
            "schema": 1,
            "kind": "depth-pseudo-labels",
            "status": "complete",
            "samples": [],
            "sources": [],
            "annotations": [],
            "recipe": {"teacher": "depth-anything/DA3MONO-LARGE", "label_size": 4},
            "teacher": {"license": "Apache-2.0"},
        }
        for split, ids, role in (("train", [1, 2], "train"), ("val", [3], "dev")):
            manifest_path = self.root / f"manifests/{split}/manifest.json"
            self.paths[split] = manifest_path
            manifest: dict[str, Any] = {
                "schema": 1,
                "status": "complete",
                "dataset": "coco",
                "version": "2017",
                "split": "train",
                "role": role,
                "samples": [],
                "annotations": [],
                "sources": [],
            }
            images, annotations, poses = [], [], []
            for image_id in ids:
                image_path = self.root / f"images/coco2017/train2017/{image_id:012}.png"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                rgb = np.zeros((6, 8, 3), dtype=np.uint8)
                rgb[..., 0] = np.arange(8)[None] * 20
                rgb[..., 1] = image_id * 20
                rgb[1:5, 1:4, 2] = 255
                Image.fromarray(rgb).save(image_path)
                image = {"id": image_id, "file_name": image_path.name, "width": 8, "height": 6, "license": 4}
                asset = self.asset(image_path)
                key = f"coco2017:train2017/{image_path.name}"
                images.append(image)
                manifest["samples"].append(
                    {"id": image_id, "image_key": key, "status": "complete", "image": image, "assets": [asset]}
                )
                if image_id != 2:
                    annotation = {
                        "id": image_id * 10,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": [1, 1, 3, 4],
                        "area": 12,
                        "iscrowd": 0,
                        "segmentation": [[1, 1, 4, 1, 4, 5, 1, 5]],
                    }
                    annotations.append(annotation)
                    points = [0, 0, 0] * 17
                    points[3:9] = [2, 2, 2, 3, 2, 1]
                    poses.append({**annotation, "keypoints": points, "num_keypoints": 2})
                label_path = self.root / f"derived/depth/fixture/labels/{image_id}.npz"
                label_path.parent.mkdir(parents=True, exist_ok=True)
                inverse = np.tile(np.arange(1, 5, dtype=np.float32), (4, 1))
                valid = np.ones((4, 4), dtype=bool)
                valid[0, 0] = False
                inverse[~valid] = 0
                np.savez(
                    label_path,
                    inverse_depth=inverse,
                    valid_mask=valid,
                    original_wh=np.array([8, 6]),
                    teacher_hw=np.array([28, 42]),
                )
                self.depth["samples"].append(
                    {
                        "id": image_id,
                        "image_key": key,
                        "status": "complete",
                        "role": role,
                        "input_manifest": manifest_path.relative_to(self.root).as_posix(),
                        "image": asset,
                        "original_wh": [8, 6],
                        "teacher_hw": [28, 42],
                        "label_hw": [4, 4],
                        "valid_fraction": float(valid.mean()),
                        "assets": [
                            {**asset, "role": "rgb"},
                            {**self.asset(label_path), "role": "pseudo_inverse_depth"},
                        ],
                    }
                )
            category = {"id": 1, "name": "person", "supercategory": "person"}
            for filename, anns, categories in (
                ("annotations.json", annotations, [category]),
                ("person_keypoints.json", poses, [{**category, "keypoints": JOINTS, "skeleton": [[2, 3]]}]),
            ):
                path = manifest_path.parent / filename
                self.write_json(path, {"images": images, "annotations": anns, "categories": categories})
                manifest["annotations"].append(self.asset(path))
            self.manifests[split] = manifest
            self.write_json(manifest_path, manifest)
        self.paths["depth"] = self.root / "derived/depth/fixture/manifest.json"
        self.write_json(self.paths["depth"], self.depth)
        self.command = [
            "data",
            "prepare",
            "--root",
            str(self.root),
            "--name",
            "fixture",
            "--train-manifest",
            str(self.paths["train"]),
            "--val-manifest",
            str(self.paths["val"]),
            "--depth-manifest",
            str(self.paths["depth"]),
        ]
        self.output = self.root / "collections/fixture"

    def asset(self, path: Path) -> dict[str, Any]:
        return {
            "path": path.relative_to(self.root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": dl._hash(path),
            "source": "fixture",
        }

    @staticmethod
    def write_json(path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def prepare(self) -> None:
        self.assertEqual(main(self.command), 0)

    def test_depth_training_dataset_and_preparation_api(self) -> None:
        from omni.depth_training.dataset import build_datasets, verify_datasets
        from omni.depth_training.generate_data.api import generate_depth_labels, prepare_depth_collection

        self.assertEqual(generate_depth_labels(self.root, [self.paths["train"], self.paths["val"]], dry_run=True), 0)
        with self.assertRaises(ValueError):
            generate_depth_labels(self.root, [], dry_run=True)
        arguments = (self.root, "fixture", self.paths["train"], self.paths["val"], self.paths["depth"])
        self.assertEqual(prepare_depth_collection(*arguments, dry_run=True), 0)
        self.assertFalse(self.output.exists())
        self.assertEqual(prepare_depth_collection(*arguments), 0)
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
        (self.root / asset["path"]).write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            verify_datasets(train, val)

    def test_depth_dataset_rejects_validation_augmentation(self) -> None:
        from omni.depth_training.dataset import DepthDataset

        self.prepare()
        with self.assertRaises(ValueError):
            DepthDataset(self.output, "val", horizontal_flip=0.5)

    def test_depth_verification_rejects_duplicate_rgb_across_splits(self) -> None:
        from omni.depth_training.dataset import build_datasets, verify_datasets

        self.prepare()
        train, val = build_datasets(self.output, image_size=8)
        val.rows[0]["image"] = copy.deepcopy(train.rows[0]["image"])
        with self.assertRaisesRegex(ValueError, "overlap"):
            verify_datasets(train, val)

    def test_prepare_dry_run_resume_and_verify(self) -> None:
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(main([*self.command, "--dry-run"]), 0)
        self.assertFalse((self.root / "collections").exists())
        self.prepare()
        metadata = json.loads((self.output / "collection.json").read_text())
        self.assertEqual(metadata["counts"], {"train": 2, "val": 1})
        rows = [json.loads(line) for line in (self.output / "train.jsonl").read_text().splitlines()]
        self.assertEqual(rows[1]["targets"]["instances"]["state"], "annotated_empty")
        self.assertEqual(rows[1]["targets"]["pose"]["state"], "no_labeled_keypoints")
        mtimes = {p: p.stat().st_mtime_ns for p in self.output.iterdir()}
        self.prepare()
        self.assertEqual(mtimes, {p: p.stat().st_mtime_ns for p in self.output.iterdir()})
        for relative, payload in before.items():
            self.assertEqual((self.root / relative).read_bytes(), payload)
        self.assertEqual(main(["data", "verify", "--root", str(self.root)]), 0)
        (self.output / "train.jsonl").write_text("modified")
        self.assertEqual(main(self.command), 1)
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
            OmniDataset(self.output, split="val", horizontal_flip=0.5)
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
            self.write_json(path, document)
            self.manifests["train"]["annotations"][0] = self.asset(path)
            self.write_json(self.paths["train"], self.manifests["train"])
            self.assertEqual(main([*self.command, "--name", name]), 0)
            dataset = OmniDataset(self.root / f"collections/{name}", tasks=("masks",))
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
        row["assets"][1] = {**self.asset(path), "role": "pseudo_inverse_depth"}
        self.write_json(self.paths["depth"], self.depth)
        self.prepare()
        report = json.loads((self.output / "report.json").read_text())
        self.assertEqual(report["partitions"]["train"]["images"], 2)
        self.assertEqual(len(report["partitions"]["train"]["depth_valid_fraction_below_0_1"]), 1)
        row["assets"][1]["path"] = "../outside.npz"
        self.write_json(self.paths["depth"], self.depth)
        self.assertEqual(main([*self.command, "--name", "unsafe"]), 1)

    def test_reject_benchmark_and_missing_label(self) -> None:
        manifest = self.manifests["val"]
        manifest["role"] = "eval"
        self.write_json(self.paths["val"], manifest)
        self.assertEqual(main(self.command), 1)
        manifest["role"] = "dev"
        self.write_json(self.paths["val"], manifest)
        self.depth["samples"].pop()
        self.write_json(self.paths["depth"], self.depth)
        self.assertEqual(main(self.command), 1)
        self.assertFalse(self.output.exists())

    def test_reject_duplicate_depth_and_wrong_geometry(self) -> None:
        self.depth["samples"].append(copy.deepcopy(self.depth["samples"][0]))
        self.write_json(self.paths["depth"], self.depth)
        self.assertEqual(main(self.command), 1)
        self.depth["samples"].pop()
        self.depth["samples"][0]["original_wh"] = [7, 6]
        self.write_json(self.paths["depth"], self.depth)
        self.assertEqual(main(self.command), 1)

    def test_reject_changed_assets_and_pose_identity(self) -> None:
        path = self.root / self.manifests["train"]["annotations"][1]["path"]
        document = json.loads(path.read_text())
        document["annotations"][0]["bbox"][0] += 1
        self.write_json(path, document)
        self.assertEqual(main(self.command), 1)  # Checksum mismatch.
        self.manifests["train"]["annotations"][1] = self.asset(path)
        self.write_json(self.paths["train"], self.manifests["train"])
        self.assertEqual(main(self.command), 1)  # Checksum now valid, identity is not.

    def test_reject_image_byte_leakage(self) -> None:
        source = self.root / self.manifests["train"]["samples"][0]["assets"][0]["path"]
        sample = self.manifests["val"]["samples"][0]
        target = self.root / sample["assets"][0]["path"]
        target.write_bytes(source.read_bytes())
        asset = self.asset(target)
        sample["assets"] = [asset]
        self.write_json(self.paths["val"], self.manifests["val"])
        self.depth["samples"][-1]["image"] = asset
        self.write_json(self.paths["depth"], self.depth)
        self.assertEqual(main(self.command), 1)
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
            moved = OmniDataset(relocated / "collections/fixture", split="val", tasks=("depth",))
            self.assertEqual(len(moved), 1)
            self.assertEqual(moved[0]["image"].shape, (3, 6, 8))
        finally:
            relocated.rename(self.root)

    def test_pinned_held_out_bundle_stays_out_of_training(self) -> None:
        image_path = self.root / "datasets/da2k/image.png"
        image_path.parent.mkdir(parents=True)
        Image.new("RGB", (8, 6), (7, 18, 29)).save(image_path)
        path = self.root / "manifests/da2k/manifest.json"
        annotations = path.with_name("annotations.json")
        image_id = "images/outdoor/image.png"
        self.write_json(annotations, {image_id: [{"point1": [0, 0], "point2": [5, 7], "closer_point": "point1"}]})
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
                    "assets": [{**self.asset(image_path), "role": "rgb"}],
                }
            ],
            "sources": [],
            "annotations": [self.asset(annotations)],
        }
        self.write_json(path, benchmark)
        self.assertEqual(main([*self.command, "--eval-manifest", str(path)]), 0)
        bundle = json.loads((self.output / "evaluation.json").read_text())
        self.assertEqual(bundle["role"], "eval")
        self.assertEqual(bundle["benchmarks"]["da2k"]["images"], 1)
        self.assertFalse(bundle["benchmarks"]["da2k"]["full_benchmark"])
        self.assertEqual(len(OmniDataset(self.output, tasks=("depth",))), 2)
        with patch(
            "omni.depth_training.eval_depth._load_predictor", side_effect=AssertionError("No model during dry-run")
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
        benchmark["samples"][0]["assets"] = [{**self.asset(image_path), "role": "rgb"}]
        self.write_json(path, benchmark)
        self.assertEqual(main([*self.command, "--name", "leaked", "--eval-manifest", str(path)]), 1)


if __name__ == "__main__":
    unittest.main()
