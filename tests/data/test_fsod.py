"""Zero/few-shot detection dataset assembly tests; synthetic CPU fixtures only."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from factories import BOX_HEADER, BOX_ROWS, DetectionSelections, manifest_asset_record, write_json
from PIL import Image

from omni.data.detection import DetectionConfig
from omni.data.fsod import prepare_detection


class DetectionDatasetTest(DetectionSelections, unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-fsod-")
        self.addCleanup(self.temporary.cleanup)
        self.populate(Path(self.temporary.name))

    def test_zsd_writes_base_novel_classes_and_dataset(self) -> None:
        self.assertEqual(prepare_detection(self.config("zsd", "zsd")), 0)
        output = self.root / "datasets/detection/zsd"
        self.assertEqual(
            {path.name for path in output.iterdir()},
            {"dataset.json", "classes.json", "DATACARD.md", "train.jsonl", "valid.jsonl", "test.jsonl",
             "train", "valid", "test", "_omni_assets.json"},
        )
        dataset = json.loads((output / "dataset.json").read_text())
        self.assertEqual(dataset["protocol"], "zsd")
        self.assertEqual(dataset["counts"], {"train": 1, "valid": 1, "test": 5})
        self.assertEqual(dataset["sources"]["base"]["selection"], "coco/base")
        self.assertEqual(dataset["sources"]["novel"]["selection"], "openimages/novel")
        self.assertIn("classes.json", dataset["files"])

        classes = json.loads((output / "classes.json").read_text())
        self.assertEqual(classes["novel"], ["telescope", "wheelchair"])
        self.assertIn("furniture", classes["excluded"])
        self.assertIn("car", classes["base"])

        base_rows = self.rows(output / "train.jsonl") + self.rows(output / "valid.jsonl")
        novel_rows = self.rows(output / "test.jsonl")
        self.assertEqual(len(base_rows), 2)
        self.assertEqual(len(novel_rows), 5)
        self.assertEqual({row["partition"] for row in base_rows}, {"train", "valid"})
        self.assertEqual({row["partition"] for row in novel_rows}, {"test"})
        self.assertTrue(
            all(
                box["class"] in classes["base"]
                for row in base_rows
                for box in row["targets"]["detection"]["boxes"]
            )
        )
        self.assertTrue(
            all(
                box["class"] in classes["novel"]
                for row in novel_rows
                for box in row["targets"]["detection"]["boxes"]
            )
        )
        self.assertEqual(base_rows[0]["image"]["width"], 8)
        self.assertEqual(base_rows[0]["image"]["height"], 6)
        person = next(row for row in base_rows if row["source"]["image_id"] == 1)
        self.assertEqual(person["targets"]["detection"]["boxes"][0]["bbox"], [1.0, 1.0, 3.0, 4.0])

    def test_fsod_samples_exact_shots_and_disjoint_query(self) -> None:
        self.assertEqual(prepare_detection(self.config("fsod", "fsod", shots=2)), 0)
        output = self.root / "datasets/detection/fsod"
        self.assertEqual(
            {path.name for path in output.iterdir()},
            {"dataset.json", "classes.json", "DATACARD.md", "train.jsonl", "valid.jsonl", "test.jsonl",
             "support.jsonl", "query.jsonl", "train", "valid", "test", "_omni_assets.json"},
        )
        dataset = json.loads((output / "dataset.json").read_text())
        support = self.rows(output / "support.jsonl")
        query = self.rows(output / "query.jsonl")
        self.assertEqual(dataset["counts"]["support"], len(support))
        self.assertEqual(dataset["counts"]["query"], len(query))
        self.assertEqual(dataset["counts"]["train"] + dataset["counts"]["valid"], 2)
        self.assertEqual(dataset["counts"]["test"], 5)
        self.assertEqual({row["partition"] for row in support}, {"support"})
        self.assertEqual({row["partition"] for row in query}, {"query"})

        counts = {name: 0 for name in ("telescope", "wheelchair")}
        for row in support:
            for name in row["support_classes"]:
                counts[name] += 1
            self.assertTrue(
                set(row["support_classes"])
                <= {box["class"] for box in row["targets"]["detection"]["boxes"]}
            )
        self.assertEqual(counts, {"telescope": 2, "wheelchair": 2})

        support_keys = {row["sample_id"] for row in support}
        query_keys = {row["sample_id"] for row in query}
        support_digests = {row["image"]["sha256"] for row in support}
        query_digests = {row["image"]["sha256"] for row in query}
        self.assertFalse(support_keys & query_keys)
        self.assertFalse(support_digests & query_digests)
        self.assertTrue(all(row["targets"]["detection"]["boxes"] for row in query))
        self.assertTrue(support_keys | query_keys == {row["sample_id"] for row in self.rows(output / "test.jsonl")})

    def test_fsod_episodes_are_optional_and_deterministic(self) -> None:
        self.assertEqual(
            prepare_detection(self.config("episodes", "fsod", shots=2, episodes=4)), 0
        )
        output = self.root / "datasets/detection/episodes"
        episodes = self.rows(output / "episodes.jsonl")
        self.assertEqual([row["episode"] for row in episodes], [0, 1, 2, 3])
        self.assertTrue(all(row["classes"] == ["telescope", "wheelchair"] for row in episodes))
        self.assertTrue(all(row["shots"] == 2 for row in episodes))
        all_novel = {row["sample_id"] for row in self.rows(output / "test.jsonl")}
        for ep in episodes:
            self.assertFalse(set(ep["support"]) & set(ep["query"]))
            self.assertEqual(set(ep["support"]) | set(ep["query"]), all_novel)
        self.assertGreater(len({tuple(ep["support"]) for ep in episodes}), 1)
        # Deterministic across runs with the same seed.
        self.assertEqual(
            prepare_detection(self.config("episodes-2", "fsod", shots=2, episodes=4)), 0
        )
        self.assertEqual(
            (output / "episodes.jsonl").read_bytes(),
            (self.root / "datasets/detection/episodes-2/episodes.jsonl").read_bytes(),
        )

    def test_eval_k_shot_support_is_a_prefix_of_the_published_order(self) -> None:
        """Evaluating a 10-shot support set at k shots matches a direct k-shot build."""
        from omni.data.fsod import _sample_shots
        from omni.zero_shot.eval.fsod import nested_support_rows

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
        for shots in (1, 2, 5):
            direct = _sample_shots(pool, classes, shots, 42)
            selected = nested_support_rows(published, classes, shots, 42)
            for name in classes:
                expected = {row["sample_id"] for row in direct if name in row["support_classes"]}
                self.assertEqual({row["sample_id"] for row in selected[name]}, expected, msg=f"{name} k={shots}")

    def test_dry_run_writes_nothing_and_repeat_verifies(self) -> None:
        config = self.config("repeat", "fsod", shots=2)
        self.assertEqual(prepare_detection(config), 0)
        output = self.root / "datasets/detection/repeat"
        before = (output / "dataset.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare_detection(config)
        self.assertEqual((output / "dataset.json").read_bytes(), before)

        dry = self.config("dry", "fsod", shots=2, dry_run=True)
        self.assertEqual(prepare_detection(dry), 0)
        self.assertFalse((self.root / "datasets/detection/dry").exists())

    def test_insufficient_shots_and_name_conflict_are_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "Not enough images"):
            prepare_detection(self.config("too-few", "fsod", shots=5))
        self.assertEqual(prepare_detection(self.config("same", "zsd")), 0)
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare_detection(self.config("same", "fsod", shots=2))

    def test_verify_zero_shot_dataset_with_linked_assets(self) -> None:
        from omni import main

        self.assertEqual(prepare_detection(self.config("layout", "zsd")), 0)
        self.assertEqual(main(["data", "verify", "--root", str(self.root)]), 0)

    def test_cli_dispatches_detection_prepare(self) -> None:
        from omni import main

        self.assertEqual(
            main(
                [
                    "data",
                    "prepare",
                    "detection",
                    "--root",
                    str(self.root),
                    "--protocol",
                    "zsd",
                    "--name",
                    "cli-zsd",
                    "--base-selection",
                    "coco/base",
                    "--novel-selection",
                    "openimages/novel",
                    "--min-instances",
                    "2",
                ]
            ),
            0,
        )
        self.assertTrue((self.root / "datasets/detection/cli-zsd/dataset.json").is_file())

    def test_train_valid_categories_exclude_novel_and_preserve_oi_flags_and_clamp_boxes(self) -> None:
        raw = self.root / "raw/openimages/v7"
        boxes_path = raw / "oidv6-train-annotations-bbox.csv"
        # Add a depiction/inside box, a boundary-epsilon box, and a degenerate box (XMin == XMax).
        extra = (
            "aaa,xclick,/m/01,1,-0.00005,0.5,0.1,1.00005,0,0,0,1,1\n"
            "bbb,xclick,/m/01,1,0.3,0.3,0.1,0.4,0,0,0,0,0\n"
        )
        boxes_path.write_text(BOX_HEADER + BOX_ROWS + extra)
        # Re-record sha256/bytes of boxes CSV in novel manifest.
        manifest = json.loads(self.novel_manifest.read_text())
        manifest["sources"][0] = manifest_asset_record(self.root, boxes_path)
        self.novel_manifest.write_text(json.dumps(manifest))

        self.assertEqual(prepare_detection(self.config("flags-clamp", "zsd")), 0)
        output = self.root / "datasets/detection/flags-clamp"
        classes = json.loads((output / "classes.json").read_text())
        for split in ("train", "valid"):
            coco = json.loads((output / f"{split}/_annotations.coco.json").read_text())
            self.assertEqual([cat["name"] for cat in coco["categories"]], classes["base"])
        test_coco = json.loads((output / "test/_annotations.coco.json").read_text())
        self.assertEqual([cat["name"] for cat in test_coco["categories"]], classes["base"] + classes["novel"])

        dataset = json.loads((output / "dataset.json").read_text())
        self.assertEqual(dataset["annotation_coverage"]["skipped_degenerate_boxes"], 1)
        aaa = next(row for row in self.rows(output / "test.jsonl") if row["source"]["image_id"] == "aaa")
        depiction_boxes = [box for box in aaa["targets"]["detection"]["boxes"] if box.get("is_depiction")]
        self.assertEqual(len(depiction_boxes), 1)
        self.assertTrue(depiction_boxes[0]["is_inside"])
        self.assertEqual(depiction_boxes[0]["bbox"][0], 0.0)

    def test_strict_zsd_excludes_base_images_with_novel_boxes(self) -> None:
        # Build a 3-image COCO base selection where image 3 has a novel 'wheelchair' box.
        directory = self.root / "selections/coco/base-with-novel"
        directory.mkdir(parents=True)
        assets = {}
        for image_id, color in ((11, (11, 21, 31)), (12, (41, 51, 61)), (13, (71, 81, 91))):
            path = self.root / f"raw/coco/2017/train2017/{image_id}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), color).save(path)
            assets[image_id] = manifest_asset_record(self.root, path)
        annotations = directory / "annotations.json"
        write_json(
            annotations,
            {
                "images": [
                    {"id": image_id, "file_name": f"{image_id}.png", "width": 8, "height": 6}
                    for image_id in (11, 12, 13)
                ],
                "annotations": [
                    {"id": 100, "image_id": 11, "category_id": 1, "bbox": [1, 1, 3, 4], "iscrowd": 0},
                    {"id": 101, "image_id": 12, "category_id": 2, "bbox": [0, 0, 4, 3], "iscrowd": 0},
                    {"id": 102, "image_id": 13, "category_id": 99, "bbox": [1, 1, 2, 2], "iscrowd": 0},
                ],
                "categories": [
                    {"id": 1, "name": "person"},
                    {"id": 2, "name": "car"},
                    {"id": 99, "name": "wheelchair"},
                ],
            },
        )
        base_manifest = directory / "manifest.json"
        write_json(
            base_manifest,
            {
                "schema": 1,
                "status": "complete",
                "dataset": "coco",
                "version": "2017",
                "split": "train",
                "role": "train",
                "samples": [
                    {
                        "id": image_id,
                        "image_key": f"coco2017:train2017/{image_id}.png",
                        "status": "complete",
                        "image": {"id": image_id},
                        "assets": [assets[image_id]],
                    }
                    for image_id in (11, 12, 13)
                ],
                "sources": [],
                "annotations": [manifest_asset_record(self.root, annotations)],
            },
        )
        cfg = DetectionConfig(
            root=self.root,
            name="strict-zsd",
            protocol="zsd",
            base_manifest=base_manifest,
            novel_manifest=self.novel_manifest,
            min_instances=2,
            seed=42,
        )
        self.assertEqual(prepare_detection(cfg), 0)
        output = self.root / "datasets/detection/strict-zsd"
        base_ids = {
            row["source"]["image_id"]
            for split in ("train", "valid")
            for row in self.rows(output / f"{split}.jsonl")
        }
        self.assertEqual(base_ids, {11, 12})

    def test_coco_generalized_keeps_base_only_and_iscrowd_and_crowd_excluded_from_shots(self) -> None:
        # Build a COCO novel test selection with base-only image, crowd box, and novel images.
        directory = self.root / "selections/coco/novel-gen"
        directory.mkdir(parents=True)
        assets = {}
        for image_id, color in ((21, (21, 1, 1)), (22, (22, 2, 2)), (23, (23, 3, 3)), (24, (24, 4, 4))):
            path = self.root / f"raw/coco/2017/val2017/{image_id}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), color).save(path)
            assets[image_id] = manifest_asset_record(self.root, path)
        annotations = directory / "annotations.json"
        write_json(
            annotations,
            {
                "images": [
                    {"id": image_id, "file_name": f"{image_id}.png", "width": 8, "height": 6}
                    for image_id in (21, 22, 23, 24)
                ],
                "annotations": [
                    {"id": 201, "image_id": 21, "category_id": 1, "bbox": [1, 1, 3, 3], "iscrowd": 1},
                    {"id": 202, "image_id": 22, "category_id": 99, "bbox": [1, 1, 3, 3], "iscrowd": 0},
                    {"id": 203, "image_id": 23, "category_id": 99, "bbox": [1, 1, 3, 3], "iscrowd": 0},
                    {"id": 204, "image_id": 24, "category_id": 99, "bbox": [1, 1, 3, 3], "iscrowd": 1},
                ],
                "categories": [
                    {"id": 1, "name": "person"},
                    {"id": 99, "name": "wheelchair"},
                ],
            },
        )
        novel_manifest = directory / "manifest.json"
        write_json(
            novel_manifest,
            {
                "schema": 1,
                "status": "complete",
                "dataset": "coco",
                "version": "2017",
                "split": "val",
                "role": "eval",
                "samples": [
                    {
                        "id": image_id,
                        "image_key": f"coco2017:val2017/{image_id}.png",
                        "status": "complete",
                        "image": {"id": image_id},
                        "assets": [assets[image_id]],
                    }
                    for image_id in (21, 22, 23, 24)
                ],
                "sources": [],
                "annotations": [manifest_asset_record(self.root, annotations)],
            },
        )
        cfg = DetectionConfig(
            root=self.root,
            name="coco-gen",
            protocol="fsod",
            base_manifest=self.base_manifest,
            novel_manifest=novel_manifest,
            min_instances=2,
            shots=1,
            seed=42,
        )
        self.assertEqual(prepare_detection(cfg), 0)
        output = self.root / "datasets/detection/coco-gen"
        dataset = json.loads((output / "dataset.json").read_text())
        self.assertTrue(dataset["annotation_coverage"]["generalized_test"])
        test_ids = {row["source"]["image_id"] for row in self.rows(output / "test.jsonl")}
        self.assertIn(21, test_ids)
        # Crowd-only novel image (24) must not be selected into support.
        support_ids = {row["source"]["image_id"] for row in self.rows(output / "support.jsonl")}
        self.assertNotIn(24, support_ids)
        # Asking for shots=2 leaves 0 non-crowd query images for wheelchair and must fail gate.
        with self.assertRaisesRegex(ValueError, "non-crowd"):
            prepare_detection(
                DetectionConfig(
                    root=self.root,
                    name="coco-gen-fail",
                    protocol="fsod",
                    base_manifest=self.base_manifest,
                    novel_manifest=novel_manifest,
                    min_instances=2,
                    shots=2,
                    seed=42,
                )
            )


if __name__ == "__main__":
    unittest.main()
