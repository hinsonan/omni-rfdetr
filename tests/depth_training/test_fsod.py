"""Zero/few-shot detection dataset assembly tests; synthetic CPU fixtures only."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from factories import manifest_asset_record, write_json
from PIL import Image

from omni.depth_training.data.detection_config import DetectionConfig
from omni.depth_training.data.fsod import prepare_detection

BY = "https://creativecommons.org/licenses/by/4.0/"

BOX_HEADER = (
    "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,"
    "IsGroupOf,IsDepiction,IsInside\n"
)
#: Wheelchair appears on aaa/bbb/ccc, tennis ball on aaa/ddd/eee; car and
#: furniture are excluded from the novel set.
BOX_ROWS = (
    "aaa,xclick,/m/01,1,0.1,0.2,0.1,0.2,0,0,0,0,0\n"
    "aaa,xclick,/m/02,1,0.5,0.6,0.5,0.6,0,0,0,0,0\n"
    "bbb,xclick,/m/01,1,0.1,0.4,0.1,0.4,0,0,0,0,0\n"
    "ccc,xclick,/m/01,1,0.2,0.5,0.2,0.5,0,0,0,0,0\n"
    "ddd,xclick,/m/02,1,0.1,0.3,0.1,0.3,0,0,0,0,0\n"
    "eee,xclick,/m/02,1,0.3,0.7,0.3,0.7,0,0,0,0,0\n"
    "fff,xclick,/m/03,1,0.1,0.9,0.1,0.9,0,0,0,0,0\n"
    "ggg,xclick,/m/04,1,0.1,0.9,0.1,0.9,0,0,0,0,0\n"
)
CLASS_ROWS = (
    "LabelName,DisplayName\n/m/01,Wheelchair\n/m/02,Tennis ball\n/m/03,Automobile\n/m/04,Furniture\n"
)

NOVEL_IDS = ("aaa", "bbb", "ccc", "ddd", "eee", "fff", "ggg")
COLORS = {
    "aaa": (255, 0, 0),
    "bbb": (0, 255, 0),
    "ccc": (0, 0, 255),
    "ddd": (255, 255, 0),
    "eee": (0, 255, 255),
    "fff": (255, 0, 255),
    "ggg": (128, 128, 128),
}


class DetectionDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-fsod-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.base_manifest = self.make_base()
        self.novel_manifest = self.make_novel()

    def config(
        self,
        name: str,
        protocol: str,
        *,
        shots: int = 2,
        episodes: int | None = None,
        dry_run: bool = False,
    ) -> DetectionConfig:
        """Build one detection recipe against the fixture selections."""
        return DetectionConfig(
            root=self.root,
            name=name,
            protocol=protocol,
            base_manifest=self.base_manifest,
            novel_manifest=self.novel_manifest,
            min_instances=2,
            shots=shots,
            episodes=episodes,
            seed=42,
            dry_run=dry_run,
        )

    def test_zsd_writes_base_novel_classes_and_dataset(self) -> None:
        self.assertEqual(prepare_detection(self.config("zsd", "zsd")), 0)
        output = self.root / "datasets/detection/zsd"
        self.assertEqual(
            {path.name for path in output.iterdir()},
            {"dataset.json", "classes.json", "train.jsonl", "valid.jsonl", "test.jsonl",
             "train", "valid", "test", "_omni_assets.json"},
        )
        dataset = json.loads((output / "dataset.json").read_text())
        self.assertEqual(dataset["protocol"], "zsd")
        self.assertEqual(dataset["counts"], {"train": 1, "valid": 1, "test": 5})
        self.assertEqual(dataset["sources"]["base"]["selection"], "coco/base")
        self.assertEqual(dataset["sources"]["novel"]["selection"], "openimages/novel")
        self.assertIn("classes.json", dataset["files"])

        classes = json.loads((output / "classes.json").read_text())
        self.assertEqual(classes["novel"], ["tennis ball", "wheelchair"])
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
            {"dataset.json", "classes.json", "train.jsonl", "valid.jsonl", "test.jsonl",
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

        counts = {name: 0 for name in ("tennis ball", "wheelchair")}
        for row in support:
            for name in row["support_classes"]:
                counts[name] += 1
            self.assertTrue(
                set(row["support_classes"])
                <= {box["class"] for box in row["targets"]["detection"]["boxes"]}
            )
        self.assertEqual(counts, {"tennis ball": 2, "wheelchair": 2})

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
            prepare_detection(self.config("episodes", "fsod", shots=2, episodes=2)), 0
        )
        output = self.root / "datasets/detection/episodes"
        episodes = self.rows(output / "episodes.jsonl")
        self.assertEqual([row["episode"] for row in episodes], [0, 1])
        self.assertTrue(all(row["classes"] == ["tennis ball", "wheelchair"] for row in episodes))
        self.assertTrue(all(row["shots"] == 2 for row in episodes))
        self.assertEqual(episodes[0]["support"], episodes[1]["support"])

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

    def rows(self, path: Path) -> list[dict[str, Any]]:
        """Read one JSONL partition into a list."""
        return [json.loads(line) for line in path.read_text().splitlines()]

    def make_base(self) -> Path:
        """Write two COCO base images with person and car instances."""
        directory = self.root / "selections/coco/base"
        directory.mkdir(parents=True)
        assets = {}
        for image_id, color in ((1, (10, 20, 30)), (2, (40, 50, 60))):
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
                    for image_id in (1, 2)
                ],
                "annotations": [
                    {"id": 10, "image_id": 1, "category_id": 1, "bbox": [1, 1, 3, 4], "iscrowd": 0},
                    {"id": 11, "image_id": 2, "category_id": 2, "bbox": [0, 0, 4, 3], "iscrowd": 0},
                ],
                "categories": [
                    {"id": 1, "name": "person"},
                    {"id": 2, "name": "car"},
                ],
            },
        )
        manifest_path = directory / "manifest.json"
        write_json(
            manifest_path,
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
                    for image_id in (1, 2)
                ],
                "sources": [],
                "annotations": [manifest_asset_record(self.root, annotations)],
            },
        )
        return manifest_path

    def make_novel(self) -> Path:
        """Write seven Open Images novel images and their box/class CSVs."""
        raw = self.root / "raw/openimages/v7"
        raw.mkdir(parents=True)
        boxes = raw / "oidv6-train-annotations-bbox.csv"
        classes = raw / "oidv7-class-descriptions-boxable.csv"
        boxes.write_text(BOX_HEADER + BOX_ROWS)
        classes.write_text(CLASS_ROWS)
        samples = []
        for image_id in NOVEL_IDS:
            path = self.root / f"raw/openimages/v7/train/{image_id}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), COLORS[image_id]).save(path)
            samples.append(
                {
                    "id": image_id,
                    "image_key": f"openimages-v7:{image_id}",
                    "status": "complete",
                    "image": {"id": image_id, "license": BY},
                    "assets": [manifest_asset_record(self.root, path)],
                }
            )
        manifest_path = self.root / "selections/openimages/novel/manifest.json"
        write_json(
            manifest_path,
            {
                "schema": 1,
                "status": "complete",
                "dataset": "openimages",
                "version": "v7",
                "split": "train",
                "role": "train",
                "samples": samples,
                "sources": [
                    manifest_asset_record(self.root, boxes),
                    manifest_asset_record(self.root, classes),
                ],
                "annotations": [],
            },
        )
        return manifest_path


if __name__ == "__main__":
    unittest.main()
