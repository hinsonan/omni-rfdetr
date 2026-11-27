"""Detection label extraction and class-split regression tests; CPU fixtures only."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from factories import manifest_asset_record, write_json

from omni.core.storage import Budget
from omni.data.detection import detection_label_set, detection_labels
from omni.data.taxonomy import (
    COCO_CLASSES,
    DEFAULT_BLOCKLIST,
    DEFAULT_SYNONYMS,
    build_class_split,
    canonical_name,
)

BY = "https://creativecommons.org/licenses/by/4.0/"

BOX_HEADER = (
    "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,"
    "IsGroupOf,IsDepiction,IsInside\n"
)
BOX_ROWS = (
    "aaa,xclick,/m/01,1,0.1,0.2,0.3,0.4,0,0,0,0,0\n"
    "aaa,xclick,/m/02,1,0.5,0.6,0.7,0.8,1,0,0,0,0\n"
    "bbb,xclick,/m/03,1,0.2,0.4,0.1,0.5,0,1,1,0,0\n"
    "zzz,xclick,/m/01,1,0.1,0.2,0.3,0.4,0,0,0,0,0\n"
)
CLASS_ROWS = "LabelName,DisplayName\n/m/01,Dog\n/m/02,Cat\n/m/03,Automobile\n"


class TaxonomyTest(unittest.TestCase):
    def test_canonical_name_folds_curated_synonyms_and_case(self) -> None:
        self.assertEqual(canonical_name("Automobile", DEFAULT_SYNONYMS), "car")
        self.assertEqual(canonical_name("Mobile phone", DEFAULT_SYNONYMS), "cell phone")
        self.assertEqual(canonical_name("Doughnut", DEFAULT_SYNONYMS), "donut")
        self.assertEqual(canonical_name("Dog", DEFAULT_SYNONYMS), "dog")
        self.assertEqual(canonical_name("  Novel Thing ", DEFAULT_SYNONYMS), "novel thing")

    def test_class_split_keeps_base_blocks_and_rare_classes(self) -> None:
        rows = [
            *({"ImageID": f"w{i}", "class_name": "Wheelchair", "canonical_name": "wheelchair"} for i in range(3)),
            *({"ImageID": f"t{i}", "class_name": "Telescope", "canonical_name": "telescope"} for i in range(2)),
            *({"ImageID": f"b{i}", "class_name": "Tennis ball", "canonical_name": "tennis ball"} for i in range(3)),
            *({"ImageID": f"c{i}", "class_name": "Automobile", "canonical_name": "car"} for i in range(4)),
            *({"ImageID": f"f{i}", "class_name": "Furniture", "canonical_name": "furniture"} for i in range(4)),
            *({"ImageID": "l0", "class_name": "Llama", "canonical_name": "llama"} for _ in range(1)),
        ]
        split = build_class_split(rows, min_instances=2)
        self.assertEqual(split["base"], list(COCO_CLASSES))
        self.assertEqual(split["novel"], ["wheelchair", "telescope"])
        self.assertEqual(split["excluded"], ["furniture", "llama", "tennis ball"])
        self.assertEqual(split["counts"], {"base": 80, "novel": 2})
        self.assertIn("car", split["base"])
        self.assertNotIn("car", split["novel"])
        self.assertIn("furniture", DEFAULT_BLOCKLIST)

    def test_custom_base_canonicalized_hyponyms_and_crowd_excluded(self) -> None:
        rows = [
            *({"ImageID": f"c{i}", "class_name": "Automobile", "canonical_name": "car"} for i in range(3)),
            *({"ImageID": f"t{i}", "class_name": "Coffee table", "canonical_name": "coffee table"} for i in range(3)),
            *({"ImageID": f"x{i}", "class_name": "Taxi", "canonical_name": "taxi"} for i in range(3)),
            *({"ImageID": f"g{i}", "class_name": "Accordion", "canonical_name": "accordion", "IsGroupOf": True}
              for i in range(3)),
            *({"ImageID": f"w{i}", "class_name": "Wheelchair", "canonical_name": "wheelchair", "IsGroupOf": False}
              for i in range(2)),
        ]
        coco_split = build_class_split(rows, min_instances=2)
        self.assertEqual(coco_split["novel"], ["wheelchair"])
        self.assertIn("coffee table", coco_split["excluded"])
        self.assertIn("taxi", coco_split["excluded"])
        self.assertNotIn("accordion", coco_split["novel"])

        custom = build_class_split(rows, min_instances=2, base_classes=["Automobile", "  Dog "])
        self.assertEqual(custom["base"], ["car", "dog"])
        self.assertNotIn("car", custom["novel"])
        self.assertIn("wheelchair", custom["novel"])


class DetectionLabelsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-detection-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.budget = Budget(self.root, 0, 10_000_000, 0)

    def test_openimages_boxes_are_subset_and_normalized(self) -> None:
        manifest = self.openimages_selection()
        rows, classes = detection_labels(self.root, manifest, self.budget)

        self.assertEqual([row["ImageID"] for row in rows], ["aaa", "aaa", "bbb"])
        self.assertEqual([row["class_name"] for row in rows], ["Dog", "Cat", "Automobile"])
        self.assertEqual([row["canonical_name"] for row in rows], ["dog", "cat", "car"])
        self.assertEqual(rows[0]["LabelName"], "/m/01")
        self.assertEqual((rows[0]["XMin"], rows[0]["XMax"]), (0.1, 0.2))
        self.assertTrue(rows[1]["IsOccluded"])
        self.assertTrue(rows[2]["IsTruncated"])
        self.assertTrue(rows[2]["IsGroupOf"])
        self.assertEqual(classes["classes"], {"Automobile": "/m/03", "Cat": "/m/02", "Dog": "/m/01"})
        self.assertEqual(classes["counts"], {"Automobile": 1, "Cat": 1, "Dog": 1})

        relative = detection_label_set(manifest)
        self.assertEqual(relative, "labels/detection/openimages-v7-train-novel")
        self.assertTrue((self.root / relative / "boxes.jsonl").is_file())
        self.assertTrue((self.root / relative / "classes.json").is_file())

        again, _ = detection_labels(self.root, manifest, self.budget)
        self.assertEqual(again, rows)

    def test_coco_instances_are_normalized_from_bbox(self) -> None:
        manifest = self.coco_selection()
        rows, classes = detection_labels(self.root, manifest, self.budget)

        self.assertEqual([row["ImageID"] for row in rows], ["1", "2"])
        self.assertEqual([row["class_name"] for row in rows], ["person", "hair drier"])
        self.assertEqual(rows[0]["canonical_name"], "person")
        self.assertAlmostEqual(rows[0]["XMin"], 1 / 8)
        self.assertAlmostEqual(rows[0]["XMax"], 4 / 8)
        self.assertAlmostEqual(rows[0]["YMin"], 1 / 6)
        self.assertAlmostEqual(rows[0]["YMax"], 5 / 6)
        self.assertFalse(rows[0]["IsGroupOf"])
        self.assertTrue(rows[1]["IsGroupOf"])
        self.assertEqual(classes["classes"], {"hair drier": "2", "person": "1"})
        self.assertEqual(detection_label_set(manifest), "labels/detection/coco-2017-train")

    def openimages_selection(self) -> Path:
        """Write raw Open Images CSVs and a selection manifest selecting aaa/bbb."""
        raw = self.root / "raw/openimages/v7"
        raw.mkdir(parents=True)
        boxes = raw / "oidv6-train-annotations-bbox.csv"
        classes = raw / "oidv7-class-descriptions-boxable.csv"
        boxes.write_text(BOX_HEADER + BOX_ROWS)
        classes.write_text(CLASS_ROWS)
        manifest_path = self.root / "selections/openimages/train-novel/manifest.json"
        write_json(
            manifest_path,
            {
                "schema": 1,
                "status": "complete",
                "dataset": "openimages",
                "version": "v7",
                "split": "train",
                "role": "train",
                "samples": [
                    {
                        "id": image_id,
                        "image_key": f"openimages-v7:{image_id}",
                        "status": "complete",
                        "image": {"id": image_id, "license": BY},
                    }
                    for image_id in ("aaa", "bbb")
                ],
                "sources": [
                    manifest_asset_record(self.root, boxes),
                    manifest_asset_record(self.root, classes),
                ],
                "annotations": [],
            },
        )
        return manifest_path

    def coco_selection(self) -> Path:
        """Write a COCO instances subset and a selection manifest selecting 1/2."""
        directory = self.root / "selections/coco/train"
        directory.mkdir(parents=True)
        annotations = directory / "annotations.json"
        write_json(
            annotations,
            {
                "images": [
                    {"id": 1, "file_name": "1.png", "width": 8, "height": 6},
                    {"id": 2, "file_name": "2.png", "width": 8, "height": 6},
                ],
                "annotations": [
                    {"id": 10, "image_id": 1, "category_id": 1, "bbox": [1, 1, 3, 4], "iscrowd": 0},
                    {"id": 11, "image_id": 2, "category_id": 2, "bbox": [0, 0, 4, 3], "iscrowd": 1},
                ],
                "categories": [
                    {"id": 1, "name": "person"},
                    {"id": 2, "name": "hair drier"},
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
                    {"id": image_id, "image_key": f"coco2017:{image_id}", "status": "complete"}
                    for image_id in (1, 2)
                ],
                "sources": [],
                "annotations": [manifest_asset_record(self.root, annotations)],
            },
        )
        return manifest_path


if __name__ == "__main__":
    unittest.main()
