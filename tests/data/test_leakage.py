"""Leakage audit: clean datasets pass and each planted overlap is caught."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from omni.data.leakage import HeldOut, audit_detection, load_held_out


def _image(path: Path, seed: int) -> str:
    """Write a deterministic gradient image and return its file digest."""
    import hashlib

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (32, 32))
    image.putdata([((x * seed) % 256, (y * 3 + seed) % 256, (x + y) % 256) for y in range(32) for x in range(32)])
    image.save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row(split: str, index: int, source_id: str, box_class: str, digest: str, path: str) -> dict:
    """Build one published index row with a single box."""
    return {
        "sample_id": f"{split}-{index}",
        "partition": split,
        "source": {"dataset": "openimages", "version": "v7", "split": "train", "image_id": source_id},
        "image": {"path": path, "sha256": digest, "width": 32, "height": 32},
        "targets": {"detection": {"boxes": [{"class": box_class, "bbox": [1, 1, 8, 8]}]}},
    }


class LeakageAuditTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _publish(self, splits: dict[str, list[dict]], novel: list[str], generalized: bool = False) -> None:
        """Write indexes, class split and dataset metadata for synthetic rows."""
        for name, rows in splits.items():
            (self.dataset / f"{name}.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        (self.dataset / "classes.json").write_text(json.dumps({"base": ["dog"], "novel": novel}))
        (self.dataset / "dataset.json").write_text(
            json.dumps(
                {
                    "annotation_coverage": {"generalized_test": generalized, "known_novel_boxes_in_base": 3},
                }
            )
        )

    def _clean_splits(self) -> dict[str, list[dict]]:
        """Return train, valid and test rows with distinct images, sources and classes."""
        train = _row("train", 0, "a1", "dog", _image(self.dataset / "train/a.png", 3), "train/a.png")
        valid = _row("valid", 0, "b1", "dog", _image(self.dataset / "valid/b.png", 7), "valid/b.png")
        test = _row("test", 0, "c1", "wheel", _image(self.dataset / "test/c.png", 11), "test/c.png")
        return {"train": [train], "valid": [valid], "test": [test]}

    def test_clean_dataset_passes_and_reports_dropped_boxes(self) -> None:
        self._publish(self._clean_splits(), novel=["wheel"])
        report = audit_detection(self.dataset, None)
        self.assertTrue(report["passed"], report["violations"])
        self.assertEqual(report["dropped_novel_boxes"], 3)
        self.assertEqual(report["checks"]["novel_boxes_in_training"], 0)

    def test_source_shared_across_splits_fails(self) -> None:
        splits = self._clean_splits()
        splits["test"][0]["source"]["image_id"] = "a1"
        self._publish(splits, novel=["wheel"])
        report = audit_detection(self.dataset, None)
        self.assertFalse(report["passed"])
        self.assertEqual(report["checks"]["source_identity_overlaps"], 1)

    def test_identical_pixels_under_different_ids_fail(self) -> None:
        splits = self._clean_splits()
        splits["test"][0]["image"]["path"] = "train/a.png"
        self._publish(splits, novel=["wheel"])
        report = audit_detection(self.dataset, None)
        self.assertFalse(report["passed"])
        self.assertEqual(report["checks"]["pixel_overlaps"], 1)

    def test_held_out_image_in_training_fails(self) -> None:
        splits = self._clean_splits()
        self._publish(splits, novel=["wheel"])
        held = HeldOut(ids=frozenset({("openimages", "a1")}), digests=frozenset())
        report = audit_detection(self.dataset, held)
        self.assertFalse(report["passed"])
        self.assertEqual(report["checks"]["held_out_hits"], 1)

    def test_novel_box_in_training_fails(self) -> None:
        splits = self._clean_splits()
        splits["train"][0]["targets"]["detection"]["boxes"].append({"class": "wheel", "bbox": [1, 1, 4, 4]})
        self._publish(splits, novel=["wheel"])
        report = audit_detection(self.dataset, None)
        self.assertFalse(report["passed"])
        self.assertEqual(report["checks"]["novel_boxes_in_training"], 1)

    def test_base_box_in_test_fails_unless_generalized(self) -> None:
        splits = self._clean_splits()
        splits["test"][0]["targets"]["detection"]["boxes"].append({"class": "dog", "bbox": [1, 1, 4, 4]})
        self._publish(splits, novel=["wheel"])
        self.assertFalse(audit_detection(self.dataset, None)["passed"])
        self._publish(splits, novel=["wheel"], generalized=True)
        self.assertTrue(audit_detection(self.dataset, None)["passed"])

    def test_near_duplicate_is_reported_without_failing(self) -> None:
        splits = self._clean_splits()
        brighter = Image.open(self.dataset / "train/a.png").convert("RGB").point(lambda value: min(255, value + 2))
        (self.dataset / "test").mkdir(exist_ok=True)
        brighter.save(self.dataset / "test/near.png")
        splits["test"][0]["image"]["path"] = "test/near.png"
        self._publish(splits, novel=["wheel"])
        report = audit_detection(self.dataset, None)
        self.assertTrue(report["passed"], report["violations"])
        self.assertGreaterEqual(report["near_duplicates"]["count"], 1)

    def test_fsod_support_reusing_a_training_image_fails(self) -> None:
        splits = self._clean_splits()
        support = _row("support", 0, "a1", "wheel", splits["train"][0]["image"]["sha256"], "train/a.png")
        splits["support"] = [support]
        self._publish(splits, novel=["wheel"])
        report = audit_detection(self.dataset, None)
        self.assertFalse(report["passed"])
        self.assertGreaterEqual(report["checks"]["source_identity_overlaps"], 1)

    def test_registry_loads_entries_and_rejects_malformed_files(self) -> None:
        registry = self.root / "held.json"
        registry.write_text(json.dumps({"entries": [{"dataset": "coco", "image_id": 7, "sha256": "ab"}]}))
        held = load_held_out(registry)
        self.assertTrue(held.contains("coco", 7, "zz"))
        self.assertTrue(held.contains("openimages", "x", "ab"))
        registry.write_text(json.dumps({"entries": [{"dataset": "coco"}]}))
        with self.assertRaises(ValueError):
            load_held_out(registry)

    def test_fsod_support_query_and_held_out_and_disk_hash_and_flipped_near_dup(self) -> None:
        splits = self._clean_splits()
        # Spoof JSONL sha256 on train; audit must hash bytes on disk and still catch held-out digest.
        real_train_sha = splits["train"][0]["image"]["sha256"]
        splits["train"][0]["image"]["sha256"] = "0" * 64
        self._publish(splits, novel=["wheel"])
        held = HeldOut(ids=frozenset(), digests=frozenset({real_train_sha}))
        report = audit_detection(self.dataset, held)
        self.assertFalse(report["passed"])
        self.assertEqual(report["checks"]["held_out_hits"], 1)

        # FSOD support/query overlap and support held-out hit.
        splits = self._clean_splits()
        sup = _row("support", 0, "c1", "wheel", splits["test"][0]["image"]["sha256"], "test/c.png")
        qry = _row("query", 0, "c1", "wheel", splits["test"][0]["image"]["sha256"], "test/c.png")
        splits["support"] = [sup]
        splits["query"] = [qry]
        self._publish(splits, novel=["wheel"])
        report = audit_detection(self.dataset, HeldOut(ids=frozenset({("openimages", "c1")}), digests=frozenset()))
        self.assertFalse(report["passed"])
        self.assertGreaterEqual(report["checks"]["source_identity_overlaps"], 1)
        self.assertGreaterEqual(report["checks"]["pixel_overlaps"], 1)
        self.assertEqual(report["checks"]["held_out_hits"], 1)

        # Clean up support/query indexes before testing horizontally flipped near-duplicate.
        (self.dataset / "support.jsonl").unlink()
        (self.dataset / "query.jsonl").unlink()
        splits = self._clean_splits()
        flipped = Image.open(self.dataset / "train/a.png").convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        (self.dataset / "test").mkdir(exist_ok=True)
        flipped.save(self.dataset / "test/flipped.png")
        splits["test"][0]["image"]["path"] = "test/flipped.png"
        self._publish(splits, novel=["wheel"])
        report = audit_detection(self.dataset, None)
        self.assertTrue(report["passed"], report["violations"])
        self.assertGreaterEqual(report["near_duplicates"]["count"], 1)
