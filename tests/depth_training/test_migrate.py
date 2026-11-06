"""Legacy-root migration tests; synthetic trees only, no external data."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

from factories import write_json

from omni.depth_training.data.migrate import migrate_layout

LABEL_HASH = "abc1234567890def"
LABEL_NAME = "pilot"


def _record(root: Path, relative: str) -> dict[str, Any]:
    """Build an integrity record for one fixture file."""
    path = root / relative
    payload = path.read_bytes()
    return {
        "path": relative,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


class MigrateLayoutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-migrate-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self._build_legacy()
        self.backup = self.root / "backup"

    def _build_legacy(self) -> None:
        """Write a small legacy tree covering every migration move and rewrite."""
        root = self.root
        for relative, payload in (
            ("downloads/annotations_trainval2017.zip", b"archive"),
            ("downloads/annotations_trainval2017.zip.omni.json", b"{}"),
            ("images/coco2017/train2017/1.png", b"image"),
            ("manifests/coco-train/annotations.json", b"{}"),
            ("manifests/da2k-test-eval/manifest.json", b"{}"),
            ("datasets/da2k/image.png", b"da2k"),
            (f"derived/depth/da3mono-{LABEL_HASH}/labels/1.npz", b"npz"),
            ("collections/legacy/train.jsonl", b"{}\n"),
            ("collections/legacy/evaluation.json", b"{}"),
            ("runs/legacy-run/history.jsonl", b"{}\n"),
        ):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)

        selection = {
            "schema": 1,
            "status": "complete",
            "dataset": "coco",
            "version": "2017",
            "split": "train",
            "role": "train",
            "samples": [
                {
                    "id": 1,
                    "image_key": "coco2017:train2017/1.png",
                    "status": "complete",
                    "path": "images/coco2017/train2017/1.png",
                    "assets": [_record(root, "images/coco2017/train2017/1.png")],
                }
            ],
            "sources": [_record(root, "downloads/annotations_trainval2017.zip")],
            "annotations": [_record(root, "manifests/coco-train/annotations.json")],
        }
        write_json(root / "manifests/coco-train/manifest.json", selection)

        benchmark = {
            "schema": 1,
            "status": "complete",
            "dataset": "da2k",
            "version": "fixture",
            "split": "test",
            "role": "eval",
            "samples": [
                {
                    "id": "images/outdoor/image.png",
                    "image_key": "da2k:images/outdoor/image.png",
                    "status": "complete",
                    "assets": [_record(root, "datasets/da2k/image.png")],
                }
            ],
            "sources": [],
            "annotations": [],
        }
        write_json(root / "manifests/da2k-test-eval/manifest.json", benchmark)

        labels = {
            "schema": 1,
            "kind": "depth-pseudo-labels",
            "status": "complete",
            "samples": [
                {
                    "id": 1,
                    "image_key": "coco2017:train2017/1.png",
                    "status": "complete",
                    "role": "train",
                    "input_manifest": "manifests/coco-train/manifest.json",
                    "image": _record(root, "images/coco2017/train2017/1.png"),
                    "assets": [
                        {
                            **_record(root, f"derived/depth/da3mono-{LABEL_HASH}/labels/1.npz"),
                            "role": "pseudo_inverse_depth",
                        }
                    ],
                }
            ],
            "sources": [],
            "annotations": [],
        }
        write_json(root / f"derived/depth/da3mono-{LABEL_HASH}/manifest.json", labels)

        row = {
            "sample_id": "coco2017:train2017/1.png",
            "partition": "train",
            "source": {"manifest": "manifests/coco-train/manifest.json"},
            "image": _record(root, "images/coco2017/train2017/1.png"),
            "targets": {
                "depth": {
                    "asset": _record(root, f"derived/depth/da3mono-{LABEL_HASH}/labels/1.npz")
                }
            },
        }
        (root / "collections/legacy/train.jsonl").write_text(json.dumps(row) + "\n")
        evaluation = {
            "schema": 1,
            "kind": "omni-held-out-depth",
            "benchmarks": {
                "da2k": {
                    "manifest": _record(root, "manifests/da2k-test-eval/manifest.json"),
                    "split": "test",
                    "images": 1,
                }
            },
        }
        write_json(root / "collections/legacy/evaluation.json", evaluation)
        collection = {
            "schema": 1,
            "kind": "omni-training-collection",
            "name": "legacy",
            "counts": {"train": 1},
            "inputs": [_record(root, "manifests/coco-train/manifest.json")],
            "annotation_sets": {
                "coco_train_instances": _record(root, "manifests/coco-train/annotations.json")
            },
            "files": {
                "train": _record(root, "collections/legacy/train.jsonl"),
                "evaluation": _record(root, "collections/legacy/evaluation.json"),
            },
        }
        write_json(root / "collections/legacy/collection.json", collection)
        write_json(
            root / "downloads/annotations_trainval2017.zip.omni.json",
            {
                **_record(root, "downloads/annotations_trainval2017.zip"),
                "source": "fixture",
            },
        )

    def _migrate(self, *, dry_run: bool = False) -> str:
        """Run the migration and return its printed plan."""
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(
                migrate_layout(
                    self.root,
                    dry_run=dry_run,
                    backup_dir=self.backup,
                    label_names={LABEL_HASH: LABEL_NAME},
                ),
                0,
            )
        return output.getvalue()

    def test_dry_run_writes_nothing(self) -> None:
        output = self._migrate(dry_run=True)
        self.assertIn("Dry run: migration plan", output)
        self.assertIn("downloads/annotations_trainval2017.zip -> raw/coco/2017", output)
        self.assertIn("manifests/coco-train -> selections/coco/coco-train", output)
        self.assertIn(f"derived/depth/da3mono-{LABEL_HASH} -> labels/depth/{LABEL_NAME}", output)
        self.assertTrue((self.root / "downloads/annotations_trainval2017.zip").is_file())
        self.assertTrue((self.root / "manifests/coco-train/manifest.json").is_file())
        self.assertFalse((self.root / "raw").exists())
        self.assertFalse((self.root / "selections").exists())
        self.assertFalse((self.root / "labels/depth").exists())
        self.assertFalse((self.root / "datasets/depth").exists())
        self.assertFalse((self.root / "runs/depth").exists())
        self.assertFalse(self.backup.exists())

    def test_real_run_moves_rewrites_and_backs_up(self) -> None:
        self._migrate()
        root = self.root
        self.assertFalse((root / "downloads/annotations_trainval2017.zip").exists())
        self.assertTrue((root / "raw/coco/2017/annotations_trainval2017.zip").is_file())
        receipt = json.loads((root / "raw/coco/2017/annotations_trainval2017.zip.omni.json").read_text())
        self.assertEqual(receipt["path"], "raw/coco/2017/annotations_trainval2017.zip")
        self.assertTrue((root / "raw/coco/2017/train2017/1.png").is_file())
        self.assertTrue((root / "raw/da2k/528f83c/image.png").is_file())

        manifest = json.loads((root / "selections/coco/coco-train/manifest.json").read_text())
        self.assertEqual(manifest["samples"][0]["path"], "raw/coco/2017/train2017/1.png")
        self.assertEqual(manifest["samples"][0]["assets"][0]["path"], "raw/coco/2017/train2017/1.png")
        self.assertEqual(manifest["sources"][0]["path"], "raw/coco/2017/annotations_trainval2017.zip")
        self.assertEqual(manifest["annotations"][0]["path"], "selections/coco/coco-train/annotations.json")

        benchmark = json.loads((root / "selections/da2k/da2k-test-eval/manifest.json").read_text())
        self.assertEqual(benchmark["samples"][0]["assets"][0]["path"], "raw/da2k/528f83c/image.png")

        labels = json.loads((root / f"labels/depth/{LABEL_NAME}/manifest.json").read_text())
        sample = labels["samples"][0]
        self.assertEqual(sample["input_manifest"], "selections/coco/coco-train/manifest.json")
        self.assertEqual(sample["image"]["path"], "raw/coco/2017/train2017/1.png")
        self.assertEqual(sample["assets"][0]["path"], f"labels/depth/{LABEL_NAME}/labels/1.npz")

        collection = json.loads((root / "datasets/depth/legacy/collection.json").read_text())
        self.assertEqual(collection["inputs"][0]["path"], "selections/coco/coco-train/manifest.json")
        self.assertEqual(collection["files"]["train"]["path"], "datasets/depth/legacy/train.jsonl")
        self.assertEqual(collection["files"]["evaluation"]["path"], "datasets/depth/legacy/evaluation.json")
        self.assertEqual(
            collection["annotation_sets"]["coco_train_instances"]["path"],
            "selections/coco/coco-train/annotations.json",
        )
        row = json.loads((root / "datasets/depth/legacy/train.jsonl").read_text())
        self.assertEqual(row["image"]["path"], "raw/coco/2017/train2017/1.png")
        self.assertEqual(row["targets"]["depth"]["asset"]["path"], f"labels/depth/{LABEL_NAME}/labels/1.npz")
        self.assertEqual(row["source"]["manifest"], "selections/coco/coco-train/manifest.json")
        evaluation = json.loads((root / "datasets/depth/legacy/evaluation.json").read_text())
        self.assertEqual(
            evaluation["benchmarks"]["da2k"]["manifest"]["path"],
            "selections/da2k/da2k-test-eval/manifest.json",
        )
        self.assertTrue((root / "runs/depth/legacy-run/history.jsonl").is_file())

        backup_manifest = json.loads((self.backup / "manifests/coco-train/manifest.json").read_text())
        self.assertEqual(backup_manifest["samples"][0]["path"], "images/coco2017/train2017/1.png")
        self.assertTrue((self.backup / "selections/coco/coco-train/manifest.json").is_file())
        self.assertTrue((self.backup / "collections/legacy/collection.json").is_file())
        self.assertTrue((self.backup / "collections/legacy/train.jsonl").is_file())
        self.assertTrue((self.backup / "downloads/annotations_trainval2017.zip.omni.json").is_file())
        self.assertFalse((root / "manifests/coco-train").exists())
        self.assertFalse((root / f"derived/depth/da3mono-{LABEL_HASH}").exists())
        self.assertFalse((root / "collections/legacy").exists())
        self.assertFalse((root / "runs/legacy-run").exists())

    def test_second_run_is_safe(self) -> None:
        self._migrate()
        before = {
            path.relative_to(self.root).as_posix(): path.read_bytes()
            for path in (self.root / "datasets/depth/legacy").iterdir()
            if path.is_file()
        }
        output = self._migrate()
        self.assertIn("Moves (0)", output)
        self.assertIn("Rewrites (0)", output)
        after = {
            path.relative_to(self.root).as_posix(): path.read_bytes()
            for path in (self.root / "datasets/depth/legacy").iterdir()
            if path.is_file()
        }
        self.assertEqual(after, before)
        self.assertTrue((self.root / "raw/coco/2017/train2017/1.png").is_file())
        self.assertTrue((self.root / f"labels/depth/{LABEL_NAME}/labels/1.npz").is_file())


if __name__ == "__main__":
    unittest.main()
