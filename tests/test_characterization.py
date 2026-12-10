"""Happy-path artifact contracts: file sets and JSON key sets.

These are characterization tests for the public commands. They assert that the
documented artifacts and their top-level keys do not silently disappear.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from factories import ProbeModel, make_collection_root, make_eval_root, probe_recipe, run_stub_fetch, sample

from omni import main
from omni.data.collection import CollectionConfig, prepare_collection
from omni.depth.training.train import train_depth

HISTORY_KEYS = {
    "epoch",
    "stage",
    "train_loss",
    "train_images",
    "train_skipped",
    "val_loss",
    "val_images",
    "val_skipped",
    "monitored_loss",
    "best_loss",
    "best_epoch",
    "improved",
    "lr",
    "lr_preserve",
    "diagnostics",
    "parts",
    "val_parts",
    "elapsed_seconds",
}
CHECKPOINT_KEYS = {
    "schema",
    "kind",
    "variant",
    "target",
    "base_fingerprint",
    "training_status",
    "depth_head_state_dict",
    "metadata",
}
COLLECTION_KEYS = {
    "schema",
    "kind",
    "name",
    "storage",
    "counts",
    "inputs",
    "annotation_sets",
    "depth_recipe",
    "teacher",
    "split_recipe",
    "detection_coverage",
    "files",
}
SUMMARY_KEYS = {"datasets", "all_selected_succeeded", "status", "elapsed_seconds", "warning"}
MANIFEST_KEYS = {
    "schema",
    "downloader_version",
    "downloader_sha256",
    "dataset",
    "version",
    "split",
    "role",
    "seed",
    "requested_images",
    "exclusion_sha256",
    "terms",
    "license_note",
    "license_acknowledged",
    "sampling",
    "status",
    "samples",
    "sources",
    "annotations",
    "created_utc",
}


class TrainingArtifactTest(unittest.TestCase):
    def test_run_writes_expected_files_and_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            train_depth(
                ProbeModel(),
                [sample(index) for index in range(4)],
                [sample(index) for index in range(2)],
                probe_recipe(epochs=1),
                output,
                device=torch.device("cpu"),
            )
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {
                    "recipe.json",
                    "history.jsonl",
                    "run.json",
                    "checkpoints",
                    "jobs",
                    "reports",
                    "plots",
                },
            )
            self.assertEqual(
                {path.name for path in (output / "checkpoints").iterdir()},
                {"best_model", "training_state.pt", "epoch-0000"},
            )
            self.assertEqual(
                {path.name for path in (output / "checkpoints" / "best_model").iterdir()},
                {"best_model.pt", "depth_head.pt"},
            )
            self.assertEqual(
                {path.name for path in (output / "checkpoints" / "epoch-0000").iterdir()},
                {"epoch-0000.pt", "state-0000.pt", "depth_head.pt"},
            )
            row = json.loads((output / "history.jsonl").read_text().splitlines()[0])
            self.assertTrue(HISTORY_KEYS <= set(row))
            checkpoint = torch.load(
                output / "checkpoints" / "best_model" / "best_model.pt", map_location="cpu", weights_only=True
            )
            self.assertTrue(CHECKPOINT_KEYS <= set(checkpoint))
            self.assertEqual(checkpoint["training_status"], "trained")


class CollectionArtifactTest(unittest.TestCase):
    def test_prepare_writes_expected_files_and_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = make_collection_root(root)
            config = CollectionConfig(
                root=root,
                name="fixture",
                train_manifest=fixture.paths["train"],
                val_manifest=fixture.paths["val"],
                depth_manifest=fixture.paths["depth"],
            )
            self.assertEqual(prepare_collection(config), 0)
            self.assertEqual(
                {path.name for path in fixture.output.iterdir()},
                {"DATACARD.md", "dataset.json", "taxonomy.json", "report.json", "_omni_assets.json", "train", "valid"},
            )
            collection = json.loads((fixture.output / "dataset.json").read_text())
            self.assertTrue(COLLECTION_KEYS <= set(collection))
            self.assertEqual(collection["kind"], "omni-depth-dataset")
            self.assertEqual(collection["counts"], {"train": 2, "valid": 1})
            for split in ("train", "valid"):
                self.assertTrue((fixture.output / split / "depth.jsonl").is_file())
                self.assertTrue((fixture.output / split / "_annotations.coco.json").is_file())


class EvaluationArtifactTest(unittest.TestCase):
    def test_eval_writes_expected_files_and_summary_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = make_eval_root(Path(directory))
            predictor = lambda _path, row: fixture.predictions[row["image_key"]]  # noqa: E731
            with patch(
                "omni.depth.eval.predictors.load_predictor",
                return_value=(predictor, {"model": "fixture"}),
            ):
                self.assertEqual(main(fixture.command), 0)
            self.assertEqual(
                {path.name for path in fixture.output.iterdir()},
                {"protocol.json", "run.json", "summary.json", "failures.json", "per_image.jsonl"},
            )
            summary = json.loads((fixture.output / "summary.json").read_text())
            self.assertTrue(SUMMARY_KEYS <= set(summary))
            self.assertEqual(set(summary["datasets"]), {"da2k", "diode", "nyuv2", "kitti"})


class FetchArtifactTest(unittest.TestCase):
    def test_fetch_manifest_keeps_its_top_level_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            self.assertEqual(run_stub_fetch(root), 0)
            manifest = json.loads((root / "selections/da2k/test-smoke-1-seed42/manifest.json").read_text())
            self.assertTrue(MANIFEST_KEYS <= set(manifest))


if __name__ == "__main__":
    unittest.main()
