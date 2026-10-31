"""CPU benchmark fixtures; no model downloads or teacher dependency required."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from omni import main
from omni.depth_training.depth_metrics import EvaluationError, aligned_metrics, native_mask, pairwise_metrics, protocol
from omni.depth_training.eval_depth import _aggregate, depth_checkpoint, load_depth_checkpoint
from omni.depth_training.generate_data import download as dl


class MetricTest(unittest.TestCase):
    def setUp(self) -> None:
        self.gt = np.linspace(1, 8, 48, dtype=np.float64).reshape(6, 8)
        self.mask = np.ones((6, 8), dtype=bool)

    def test_exact_affine_inverse_alignment(self) -> None:
        inverse = (1 / self.gt + 0.1) / 3
        metrics, alignment, depth = aligned_metrics(inverse, self.gt, self.mask, (0.001, 10))
        np.testing.assert_allclose(depth, self.gt, rtol=1e-12)
        self.assertAlmostEqual(alignment["scale"], 3)
        self.assertAlmostEqual(alignment["shift"], -0.1)
        for key in ("abs_rel", "sq_rel", "rmse", "rmse_log", "log10"):
            self.assertLess(metrics[key], 1e-12)
        for key in ("delta1", "delta2", "delta3"):
            self.assertEqual(metrics[key], 1)

    def test_affine_invariance_and_clipped_metric_math(self) -> None:
        prediction = 1 / self.gt + np.sin(self.gt) * 0.12
        metrics, diagnostics, depth = aligned_metrics(prediction, self.gt, self.mask, (0.5, 6))
        other, _, other_depth = aligned_metrics(17 * prediction + 39, self.gt, self.mask, (0.5, 6))
        np.testing.assert_allclose(list(metrics.values()), list(other.values()), rtol=1e-10)
        np.testing.assert_allclose(depth, other_depth, rtol=1e-10)
        self.assertTrue(bool(((depth >= 0.5) & (depth <= 6)).all()))
        self.assertGreater(diagnostics["clipped_fraction"], 0)
        self.assertAlmostEqual(metrics["abs_rel"], float(np.mean(np.abs(depth - self.gt) / self.gt)))
        self.assertAlmostEqual(metrics["rmse"], float(np.sqrt(np.mean((depth - self.gt) ** 2))))

    def test_degenerate_nonfinite_and_reversed_predictions_fail(self) -> None:
        for inverse, code in (
            (np.ones_like(self.gt), "degenerate_alignment"),
            (np.full_like(self.gt, np.nan), "nonfinite_prediction"),
            (np.full_like(self.gt, -1), "negative_prediction"),
            (2 - 1 / self.gt, "nonpositive_alignment"),
        ):
            with self.subTest(code=code), self.assertRaises(EvaluationError) as caught:
                aligned_metrics(inverse, self.gt, self.mask, (0.001, 10))
            self.assertEqual(caught.exception.code, code)
        inverse = 1 / self.gt
        inverse[0, 0] = np.inf
        self.mask[0, 0] = False
        with self.assertRaises(EvaluationError):
            aligned_metrics(inverse, self.gt, self.mask, (0.001, 10))  # Even outside GT support.
        with self.assertRaises(EvaluationError):
            aligned_metrics(np.ones((6, 7)), self.gt, self.mask, (0.001, 10))
        with self.assertRaises(EvaluationError):
            aligned_metrics(1 / self.gt, self.gt, np.zeros_like(self.mask), (0.001, 10))

    def test_crops_ranges_and_native_masks(self) -> None:
        ny = np.ones((480, 640))
        mask = native_mask("nyuv2", ny, np.ones_like(ny))
        self.assertEqual(int(mask.sum()), (471 - 45) * (601 - 41))
        self.assertTrue(mask[45, 41])
        self.assertFalse(mask[471, 601])
        with self.assertRaises(EvaluationError):
            native_mask("nyuv2", self.gt, self.mask)
        kitti = np.ones((100, 200))
        for crop in ("garg", "eigen"):
            result = native_mask("kitti", kitti, np.ones_like(kitti), kitti_crop=crop)
            settings = protocol()["kitti"][f"{crop}_fraction_yxyx"]
            y1, y2, x1, x2 = np.floor(np.array(settings) * [100, 100, 200, 200]).astype(int)
            self.assertEqual(int(result.sum()), (y2 - y1) * (x2 - x1))
        depth = np.array([[0, np.nan, 0.001, 10, 149, 150]], dtype=float)
        source = np.array([[1, 1, 1, 0, 1, 1]], dtype=float)
        np.testing.assert_array_equal(native_mask("diode", depth, source), [[False, False, False, False, True, False]])

    def test_da2k_row_column_direction_ties_and_bounds(self) -> None:
        inverse = np.ones((3, 7))
        inverse[1, 5] = 9
        pairs = [
            {"point1": [1, 5], "point2": [2, 1], "closer_point": "point1"},
            {"point1": [2, 1], "point2": [1, 5], "closer_point": "point2"},
            {"point1": [0, 0], "point2": [0, 1], "closer_point": "point1"},
        ]
        result = pairwise_metrics(inverse, pairs, inverse.shape)
        self.assertEqual(result["correct_pairs"], 2)
        self.assertEqual(result["ties"], 1)
        self.assertAlmostEqual(result["pair_accuracy"], 2 / 3)
        for point in ([7, 1], [-1, 0], [1.5, 2], [True, 1]):
            with self.subTest(point=point), self.assertRaises(EvaluationError):
                pairwise_metrics(inverse, [{**pairs[0], "point1": point}], inverse.shape)
        records = [
            {"status": "ok", "result": {"pairs": 1, "correct_pairs": 1, "ties": 0}},
            {"status": "ok", "result": {"pairs": 3, "correct_pairs": 0, "ties": 1}},
        ]
        self.assertEqual(_aggregate(records, "da2k")["pair_accuracy"], 0.25)


class EvaluatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-eval-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.predictions = {}
        self.manifests = []
        for dataset, split, shape in (
            ("da2k", "test", (8, 12)),
            ("diode", "val", (8, 12)),
            ("nyuv2", "test", (480, 640)),
            ("kitti", "eigen", (40, 100)),
        ):
            samples = []
            pairs = {}
            for index in range(2):
                image_id = f"images/outdoor/{index}.png" if dataset == "da2k" else str(index)
                key = f"{dataset}:{image_id}"
                image_path = self.root / f"datasets/{dataset}/{index}.png"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (shape[1], shape[0]), (index * 50, 90, 150)).save(image_path)
                gt = np.linspace(1, 6, shape[0] * shape[1], dtype=np.float32).reshape(shape)
                assets = [{**self.asset(image_path), "role": "rgb"}]
                self.predictions[key] = 1 / gt
                if dataset == "da2k":
                    pairs[image_id] = [{"point1": [0, 1], "point2": [4, 8], "closer_point": "point1"}]
                else:
                    depth_path = image_path.with_name(f"{index}-depth.npy")
                    mask_path = image_path.with_name(f"{index}-mask.npy")
                    np.save(depth_path, gt[..., None] if dataset == "diode" else gt)
                    np.save(mask_path, np.ones(shape, dtype=np.float32))
                    assets.extend(
                        [{**self.asset(depth_path), "role": "depth"}, {**self.asset(mask_path), "role": "valid_mask"}]
                    )
                samples.append(
                    {
                        "id": image_id,
                        "image_key": key,
                        "status": "complete",
                        "assets": assets,
                        "domain": "indoors" if index == 0 else "outdoor",
                        "benchmark_index": index,
                    }
                )
            path = self.root / f"manifests/{dataset}/manifest.json"
            annotations = []
            if dataset == "da2k":
                annotation_path = path.with_name("annotations.json")
                self.write_json(annotation_path, pairs)
                annotations.append(self.asset(annotation_path))
            self.write_json(
                path,
                {
                    "schema": 1,
                    "dataset": dataset,
                    "split": split,
                    "role": "eval",
                    "status": "complete",
                    "version": "eigen-697-raw-fixture" if dataset == "kitti" else "fixture",
                    "samples": samples,
                    "sources": [],
                    "annotations": annotations,
                    "benchmark": {"full_count": 697 if dataset == "kitti" else 654},
                },
            )
            self.manifests.append(path)
        self.output = self.root / "results"
        self.command = [
            "eval",
            "depth",
            "--root",
            str(self.root),
            "--model",
            "da3",
            "--output",
            str(self.output),
            "--previews",
            "0",
            "--kitti-split",
            "eigen",
        ]

    def asset(self, path: Path) -> dict[str, Any]:
        return {
            "path": path.relative_to(self.root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": dl._hash(path),
        }

    @staticmethod
    def write_json(path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def predictor(self, path: Path, row: dict[str, Any]) -> Any:
        return self.predictions[row["image_key"]]

    def run_mock(self, arguments: list[str] | None = None) -> int:
        with patch(
            "omni.depth_training.eval_depth._load_predictor", return_value=(self.predictor, {"model": "fixture"})
        ):
            return main(self.command + (arguments or []))

    def test_dry_run_and_complete_reporting(self) -> None:
        with patch(
            "omni.depth_training.eval_depth._load_predictor", side_effect=AssertionError("No model during dry-run")
        ):
            self.assertEqual(main([*self.command, "--dry-run"]), 0)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.run_mock(["--previews", "1", "--save-predictions"]), 0)
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["datasets"]["da2k"]["metrics"]["pair_accuracy"], 1)
        for name in ("diode", "nyuv2", "kitti"):
            report = summary["datasets"][name]
            self.assertEqual(report["successful_images"], 2)
            self.assertFalse(report["full_benchmark"])
            self.assertLess(report["metrics"]["abs_rel"], 1e-6)
        records = [json.loads(line) for line in (self.output / "per_image.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 8)
        self.assertEqual(len(list((self.output / "predictions").glob("*.npz"))), 8)
        self.assertEqual(len(list((self.output / "previews").glob("*.jpg"))), 4)
        self.assertEqual(json.loads((self.output / "failures.json").read_text()), [])
        before = (self.output / "summary.json").read_bytes()
        self.assertEqual(self.run_mock(), 1)
        self.assertEqual((self.output / "summary.json").read_bytes(), before)

    def test_failed_predictions_are_not_hidden_in_averages(self) -> None:
        self.predictions["diode:0"][:] = np.nan
        self.assertEqual(self.run_mock(), 1)
        summary = json.loads((self.output / "summary.json").read_text())
        result = summary["datasets"]["diode"]
        self.assertEqual(summary["status"], "completed_with_failures")
        self.assertIsNone(result["metrics"])
        self.assertIsNotNone(result["successful_only_metrics"])
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["failure_counts"], {"nonfinite_prediction": 1})
        self.assertEqual(len(json.loads((self.output / "failures.json").read_text())), 1)

    def test_fail_fast_marks_unattempted_samples(self) -> None:
        self.predictions["da2k:images/outdoor/0.png"][:] = np.nan
        self.assertEqual(self.run_mock(["--fail-fast"]), 1)
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(summary["status"], "aborted")
        self.assertEqual(summary["datasets"]["diode"]["not_attempted_images"], 2)
        self.assertEqual(summary["datasets"]["da2k"]["not_attempted_images"], 1)

    def test_interruption_preserves_incomplete_reports(self) -> None:
        def interrupted(path: Path, row: dict[str, Any]) -> Any:
            raise KeyboardInterrupt("fixture interruption")

        with patch("omni.depth_training.eval_depth._load_predictor", return_value=(interrupted, {"model": "fixture"})):
            with self.assertRaises(KeyboardInterrupt):
                main(self.command)
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(summary["status"], "aborted")
        self.assertEqual(summary["datasets"]["da2k"]["not_attempted_images"], 2)
        self.assertIn("KeyboardInterrupt", json.loads((self.output / "run.json").read_text())["abort_reason"])

    def test_smoke_limits_and_manifest_ambiguity(self) -> None:
        self.assertEqual(self.run_mock(["--max-images", "1"]), 0)
        result = json.loads((self.output / "summary.json").read_text())["datasets"]["da2k"]
        self.assertEqual(result["selected_images"], 1)
        self.assertEqual(result["manifest_images"], 2)
        self.assertFalse(result["full_benchmark"])
        duplicate = self.root / "manifests/da2k-extra/manifest.json"
        self.write_json(duplicate, json.loads(self.manifests[0].read_text()))
        self.output = self.root / "ambiguous"
        self.command[self.command.index("--output") + 1] = str(self.output)
        self.assertEqual(self.run_mock(), 1)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.run_mock(["--manifest", *map(str, self.manifests)]), 0)

    def test_improved_protocol_is_separate_from_legacy(self) -> None:
        self.command[self.command.index("--kitti-split") + 1] = "eigen_benchmark"
        self.assertEqual(self.run_mock(), 1)
        manifest_path = self.manifests[-1]
        manifest = json.loads(manifest_path.read_text())
        manifest.update(split="eigen_benchmark", version="eigen-benchmark-652-improved-fixture")
        manifest["benchmark"]["full_count"] = 652
        self.write_json(manifest_path, manifest)
        self.assertEqual(self.run_mock(), 0)
        settings = json.loads((self.output / "protocol.json").read_text())
        self.assertEqual(settings["version"], "omni-relative-depth-v2-improved-kitti")
        self.assertEqual(settings["kitti"]["crop"], "none")
        self.assertEqual(settings["kitti"]["split"], "eigen_benchmark")
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(summary["datasets"]["kitti"]["benchmark_full_count"], 652)

    def test_auto_selection_prefers_one_complete_full_manifest(self) -> None:
        original = json.loads(self.manifests[2].read_text())
        original["requested_images"] = None
        template = original["samples"][0]
        original["samples"] = [
            {**template, "id": str(i), "image_key": f"nyuv2:{i}", "benchmark_index": i} for i in range(654)
        ]
        full = self.root / "manifests/nyuv2-full/manifest.json"
        self.write_json(full, original)
        self.assertEqual(self.run_mock(["--benchmarks", "nyuv2", "--max-images", "1"]), 0)
        run = json.loads((self.output / "run.json").read_text())
        self.assertEqual(run["selections"][0]["manifest"]["path"], full.relative_to(self.root).as_posix())
        self.assertEqual(run["selections"][0]["manifest_images"], 654)

    def test_preflight_integrity_and_role_guards(self) -> None:
        manifest_path = self.manifests[1]
        manifest = json.loads(manifest_path.read_text())
        manifest["role"] = "train"
        self.write_json(manifest_path, manifest)
        self.assertEqual(self.run_mock(), 1)
        manifest["role"] = "eval"
        self.write_json(manifest_path, manifest)
        asset = manifest["samples"][0]["assets"][0]
        (self.root / asset["path"]).write_bytes(b"corrupt")
        self.assertEqual(self.run_mock(), 1)
        self.assertFalse(self.output.exists())

    def test_untrained_requires_explicit_opt_in(self) -> None:
        arguments = [
            "eval",
            "depth",
            "--root",
            str(self.root),
            "--output",
            str(self.output),
            "--dry-run",
            "--kitti-split",
            "eigen",
        ]
        self.assertEqual(main(arguments), 1)
        self.assertEqual(main([*arguments, "--allow-untrained"]), 0)


class CheckpointTest(unittest.TestCase):
    def test_head_round_trip_and_base_buffer_guard(self) -> None:
        class Tiny(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base = torch.nn.Linear(2, 2)
                self.base.register_buffer("marker", torch.ones(1))
                self.depth_head = torch.nn.Linear(2, 1)
                self.variant = "seg-nano"

        model = Tiny()
        checkpoint = depth_checkpoint(model, trained=False, metadata={"torch": torch.__version__})
        with tempfile.TemporaryDirectory(prefix="omni-checkpoint-") as temporary:
            path = Path(temporary) / "head.pt"
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                load_depth_checkpoint(model, path)
            with torch.no_grad():
                model.depth_head.weight.add_(3)
            metadata = load_depth_checkpoint(model, path, allow_untrained=True)
            self.assertEqual(metadata["training_status"], "untrained")
            torch.testing.assert_close(model.depth_head.weight, checkpoint["depth_head_state_dict"]["weight"])
            with torch.no_grad():
                model.base.marker.add_(1)
            with self.assertRaises(ValueError):
                load_depth_checkpoint(model, path, allow_untrained=True)
            with torch.no_grad():
                model.base.marker.sub_(1)
            checkpoint["target"] = "metric_depth"
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                load_depth_checkpoint(model, path, allow_untrained=True)


if __name__ == "__main__":
    unittest.main()
