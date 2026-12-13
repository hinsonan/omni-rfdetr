"""Optimizer wiring, checkpoint/resume behavior and model-free CLI boundaries."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import cast
from unittest.mock import patch

import torch
from factories import REPO_ROOT, NamedHead, ProbeModel, probe_recipe, sample
from torch import nn

from omni import main
from omni.core.optim import ModelEMA, WarmupCosine
from omni.depth.training.optim import (
    adapter_parameter,
    parameter_groups,
    set_adaptation_stage,
)
from omni.depth.training.recipe import DepthRecipe
from omni.depth.training.train import train_depth

ROOT = REPO_ROOT


class OptimizerTest(unittest.TestCase):
    def test_groups_stages_schedule_and_ema(self) -> None:
        module = NamedHead()
        neck = module.neck
        reassemble = cast(nn.Conv2d, neck.reassemble_stage)
        head = module.head
        groups = {group["name"]: group for group in parameter_groups(module, DepthRecipe())}
        self.assertGreater(groups["adapter_decay"]["lr"], groups["preserve_decay"]["lr"])
        self.assertEqual(groups["adapter_no_decay"]["weight_decay"], 0.0)
        self.assertGreater(groups["preserve_decay"]["weight_decay"], 0.0)
        self.assertEqual(set_adaptation_stage(module, 0, DepthRecipe()), "decoder")
        self.assertTrue(head.weight.requires_grad)
        staged = DepthRecipe(adapt_only_epochs=1)
        self.assertEqual(set_adaptation_stage(module, 0, staged), "adapter")
        self.assertTrue(reassemble.weight.requires_grad)
        self.assertFalse(head.weight.requires_grad)
        self.assertEqual(set_adaptation_stage(module, 1, staged), "decoder")
        self.assertTrue(head.weight.requires_grad)
        self.assertTrue(adapter_parameter("neck.reassemble_stage.layers.0.weight"))

        optimizer = torch.optim.AdamW(module.parameters(), lr=1e-4)
        schedule = WarmupCosine(optimizer, 10, DepthRecipe(warmup_fraction=0.4))
        first = float(optimizer.param_groups[0]["lr"])
        schedule.step()
        second = float(optimizer.param_groups[0]["lr"])
        for _ in range(9):
            schedule.step()
        last = float(optimizer.param_groups[0]["lr"])
        self.assertLess(first, second)
        self.assertGreater(second, last)
        self.assertGreaterEqual(last, 1e-6)

        before = head.weight.detach().clone()
        ema = ModelEMA(module, 0.5)
        with torch.no_grad():
            head.weight.add_(1)
        ema.update(module)
        shadow = ema.state_dict()["head.weight"]
        self.assertFalse(torch.equal(shadow, before))
        self.assertFalse(torch.equal(shadow, head.weight.detach().cpu()))
        ema.load_state_dict(ema.state_dict())


class LoopTest(unittest.TestCase):
    def test_validation_installs_device_local_ema_and_serializes_once(self) -> None:
        original = ModelEMA.state_dict
        calls = 0

        def tracked(ema: ModelEMA) -> dict[str, torch.Tensor]:
            nonlocal calls
            calls += 1
            return original(ema)

        with tempfile.TemporaryDirectory() as directory, patch.object(ModelEMA, "state_dict", tracked):
            output = Path(directory) / "run"
            train_depth(
                ProbeModel(), [sample(0)], [sample(0)], probe_recipe(epochs=1), output, device=torch.device("cpu")
            )
            self.assertEqual(calls, 1)  # Only the resumable-state serialization.
            state = torch.load(output / "checkpoints" / "training_state.pt", map_location="cpu", weights_only=True)
            self.assertTrue(all(value.device.type == "cpu" for value in state["ema"].values()))

    def test_all_invalid_batch_is_counted_as_skipped(self) -> None:
        from omni.depth.training.epoch import validate_epoch

        model = ProbeModel()
        row = sample(0)
        row["targets"]["depth"]["valid_mask"] = torch.zeros((16, 16), dtype=torch.bool)  # type: ignore[index]
        stats = validate_epoch(
            model, model.depth_head, [row], probe_recipe(), torch.device("cpu"), "fp32", 0
        )
        self.assertEqual(stats.images, 0)
        self.assertEqual(stats.skipped, 1)

    def test_run_and_resume_write_auditable_artifacts(self) -> None:
        model = ProbeModel()
        recipe = probe_recipe(epochs=2)
        rows = [sample(index) for index in range(6)]
        val = [sample(index) for index in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            first = train_depth(model, rows, val, recipe, output, device=torch.device("cpu"))
            self.assertEqual(len(first["history"]), 2)
            self.assertTrue(first["base_unchanged"])
            self.assertTrue((output / "checkpoints" / "best_model" / "best_model.pt").is_file())
            self.assertTrue((output / "checkpoints" / "best_model" / "depth_head.pt").is_file())
            best_payload = torch.load(
                output / "checkpoints" / "best_model" / "best_model.pt", map_location="cpu", weights_only=True
            )
            task_payload = torch.load(
                output / "checkpoints" / "best_model" / "depth_head.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(best_payload["kind"], task_payload["kind"])
            self.assertEqual(set(best_payload["depth_head_state_dict"]), set(task_payload["depth_head_state_dict"]))
            for key, value in best_payload["depth_head_state_dict"].items():
                self.assertTrue(torch.equal(value, task_payload["depth_head_state_dict"][key]), key)
            for epoch in (0, 1):
                epoch_dir = output / "checkpoints" / f"epoch-{epoch:04d}"
                self.assertTrue((epoch_dir / "depth_head.pt").is_file())
                epoch_payload = torch.load(epoch_dir / "depth_head.pt", map_location="cpu", weights_only=True)
                periodic = torch.load(epoch_dir / f"epoch-{epoch:04d}.pt", map_location="cpu", weights_only=True)
                self.assertEqual(
                    set(epoch_payload["depth_head_state_dict"]), set(periodic["depth_head_state_dict"])
                )
            self.assertTrue((output / "checkpoints" / "training_state.pt").is_file())
            self.assertTrue((output / "recipe.json").is_file())
            history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
            self.assertEqual([row["epoch"] for row in history], [0, 1])
            self.assertTrue(all(row["train_images"] == 6 for row in history))
            self.assertTrue(all("val_parts" in row and "lr_preserve" in row for row in history))
            from omni.depth.core.checkpoint import load_depth_head

            loaded = load_depth_head(model, output / "checkpoints" / "best_model" / "best_model.pt")
            self.assertEqual(loaded["training_status"], "trained")
            self.assertIn("EMA training-split validation", str(loaded["metadata"]["selection"]))
            self.assertIn("diagnostics", loaded["metadata"])

            resumed = train_depth(
                model, rows, val, recipe.replace(epochs=3), output, device=torch.device("cpu"), resume=output
            )
            self.assertEqual(len(resumed["history"]), 3)
            self.assertEqual(resumed["history"][-1]["epoch"], 2)
            self.assertIsNotNone(resumed["resumed_from"])
            state_after = torch.load(
                output / "checkpoints" / "training_state.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(state_after["ema_updates"], 9)

            with self.assertRaises(ValueError):
                train_depth(model, rows, val, recipe, output, device=torch.device("cpu"))

    def test_validate_epoch_uses_untrimmed_loss_and_strided_diagnostics(self) -> None:
        from omni.depth.training.epoch import validate_epoch

        model = ProbeModel()
        val_rows = [sample(index, offset=float(index) * 0.5) for index in range(10)]
        recipe_trimmed = probe_recipe(ssi_trim=0.4, batch_size=2)
        recipe_untrimmed = probe_recipe(ssi_trim=0.0, batch_size=2)
        summary_trimmed = validate_epoch(
            model, model.depth_head, val_rows, recipe_trimmed, torch.device("cpu"), "fp32", 0, diagnostics=4
        )
        summary_untrimmed = validate_epoch(
            model, model.depth_head, val_rows, recipe_untrimmed, torch.device("cpu"), "fp32", 0, diagnostics=4
        )
        self.assertAlmostEqual(summary_trimmed.loss, summary_untrimmed.loss, places=6)
        self.assertEqual(len(summary_trimmed.samples), 4)
        # Strided sampling over 10 items with count=4 picks indices {0, 2, 5, 7}, not {0, 1, 2, 3}.
        captured_means = [float(item.target.mean()) for item in summary_trimmed.samples]
        expected_means = [float(val_rows[i]["targets"]["depth"]["inverse_depth"].mean()) for i in (0, 2, 5, 7)]
        for actual, expected in zip(captured_means, expected_means, strict=True):
            self.assertAlmostEqual(actual, expected, places=5)

    def test_random_head_and_precision_auto_cli_defaults(self) -> None:
        import argparse

        from omni.depth.training.cli import _device_precision, _recipe, add_parser

        parser = argparse.ArgumentParser()
        add_parser(parser.add_subparsers(dest="command", required=True))
        parsed = parser.parse_args(["train", "depth", "--random-head", "--lr", "3e-4"])
        self.assertEqual(parsed.precision, "auto")
        recipe = _recipe(parsed)
        self.assertEqual(recipe.adapt_only_epochs, 0)
        self.assertEqual(recipe.lr_preserve, 3e-4)

        cpu_args = parser.parse_args(["train", "depth", "--device", "cpu"])
        device, precision = _device_precision(cpu_args)
        self.assertEqual(device.type, "cpu")
        self.assertEqual(precision, "fp32")

    def test_dataset_nearest_depth_resize_and_synchronized_crop(self) -> None:
        from factories import make_collection_root

        from omni.data.collection import CollectionConfig, prepare_collection
        from omni.depth.training.build import build_datasets

        with tempfile.TemporaryDirectory() as directory:
            fixture = make_collection_root(Path(directory))
            config = CollectionConfig(
                root=fixture.root,
                name="fixture",
                train_manifest=fixture.paths["train"],
                val_manifest=fixture.paths["val"],
                depth_manifest=fixture.paths["depth"],
            )
            self.assertEqual(prepare_collection(config), 0)
            train_no_crop, val = build_datasets(fixture.output, image_size=16, horizontal_flip=0.0, crop_prob=0.0)
            # Depth values are resampled (bilinear, full-coverage validity), so only the range is pinned here.
            depth_map = train_no_crop[0]["targets"]["depth"]["inverse_depth"]
            self.assertTrue(float(depth_map.min()) >= 0.0 and float(depth_map.max()) <= 4.0)
            self.assertEqual(val[0]["geometry"]["crop"], None)

            # Synchronized random resized crop is deterministic per (seed, epoch, sample_id) and changes across epochs.
            cropped_a, _ = build_datasets(
                fixture.output, image_size=16, horizontal_flip=0.0, crop_prob=1.0, seed=11
            )
            cropped_b, _ = build_datasets(
                fixture.output, image_size=16, horizontal_flip=0.0, crop_prob=1.0, seed=11
            )
            item_a = cropped_a[0]
            item_b = cropped_b[0]
            self.assertIsNotNone(item_a["geometry"]["crop"])
            self.assertEqual(item_a["image"].shape, (3, 16, 16))
            self.assertEqual(item_a["targets"]["depth"]["inverse_depth"].shape, (16, 16))
            torch.testing.assert_close(item_a["image"], item_b["image"])
            torch.testing.assert_close(
                item_a["targets"]["depth"]["inverse_depth"], item_b["targets"]["depth"]["inverse_depth"]
            )
            cropped_a.set_epoch(1)
            self.assertNotEqual(cropped_a[0]["geometry"]["crop"], item_a["geometry"]["crop"])

    def test_changed_recipe_cannot_resume(self) -> None:
        model = ProbeModel()
        recipe = probe_recipe(epochs=1)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            train_depth(model, [sample(0)], [sample(0)], recipe, output, device=torch.device("cpu"))
            for changes in ({"lr": 3e-3}, {"gradient_weight": 3.0}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    train_depth(
                        model,
                        [sample(0)],
                        [sample(0)],
                        recipe.replace(**changes, epochs=2),
                        output,
                        device=torch.device("cpu"),
                        resume=output,
                    )

    def test_resume_selection_metric_recomputes_best_and_patience_from_history(self) -> None:
        from omni.depth.training.epoch import EpochSummary

        model = ProbeModel()
        rows = [sample(index) for index in range(2)]
        losses = [10.0 - epoch for epoch in range(10)] + [1.1, 1.2]
        diagnostics = [
            {"images": 1.0, "failures": 0.0, "abs_rel": 0.1 + epoch}
            for epoch in range(10)
        ] + [
            {"images": 1.0, "failures": 0.0, "abs_rel": 10.1},
            {"images": 1.0, "failures": 0.0, "abs_rel": 11.1},
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"

            def fake_train_and_validate(*args: object, **kwargs: object) -> tuple[EpochSummary, EpochSummary]:
                epoch = int(args[-1])
                return (
                    EpochSummary(loss=1.0, images=1, skipped=0, loss_parts={}),
                    EpochSummary(loss=losses[epoch], images=1, skipped=0, loss_parts={}),
                )

            with patch(
                "omni.depth.training.train._train_and_validate", side_effect=fake_train_and_validate
            ), patch("omni.depth.training.train.depth_diagnostics", side_effect=diagnostics):
                initial = train_depth(
                    model,
                    rows,
                    rows,
                    probe_recipe(epochs=10, patience=20, selection_metric="val_abs_rel"),
                    output,
                    device=torch.device("cpu"),
                    keep_checkpoints=20,
                    report=False,
                )
                self.assertEqual(initial["best_epoch"], 0)
                resumed = train_depth(
                    model,
                    rows,
                    rows,
                    probe_recipe(epochs=20, patience=2, selection_metric="val_loss"),
                    output,
                    device=torch.device("cpu"),
                    resume=output,
                    keep_checkpoints=20,
                    report=False,
                )

            self.assertEqual([row["epoch"] for row in resumed["history"]], list(range(12)))
            self.assertEqual(resumed["best_epoch"], 9)
            self.assertAlmostEqual(resumed["best_loss"], 1.0)
            best = torch.load(
                output / "checkpoints" / "best_model" / "best_model.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(best["metadata"]["epoch"], 9)
            self.assertEqual(best["metadata"]["selection_metric"], "val_abs_rel")
            active_recipe = json.loads((output / "recipe.json").read_text())
            self.assertEqual(active_recipe["selection_metric"], "val_loss")
            self.assertEqual(active_recipe["patience"], 2)
            self.assertEqual(active_recipe["epochs"], 20)

    def test_resume_with_changed_patience(self) -> None:
        model = ProbeModel()
        rows = [sample(0), sample(1)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            train_depth(
                model, rows, rows, probe_recipe(epochs=1, patience=8), output, device=torch.device("cpu"),
                report=False,
            )
            result = train_depth(
                model,
                rows,
                rows,
                probe_recipe(epochs=2, patience=1),
                output,
                device=torch.device("cpu"),
                resume=output,
                report=False,
            )
            self.assertEqual(len(result["history"]), 2)
            self.assertEqual(json.loads((output / "recipe.json").read_text())["patience"], 1)

    def test_selection_metric_picks_best_epoch_and_logs_sources(self) -> None:
        model = ProbeModel()
        rows = [{**sample(index), "sample_id": f"{'coco' if index % 2 else 'trans'}/{index}.jpg"} for index in range(6)]
        val = [{**sample(index), "sample_id": f"{'coco' if index % 2 else 'trans'}/{index}.jpg"} for index in range(4)]
        for metric in ("val_loss", "val_abs_rel", "val_delta1"):
            with self.subTest(metric=metric), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "run"
                recipe = probe_recipe(epochs=3, selection_metric=metric, val_diagnostics=4)
                result = train_depth(model, rows, val, recipe, output, device=torch.device("cpu"))
                history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
                objectives = [row["monitored_loss"] for row in history]
                self.assertEqual(result["best_epoch"], objectives.index(min(objectives)))
                self.assertAlmostEqual(result["best_loss"], min(objectives))
                for row in history:
                    self.assertEqual(row["selection_metric"], metric)
                    expected = {
                        "val_loss": row["val_loss"],
                        "val_abs_rel": row["diagnostics"]["abs_rel"],
                        "val_delta1": 1.0 - row["diagnostics"]["delta1"],
                    }[metric]
                    self.assertAlmostEqual(row["monitored_loss"], expected, places=6)
                    self.assertEqual(set(row["val_sources"]), {"coco", "trans"})
                    self.assertEqual(sum(stats["images"] for stats in row["val_sources"].values()), row["val_images"])
                    self.assertGreaterEqual(row["failure_rate"], 0.0)
                    self.assertLessEqual(row["failure_rate"], 1.0)
                best = torch.load(
                    output / "checkpoints" / "best_model" / "best_model.pt", map_location="cpu", weights_only=True
                )
                self.assertEqual(best["metadata"]["selection_metric"], metric)

    def test_monitored_value_without_scored_images_cannot_win(self) -> None:
        from omni.depth.training.epoch import EpochSummary
        from omni.depth.training.train import _monitored_value

        summary = EpochSummary(loss=0.5, images=1, skipped=0, loss_parts={})
        unscored = {"images": 0.0, "failures": 3.0}
        self.assertEqual(_monitored_value(probe_recipe(selection_metric="val_loss"), summary, unscored), (0.5, False))
        self.assertEqual(
            _monitored_value(probe_recipe(selection_metric="val_abs_rel"), summary, unscored), (float("inf"), False)
        )
        self.assertEqual(
            _monitored_value(probe_recipe(selection_metric="val_delta1"), summary, unscored), (float("-inf"), True)
        )

    def test_validate_epoch_splits_loss_by_source(self) -> None:
        from omni.depth.training.epoch import validate_epoch

        model = ProbeModel()
        rows = [
            {**sample(0), "sample_id": "coco/a.jpg"},
            {**sample(1), "sample_id": "trans/b.png"},
            {**sample(2), "sample_id": "coco/c.jpg"},
            {**sample(3), "source": "explicit", "sample_id": "coco/d.jpg"},
            {**sample(4), "sample_id": "flat.jpg"},
        ]
        summary = validate_epoch(
            model, model.depth_head, rows, probe_recipe(batch_size=2), torch.device("cpu"), "fp32", 0
        )
        self.assertEqual(set(summary.source_losses), {"coco", "trans", "explicit", "root"})
        self.assertEqual(sum(stats["images"] for stats in summary.source_losses.values()), summary.images)
        self.assertEqual(summary.source_losses["coco"]["images"], 2.0)
        self.assertEqual(summary.source_losses["explicit"]["images"], 1.0)


class ImageSplitTest(unittest.TestCase):
    def test_stratify_by_dir_gives_each_source_its_share(self) -> None:
        from omni.data.image_source import scan_image_directory

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "images"
            for name, count in (("coco", 20), ("trans", 10)):
                (root / name).mkdir(parents=True)
                for index in range(count):
                    (root / name / f"{index:04d}.jpg").write_bytes(b"x" * (10 + index))
            for index in range(5):
                (root / f"flat{index}.jpg").write_bytes(b"y" * (100 + index))
            split_out = Path(directory) / "split"
            rows = scan_image_directory(root, holdout_fraction=0.2, stratify_by_dir=True, split_out=split_out)
            counts: dict[str, dict[str, int]] = {}
            for row in rows:
                source = row["sample_id"].split("/", 1)[0] if "/" in row["sample_id"] else "root"
                counts.setdefault(source, {"train": 0, "valid": 0})[row["partition"]] += 1
            self.assertEqual(counts["coco"]["valid"], 4)
            self.assertEqual(counts["trans"]["valid"], 2)
            self.assertEqual(counts["root"]["valid"], 1)
            manifest = json.loads((split_out / "manifest.json").read_text())
            self.assertIs(manifest["stratify_by_dir"], True)


class DiskPreflightTest(unittest.TestCase):
    def test_low_disk_refuses_unless_overridden(self) -> None:
        import argparse
        from collections import namedtuple

        from omni.depth.training.cli import _estimated_cache_bytes, _preflight_disk, _recipe, add_parser

        parser = argparse.ArgumentParser()
        add_parser(parser.add_subparsers(dest="command", required=True))
        rows = [{"sample_id": f"{index}.jpg"} for index in range(1000)]
        expected = _estimated_cache_bytes(1000, 504)
        self.assertEqual(expected, 1000 * (int(504 * 504 * 0.75 * 2) + 4096))
        self.assertEqual(_estimated_cache_bytes(1000, 504, "float32"), 1000 * (int(504 * 504 * 0.75 * 4) + 4096))
        self.assertEqual(_estimated_cache_bytes(0, 504), 0)
        self.assertEqual(
            _recipe(parser.parse_args(["train", "depth", "--selection-metric", "val_delta1"])).selection_metric,
            "val_delta1",
        )
        usage = namedtuple("usage", "total used free")
        reserve = 5 * 1024**3
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            args = parser.parse_args(["train", "depth", "--images", directory])
            with patch("omni.depth.training.cli.shutil.disk_usage", return_value=usage(0, 0, expected + reserve - 1)):
                with self.assertRaisesRegex(ValueError, "allow-low-disk"):
                    _preflight_disk(cache, rows, args)
                overridden = parser.parse_args(["train", "depth", "--images", directory, "--allow-low-disk"])
                _preflight_disk(cache, rows, overridden)
            with patch("omni.depth.training.cli.shutil.disk_usage", return_value=usage(0, 0, expected + reserve)):
                _preflight_disk(cache, rows, args)


class CliTest(unittest.TestCase):
    def test_dry_run_without_collection_fails(self) -> None:
        self.assertEqual(main(["train", "depth", "--dry-run"]), 1)

    def test_dry_run_validates_a_collection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = {
                "schema": 1,
                "kind": "omni-depth-dataset",
                "counts": {"train": 3, "valid": 1},
                "files": {
                    "train": {"path": "train.jsonl"},
                    "valid": {"path": "valid/depth.jsonl"},
                    "taxonomy": {"path": "taxonomy.json"},
                },
            }
            (root / "dataset.json").write_text(json.dumps(payload))
            self.assertEqual(
                main(["train", "depth", "--dry-run", "--collection", str(root)]),
                0,
            )
            payload["kind"] = "something-else"
            (root / "dataset.json").write_text(json.dumps(payload))
            self.assertEqual(main(["train", "depth", "--dry-run", "--collection", str(root)]), 1)

    def test_help_does_not_import_torch_or_rfdetr(self) -> None:
        script = """
import sys
blocked = ("torch", "rfdetr", "torchvision", "transformers")

class Blocker:
    def find_spec(self, name, path, target=None):
        if name in blocked or name.split(".")[0] in blocked:
            raise ImportError(name)
        return None

sys.meta_path.insert(0, Blocker())
from omni import main
for argv in (["--help"], ["data", "prepare", "depth", "--help"], ["train", "depth", "--help"],
             ["eval", "compare", "--help"], ["eval", "depth", "--help"]):
    try:
        main(argv)
    except SystemExit as error:
        if error.code not in (0, None):
            raise SystemExit(error.code)
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env={"PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"},
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_images_dry_run_reports_a_saved_split_index(self) -> None:
        """A dry run names the index it reused, and --verify-bytes re-stats it."""
        from omni.data.image_source import scan_image_directory

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "images"
            root.mkdir()
            for index in range(60):
                (root / f"{index:04d}.jpg").write_bytes(b"x" * (10 + index))
            splits = Path(directory) / "splits"
            scan_image_directory(root, holdout_fraction=0.25, split_out=splits)
            cache = Path(directory) / "cache"
            argv = [
                "train", "depth", "--dry-run", "--images", str(root),
                "--split", str(splits), "--cache", str(cache),
            ]
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(argv), 0)
            self.assertIn("split_rows=index", output.getvalue())
            self.assertIn("--verify-bytes", output.getvalue())
            self.assertFalse(cache.exists(), "a dry run must not create the cache")

            (root / "0000.jpg").unlink()
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([*argv, "--verify-bytes"]), 1)

    def test_default_dry_run_reuses_the_cache_split_until_rescan(self) -> None:
        """A matching cache split is reused without a scan; --rescan picks up new images."""
        import re

        from omni.data.image_source import scan_image_directory

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "images"
            root.mkdir()
            for index in range(400):
                (root / f"{index:04d}.jpg").write_bytes(b"x" * (10 + index))
            cache = Path(directory) / "cache"
            rows = scan_image_directory(root, split_out=cache / "splits")
            argv = ["train", "depth", "--dry-run", "--images", str(root), "--cache", str(cache)]

            def run(extra: list[str]) -> tuple[int, str]:
                output = io.StringIO()
                with redirect_stdout(output):
                    code = main([*argv, *extra])
                return code, output.getvalue()

            def counts(text: str) -> tuple[int, int]:
                match = re.search(r"train=(\d+) val=(\d+)", text)
                assert match is not None, text
                return int(match.group(1)), int(match.group(2))

            expected = (
                sum(row["partition"] == "train" for row in rows),
                sum(row["partition"] == "valid" for row in rows),
            )
            with patch("omni.data.image_source.scan_image_directory", side_effect=AssertionError("unexpected scan")):
                code, text = run([])
                self.assertEqual(code, 0)
                self.assertIn("Reusing split", text)
                self.assertIn("split_rows=index", text)
                self.assertEqual(counts(text), expected)
                (root / "new.jpg").write_bytes(b"added-later")
                code, text = run([])
                self.assertEqual(code, 0)
                self.assertEqual(counts(text), expected)

            code, text = run(["--rescan"])
            self.assertEqual(code, 0)
            self.assertNotIn("Reusing split", text)
            train, valid = counts(text)
            self.assertEqual(train + valid, sum(expected) + 1)
            manifest = json.loads((cache / "splits" / "manifest.json").read_text())
            self.assertEqual(manifest["counts"], {"train": expected[0], "valid": expected[1]})

    def test_images_dry_run_writes_nothing_and_validates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "images"
            root.mkdir()
            for index in range(60):
                (root / f"{index:04d}.jpg").write_bytes(b"x" * (10 + index))
            cache = Path(directory) / "cache"
            self.assertEqual(
                main([
                    "train", "depth", "--dry-run", "--images", str(root),
                    "--holdout-fraction", "0.25", "--cache", str(cache),
                ]),
                0,
            )
            self.assertFalse(cache.exists(), "a dry run must not create the cache")

    def test_images_rejects_conflicting_flags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "images"
            root.mkdir()
            (root / "0000.jpg").write_bytes(b"x")
            base = ["train", "depth", "--dry-run", "--images", str(root),
                    "--holdout-fraction", "0.5"]
            self.assertEqual(main(base + ["--collection", str(root)]), 1)
            self.assertEqual(main(base + ["--split", str(root)]), 1)
            self.assertEqual(main(base + ["--teacher-resolution", "0"]), 1)

    def test_images_dry_run_is_model_free(self) -> None:
        script = """
import sys
blocked = ("torch", "rfdetr", "torchvision", "transformers")
class Blocker:
    def find_spec(self, name, path, target=None):
        if name in blocked or name.split(".")[0] in blocked:
            raise ImportError(name)
        return None
sys.meta_path.insert(0, Blocker())
from omni import main
raise SystemExit(main(["train", "depth", "--dry-run", "--images", sys.argv[1],
                       "--holdout-fraction", "0.25"]))
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "images"
            root.mkdir()
            for index in range(40):
                (root / f"{index:04d}.jpg").write_bytes(b"x" * (10 + index))
            completed = subprocess.run(
                [sys.executable, "-c", script, str(root)],
                cwd=REPO_ROOT,
                env={"PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"},
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertFalse((Path(f"{root}.cache")).exists())
