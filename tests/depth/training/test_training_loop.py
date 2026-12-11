"""Optimizer wiring, checkpoint/resume behavior and model-free CLI boundaries."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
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
            # Nearest-neighbor resize preserves exact discrete inverse-depth values {0, 1, 2, 3, 4}.
            depth_map = train_no_crop[0]["targets"]["depth"]["inverse_depth"]
            unique_vals = set(depth_map.unique().tolist())
            self.assertTrue(unique_vals <= {0.0, 1.0, 2.0, 3.0, 4.0}, unique_vals)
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
            with self.assertRaises(ValueError):
                train_depth(
                    model,
                    [sample(0)],
                    [sample(0)],
                    recipe.replace(lr=3e-3, epochs=2),
                    output,
                    device=torch.device("cpu"),
                    resume=output,
                )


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
