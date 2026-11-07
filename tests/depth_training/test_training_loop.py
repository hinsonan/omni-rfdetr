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
from omni.depth_training.training.common.optim import ModelEMA, WarmupCosine
from omni.depth_training.training.depth.optim import (
    adapter_parameter,
    parameter_groups,
    set_adaptation_stage,
)
from omni.depth_training.training.depth.recipe import DepthRecipe
from omni.depth_training.training.depth.train import train_depth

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
        self.assertEqual(set_adaptation_stage(module, 0, DepthRecipe()), "adapter")
        self.assertTrue(reassemble.weight.requires_grad)
        self.assertFalse(head.weight.requires_grad)
        self.assertEqual(set_adaptation_stage(module, 1, DepthRecipe()), "decoder")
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
            state = torch.load(output / "training_state.pt", map_location="cpu", weights_only=True)
            self.assertTrue(all(value.device.type == "cpu" for value in state["ema"].values()))

    def test_all_invalid_batch_is_counted_as_skipped(self) -> None:
        from omni.depth_training.training.depth.epoch import validate_epoch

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
            self.assertTrue((output / "depth_head.pt").is_file())
            self.assertTrue((output / "training_state.pt").is_file())
            self.assertTrue((output / "recipe.json").is_file())
            history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
            self.assertEqual([row["epoch"] for row in history], [0, 1])
            self.assertTrue(all(row["train_images"] == 6 for row in history))
            self.assertTrue(all("val_parts" in row and "lr_preserve" in row for row in history))
            from omni.depth_training.core.checkpoint import load_depth_head

            loaded = load_depth_head(model, output / "depth_head.pt")
            self.assertEqual(loaded["training_status"], "trained")
            self.assertIn("EMA collection validation", str(loaded["metadata"]["selection"]))
            self.assertIn("diagnostics", loaded["metadata"])

            resumed = train_depth(
                model, rows, val, recipe.replace(epochs=3), output, device=torch.device("cpu"), resume=output
            )
            self.assertEqual(len(resumed["history"]), 3)
            self.assertEqual(resumed["history"][-1]["epoch"], 2)
            self.assertIsNotNone(resumed["resumed_from"])

            with self.assertRaises(ValueError):
                train_depth(model, rows, val, recipe, output, device=torch.device("cpu"))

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
    def test_self_check_and_missing_collection(self) -> None:
        self.assertEqual(main(["train", "depth", "--self-check"]), 0)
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
