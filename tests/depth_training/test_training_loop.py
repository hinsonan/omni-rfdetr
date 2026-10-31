"""Optimizer wiring, checkpoint/resume behavior and model-free CLI boundaries."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from omni import main
from omni.depth_training.loop import fit_depth
from omni.depth_training.optim import (
    ModelEMA,
    WarmupCosine,
    adapter_parameter,
    parameter_groups,
    set_adaptation_stage,
)
from omni.depth_training.recipe import DepthRecipe

ROOT = Path(__file__).resolve().parents[2]


def _pattern(height: int = 16, width: int = 16) -> torch.Tensor:
    y = torch.linspace(0.25, 1.8, height)
    x = torch.linspace(0.4, 1.4, width)
    return y[:, None] * x[None, :] + 0.2


def _sample(index: int) -> dict[str, object]:
    target = _pattern() + index * 0.01
    image = (target / target.max()).unsqueeze(0).repeat(3, 1, 1)
    return {
        "image": image.float().clamp(0, 1),
        "targets": {
            "depth": {
                "inverse_depth": target.float(),
                "valid_mask": torch.ones_like(target, dtype=torch.bool),
            }
        },
    }


def _probe_recipe(**changes: object) -> DepthRecipe:
    payload = {
        **DepthRecipe().to_dict(),
        "batch_size": 2,
        "accumulation": 1,
        "workers": 0,
        "photometric": False,
        "horizontal_flip": 0.0,
        "adapt_only_epochs": 0,
        "gradient_scales": 2,
        "ranking_pairs": 32,
        "ranking_weight": 0.0,
        "lr": 1e-2,
        "lr_preserve": 1e-2,
        "val_diagnostics": 2,
        "patience": 5,
    }
    payload.update(changes)
    return DepthRecipe.from_dict(payload)


class _NamedHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.neck = nn.Module()
        self.neck.reassemble_stage = nn.Conv2d(1, 1, 1)
        self.neck.convs = nn.Conv2d(1, 1, 1)
        self.neck.fusion_stage = nn.Conv2d(1, 1, 1)
        self.head = nn.Conv2d(1, 1, 1)
        self.norm = nn.BatchNorm2d(1)


class _Probe(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.variant = "seg-nano"
        self.base = nn.Linear(1, 1)
        self.depth_head = nn.Conv2d(3, 1, 1)
        self.means = (0.485, 0.456, 0.406)
        self.stds = (0.229, 0.224, 0.225)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, images: torch.Tensor, *, tasks: object = ("depth",)) -> dict[str, torch.Tensor]:
        del tasks
        return {"pred_depth": F.softplus(self.depth_head(images))}


class OptimizerTest(unittest.TestCase):
    def test_groups_stages_schedule_and_ema(self) -> None:
        module = _NamedHead()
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
    def test_all_invalid_batch_is_counted_as_skipped(self) -> None:
        from omni.depth_training.loop import _run_epoch

        model = _Probe()
        sample = _sample(0)
        sample["targets"]["depth"]["valid_mask"] = torch.zeros((16, 16), dtype=torch.bool)  # type: ignore[index]
        stats = _run_epoch(
            model, model.depth_head, [sample], _probe_recipe(), torch.device("cpu"), "fp32", 0, train=False
        )
        self.assertEqual(stats.images, 0)
        self.assertEqual(stats.skipped, 1)

    def test_run_and_resume_write_auditable_artifacts(self) -> None:
        model = _Probe()
        recipe = _probe_recipe(epochs=2)
        rows = [_sample(index) for index in range(6)]
        val = [_sample(index) for index in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            first = fit_depth(model, rows, val, recipe, output, device=torch.device("cpu"))
            self.assertEqual(len(first["history"]), 2)
            self.assertTrue(first["base_unchanged"])
            self.assertTrue((output / "depth_head.pt").is_file())
            self.assertTrue((output / "training_state.pt").is_file())
            self.assertTrue((output / "recipe.json").is_file())
            history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
            self.assertEqual([row["epoch"] for row in history], [0, 1])
            self.assertTrue(all(row["train_images"] == 6 for row in history))
            self.assertTrue(all("val_parts" in row and "lr_preserve" in row for row in history))
            from omni.depth_training.eval_depth import load_depth_checkpoint

            loaded = load_depth_checkpoint(model, output / "depth_head.pt")
            self.assertEqual(loaded["training_status"], "trained")
            self.assertIn("EMA collection validation", str(loaded["metadata"]["selection"]))
            self.assertIn("diagnostics", loaded["metadata"])

            resumed = fit_depth(
                model, rows, val, recipe.replace(epochs=3), output, device=torch.device("cpu"), resume=output
            )
            self.assertEqual(len(resumed["history"]), 3)
            self.assertEqual(resumed["history"][-1]["epoch"], 2)
            self.assertIsNotNone(resumed["resumed_from"])

            with self.assertRaises(ValueError):
                fit_depth(model, rows, val, recipe, output, device=torch.device("cpu"))

    def test_changed_recipe_cannot_resume(self) -> None:
        model = _Probe()
        recipe = _probe_recipe(epochs=1)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            fit_depth(model, [_sample(0)], [_sample(0)], recipe, output, device=torch.device("cpu"))
            with self.assertRaises(ValueError):
                fit_depth(
                    model,
                    [_sample(0)],
                    [_sample(0)],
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
                "kind": "omni-training-collection",
                "counts": {"train": 3, "val": 1},
                "files": {
                    "train": {"path": "train.jsonl"},
                    "val": {"path": "val.jsonl"},
                    "taxonomy": {"path": "taxonomy.json"},
                },
            }
            (root / "collection.json").write_text(json.dumps(payload))
            self.assertEqual(
                main(["train", "depth", "--dry-run", "--collection", str(root)]),
                0,
            )
            payload["kind"] = "something-else"
            (root / "collection.json").write_text(json.dumps(payload))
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
for argv in (["--help"], ["train", "depth", "--help"], ["eval", "compare", "--help"], ["eval", "depth", "--help"]):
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
