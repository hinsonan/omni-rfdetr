"""Depth-adaptation recipe, loss and CLI. No RF-DETR download."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import torch
import yaml

from omni import main
from omni.training.recipe import DepthRecipe
from omni.training.verify import self_check

ROOT = Path(__file__).resolve().parents[1]


class RecipeTest(unittest.TestCase):
    def test_packaged_yaml_matches_defaults(self) -> None:
        payload = yaml.safe_load((ROOT / "configs/depth/da-adapt.yaml").read_text())
        self.assertEqual(DepthRecipe.from_dict(payload).to_dict(), {**DepthRecipe().to_dict(), **payload})
        for key, value in payload.items():
            self.assertEqual(getattr(DepthRecipe(), key), value)

    def test_rejects_benchmark_unsafe_and_unknown_keys(self) -> None:
        with self.assertRaises(ValueError):
            DepthRecipe(min_valid_pixels=4)
        with self.assertRaises(ValueError):
            DepthRecipe.from_dict({"nyuv2_epochs": 10})
        with self.assertRaises(ValueError):
            DepthRecipe(gradient_weight=float("nan"))


class SelfCheckTest(unittest.TestCase):
    def test_probe_and_checkpoint_roundtrip(self) -> None:
        self.assertEqual(self_check(), 0)


class HelpTest(unittest.TestCase):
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
for argv in (["train", "depth", "--help"], ["eval", "compare", "--help"], ["--help"]):
    try:
        main(argv)
    except SystemExit as error:
        if error.code not in (0, None):
            raise SystemExit(error.code)
"""
        env = {"PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"}
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_cli_self_check(self) -> None:
        self.assertEqual(main(["train", "depth", "--self-check"]), 0)

    def test_dry_run_requires_a_collection(self) -> None:
        self.assertEqual(main(["train", "depth", "--dry-run"]), 1)


class FiniteLossTest(unittest.TestCase):
    def test_ranking_prefers_the_true_order(self) -> None:
        from omni.training.losses import adaptation_loss

        recipe = DepthRecipe(gradient_weight=0, order_penalty=0, ranking_weight=1, ssi_trim=0)
        target = torch.linspace(0.2, 2.0, 64).reshape(8, 8)
        valid = torch.ones_like(target, dtype=torch.bool)
        torch.manual_seed(0)
        correct = adaptation_loss(target, target, valid, recipe).total
        torch.manual_seed(0)
        reversed_map = target.max() + target.min() - target
        wrong = adaptation_loss(reversed_map, target, valid, recipe).total
        self.assertLess(float(correct), float(wrong))
