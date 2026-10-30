"""Recipe validation and packaged YAML agreement. No model or dataset required."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import yaml

from omni.depth_training.recipe import NATIVE_RESOLUTION, DepthRecipe

ROOT = Path(__file__).resolve().parents[2]


class RecipeTest(unittest.TestCase):
    def test_legacy_import_uses_same_recipe(self) -> None:
        from omni.depth_training.recipe import DepthRecipe as NewRecipe

        self.assertIs(DepthRecipe, NewRecipe)

    def test_packaged_yaml_matches_defaults(self) -> None:
        payload = yaml.safe_load((ROOT / "src/omni/depth_training/configs/da-adapt.yaml").read_text())
        self.assertIsInstance(payload, dict)
        recipe = DepthRecipe.from_dict(payload)
        for key, value in payload.items():
            self.assertEqual(getattr(recipe, key), value, key)
        self.assertEqual(recipe.effective_batch_size, recipe.batch_size * recipe.accumulation)

    def test_roundtrip_and_replace(self) -> None:
        recipe = DepthRecipe()
        self.assertEqual(DepthRecipe.from_dict(recipe.to_dict()), recipe)
        changed = recipe.replace(epochs=3, space="depth")
        self.assertEqual(changed.epochs, 3)
        self.assertEqual(changed.space, "depth")
        self.assertEqual(recipe.epochs, 20)

    def test_rejects_unknown_and_invalid_values(self) -> None:
        for payload in (
            {"nyuv2_epochs": 10},
            {"space": "meters"},
            {"min_valid_pixels": 4},
            {"gradient_weight": -1.0},
            {"gradient_weight": math.nan},
            {"ranking_temperature": 0.0},
            {"ranking_local_fraction": 1.5},
            {"epochs": 0},
            {"patience": 0},
            {"val_diagnostics": -1},
            {"limit_samples": 0},
            {"lr": 1e-5, "lr_preserve": 1e-6, "min_lr": 1e-5},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                DepthRecipe.from_dict(payload)

    def test_resolutions_cover_every_variant(self) -> None:
        variants = {"seg-nano", "seg-small", "seg-medium", "seg-large", "seg-xlarge", "seg-2xlarge"}
        self.assertEqual(set(NATIVE_RESOLUTION), variants)
        self.assertEqual(NATIVE_RESOLUTION["seg-large"], 504)
