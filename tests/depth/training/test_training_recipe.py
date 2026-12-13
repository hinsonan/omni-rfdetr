"""Recipe validation and packaged YAML agreement. No model or dataset required."""

from __future__ import annotations

import math
import unittest

import yaml
from factories import REPO_ROOT

from omni.core.runtime import NATIVE_RESOLUTION
from omni.depth.training.recipe import DepthRecipe


class RecipeTest(unittest.TestCase):
    def test_packaged_yaml_matches_defaults(self) -> None:
        payload = yaml.safe_load(
            (REPO_ROOT / "src/omni/depth/training/configs/da-adapt.yaml").read_text()
        )
        self.assertIsInstance(payload, dict)
        # Optional smoke limits default to None and are intentionally left out.
        defaults = {key: value for key, value in DepthRecipe().to_dict().items() if value is not None}
        self.assertEqual(payload, defaults)
        recipe = DepthRecipe.from_dict(payload)
        self.assertEqual(recipe.effective_batch_size, recipe.batch_size * recipe.accumulation)

    def test_tuned_v2_recipe_loads(self) -> None:
        recipe = DepthRecipe.from_yaml(
            REPO_ROOT / "src/omni/depth/training/configs/da-adapt-v2.yaml"
        )
        self.assertEqual(recipe.name, "da-adapt-v2")
        self.assertEqual(recipe.ema_decay, 0.999)
        self.assertEqual(recipe.crop_prob, 0.7)
        self.assertEqual(recipe.crop_scale, (0.4, 1.0))
        self.assertEqual(recipe.gradient_weight, 2.5)
        self.assertEqual(recipe.ranking_weight, 0.25)
        self.assertEqual(recipe.ranking_pairs, 4096)
        self.assertEqual(recipe.ranking_local_fraction, 0.35)
        self.assertEqual(recipe.selection_metric, "val_loss")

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
            {"crop_prob": -0.1},
            {"crop_prob": 1.5},
            {"crop_scale": [0.8, 0.5]},
            {"crop_scale": [0.0, 1.0]},
            {"crop_ratio": [1.5, 0.5]},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                DepthRecipe.from_dict(payload)

    def test_selection_and_loss_fields_defaults_and_validation(self) -> None:
        recipe = DepthRecipe()
        self.assertEqual(recipe.selection_metric, "val_loss")
        self.assertEqual(recipe.negative_weight, 1.0)
        self.assertEqual(recipe.mask_erode_px, 0)
        self.assertEqual(recipe.val_diagnostics, 512)
        accepted = DepthRecipe.from_dict(
            {"selection_metric": "val_abs_rel", "negative_weight": 0.0, "mask_erode_px": 2}
        )
        self.assertEqual(accepted.selection_metric, "val_abs_rel")
        self.assertEqual(accepted.mask_erode_px, 2)
        for payload in (
            {"negative_weight": -0.5},
            {"negative_weight": math.inf},
            {"mask_erode_px": -1},
            {"mask_erode_px": 1.5},
            {"mask_erode_px": True},
            {"selection_metric": "val_accuracy"},
            {"selection_metric": "val_delta1", "val_diagnostics": 0},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                DepthRecipe.from_dict(payload)
        loss_only = DepthRecipe.from_dict({"selection_metric": "val_loss", "val_diagnostics": 0})
        self.assertEqual(loss_only.val_diagnostics, 0)

    def test_resolutions_cover_every_variant(self) -> None:
        variants = {"seg-nano", "seg-small", "seg-medium", "seg-large", "seg-xlarge", "seg-2xlarge"}
        self.assertEqual(set(NATIVE_RESOLUTION), variants)
        self.assertEqual(NATIVE_RESOLUTION["seg-large"], 504)
