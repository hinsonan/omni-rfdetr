"""Recipe validation and packaged YAML agreement. No model or dataset required."""

from __future__ import annotations

import math

import pytest
import yaml
from factories import REPO_ROOT

from omni.core.runtime import NATIVE_RESOLUTION
from omni.depth.training.recipe import DepthRecipe


def test_packaged_yaml_matches_defaults() -> None:
    payload = yaml.safe_load((REPO_ROOT / "src/omni/depth/training/configs/da-adapt.yaml").read_text())
    assert isinstance(payload, dict)
    # Optional smoke limits default to None and are intentionally left out.
    defaults = {key: value for key, value in DepthRecipe().to_dict().items() if value is not None}
    assert payload == defaults
    recipe = DepthRecipe.from_dict(payload)
    assert recipe.effective_batch_size == recipe.batch_size * recipe.accumulation


def test_tuned_v2_recipe_loads() -> None:
    recipe = DepthRecipe.from_yaml(REPO_ROOT / "src/omni/depth/training/configs/da-adapt-v2.yaml")
    assert recipe.name == "da-adapt-v2"
    assert recipe.ema_decay == 0.999
    assert recipe.crop_prob == 0.7
    assert recipe.crop_scale == (0.4, 1.0)
    assert recipe.gradient_weight == 2.5
    assert recipe.ranking_weight == 0.25
    assert recipe.ranking_pairs == 4096
    assert recipe.ranking_local_fraction == 0.35
    assert recipe.ranking_local_gap_factor == 0.001
    assert recipe.selection_metric == "val_abs_rel_macro"
    assert recipe.ranking_hard_fraction == 0.0


def test_roundtrip_and_replace() -> None:
    recipe = DepthRecipe()
    assert DepthRecipe.from_dict(recipe.to_dict()) == recipe
    changed = recipe.replace(epochs=3, space="depth")
    assert changed.epochs == 3
    assert changed.space == "depth"
    assert recipe.epochs == 20


@pytest.mark.parametrize(
    "payload",
    [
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
        {"validation_macro_min_images": 0},
        {"selection_guard_tolerance": -0.1},
        {"ordinal_global_pairs": 0},
        {"limit_samples": 0},
        {"lr": 1e-5, "lr_preserve": 1e-6, "min_lr": 1e-5},
        {"crop_prob": -0.1},
        {"crop_prob": 1.5},
        {"crop_scale": [0.8, 0.5]},
        {"crop_scale": [0.0, 1.0]},
        {"crop_ratio": [1.5, 0.5]},
    ],
)
def test_rejects_unknown_and_invalid_values(payload: dict) -> None:
    with pytest.raises(ValueError):
        DepthRecipe.from_dict(payload)


def test_selection_and_loss_fields_defaults_and_validation() -> None:
    recipe = DepthRecipe()
    assert recipe.selection_metric == "val_abs_rel_macro"
    assert recipe.val_diagnostics is None
    assert recipe.validation_macro_min_images == 100
    assert recipe.ordinal_global_pairs == 512
    assert recipe.ordinal_local_pairs == 512
    assert recipe.ordinal_local_radius == 4
    assert recipe.selection_guard_tolerance == 0.002
    assert recipe.min_source_valid_fraction == 0.0
    assert recipe.negative_weight == 1.0
    assert recipe.mask_erode_px == 0
    accepted = DepthRecipe.from_dict({"selection_metric": "val_abs_rel", "negative_weight": 0.0, "mask_erode_px": 2})
    assert accepted.selection_metric == "val_abs_rel"
    assert accepted.mask_erode_px == 2
    macro = DepthRecipe.from_dict({"selection_metric": "val_abs_rel_macro", "val_diagnostics": 64})
    assert macro.selection_metric == "val_abs_rel_macro"
    assert macro.val_diagnostics == 64
    loss_only = DepthRecipe.from_dict({"selection_metric": "val_loss", "val_diagnostics": 0})
    assert loss_only.val_diagnostics == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"negative_weight": -0.5},
        {"negative_weight": math.inf},
        {"mask_erode_px": -1},
        {"mask_erode_px": 1.5},
        {"mask_erode_px": True},
        {"selection_metric": "val_accuracy"},
        {"selection_metric": "val_delta1", "val_diagnostics": 0},
        {"selection_metric": "val_abs_rel_macro", "val_diagnostics": 0},
        {"validation_macro_min_images": True},
    ],
)
def test_selection_and_loss_fields_reject_invalid_values(payload: dict) -> None:
    with pytest.raises(ValueError):
        DepthRecipe.from_dict(payload)


def test_resolutions_cover_every_variant() -> None:
    variants = {"seg-nano", "seg-small", "seg-medium", "seg-large", "seg-xlarge", "seg-2xlarge"}
    assert set(NATIVE_RESOLUTION) == variants
    assert NATIVE_RESOLUTION["seg-large"] == 504
