"""Sky/loss interaction, recipe validation guards and dataset sky-mask plumbing."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from factories import make_collection_root, manifest_asset_record, pattern, write_json

from omni.data.depth.collection import CollectionConfig, prepare_collection
from omni.depth.training.build import build_datasets
from omni.depth.training.losses import adaptation_loss
from omni.depth.training.recipe import DepthRecipe


def _sky_recipe(**changes: object) -> DepthRecipe:
    """Recipe isolating the sky term from other loss components."""
    payload: dict[str, object] = {
        "local_ssi_weight": 0.0,
        "gradient_weight": 0.0,
        "ranking_weight": 0.0,
        "order_penalty": 0.0,
        "sky_weight": 1.0,
    }
    payload.update(changes)
    return DepthRecipe(**payload)  # type: ignore[arg-type]


def test_sky_term_survives_mask_erosion_when_sky_is_disjoint_from_valid() -> None:
    """Teacher sky and valid masks are disjoint; erosion must not erase the sky term."""
    target = pattern(16, 16)
    sky = torch.zeros_like(target, dtype=torch.bool)
    sky[:4, :] = True
    valid = ~sky
    target = torch.where(valid, target, torch.zeros_like(target))
    prediction = 2.0 * target + 0.5
    for radius in (0, 1):
        result = adaptation_loss(prediction, target, valid, _sky_recipe(mask_erode_px=radius), sky=sky)
        assert "sky" in result.parts
        assert result.parts["sky"] > 0.0


def test_sky_weight_zero_keeps_sky_out_of_parts_and_total() -> None:
    """Default sky_weight=0 leaves the sky term inactive even with a mask supplied."""
    target = pattern(16, 16)
    sky = torch.zeros_like(target, dtype=torch.bool)
    sky[0, :] = True
    valid = ~sky
    result = adaptation_loss(
        2.0 * target + 0.4,
        torch.where(valid, target, torch.zeros_like(target)),
        valid,
        _sky_recipe(sky_weight=0.0),
        sky=sky,
    )
    assert "sky" not in result.parts


@pytest.mark.parametrize(
    "payload",
    [
        {"local_ssi_weight": True},
        {"gradient_weight": True},
        {"ranking_weight": True},
        {"ranking_margin": True},
        {"gradient_huber_delta": True},
        {"gradient_trim": True},
        {"sky_relative_depth": True},
        {"local_ssi_spread_floor": True},
        {"ranking_local_fraction": True},
        {"limit_samples": True},
        {"gradient_scales": True},
        {"ranking_pairs": True},
        {"gradient_loss": "l1_euclidean"},
        {"ranking_local_fraction": 0.6, "ranking_global_fraction": 0.5},
    ],
)
def test_recipe_rejects_booleans_invalid_modes_and_overfull_ranking(payload: dict) -> None:
    """New numeric and ranking fields reject booleans and invalid combinations."""
    with pytest.raises(ValueError):
        DepthRecipe.from_dict(payload)


def test_dataset_loads_and_transforms_optional_sky_mask(tmp_path) -> None:
    """Collection labels carrying sky_mask expose it in dataset geometry."""
    fixture = make_collection_root(tmp_path)
    for label_path in (fixture.root / "labels/depth/fixture/labels").glob("*.npz"):
        with np.load(label_path, allow_pickle=False) as arrays:
            payload = {name: arrays[name] for name in arrays.files}
        valid = payload["valid_mask"].copy()
        sky = np.zeros_like(valid, dtype=bool)
        sky[0, :] = True
        payload["sky_mask"] = sky
        np.savez(label_path, **payload)
        for sample in fixture.depth["samples"]:
            for asset in sample["assets"]:
                if asset.get("role") == "pseudo_inverse_depth" and asset["path"].endswith(f"/{label_path.name}"):
                    asset.update(manifest_asset_record(fixture.root, label_path))
    write_json(fixture.paths["depth"], fixture.depth)
    config = CollectionConfig(
        root=fixture.root,
        name="fixture",
        train_manifest=fixture.paths["train"],
        val_manifest=fixture.paths["val"],
        depth_manifest=fixture.paths["depth"],
    )
    assert prepare_collection(config) == 0
    train, val = build_datasets(fixture.output, image_size=16, horizontal_flip=0.0, crop_prob=0.0)
    for dataset in (train, val):
        depth = dataset[0]["targets"]["depth"]
        assert depth["sky_mask"].dtype == torch.bool
        assert depth["sky_mask"].shape == depth["valid_mask"].shape == (16, 16)
    # The fixture's sky row is top-aligned; interpolation keeps it in the top area.
    sky = train[0]["targets"]["depth"]["sky_mask"]
    assert bool(sky[:2].any())
    assert not bool(sky[8:].any())


def test_dense_inverse_metrics_reject_nonpositive_alignment_and_constant_prediction() -> None:
    """Degenerate affine fits and nonpositive aligned inverse depth fail explicitly."""
    from omni.depth.core.validation import inverse_dense_metrics

    target = np.tile(np.arange(1, 5, dtype=np.float64), (4, 1))
    valid = np.ones_like(target, dtype=bool)
    metrics, reason = inverse_dense_metrics(2.0 * target + 0.5, target, valid)
    assert reason is None and metrics is not None
    assert metrics["abs_rel"] == pytest.approx(0.0, abs=1e-12)
    assert metrics["delta1"] == 1.0
    _, reason = inverse_dense_metrics(np.ones_like(target), target, valid)
    assert reason == "degenerate_alignment"
    _, reason = inverse_dense_metrics(np.full_like(target, np.nan), target, valid)
    assert reason == "nonfinite_prediction"
    rng = np.random.default_rng(1)
    aligned_reason = None
    for _ in range(8):
        bad_target = rng.uniform(0.01, 100.0, (4, 4)) ** rng.uniform(1, 3)
        bad_prediction = (
            bad_target * rng.uniform(0.1, 10.0)
            + rng.uniform(0, 100)
            + rng.normal(0.0, abs(rng.normal(0, 10)), (4, 4))
        )
        _, aligned_reason = inverse_dense_metrics(
            bad_prediction, bad_target, np.ones_like(bad_target, dtype=bool)
        )
        if aligned_reason == "nonpositive_aligned_depth":
            break
    assert aligned_reason == "nonpositive_aligned_depth"


def test_mixed_sky_masks_keep_labelled_samples_active() -> None:
    """A batch mixing sky-labelled and legacy samples treats missing masks as all-false."""
    from omni.depth.training.epoch import _stack_sky

    target = pattern(16, 16)
    first = torch.zeros_like(target, dtype=torch.bool)
    first[0, :] = True
    labelled = {"targets": {"depth": {"sky_mask": first}}}
    legacy = {"targets": {"depth": {}}}
    stacked = _stack_sky([labelled, legacy], torch.device("cpu"))
    assert stacked is not None
    assert stacked.shape == (2, 16, 16)
    assert torch.equal(stacked[0], first)
    assert not bool(stacked[1].any())
    assert _stack_sky([legacy, legacy], torch.device("cpu")) is None
