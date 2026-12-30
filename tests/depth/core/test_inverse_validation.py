"""Inverse-depth validation metric space, failure accounting and selection guards."""

from __future__ import annotations

import json
import math

import numpy as np

from omni.depth.core.validation import (
    inverse_dense_metrics,
    score_validation_image,
    summarize_validation_records,
)
from omni.depth.training.epoch import EpochSummary
from omni.depth.training.recipe import DepthRecipe
from omni.depth.training.train import _monitored_value


def test_dense_metrics_differ_from_metric_depth_reciprocal_definition() -> None:
    """Metrics are computed on aligned inverse depth, not on reciprocal metric depth."""
    target = np.tile(np.linspace(0.5, 2.0, 8, dtype=np.float64), (8, 1))
    # A small multiplicative perturbation in inverse space has a different metric-depth error.
    prediction = target * 1.1
    valid = np.ones_like(target, dtype=bool)
    metrics, reason = inverse_dense_metrics(prediction, target, valid)
    assert reason is None and metrics is not None
    # Positive-scale affine alignment can absorb the global 1.1 multiplier almost exactly,
    # but residual structure remains only if the perturbation varies spatially.
    assert metrics["abs_rel"] < 1e-6
    metrics_varied = inverse_dense_metrics(prediction * np.linspace(0.95, 1.05, 8)[None, :], target, valid)
    assert metrics_varied[0] is not None
    assert metrics_varied[0]["abs_rel"] > 0
    assert math.isfinite(metrics_varied[0]["rmse_log"])


def test_ordinal_failure_excludes_image_from_dense_means_and_coverage() -> None:
    """A failed image is not counted as both scored and failed."""
    target = np.ones((8, 8), dtype=np.float64)
    prediction = np.ones((8, 8), dtype=np.float64)
    record = score_validation_image(
        prediction,
        target,
        np.ones_like(target, dtype=bool),
        sample_id="flat",
        source="src",
        seed=1,
        global_pairs=8,
        local_pairs=8,
        local_radius=2,
        global_gap_factor=0.05,
        local_gap_factor=0.02,
    )
    assert record["status"] == "failed"
    assert record["dense"] == {}
    summary = summarize_validation_records([record], macro_min_images=1)
    assert (summary["visited"], summary["images"], summary["failures"], summary["skipped"]) == (1, 0, 1, 0)


def test_stale_validation_artifacts_are_pruned_on_resume(tmp_path) -> None:
    """Epochs beyond the resumed position lose stale validation artifacts and latest pointer."""
    from omni.depth.training.train import _prune_stale_validation_artifacts

    root = tmp_path / "validation"
    for epoch in (0, 1, 2):
        directory = root / f"epoch-{epoch:04d}"
        directory.mkdir(parents=True)
        (directory / "metrics.json").write_text(f'{{"epoch": {epoch}}}')
    (root / "latest.json").write_text('{"epoch": 2}')
    _prune_stale_validation_artifacts(tmp_path, 1)
    assert (root / "epoch-0000" / "metrics.json").is_file()
    assert not (root / "epoch-0001").exists()
    assert not (root / "epoch-0002").exists()
    latest = json.loads((root / "latest.json").read_text())
    assert latest["kind"] == "omni-depth-validation-latest"
    assert latest["epoch"] == 0
    assert latest["metrics"] == "validation/epoch-0000/metrics.json"


def test_guard_rejected_history_rows_are_skipped_when_reselecting() -> None:
    """Changing selection metric never promotes a previously guard-rejected row."""
    from omni.depth.training.train import _best_from_history

    history = [
        {"epoch": 0, "val_abs_rel_macro": 0.10, "guard_rejected": False},
        {"epoch": 1, "val_abs_rel_macro": 0.05, "guard_rejected": True},
        {"epoch": 2, "val_abs_rel_macro": 0.12, "guard_rejected": False},
    ]
    best, epoch = _best_from_history(history, "val_abs_rel_macro", 0)
    assert (best, epoch) == (0.10, 0)


def test_non_loss_selection_never_falls_back_to_validation_loss() -> None:
    """Empty diagnostics give worst directional values for non-loss selection metrics."""
    summary = EpochSummary(loss=0.5, images=4, skipped=0, loss_parts={})
    for metric, expected in (
        ("val_abs_rel", math.inf),
        ("val_abs_rel_macro", math.inf),
        ("val_delta1", -math.inf),
    ):
        recipe = DepthRecipe(selection_metric=metric)
        value, higher = _monitored_value(recipe, summary, {})
        assert value == expected, metric
        assert higher == (metric == "val_delta1")
