"""Validation loop behavior and per-epoch validation artifacts/plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
from factories import ProbeModel, probe_recipe, sample

from omni.core.plots import render_plots
from omni.core.storage import sha256
from omni.depth.training.epoch import EpochSummary, validate_epoch
from omni.depth.training.losses import adaptation_loss as real_adaptation_loss
from omni.depth.training.train import train_depth

CPU = torch.device("cpu")


def _load(path: Path) -> Any:
    """Load a checkpoint payload onto the CPU."""
    return torch.load(path, map_location="cpu", weights_only=True)


def _history(output: Path) -> list[dict[str, Any]]:
    """Read the per-epoch history rows of a run."""
    return [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]


def _fake_summary(epoch: int, diagnostics: dict[str, float] | None = None) -> EpochSummary:
    """Build a validation summary, optionally with injected flat diagnostics."""
    summary = EpochSummary(loss=1.0 - 0.01 * epoch, images=1, skipped=0, loss_parts={})
    if diagnostics is not None:
        summary.diagnostics = diagnostics
    return summary


def _diagnostics(abs_rel: float, macro: float, pair: float) -> dict[str, float]:
    """Build flat diagnostic values with controlled abs_rel, macro and pair accuracy."""
    return {
        "images": 1.0,
        "failures": 0.0,
        "abs_rel": abs_rel,
        "abs_rel_macro": macro,
        "ordinal_combined_pair_accuracy": pair,
    }


def test_full_validation_visits_every_image_without_retaining_samples() -> None:
    model = ProbeModel()
    rows = [sample(index, offset=float(index) * 0.1) for index in range(7)]
    full = validate_epoch(
        model,
        model.depth_head,
        rows,
        probe_recipe(batch_size=3, val_diagnostics=None),
        CPU,
        "fp32",
        0,
        diagnostics=None,
    )
    assert len(full.records) == 7
    assert {record["sample_id"] for record in full.records} == {str(index) for index in range(7)}
    assert full.samples == []
    assert full.diagnostics["visited"] == 7
    assert sum(source["visited"] for source in full.diagnostics["sources"].values()) == 7
    assert sum(record["status"] != "ok" for record in full.records) == len(full.failures)

    disabled = validate_epoch(
        model,
        model.depth_head,
        rows,
        probe_recipe(batch_size=3),
        CPU,
        "fp32",
        0,
        diagnostics=0,
    )
    assert disabled.records == []
    assert disabled.failures == []
    assert disabled.diagnostics == {}

    capped = validate_epoch(
        model,
        model.depth_head,
        rows,
        probe_recipe(batch_size=3),
        CPU,
        "fp32",
        0,
        diagnostics=3,
    )
    assert len(capped.records) == 3
    assert len(capped.samples) == 3


def test_min_source_valid_fraction_skips_with_explicit_reason() -> None:
    model = ProbeModel()
    rows = [sample(0), sample(1)]
    rows[1]["targets"]["depth"]["source_valid_fraction"] = 0.1
    summary = validate_epoch(
        model,
        model.depth_head,
        rows,
        probe_recipe(batch_size=2, val_diagnostics=None, min_source_valid_fraction=0.5),
        CPU,
        "fp32",
        0,
        diagnostics=None,
    )
    skipped = [record for record in summary.records if record["status"] == "skipped"]
    assert len(skipped) == 1
    assert skipped[0]["sample_id"] == "1"
    assert skipped[0]["reason"] == "low_valid_fraction"
    assert any(failure["reason"] == "low_valid_fraction" for failure in summary.failures)
    assert summary.skipped >= 1


def test_sky_mask_is_forwarded_when_every_sample_has_one() -> None:
    model = ProbeModel()
    with_sky = [sample(0)]
    with_sky[0]["targets"]["depth"]["sky_mask"] = torch.zeros((16, 16), dtype=torch.bool)
    with patch("omni.depth.training.epoch.adaptation_loss", wraps=real_adaptation_loss) as scored:
        validate_epoch(
            model,
            model.depth_head,
            with_sky,
            probe_recipe(batch_size=1),
            CPU,
            "fp32",
            0,
            diagnostics=0,
        )
    assert scored.call_args.kwargs["sky"] is not None
    assert scored.call_args.kwargs["sky"].shape == (1, 16, 16)

    with patch("omni.depth.training.epoch.adaptation_loss", wraps=real_adaptation_loss) as scored:
        validate_epoch(
            model,
            model.depth_head,
            [sample(0)],
            probe_recipe(batch_size=1),
            CPU,
            "fp32",
            0,
            diagnostics=0,
        )
    assert scored.call_args.kwargs["sky"] is None


def test_per_epoch_validation_artifacts_are_written_and_kept_after_pruning(tmp_path: Path) -> None:
    output = tmp_path / "run"
    recipe = probe_recipe(
        epochs=3,
        selection_metric="val_loss",
        val_diagnostics=None,
        validation_macro_min_images=1,
    )
    train_depth(
        ProbeModel(),
        [sample(index) for index in range(6)],
        [sample(index) for index in range(4)],
        recipe,
        output,
        device=CPU,
        keep_checkpoints=1,
        keep_best=1,
        report=False,
    )
    history = _history(output)
    assert [row["epoch"] for row in history] == [0, 1, 2]
    for row in history:
        assert "validation_metrics" in row
        assert "validation_per_image" in row
        assert "validation_failures" in row
        assert "validation_plot" in row
        assert {"images", "failures"} <= set(row["diagnostics"])
        assert "val_sources" in row
        assert "validation_sources" in row
        assert isinstance(row["guard_rejected"], bool)
        assert "guard" in row
        assert (output / row["validation_metrics"]).is_file()

    latest = json.loads((output / "validation" / "latest.json").read_text())
    assert latest["epoch"] == 2
    assert latest["metrics"] == "validation/epoch-0002/metrics.json"

    for epoch in range(3):
        directory = output / "validation" / f"epoch-{epoch:04d}"
        metrics_path = directory / "metrics.json"
        per_image_path = directory / "per_image.jsonl"
        failures_path = directory / "failures.json"
        assert metrics_path.is_file()
        assert per_image_path.is_file()
        assert failures_path.is_file()
        metrics = json.loads(metrics_path.read_text())
        assert metrics["kind"] == "omni-depth-validation-metrics"
        assert metrics["epoch"] == epoch
        assert metrics["selection_metric"] == "val_loss"
        assert metrics["weights"] == "ema"
        assert metrics["selection"]
        assert "objective" in metrics and "improved" in metrics and "guard" in metrics
        assert metrics["recipe"]["selection_metric"] == "val_loss"
        assert "provenance" in metrics and "head_architecture" in metrics
        assert metrics["coverage"]["visited"] == 4
        assert metrics["coverage"]["images"] + metrics["coverage"]["skipped"] + metrics["coverage"]["failures"] == 4
        assert "train" in metrics["loss_parts"] and "validation" in metrics["loss_parts"]
        assert {"dense", "ordinal", "macro", "sources", "aggregate"} <= set(metrics)
        assert {"path", "sha256"} <= set(metrics["checkpoint"])
        checkpoint_path = output / metrics["checkpoint"]["path"]
        if checkpoint_path.is_file():
            assert metrics["checkpoint"]["sha256"] == sha256(checkpoint_path)

        rows = [json.loads(line) for line in per_image_path.read_text().splitlines() if line.strip()]
        assert [row["sample_id"] for row in rows] == ["0", "1", "2", "3"]
        expected_keys = {
            "sample_id",
            "source",
            "dense",
            "ordinal",
            "valid_pixels",
            "valid_fraction",
            "status",
            "reason",
        }
        for row in rows:
            assert expected_keys <= set(row)
        failures = json.loads(failures_path.read_text())
        assert isinstance(failures, list)
        expected_failures = [row for row in rows if row["status"] != "ok"]
        assert len(failures) == len(expected_failures)
        for failure in failures:
            assert {"sample_id", "source", "status", "reason"} <= set(failure)
            assert failure["reason"]

    # Text validation artifacts live outside checkpoints/ and survive pruning.
    assert any(not (output / "checkpoints" / f"epoch-{epoch:04d}").is_dir() for epoch in (0, 1))
    for epoch in (0, 1, 2):
        assert (output / "validation" / f"epoch-{epoch:04d}" / "metrics.json").is_file()


def test_selection_guard_rejects_objective_improvement(tmp_path: Path) -> None:
    output = tmp_path / "run"
    per_epoch = {
        0: _diagnostics(0.10, 0.10, 0.90),
        1: _diagnostics(0.50, 0.05, 0.80),
        2: _diagnostics(0.101, 0.04, 0.899),
    }

    def fake_train_and_validate(*args: object, **kwargs: object) -> tuple[EpochSummary, EpochSummary]:
        """Return controlled validation diagnostics per epoch."""
        epoch = int(args[-1])
        return _fake_summary(epoch), _fake_summary(epoch, per_epoch[epoch])

    recipe = probe_recipe(
        epochs=3,
        selection_metric="val_abs_rel_macro",
        val_diagnostics=None,
        validation_macro_min_images=1,
        selection_guard_tolerance=0.002,
    )
    with patch("omni.depth.training.train._train_and_validate", side_effect=fake_train_and_validate):
        result = train_depth(
            ProbeModel(), [sample(0)], [sample(0)], recipe, output, device=CPU, keep_checkpoints=5, report=False
        )
    history = _history(output)
    assert history[0]["improved"] is True
    assert history[1]["improved"] is False
    assert history[1]["guard_rejected"] is True
    assert "val_abs_rel_degraded" in history[1]["guard_reasons"]
    assert "pair_accuracy_combined_degraded" in history[1]["guard_reasons"]
    assert history[2]["improved"] is True
    assert history[2]["guard_rejected"] is False
    assert result["best_epoch"] == 2
    assert result["best_loss"] == pytest.approx(0.04)
    rejected_metrics = json.loads((output / "validation/epoch-0001/metrics.json").read_text())
    assert rejected_metrics["improved"] is False
    assert rejected_metrics["guard"]["rejected"] is True
    assert rejected_metrics["guard"]["reasons"]
    best = _load(output / "checkpoints/best_model/best_model.pt")
    assert best["metadata"]["epoch"] == 2


def test_resumed_selection_metric_recomputes_best_for_val_abs_rel_macro(tmp_path: Path) -> None:
    output = tmp_path / "run"
    per_epoch = {
        0: _diagnostics(0.10, 0.30, 0.90),
        1: _diagnostics(0.20, 0.10, 0.90),
        2: _diagnostics(0.30, 0.20, 0.90),
        3: _diagnostics(0.15, 0.40, 0.90),
        4: _diagnostics(0.15, 0.50, 0.90),
    }

    def fake_train_and_validate(*args: object, **kwargs: object) -> tuple[EpochSummary, EpochSummary]:
        """Return controlled validation diagnostics per epoch."""
        epoch = int(args[-1])
        return _fake_summary(epoch), _fake_summary(epoch, per_epoch[epoch])

    with patch("omni.depth.training.train._train_and_validate", side_effect=fake_train_and_validate):
        initial = train_depth(
            ProbeModel(),
            [sample(0)],
            [sample(0)],
            probe_recipe(
                epochs=3,
                selection_metric="val_abs_rel",
                val_diagnostics=None,
                validation_macro_min_images=1,
            ),
            output,
            device=CPU,
            keep_checkpoints=10,
            report=False,
        )
        assert initial["best_epoch"] == 0
        resumed = train_depth(
            ProbeModel(),
            [sample(0)],
            [sample(0)],
            probe_recipe(
                epochs=5,
                selection_metric="val_abs_rel_macro",
                val_diagnostics=None,
                validation_macro_min_images=1,
            ),
            output,
            device=CPU,
            resume=output,
            keep_checkpoints=10,
            report=False,
        )
    assert resumed["best_epoch"] == 1
    assert resumed["best_loss"] == pytest.approx(0.10)
    history = _history(output)
    assert [row["epoch"] for row in history] == [0, 1, 2, 3, 4]
    assert history[1]["val_abs_rel_macro"] == pytest.approx(0.10)
    assert history[-1]["selection_metric"] == "val_abs_rel_macro"
    state = _load(output / "checkpoints" / "training_state.pt")
    assert state["best_epoch"] == 1
    best = _load(output / "checkpoints/best_model/best_model.pt")
    assert best["metadata"]["epoch"] == 1


def test_render_plots_creates_validation_metrics_and_epoch_snapshots(tmp_path: Path) -> None:
    rows = []
    for epoch in range(2):
        rows.append(
            {
                "epoch": epoch,
                "train_loss": 1.0,
                "val_loss": 0.9 - 0.1 * epoch,
                "improved": epoch == 1,
                "best_epoch": 1,
                "selection_metric": "val_abs_rel_macro",
                "val_abs_rel_macro": 0.3 - 0.05 * epoch,
                "monitored_loss": 0.3 - 0.05 * epoch,
                "val_images": 2,
                "val_skipped": 0,
                "diagnostics": {
                    "images": 2.0,
                    "failures": 0.0,
                    "skipped": 0.0,
                    "abs_rel": 0.2 - 0.01 * epoch,
                    "sq_rel": 0.1,
                    "rmse": 0.3,
                    "rmse_log": 0.2,
                    "log10": 0.05,
                    "delta1": 0.8 + 0.01 * epoch,
                    "delta2": 0.9,
                    "delta3": 0.95,
                    "ordinal_global_pair_accuracy": 0.7,
                    "ordinal_local_pair_accuracy": 0.75,
                    "ordinal_combined_pair_accuracy": 0.72 + 0.01 * epoch,
                    "abs_rel_macro": 0.3 - 0.05 * epoch,
                },
                "validation_sources": {
                    "coco": {
                        "images": 1,
                        "dense": {"abs_rel": 0.2, "delta1": 0.8},
                        "ordinal": {"combined_pair_accuracy": 0.72},
                    },
                    "trans": {
                        "images": 1,
                        "dense": {"abs_rel": 0.3, "delta1": 0.7},
                        "ordinal": {"combined_pair_accuracy": 0.65},
                    },
                },
            }
        )
    (tmp_path / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    written = render_plots(tmp_path)
    names = {path.name for path in written}
    assert "validation_metrics.png" in names
    assert (tmp_path / "plots" / "validation_metrics.png").is_file()
    assert (tmp_path / "plots" / "validation_metrics.png").stat().st_size > 0
    for epoch in range(2):
        snapshot = tmp_path / "validation" / f"epoch-{epoch:04d}" / "metrics.png"
        assert snapshot.is_file()
        assert snapshot.stat().st_size > 0

    no_validation = tmp_path / "no_validation"
    no_validation.mkdir()
    (no_validation / "history.jsonl").write_text(json.dumps({"epoch": 0, "train_loss": 1.0, "val_loss": 0.5}) + "\n")
    names = {path.name for path in render_plots(no_validation)}
    assert "validation_metrics.png" not in names
    assert not (no_validation / "validation").exists()


def test_diagnostics_plot_excludes_raw_count_series() -> None:
    """The diagnostics figure plots only interpretable errors and accuracies."""
    from matplotlib.figure import Figure

    from omni.core.plots import _diagnostics

    row = {
        "epoch": 0,
        "diagnostics": {
            "abs_rel": 0.2,
            "delta1": 0.8,
            "ordinal_combined_pair_accuracy": 0.7,
            "ordinal_combined_pairs": 4096.0,
            "visited": 4.0,
            "images": 4.0,
            "failures": 0.0,
        },
    }
    figure = Figure()
    assert _diagnostics(figure, [row])
    labels = {line.get_label() for axis in figure.axes for line in axis.get_lines()}
    assert {"abs_rel", "delta1", "ordinal_combined_pair_accuracy"} <= labels
    assert not labels & {"visited", "images", "failures", "ordinal_combined_pairs"}
