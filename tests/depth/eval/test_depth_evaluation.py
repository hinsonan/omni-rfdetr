"""CPU benchmark fixtures; no model downloads or teacher dependency required."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from factories import EvalFixture, make_eval_root, write_json

from omni import main
from omni.depth.core.checkpoint import load_depth_head, save_depth_head
from omni.depth.core.metrics import EvaluationError, aligned_metrics, native_mask, pairwise_metrics, protocol
from omni.depth.eval.config import EvalConfig
from omni.depth.eval.preflight import preflight
from omni.depth.eval.report import aggregate_dataset


@pytest.fixture
def gt() -> np.ndarray:
    """A 6x8 ground-truth depth ramp."""
    return np.linspace(1, 8, 48, dtype=np.float64).reshape(6, 8)


@pytest.fixture
def valid() -> np.ndarray:
    """Every ground-truth pixel valid."""
    return np.ones((6, 8), dtype=bool)


@pytest.fixture
def fx(tmp_path: Path) -> EvalFixture:
    """Synthetic held-out root with one manifest per benchmark and their predictions."""
    return make_eval_root(tmp_path)


def _run(fx: EvalFixture, arguments: list[str] | None = None) -> int:
    """Run the depth evaluator on the fixture's predictions, without loading a model."""

    def predictor(path: Path, row: dict[str, Any]) -> Any:
        return fx.predictions[row["image_key"]]

    with patch("omni.depth.eval.predictors.load_predictor", return_value=(predictor, {"model": "fixture"})):
        return main(fx.command + (arguments or []))


def _summary(fx: EvalFixture) -> dict[str, Any]:
    """The summary written by the last run."""
    return json.loads((fx.output / "summary.json").read_text())


def test_exact_affine_inverse_alignment(gt, valid) -> None:
    metrics, alignment, depth = aligned_metrics((1 / gt + 0.1) / 3, gt, valid, (0.001, 10))
    np.testing.assert_allclose(depth, gt, rtol=1e-12)
    assert alignment["scale"] == pytest.approx(3, rel=0, abs=5e-8)
    assert alignment["shift"] == pytest.approx(-0.1, rel=0, abs=5e-8)
    for key in ("abs_rel", "sq_rel", "rmse", "rmse_log", "log10"):
        assert metrics[key] < 1e-12
    for key in ("delta1", "delta2", "delta3"):
        assert metrics[key] == 1


def test_robust_fit_ignores_a_corrupt_ground_truth_patch(gt, valid) -> None:
    corrupt = gt.copy()
    corrupt[2:4, 2:5] = 0.05
    _, alignment, depth = aligned_metrics((1 / gt + 0.1) / 3, corrupt, valid, (0.001, 10))
    assert alignment["scale"] == pytest.approx(3, rel=0, abs=5e-8)
    assert alignment["shift"] == pytest.approx(-0.1, rel=0, abs=5e-8)
    np.testing.assert_allclose(depth, gt, rtol=1e-12)


def test_robust_affine_guards_against_negative_scale_refit() -> None:
    from omni.depth.core.metrics import _robust_affine

    rng = np.random.default_rng(0)
    x = np.linspace(0.1, 2.0, 100, dtype=np.float64)
    y = 1.5 * x + 0.2 + rng.normal(0.0, 0.05, size=x.shape)
    scale, shift = _robust_affine(x, y)
    assert scale > 0.0
    assert scale == pytest.approx(1.5, rel=0, abs=0.1)
    assert shift == pytest.approx(0.2, rel=0, abs=0.1)

    # If a refit returns a negative slope, the previous positive fit must be kept.
    calls = {"count": 0}

    def fake_ols(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
        calls["count"] += 1
        return (2.0, 0.5) if calls["count"] == 1 else (-1.0, 0.5)

    with patch("omni.depth.core.metrics._ols", side_effect=fake_ols):
        assert _robust_affine(x, y) == (2.0, 0.5)
    assert calls["count"] == 2


def test_affine_invariance_and_clipped_metric_math(gt, valid) -> None:
    prediction = 1 / gt + np.sin(gt) * 0.12
    metrics, diagnostics, depth = aligned_metrics(prediction, gt, valid, (0.5, 6))
    other, _, other_depth = aligned_metrics(17 * prediction + 39, gt, valid, (0.5, 6))
    np.testing.assert_allclose(list(metrics.values()), list(other.values()), rtol=1e-10)
    np.testing.assert_allclose(depth, other_depth, rtol=1e-10)
    assert bool(((depth >= 0.5) & (depth <= 6)).all())
    assert diagnostics["clipped_fraction"] > 0
    assert metrics["abs_rel"] == pytest.approx(float(np.mean(np.abs(depth - gt) / gt)), rel=0, abs=5e-8)
    assert metrics["rmse"] == pytest.approx(float(np.sqrt(np.mean((depth - gt) ** 2))), rel=0, abs=5e-8)


def test_degenerate_nonfinite_and_reversed_predictions_fail(gt, valid) -> None:
    for inverse, code in (
        (np.ones_like(gt), "degenerate_alignment"),
        (np.full_like(gt, np.nan), "nonfinite_prediction"),
        (np.full_like(gt, -1), "negative_prediction"),
        (2 - 1 / gt, "nonpositive_alignment"),
    ):
        with pytest.raises(EvaluationError) as caught:
            aligned_metrics(inverse, gt, valid, (0.001, 10))
        assert caught.value.code == code, code
    inverse = 1 / gt
    inverse[0, 0] = np.inf
    valid[0, 0] = False
    with pytest.raises(EvaluationError):
        aligned_metrics(inverse, gt, valid, (0.001, 10))  # Even outside GT support.
    with pytest.raises(EvaluationError):
        aligned_metrics(np.ones((6, 7)), gt, valid, (0.001, 10))
    with pytest.raises(EvaluationError):
        aligned_metrics(1 / gt, gt, np.zeros_like(valid), (0.001, 10))


def test_crops_ranges_and_native_masks(gt, valid) -> None:
    ny = np.ones((480, 640))
    mask = native_mask("nyuv2", ny, np.ones_like(ny))
    assert int(mask.sum()) == (471 - 45) * (601 - 41)
    assert mask[45, 41]
    assert not mask[471, 601]
    with pytest.raises(EvaluationError):
        native_mask("nyuv2", gt, valid)
    kitti = np.ones((100, 200))
    for crop in ("garg", "eigen"):
        result = native_mask("kitti", kitti, np.ones_like(kitti), kitti_crop=crop)
        y1, y2, x1, x2 = np.floor(np.array(protocol()["kitti"][f"{crop}_fraction_yxyx"]) * [100, 100, 200, 200])
        assert int(result.sum()) == int((y2 - y1) * (x2 - x1))
    depth = np.array([[0, np.nan, 0.001, 10, 149, 150]], dtype=float)
    source = np.array([[1, 1, 1, 0, 1, 1]], dtype=float)
    np.testing.assert_array_equal(native_mask("diode", depth, source), [[False, False, False, False, True, False]])


def test_da2k_row_column_direction_ties_and_bounds() -> None:
    inverse = np.ones((3, 7))
    inverse[1, 5] = 9
    pairs = [
        {"point1": [1, 5], "point2": [2, 1], "closer_point": "point1"},
        {"point1": [2, 1], "point2": [1, 5], "closer_point": "point2"},
        {"point1": [0, 0], "point2": [0, 1], "closer_point": "point1"},
    ]
    result = pairwise_metrics(inverse, pairs, inverse.shape)
    assert result["correct_pairs"] == 2
    assert result["ties"] == 1
    assert result["pair_accuracy"] == pytest.approx(2 / 3, rel=0, abs=5e-8)
    for point in ([7, 1], [-1, 0], [1.5, 2], [True, 1]):
        with pytest.raises(EvaluationError):
            pairwise_metrics(inverse, [{**pairs[0], "point1": point}], inverse.shape)
    records = [
        {"status": "ok", "result": {"pairs": 1, "correct_pairs": 1, "ties": 0}},
        {"status": "ok", "result": {"pairs": 3, "correct_pairs": 0, "ties": 1}},
    ]
    assert aggregate_dataset(records, "da2k")["pair_accuracy"] == 0.25


def test_dry_run_and_complete_reporting(fx: EvalFixture) -> None:
    with patch("omni.depth.eval.predictors.load_predictor", side_effect=AssertionError("No model during dry-run")):
        assert main([*fx.command, "--dry-run"]) == 0
    assert not fx.output.exists()
    assert _run(fx, ["--previews", "1", "--save-predictions"]) == 0
    summary = _summary(fx)
    assert summary["status"] == "complete"
    assert summary["datasets"]["da2k"]["metrics"]["pair_accuracy"] == 1
    for name in ("diode", "nyuv2", "kitti"):
        report = summary["datasets"][name]
        assert report["successful_images"] == 2
        assert not report["full_benchmark"]
        assert report["metrics"]["abs_rel"] < 1e-6
    records = [json.loads(line) for line in (fx.output / "per_image.jsonl").read_text().splitlines()]
    assert len(records) == 8
    assert len(list((fx.output / "predictions").glob("*.npz"))) == 8
    assert len(list((fx.output / "previews").glob("*.jpg"))) == 4
    assert json.loads((fx.output / "failures.json").read_text()) == []
    before = (fx.output / "summary.json").read_bytes()
    assert _run(fx) == 1
    assert (fx.output / "summary.json").read_bytes() == before


def test_failed_predictions_are_not_hidden_in_averages(fx: EvalFixture) -> None:
    fx.predictions["diode:0"][:] = np.nan
    assert _run(fx) == 1
    summary = _summary(fx)
    result = summary["datasets"]["diode"]
    assert summary["status"] == "completed_with_failures"
    assert result["metrics"] is None
    assert result["successful_only_metrics"] is not None
    assert result["coverage"] == 0.5
    assert result["failure_counts"] == {"nonfinite_prediction": 1}
    assert len(json.loads((fx.output / "failures.json").read_text())) == 1


def test_min_coverage_relaxes_exit_code_but_keeps_metrics_strict(fx: EvalFixture) -> None:
    fx.predictions["diode:0"][:] = np.nan
    assert _run(fx, ["--min-coverage", "0.5"]) == 0
    summary = _summary(fx)
    assert summary["status"] == "completed_with_failures"
    assert summary["datasets"]["diode"]["metrics"] is None
    assert summary["datasets"]["diode"]["coverage"] == 0.5
    assert summary["datasets"]["nyuv2"]["metrics"] is not None


def test_min_coverage_above_observed_coverage_still_fails(fx: EvalFixture) -> None:
    fx.predictions["diode:0"][:] = np.nan
    assert _run(fx, ["--min-coverage", "0.75"]) == 1
    assert _summary(fx)["datasets"]["diode"]["metrics"] is None


@pytest.mark.parametrize("value", ["0", "-0.5", "1.01"])
def test_min_coverage_must_be_a_fraction(fx: EvalFixture, value: str) -> None:
    assert _run(fx, ["--min-coverage", value]) == 1
    assert not fx.output.exists()


def test_fail_fast_marks_unattempted_samples(fx: EvalFixture) -> None:
    fx.predictions["da2k:images/outdoor/0.png"][:] = np.nan
    assert _run(fx, ["--fail-fast"]) == 1
    summary = _summary(fx)
    assert summary["status"] == "aborted"
    assert summary["datasets"]["diode"]["not_attempted_images"] == 2
    assert summary["datasets"]["da2k"]["not_attempted_images"] == 1


def test_interruption_preserves_incomplete_reports(fx: EvalFixture) -> None:
    def interrupted(path: Path, row: dict[str, Any]) -> Any:
        raise KeyboardInterrupt("fixture interruption")

    with patch("omni.depth.eval.predictors.load_predictor", return_value=(interrupted, {"model": "fixture"})):
        with pytest.raises(KeyboardInterrupt):
            main(fx.command)
    summary = _summary(fx)
    assert summary["status"] == "aborted"
    assert summary["datasets"]["da2k"]["not_attempted_images"] == 2
    assert "KeyboardInterrupt" in json.loads((fx.output / "run.json").read_text())["abort_reason"]


def test_smoke_limits_and_manifest_ambiguity(fx: EvalFixture) -> None:
    assert _run(fx, ["--max-images", "1"]) == 0
    result = _summary(fx)["datasets"]["da2k"]
    assert result["selected_images"] == 1
    assert result["manifest_images"] == 2
    assert not result["full_benchmark"]
    write_json(fx.root / "selections/eval/da2k-extra/manifest.json", json.loads(fx.manifests["da2k"].read_text()))
    ambiguous = fx.root / "ambiguous"
    fx.command[fx.command.index("--output") + 1] = str(ambiguous)
    assert _run(fx) == 1
    assert not ambiguous.exists()
    assert _run(fx, ["--manifest", *map(str, fx.manifests.values())]) == 0


def test_default_protocol_is_eigen_652_improved(fx: EvalFixture) -> None:
    assert _run(fx) == 0
    settings = json.loads((fx.output / "protocol.json").read_text())
    assert settings["version"] == "omni-relative-depth-v4-improved-kitti"
    assert settings["kitti"]["crop"] == "none"
    assert settings["kitti"]["split"] == "eigen_benchmark"
    assert _summary(fx)["datasets"]["kitti"]["benchmark_full_count"] == 652


def test_preflight_kitti_crop_defaults_to_none(fx: EvalFixture) -> None:
    manifest = json.loads(fx.manifests["kitti"].read_text())
    manifest.update(split="eigen_benchmark", version="eigen-benchmark-652-improved-fixture")
    manifest["benchmark"]["full_count"] = 652
    write_json(fx.manifests["kitti"], manifest)
    config = EvalConfig(root=fx.root, output=fx.output, model="da3", benchmarks=("kitti",), kitti_crop=None)
    seen_crops: list[str] = []

    def spy_native_mask(*args: Any, **kwargs: Any) -> Any:
        seen_crops.append(kwargs["kitti_crop"])
        return native_mask(*args, **kwargs)

    with patch("omni.depth.eval.preflight.native_mask", side_effect=spy_native_mask):
        preflight(config, fx.root)
    assert seen_crops == ["none", "none"]


def test_auto_selection_prefers_one_complete_full_manifest(fx: EvalFixture) -> None:
    original = json.loads(fx.manifests["nyuv2"].read_text())
    original["requested_images"] = None
    template = original["samples"][0]
    original["samples"] = [
        {**template, "id": str(i), "image_key": f"nyuv2:{i}", "benchmark_index": i} for i in range(654)
    ]
    full = fx.root / "selections/eval/nyuv2-full/manifest.json"
    write_json(full, original)
    assert _run(fx, ["--benchmarks", "nyuv2", "--max-images", "1"]) == 0
    run = json.loads((fx.output / "run.json").read_text())
    assert run["selections"][0]["manifest"]["path"] == full.relative_to(fx.root).as_posix()
    assert run["selections"][0]["manifest_images"] == 654


def test_preflight_integrity_and_role_guards(fx: EvalFixture) -> None:
    manifest = json.loads(fx.manifests["diode"].read_text())
    manifest["role"] = "train"
    write_json(fx.manifests["diode"], manifest)
    assert _run(fx) == 1
    manifest["role"] = "eval"
    write_json(fx.manifests["diode"], manifest)
    (fx.root / manifest["samples"][0]["assets"][0]["path"]).write_bytes(b"corrupt")
    assert _run(fx) == 1
    assert not fx.output.exists()


def test_untrained_requires_explicit_opt_in(fx: EvalFixture) -> None:
    arguments = ["eval", "depth", "--root", str(fx.root), "--output", str(fx.output), "--dry-run"]
    assert main(arguments) == 1
    assert main([*arguments, "--allow-untrained"]) == 0


class _Tiny(torch.nn.Module):
    """A two-layer module with a base buffer, for checkpoint guards."""

    def __init__(self) -> None:
        super().__init__()
        self.base = torch.nn.Linear(2, 2)
        self.base.register_buffer("marker", torch.ones(1))
        self.depth_head = torch.nn.Linear(2, 1)
        self.variant = "seg-nano"


def test_head_round_trip_and_base_buffer_guard(tmp_path: Path) -> None:
    model = _Tiny()
    checkpoint = save_depth_head(model, trained=False, metadata={"torch": torch.__version__})
    path = tmp_path / "head.pt"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError):
        load_depth_head(model, path)
    with torch.no_grad():
        model.depth_head.weight.add_(3)
    assert load_depth_head(model, path, allow_untrained=True)["training_status"] == "untrained"
    torch.testing.assert_close(model.depth_head.weight, checkpoint["depth_head_state_dict"]["weight"])
    with torch.no_grad():
        model.base.marker.add_(1)
    with pytest.raises(ValueError):
        load_depth_head(model, path, allow_untrained=True)
    with torch.no_grad():
        model.base.marker.sub_(1)
    checkpoint["target"] = "metric_depth"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError):
        load_depth_head(model, path, allow_untrained=True)
