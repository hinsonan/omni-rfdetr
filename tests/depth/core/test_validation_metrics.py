"""Validation metric math: deterministic ordinal pairs, failure reasons and macro aggregation."""

from __future__ import annotations

import numpy as np
import pytest

from omni.depth.core.validation import (
    flatten_validation_diagnostics,
    ordinal_pair_metrics,
    sample_seed,
    score_validation_image,
    summarize_validation_records,
    validation_record,
)


def _ramp(size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Return an inverse-depth target and full validity mask on a unique ramp."""
    target = np.linspace(0.2, 2.0, size * size, dtype=np.float64).reshape(size, size)
    return target, np.ones_like(target, dtype=bool)


def _ordinal(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray, seed: int = 7) -> dict:
    """Score one image's ordinal pairs with small pair counts for speed."""
    return ordinal_pair_metrics(
        prediction,
        target,
        mask,
        global_pairs=32,
        local_pairs=32,
        local_radius=4,
        global_gap_factor=0.05,
        local_gap_factor=0.02,
        seed=seed,
    )


def test_sample_seed_is_stable_and_uses_index_without_identity() -> None:
    assert sample_seed("coco/0.jpg", 3, 42) == sample_seed("coco/0.jpg", 99, 42)
    assert sample_seed(None, 0, 42) == sample_seed("", 0, 42)
    assert sample_seed(None, 0, 42) != sample_seed(None, 1, 42)
    assert sample_seed("coco/0.jpg", 3, 42) != sample_seed("coco/0.jpg", 3, 43)


def test_ordinal_pair_accuracy_is_deterministic_and_orders_correctly() -> None:
    target, mask = _ramp()
    correct = _ordinal(target, target, mask)
    reversed_order = _ordinal(-target, target, mask)
    repeated = _ordinal(target, target, mask)

    assert correct == repeated
    assert correct["status"] == "ok"
    assert correct["global_pairs"] > 0 and correct["local_pairs"] > 0
    assert correct["global_pair_accuracy"] == pytest.approx(1.0)
    assert correct["local_pair_accuracy"] == pytest.approx(1.0)
    assert correct["combined_pair_accuracy"] == pytest.approx(1.0)
    assert reversed_order["combined_pair_accuracy"] == pytest.approx(0.0)


def test_ordinal_degenerate_and_no_pair_cases_are_explicit() -> None:
    target, mask = _ramp(16)
    constant = _ordinal(target, np.ones_like(target), mask)
    assert constant["status"] == "failed"
    assert constant["reason"] == "degenerate_teacher_std"
    assert constant["combined_pairs"] == 0
    assert constant["combined_pair_accuracy"] is None

    impossible = ordinal_pair_metrics(
        target,
        target,
        mask,
        global_pairs=32,
        local_pairs=32,
        local_radius=4,
        global_gap_factor=10.0,
        local_gap_factor=10.0,
        seed=1,
    )
    assert impossible["status"] == "failed"
    assert impossible["reason"] == "no_valid_pairs"
    assert impossible["combined_pairs"] == 0
    assert impossible["global_rejected_near_ties"] + impossible["local_rejected_near_ties"] > 0


def test_score_validation_image_reports_explicit_failures() -> None:
    target, mask = _ramp(16)
    too_small = np.zeros_like(mask)
    too_small.flat[0] = True
    insufficient = score_validation_image(
        target,
        target,
        too_small,
        sample_id="a",
        source="coco",
        seed=1,
        global_pairs=8,
        local_pairs=8,
        local_radius=4,
        global_gap_factor=0.05,
        local_gap_factor=0.02,
    )
    assert insufficient["status"] == "failed"
    assert insufficient["reason"] == "insufficient_valid_pixels"
    assert insufficient["dense"] == {}

    constant = score_validation_image(
        np.ones_like(target),
        target,
        mask,
        sample_id="b",
        source="coco",
        seed=1,
        global_pairs=8,
        local_pairs=8,
        local_radius=4,
        global_gap_factor=0.05,
        local_gap_factor=0.02,
    )
    assert constant["status"] == "failed"
    assert constant["reason"]
    assert constant["dense"] == {}

    scored = score_validation_image(
        target,
        target,
        mask,
        sample_id="c",
        source="coco",
        seed=1,
        global_pairs=8,
        local_pairs=8,
        local_radius=4,
        global_gap_factor=0.05,
        local_gap_factor=0.02,
    )
    assert scored["status"] == "ok"
    assert scored["dense"]["abs_rel"] == pytest.approx(0.0)


def test_summary_macro_excludes_small_sources_and_keeps_failure_counts() -> None:
    def dense(abs_rel: float) -> dict:
        """Build dense metrics with a controlled abs_rel."""
        return {
            "abs_rel": abs_rel,
            "sq_rel": abs_rel,
            "rmse": abs_rel,
            "rmse_log": abs_rel,
            "log10": abs_rel,
            "delta1": 0.9,
            "delta2": 0.95,
            "delta3": 0.99,
        }

    def ordinal(accuracy: float, pairs: int = 10) -> dict:
        """Build ordinal counts with a controlled combined accuracy."""
        correct = int(round(accuracy * pairs))
        return {
            "status": "ok",
            "reason": None,
            "global_pairs": pairs,
            "global_correct": correct,
            "global_pair_accuracy": accuracy,
            "global_rejected_near_ties": 1,
            "local_pairs": 0,
            "local_correct": 0,
            "local_pair_accuracy": None,
            "local_rejected_near_ties": 0,
            "combined_pairs": pairs,
            "combined_correct": correct,
            "combined_pair_accuracy": accuracy,
        }

    def ok(source: str, abs_rel: float, accuracy: float) -> dict:
        """Build a successful record."""
        record = validation_record(
            f"{source}-{abs_rel}", source, valid_pixels=100, valid_fraction=1.0, status="ok", reason=None
        )
        record["dense"] = dense(abs_rel)
        record["ordinal"] = ordinal(accuracy)
        return record

    records = [
        ok("big", 0.1, 0.8),
        ok("big", 0.3, 0.6),
        ok("small", 0.9, 0.1),
        validation_record("bad", "big", valid_pixels=2, valid_fraction=0.01, status="failed", reason="x"),
        validation_record("skip", "big", valid_pixels=0, valid_fraction=0.0, status="skipped", reason="y"),
    ]
    summary = summarize_validation_records(records, macro_min_images=2)

    assert summary["visited"] == 5
    assert summary["images"] == 3
    assert summary["failures"] == 1
    assert summary["skipped"] == 1
    assert summary["dense"]["abs_rel"] == pytest.approx((0.1 + 0.3 + 0.9) / 3)
    assert summary["macro"]["abs_rel"] == pytest.approx(0.2)
    assert summary["macro_sources"] == ["big"]
    assert summary["excluded_sources"] == ["small"]
    assert summary["sources"]["big"]["included_in_macro"] is True
    assert summary["sources"]["small"]["included_in_macro"] is False
    assert summary["sources"]["small"]["failures"] == 0
    assert summary["sources"]["big"]["failures"] == 1
    assert summary["sources"]["big"]["skipped"] == 1
    flat = flatten_validation_diagnostics(summary)
    assert flat["abs_rel_macro"] == pytest.approx(0.2)
    assert flat["images"] == 3.0
    assert flat["failures"] == 1.0
    assert flat["skipped"] == 1.0
    assert flat["ordinal_combined_pairs"] == 30.0


def test_macro_is_absent_when_no_source_reaches_min_images() -> None:
    record = validation_record("a", "small", valid_pixels=16, valid_fraction=1.0, status="ok", reason=None)
    record["dense"] = {
        "abs_rel": 0.2,
        "sq_rel": 0.2,
        "rmse": 0.2,
        "rmse_log": 0.2,
        "log10": 0.2,
        "delta1": 0.9,
        "delta2": 0.9,
        "delta3": 0.9,
    }
    summary = summarize_validation_records([record], macro_min_images=2)
    assert summary["macro"]["abs_rel"] is None
    assert summary["excluded_sources"] == ["small"]
    assert "abs_rel_macro" not in flatten_validation_diagnostics(summary)
