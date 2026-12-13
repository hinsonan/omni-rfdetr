"""Coverage-aware teacher-gap comparison and CLI behavior."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from factories import write_json

from omni import main
from omni.depth.core.metrics import protocol
from omni.depth.eval.compare import compare_runs, load_run, protocol_identity

SETTINGS = protocol("none", "standard")


def _dense_row(sample: str, abs_rel: float, delta1: float, status: str = "ok") -> dict[str, Any]:
    row: dict[str, Any] = {"sample_id": sample, "dataset": "nyuv2", "status": status}
    if status == "ok":
        row["result"] = {
            "abs_rel": abs_rel,
            "sq_rel": abs_rel * 2,
            "rmse": 1.0,
            "rmse_log": 0.2,
            "log10": 0.1,
            "delta1": delta1,
            "delta2": 0.95,
            "delta3": 0.99,
        }
    else:
        row["error_code"] = "nonpositive_alignment"
    return row


def _pair_row(sample: str, results: list[bool]) -> dict[str, Any]:
    correct = sum(results)
    return {
        "sample_id": sample,
        "dataset": "da2k",
        "status": "ok",
        "result": {
            "correct_pairs": correct,
            "pairs": len(results),
            "ties": 0,
            "pair_accuracy": correct / len(results),
            "pair_details": [{"correct": value} for value in results],
        },
    }


def _write_run(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    complete: bool,
    full: bool = True,
    protocol_payload: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    per_image: bool = True,
    names: list[str] | None = None,
) -> Path:
    path.mkdir(parents=True)
    names = names or sorted({row["dataset"] for row in rows})
    datasets: dict[str, Any] = {}
    for name in names:
        selected = [row for row in rows if row["dataset"] == name]
        successful = sum(row["status"] == "ok" for row in selected)
        datasets[name] = {
            "selected_images": len(selected),
            "successful_images": successful,
            "failed_images": len(selected) - successful,
            "all_selected_succeeded": complete and successful == len(selected),
            "full_benchmark": full,
            "metrics": metrics if complete else None,
        }
    summary = {
        "schema": 1,
        "datasets": datasets,
        "all_selected_succeeded": all(item["all_selected_succeeded"] for item in datasets.values()),
        "status": "complete" if complete else "completed_with_failures",
    }
    write_json(path / "summary.json", summary)
    write_json(path / "protocol.json", protocol_payload or SETTINGS)
    if per_image:
        (path / "per_image.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return path


def _degraded_runs(root: Path) -> tuple[Path, Path]:
    """Student and teacher runs that each fail on a different one of three images."""
    student = _write_run(
        root / "student",
        [
            _dense_row("nyuv2:a", 0.10, 0.90),
            _dense_row("nyuv2:b", 0.11, 0.89),
            _dense_row("nyuv2:c", 0.0, 0.0, status="failed"),
        ],
        complete=False,
    )
    teacher = _write_run(
        root / "teacher",
        [
            _dense_row("nyuv2:a", 0.0, 0.0, status="failed"),
            _dense_row("nyuv2:b", 0.10, 0.90),
            _dense_row("nyuv2:c", 0.11, 0.89),
        ],
        complete=False,
    )
    return student, teacher


def test_paired_subset_is_used_when_each_run_has_failures(tmp_path: Path) -> None:
    student, teacher = _degraded_runs(tmp_path)
    report = compare_runs(load_run(student), load_run(teacher), bootstrap=100, min_coverage=0.3)
    assert report["comparable"]
    assert report["passed"]
    assert not report["publication_ready"]
    dataset = report["datasets"]["nyuv2"]
    assert dataset["paired_images"] == 1
    assert dataset["coverage"]["student_successful"] == 2
    assert dataset["coverage"]["teacher_successful"] == 2
    assert dataset["source"] == "paired"
    assert dataset["coverage_passed"]
    assert dataset["paired_coverage"] == pytest.approx(1 / 3, rel=0, abs=5e-8)
    assert dataset["paired_metrics"]["student"]["abs_rel"] == pytest.approx(0.11, rel=0, abs=5e-8)
    assert "ci95_low" in dataset["bootstrap"]["abs_rel"]
    assert dataset["bootstrap"]["abs_rel"]["student_better_share"] == 0.0


def test_low_paired_coverage_fails_even_when_gates_pass(tmp_path: Path) -> None:
    student, teacher = _degraded_runs(tmp_path)
    report = compare_runs(load_run(student), load_run(teacher), bootstrap=0)
    dataset = report["datasets"]["nyuv2"]
    assert dataset["gates"]["abs_rel"]["passed"]
    assert not dataset["coverage_passed"]
    assert dataset["min_coverage"] == 0.99
    assert not dataset["passed"]
    assert not report["passed"]
    assert not report["publication_ready"]
    assert "below min_coverage" in dataset["reason"]


def test_paired_coverage_at_threshold_passes(tmp_path: Path) -> None:
    rows = [_dense_row(f"nyuv2:{index}", 0.10, 0.90) for index in range(100)]
    degraded = [*rows[:99], _dense_row("nyuv2:99", 0.0, 0.0, status="failed")]
    student = _write_run(tmp_path / "student", rows, complete=True)
    teacher = _write_run(tmp_path / "teacher", degraded, complete=False)
    report = compare_runs(load_run(student), load_run(teacher), bootstrap=0)
    dataset = report["datasets"]["nyuv2"]
    assert dataset["paired_images"] == 99
    assert dataset["coverage_passed"]
    assert dataset["passed"]
    assert report["passed"]


@pytest.mark.parametrize("value", [0.0, -0.1, 1.5])
def test_min_coverage_must_be_a_fraction(tmp_path: Path, value: float) -> None:
    rows = [_dense_row("nyuv2:a", 0.10, 0.90)]
    student = load_run(_write_run(tmp_path / "student", rows, complete=True))
    teacher = load_run(_write_run(tmp_path / "teacher", rows, complete=True))
    with pytest.raises(ValueError):
        compare_runs(student, teacher, min_coverage=value)


def test_complete_full_runs_become_publication_ready(tmp_path: Path) -> None:
    rows = [_dense_row("nyuv2:a", 0.10, 0.90), _dense_row("nyuv2:b", 0.12, 0.88)]
    student = _write_run(tmp_path / "student", rows, complete=True)
    teacher = _write_run(tmp_path / "teacher", rows, complete=True)
    report = compare_runs(load_run(student), load_run(teacher), bootstrap=50)
    assert report["passed"]
    assert report["publication_ready"]


def test_far_student_misses_gates(tmp_path: Path) -> None:
    student = _write_run(tmp_path / "student", [_dense_row("nyuv2:a", 0.20, 0.80)], complete=True)
    teacher = _write_run(tmp_path / "teacher", [_dense_row("nyuv2:a", 0.10, 0.90)], complete=True)
    report = compare_runs(load_run(student), load_run(teacher), bootstrap=0)
    assert not report["passed"]
    assert not report["publication_ready"]
    assert not report["datasets"]["nyuv2"]["gates"]["abs_rel"]["passed"]


def test_protocol_mismatch_is_refused(tmp_path: Path) -> None:
    rows = [_dense_row("nyuv2:a", 0.10, 0.90)]
    garg = protocol("garg", "standard")
    student = _write_run(tmp_path / "student", rows, complete=True, protocol_payload=SETTINGS)
    teacher = _write_run(tmp_path / "teacher", rows, complete=True, protocol_payload=garg)
    report = compare_runs(load_run(student), load_run(teacher))
    assert not report["comparable"]
    assert not report["passed"]
    assert protocol_identity(SETTINGS) != protocol_identity(garg)


def test_da2k_pairs_are_summed_on_the_paired_subset(tmp_path: Path) -> None:
    student = _write_run(tmp_path / "student", [_pair_row("da2k:a", [True, False])], complete=False)
    teacher = _write_run(tmp_path / "teacher", [_pair_row("da2k:a", [True, True])], complete=False)
    report = compare_runs(load_run(student), load_run(teacher), bootstrap=50)
    dataset = report["datasets"]["da2k"]
    assert dataset["paired_metrics"]["student"]["pair_accuracy"] == pytest.approx(0.5, rel=0, abs=5e-8)
    assert dataset["paired_metrics"]["teacher"]["pair_accuracy"] == pytest.approx(1.0, rel=0, abs=5e-8)
    assert not dataset["passed"]


def test_fallback_to_complete_set_metrics_without_per_image_records(tmp_path: Path) -> None:
    metrics = {"abs_rel": 0.11, "delta1": 0.89}
    student = _write_run(tmp_path / "student", [], complete=True, metrics=metrics, per_image=False, names=["nyuv2"])
    teacher = _write_run(tmp_path / "teacher", [], complete=True, metrics=metrics, per_image=False, names=["nyuv2"])
    report = compare_runs(load_run(student), load_run(teacher))
    dataset = report["datasets"]["nyuv2"]
    assert dataset["source"] == "primary"
    assert dataset["passed"]
    assert report["publication_ready"]


def test_cli_writes_a_report_and_refuses_overwrite(tmp_path: Path) -> None:
    rows = [_dense_row("nyuv2:a", 0.10, 0.90)]
    student = _write_run(tmp_path / "student", rows, complete=True)
    teacher = _write_run(tmp_path / "teacher", rows, complete=True)
    output = tmp_path / "gap.json"
    argv = [
        "eval", "compare", "--student", str(student), "--teacher", str(teacher),
        "--output", str(output), "--bootstrap", "50",
    ]
    assert main(argv) == 0
    assert json.loads(output.read_text())["passed"]
    assert main(argv) == 1
