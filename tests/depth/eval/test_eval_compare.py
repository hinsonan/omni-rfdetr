"""Coverage-aware teacher-gap comparison and CLI behavior."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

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


class CompareTest(unittest.TestCase):
    def test_paired_subset_is_used_when_each_run_has_failures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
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
            report = compare_runs(load_run(student), load_run(teacher), bootstrap=100, min_coverage=0.3)
            self.assertTrue(report["comparable"])
            self.assertTrue(report["passed"])
            self.assertFalse(report["publication_ready"])
            dataset = report["datasets"]["nyuv2"]
            self.assertEqual(dataset["paired_images"], 1)
            self.assertEqual(dataset["coverage"]["student_successful"], 2)
            self.assertEqual(dataset["coverage"]["teacher_successful"], 2)
            self.assertEqual(dataset["source"], "paired")
            self.assertTrue(dataset["coverage_passed"])
            self.assertAlmostEqual(dataset["paired_coverage"], 1 / 3)
            self.assertAlmostEqual(dataset["paired_metrics"]["student"]["abs_rel"], 0.11)
            self.assertIn("ci95_low", dataset["bootstrap"]["abs_rel"])
            self.assertEqual(dataset["bootstrap"]["abs_rel"]["student_better_share"], 0.0)

    def test_low_paired_coverage_fails_even_when_gates_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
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
            report = compare_runs(load_run(student), load_run(teacher), bootstrap=0)
            dataset = report["datasets"]["nyuv2"]
            self.assertTrue(dataset["gates"]["abs_rel"]["passed"])
            self.assertFalse(dataset["coverage_passed"])
            self.assertEqual(dataset["min_coverage"], 0.99)
            self.assertFalse(dataset["passed"])
            self.assertFalse(report["passed"])
            self.assertFalse(report["publication_ready"])
            self.assertIn("below min_coverage", dataset["reason"])

    def test_paired_coverage_at_threshold_passes(self) -> None:
        rows = [_dense_row(f"nyuv2:{index}", 0.10, 0.90) for index in range(100)]
        degraded = [*rows[:99], _dense_row("nyuv2:99", 0.0, 0.0, status="failed")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student = _write_run(root / "student", rows, complete=True)
            teacher = _write_run(root / "teacher", degraded, complete=False)
            report = compare_runs(load_run(student), load_run(teacher), bootstrap=0)
            dataset = report["datasets"]["nyuv2"]
            self.assertEqual(dataset["paired_images"], 99)
            self.assertTrue(dataset["coverage_passed"])
            self.assertTrue(dataset["passed"])
            self.assertTrue(report["passed"])

    def test_min_coverage_must_be_a_fraction(self) -> None:
        rows = [_dense_row("nyuv2:a", 0.10, 0.90)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student = load_run(_write_run(root / "student", rows, complete=True))
            teacher = load_run(_write_run(root / "teacher", rows, complete=True))
            for value in (0.0, -0.1, 1.5):
                with self.subTest(min_coverage=value), self.assertRaises(ValueError):
                    compare_runs(student, teacher, min_coverage=value)

    def test_complete_full_runs_become_publication_ready(self) -> None:
        rows = [_dense_row("nyuv2:a", 0.10, 0.90), _dense_row("nyuv2:b", 0.12, 0.88)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student = _write_run(root / "student", rows, complete=True)
            teacher = _write_run(root / "teacher", rows, complete=True)
            report = compare_runs(load_run(student), load_run(teacher), bootstrap=50)
            self.assertTrue(report["passed"])
            self.assertTrue(report["publication_ready"])

    def test_far_student_misses_gates(self) -> None:
        student = [_dense_row("nyuv2:a", 0.20, 0.80)]
        teacher = [_dense_row("nyuv2:a", 0.10, 0.90)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = compare_runs(
                load_run(_write_run(root / "student", student, complete=True)),
                load_run(_write_run(root / "teacher", teacher, complete=True)),
                bootstrap=0,
            )
            self.assertFalse(report["passed"])
            self.assertFalse(report["publication_ready"])
            self.assertFalse(report["datasets"]["nyuv2"]["gates"]["abs_rel"]["passed"])

    def test_protocol_mismatch_is_refused(self) -> None:
        rows = [_dense_row("nyuv2:a", 0.10, 0.90)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student = _write_run(root / "student", rows, complete=True, protocol_payload=SETTINGS)
            teacher = _write_run(
                root / "teacher", rows, complete=True, protocol_payload=protocol("garg", "standard")
            )
            report = compare_runs(load_run(student), load_run(teacher))
            self.assertFalse(report["comparable"])
            self.assertFalse(report["passed"])
            self.assertNotEqual(protocol_identity(SETTINGS), protocol_identity(protocol("garg", "standard")))

    def test_da2k_pairs_are_summed_on_the_paired_subset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student = _write_run(root / "student", [_pair_row("da2k:a", [True, False])], complete=False)
            teacher = _write_run(root / "teacher", [_pair_row("da2k:a", [True, True])], complete=False)
            report = compare_runs(load_run(student), load_run(teacher), bootstrap=50)
            dataset = report["datasets"]["da2k"]
            self.assertAlmostEqual(dataset["paired_metrics"]["student"]["pair_accuracy"], 0.5)
            self.assertAlmostEqual(dataset["paired_metrics"]["teacher"]["pair_accuracy"], 1.0)
            self.assertFalse(dataset["passed"])

    def test_fallback_to_complete_set_metrics_without_per_image_records(self) -> None:
        metrics = {"abs_rel": 0.11, "delta1": 0.89}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student = _write_run(root / "student", [], complete=True, metrics=metrics, per_image=False, names=["nyuv2"])
            teacher = _write_run(root / "teacher", [], complete=True, metrics=metrics, per_image=False, names=["nyuv2"])
            report = compare_runs(load_run(student), load_run(teacher))
            dataset = report["datasets"]["nyuv2"]
            self.assertEqual(dataset["source"], "primary")
            self.assertTrue(dataset["passed"])
            self.assertTrue(report["publication_ready"])

    def test_cli_writes_a_report_and_refuses_overwrite(self) -> None:
        rows = [_dense_row("nyuv2:a", 0.10, 0.90)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            student = _write_run(root / "student", rows, complete=True)
            teacher = _write_run(root / "teacher", rows, complete=True)
            output = root / "gap.json"
            argv = [
                "eval",
                "compare",
                "--student",
                str(student),
                "--teacher",
                str(teacher),
                "--output",
                str(output),
                "--bootstrap",
                "50",
            ]
            self.assertEqual(main(argv), 0)
            self.assertTrue(json.loads(output.read_text())["passed"])
            self.assertEqual(main(argv), 1)


if __name__ == "__main__":
    unittest.main()
