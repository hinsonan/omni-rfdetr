"""Teacher-gap report. Paper tables are not thresholds."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from omni import main
from omni.depth_metrics import protocol
from omni.eval.reference import compare_to_teacher, protocol_identity


def _summary(metrics: dict[str, float], *, full: bool = True, ok: bool = True) -> dict[str, object]:
    return {
        "datasets": {
            "nyuv2": {
                "all_selected_succeeded": ok,
                "full_benchmark": full,
                "metrics": metrics if ok else None,
            }
        }
    }


class CompareTest(unittest.TestCase):
    def test_same_protocol_gate(self) -> None:
        settings = protocol("garg", "standard", "eigen_benchmark")
        teacher = _summary({"abs_rel": 0.10, "delta1": 0.90, "pair_accuracy": 0.95})
        close = _summary({"abs_rel": 0.11, "delta1": 0.89, "pair_accuracy": 0.94})
        far = _summary({"abs_rel": 0.20, "delta1": 0.80, "pair_accuracy": 0.80})
        passed = compare_to_teacher(close, teacher, settings, settings)
        missed = compare_to_teacher(far, teacher, settings, settings)
        self.assertTrue(passed["passed"])
        self.assertTrue(passed["publication_ready"])
        self.assertFalse(missed["passed"])
        self.assertFalse(missed["publication_ready"])
        self.assertFalse(passed["literature"]["comparable"])

    def test_partial_smoke_is_not_publication_ready(self) -> None:
        settings = protocol()
        teacher = _summary({"abs_rel": 0.1, "delta1": 0.9}, full=True)
        student = _summary({"abs_rel": 0.1, "delta1": 0.9}, full=False)
        report = compare_to_teacher(student, teacher, settings, settings)
        self.assertTrue(report["passed"])
        self.assertFalse(report["publication_ready"])

    def test_protocol_mismatch_is_refused(self) -> None:
        left = protocol("garg", "standard", "eigen")
        right = protocol("none", "standard", "eigen_benchmark")
        report = compare_to_teacher(_summary({"abs_rel": 0.1}), _summary({"abs_rel": 0.1}), left, right)
        self.assertFalse(report["comparable"])
        self.assertFalse(report["passed"])
        self.assertNotEqual(protocol_identity(left), protocol_identity(right))

    def test_cli_writes_a_report(self) -> None:
        settings = protocol("garg", "standard", "eigen_benchmark")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = {
                "student": {"abs_rel": 0.11, "delta1": 0.89},
                "teacher": {"abs_rel": 0.10, "delta1": 0.90},
            }
            for name, metrics in runs.items():
                run = root / name
                run.mkdir()
                (run / "summary.json").write_text(json.dumps(_summary(metrics)))
                (run / "protocol.json").write_text(json.dumps(settings))
            output = root / "gap.json"
            argv = [
                "eval",
                "compare",
                "--student",
                str(root / "student"),
                "--teacher",
                str(root / "teacher"),
                "--output",
                str(output),
            ]
            self.assertEqual(main(argv), 0)
            self.assertTrue(json.loads(output.read_text())["passed"])
            self.assertEqual(main(argv), 1)
