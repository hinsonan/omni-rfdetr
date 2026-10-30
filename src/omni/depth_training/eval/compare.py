"""Coverage-aware teacher-gap report for held-out relative depth.

Earlier evaluation can finish with alignment failures, in which case complete-set
primary metrics are ``null``. This module therefore also computes metrics on the
intersection of successfully scored images in both runs, reports coverage
explicitly, and labels paired results as partial. Gates use the paired subset;
``publication_ready`` additionally requires that both runs cover every selected
image in full benchmarks.

Published Depth Anything tables are orientation only. The comparable ceiling is
the pinned DA3MONO-LARGE teacher run under the same protocol file.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GATES = {
    "abs_rel": {"direction": "lower", "allowance": 0.15},
    "delta1": {"direction": "higher", "allowance": 0.02},
    "pair_accuracy": {"direction": "higher", "allowance": 0.02},
}
REPORTED = {
    "sq_rel": {"direction": "lower", "allowance": 0.20},
    "rmse": {"direction": "lower", "allowance": 0.15},
    "rmse_log": {"direction": "lower", "allowance": 0.15},
    "log10": {"direction": "lower", "allowance": 0.15},
    "delta2": {"direction": "higher", "allowance": 0.01},
    "delta3": {"direction": "higher", "allowance": 0.005},
}
DENSE_METRICS = ("abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "delta1", "delta2", "delta3")

LITERATURE = {
    "depth_anything_v2": {
        "citation": "Yang et al., Depth Anything V2, arXiv:2406.09414",
        "note": "Author-protocol DA-2K accuracy is in the mid-to-high 90s; it is not an Omni number.",
    },
    "depth_anything_v3": {
        "citation": "Lin et al., Depth Anything 3, arXiv:2511.10647",
        "teacher": "depth-anything/DA3MONO-LARGE",
        "note": "DA3 predicts depth; Omni stores the reciprocal and evaluates inverse depth.",
    },
    "comparable": False,
}


@dataclass(frozen=True)
class Run:
    """One evaluation artifact directory."""

    path: Path
    summary: dict[str, Any]
    protocol: dict[str, Any]
    rows: list[dict[str, Any]]


def load_run(path: str | Path) -> Run:
    directory = _run_directory(Path(path))
    summary_path = directory / "summary.json"
    protocol_path = directory / "protocol.json"
    if not summary_path.is_file() or not protocol_path.is_file():
        raise ValueError(f"Need summary.json and protocol.json in {directory}.")
    summary = _load_json(summary_path)
    protocol = _load_json(protocol_path)
    rows: list[dict[str, Any]] = []
    per_image = directory / "per_image.jsonl"
    if per_image.is_file():
        rows = [json.loads(line) for line in per_image.read_text().splitlines() if line.strip()]
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"Malformed per-image record in {per_image}.")
    return Run(directory, summary, protocol, rows)


def protocol_identity(protocol: dict[str, Any]) -> dict[str, Any]:
    """Only fields that change the meaning of a score."""
    kitti = protocol.get("kitti") or {}
    nyuv2 = protocol.get("nyuv2") or {}
    return {
        "version": protocol.get("version"),
        "alignment": protocol.get("alignment"),
        "prediction": protocol.get("prediction"),
        "resize": protocol.get("resize"),
        "kitti_crop": kitti.get("crop"),
        "kitti_split": kitti.get("split"),
        "nyuv2_crop": nyuv2.get("crop"),
        "ranges_m": protocol.get("ranges_m"),
    }


def compare_runs(
    student: Run,
    teacher: Run,
    *,
    bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare a student run with a same-protocol teacher run."""
    left, right = protocol_identity(student.protocol), protocol_identity(teacher.protocol)
    if left != right:
        return {
            "schema": 1,
            "kind": "omni-depth-teacher-gap",
            "comparable": False,
            "passed": False,
            "publication_ready": False,
            "reason": "Protocols differ; refusing to score a cross-protocol gap.",
            "student_protocol": left,
            "teacher_protocol": right,
            "student": _run_record(student),
            "teacher": _run_record(teacher),
            "datasets": {},
            "allowances": {**GATES, **REPORTED},
            "literature": LITERATURE,
        }
    names = sorted(set(student.summary.get("datasets", {})) & set(teacher.summary.get("datasets", {})))
    if not names:
        return _report(False, "No overlapping datasets.", left, {}, _run_record(student), _run_record(teacher))
    datasets: dict[str, Any] = {}
    passed = True
    publication = True
    for name in names:
        row = _compare_dataset(student, teacher, name, bootstrap=bootstrap, seed=seed)
        datasets[name] = row
        passed = passed and bool(row["passed"])
        publication = publication and bool(row["passed"]) and bool(row["publication_ready_dataset"])
    reason = None if passed else "One or more gates miss the paired teacher allowance or lack paired images."
    return _report(passed, reason, left, datasets, _run_record(student), _run_record(teacher), publication)


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"comparable={report['comparable']} passed={report['passed']} publication_ready={report['publication_ready']}"
    ]
    if report.get("reason"):
        lines.append(str(report["reason"]))
    for name, dataset in report.get("datasets", {}).items():
        coverage = dataset["coverage"]
        lines.append(
            f"{name}: passed={dataset['passed']} paired={dataset['paired_images']} "
            f"student_ok={coverage['student_successful']}/{coverage['student_selected']} "
            f"teacher_ok={coverage['teacher_successful']}/{coverage['teacher_selected']} "
            f"full={dataset['full_benchmark']} complete={dataset['complete_both']}"
        )
        for key, row in {**dataset["gates"], **dataset["reported"]}.items():
            mark = "PASS" if row.get("passed") else "FAIL"
            detail = (
                f"relative_gap={row['relative_gap']:.4f}"
                if "relative_gap" in row
                else f"absolute_drop={row['absolute_drop']:.4f}"
            )
            lines.append(
                f"  {key:16} {mark:4} student={row['student']:.4f} teacher={row['teacher']:.4f} "
                f"{detail} allowance={row['allowance']}"
            )
    lines.append("Paired gates are computed on images both runs scored; see coverage above.")
    lines.append("Literature tables are orientation only and are not comparable to this protocol.")
    return "\n".join(lines)


def _compare_dataset(student: Run, teacher: Run, name: str, *, bootstrap: int, seed: int) -> dict[str, Any]:
    student_info = student.summary.get("datasets", {}).get(name, {})
    teacher_info = teacher.summary.get("datasets", {}).get(name, {})
    student_rows = _successful(student.rows, name)
    teacher_rows = _successful(teacher.rows, name)
    paired = sorted(set(student_rows) & set(teacher_rows))
    has_rows = bool(student.rows) and bool(teacher.rows)
    coverage = {
        "student_selected": int(student_info.get("selected_images", 0)),
        "teacher_selected": int(teacher_info.get("selected_images", 0)),
        "student_successful": len(student_rows) if has_rows else int(student_info.get("successful_images", 0)),
        "teacher_successful": len(teacher_rows) if has_rows else int(teacher_info.get("successful_images", 0)),
        "paired_images": len(paired),
    }
    complete_both = bool(student_info.get("all_selected_succeeded")) and bool(
        teacher_info.get("all_selected_succeeded")
    )
    full_both = bool(student_info.get("full_benchmark")) and bool(teacher_info.get("full_benchmark"))
    base = {
        "coverage": coverage,
        "complete_both": complete_both,
        "full_benchmark": full_both,
        "publication_ready_dataset": complete_both and full_both,
        "student_metrics": student_info.get("metrics"),
        "teacher_metrics": teacher_info.get("metrics"),
        "paired_images": len(paired),
        "source": "paired" if has_rows else "primary",
    }
    if not has_rows:
        return _from_primary(base, student_info, teacher_info)
    if not paired:
        return {
            **base,
            "passed": False,
            "reason": "No image was successfully scored by both runs.",
            "paired_metrics": {"student": {}, "teacher": {}},
            "gates": {},
            "reported": {},
            "bootstrap": {},
        }
    if name == "da2k":
        student_pairs = _pair_totals([student_rows[key] for key in paired])
        teacher_pairs = _pair_totals([teacher_rows[key] for key in paired])
        metrics = {
            "student": {"pair_accuracy": student_pairs["pair_accuracy"], "pairs": student_pairs["pairs"]},
            "teacher": {"pair_accuracy": teacher_pairs["pair_accuracy"], "pairs": teacher_pairs["pairs"]},
        }
        keys = ["pair_accuracy"]
        bootstrap_report = _bootstrap_pairs(
            [student_rows[key] for key in paired],
            [teacher_rows[key] for key in paired],
            samples=bootstrap,
            seed=seed,
        )
    else:
        metrics = {
            "student": {key: _mean_metric([student_rows[item] for item in paired], key) for key in DENSE_METRICS},
            "teacher": {key: _mean_metric([teacher_rows[item] for item in paired], key) for key in DENSE_METRICS},
        }
        keys = [key for key in (*GATES, *REPORTED) if key in DENSE_METRICS]
        bootstrap_report = _bootstrap_dense(
            [student_rows[item] for item in paired],
            [teacher_rows[item] for item in paired],
            samples=bootstrap,
            seed=seed,
        )
    gates: dict[str, Any] = {}
    reported: dict[str, Any] = {}
    passed = True
    for key in keys:
        value_student = metrics["student"].get(key)
        value_teacher = metrics["teacher"].get(key)
        if value_student is None or value_teacher is None:
            continue
        spec = GATES.get(key, REPORTED.get(key))
        if spec is None:
            continue
        row = _gap(float(value_student), float(value_teacher), spec)
        if key in GATES:
            gates[key] = row
            passed = passed and bool(row["passed"])
        else:
            reported[key] = row
    if not gates:
        passed = False
    return {
        **base,
        "passed": passed,
        "reason": None if passed else "Gate missed on the paired subset.",
        "paired_metrics": metrics,
        "gates": gates,
        "reported": reported,
        "bootstrap": bootstrap_report,
        "pairs": coverage.get("paired_images"),
    }


def _from_primary(
    base: dict[str, Any],
    student_info: dict[str, Any],
    teacher_info: dict[str, Any],
) -> dict[str, Any]:
    """Fallback for runs without per-image records; requires complete-set metrics."""
    student_metrics = student_info.get("metrics")
    teacher_metrics = teacher_info.get("metrics")
    if not isinstance(student_metrics, dict) or not isinstance(teacher_metrics, dict):
        return {
            **base,
            "passed": False,
            "reason": "Per-image rows are unavailable and complete-set metrics are null.",
            "paired_metrics": {"student": {}, "teacher": {}},
            "gates": {},
            "reported": {},
            "bootstrap": {},
        }
    gates: dict[str, Any] = {}
    reported: dict[str, Any] = {}
    for key in (*GATES, *REPORTED):
        if key not in student_metrics or key not in teacher_metrics:
            continue
        spec = GATES.get(key) or REPORTED[key]
        row = _gap(float(student_metrics[key]), float(teacher_metrics[key]), spec)
        (gates if key in GATES else reported)[key] = row
    passed = bool(gates) and all(bool(row["passed"]) for row in gates.values())
    return {
        **base,
        "passed": passed,
        "reason": None if passed else "Gate missed on complete-set metrics.",
        "paired_metrics": {"student": student_metrics, "teacher": teacher_metrics},
        "gates": gates,
        "reported": reported,
        "bootstrap": {},
    }


def _successful(rows: list[dict[str, Any]], name: str) -> dict[str, dict[str, Any]]:
    return {str(row["sample_id"]): row for row in rows if row.get("dataset") == name and row.get("status") == "ok"}


def _mean_metric(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row["result"][key]) for row in rows if key in row.get("result", {})]
    return sum(values) / len(values) if values else None


def _pair_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(int(row["result"]["correct_pairs"]) for row in rows)
    pairs = sum(int(row["result"]["pairs"]) for row in rows)
    ties = sum(int(row["result"]["ties"]) for row in rows)
    return {"correct_pairs": correct, "pairs": pairs, "ties": ties, "pair_accuracy": correct / pairs if pairs else 0.0}


def _bootstrap_dense(
    student_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for key in ("abs_rel", "delta1"):
        differences = [
            float(student["result"][key]) - float(teacher["result"][key])
            for student, teacher in zip(student_rows, teacher_rows, strict=True)
            if key in student.get("result", {}) and key in teacher.get("result", {})
        ]
        report[key] = _bootstrap(differences, samples=samples, seed=seed)
        if key == "abs_rel" and differences:
            report[key]["student_better_share"] = sum(value < 0 for value in differences) / len(differences)
    return report


def _bootstrap_pairs(
    student_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    differences: list[float] = []
    for student, teacher in zip(student_rows, teacher_rows, strict=True):
        student_pairs = student["result"].get("pair_details", [])
        teacher_pairs = teacher["result"].get("pair_details", [])
        if len(student_pairs) != len(teacher_pairs):
            raise ValueError("Paired DA-2K images disagree on pair count.")
        for left, right in zip(student_pairs, teacher_pairs, strict=True):
            differences.append(float(bool(left["correct"])) - float(bool(right["correct"])))
    return {"pair_accuracy": _bootstrap(differences, samples=samples, seed=seed)}


def _bootstrap(differences: list[float], *, samples: int, seed: int) -> dict[str, Any]:
    if not differences or samples <= 0:
        return {}
    mean = sum(differences) / len(differences)
    generator = random.Random(seed)
    count = len(differences)
    means = sorted(sum(generator.choices(differences, k=count)) / count for _ in range(samples))
    return {
        "mean_difference": mean,
        "ci95_low": means[int(0.025 * samples)],
        "ci95_high": means[int(0.975 * samples) - 1],
    }


def _gap(student: float, teacher: float, spec: dict[str, Any]) -> dict[str, Any]:
    allowance = float(spec["allowance"])
    if spec["direction"] == "lower":
        gap = (student - teacher) / max(abs(teacher), 1e-8)
        return {
            "student": student,
            "teacher": teacher,
            "direction": "lower",
            "relative_gap": gap,
            "allowance": allowance,
            "passed": gap <= allowance,
        }
    drop = teacher - student
    return {
        "student": student,
        "teacher": teacher,
        "direction": "higher",
        "absolute_drop": drop,
        "allowance": allowance,
        "passed": drop <= allowance,
    }


def _report(
    passed: bool,
    reason: str | None,
    protocol: dict[str, Any],
    datasets: dict[str, Any],
    student: dict[str, Any],
    teacher: dict[str, Any],
    publication_ready: bool = False,
) -> dict[str, Any]:
    return {
        "schema": 1,
        "kind": "omni-depth-teacher-gap",
        "comparable": True,
        "passed": passed,
        "publication_ready": publication_ready and passed,
        "reason": reason,
        "protocol": protocol,
        "student": student,
        "teacher": teacher,
        "datasets": datasets,
        "allowances": {**GATES, **REPORTED},
        "literature": LITERATURE,
        "warning": "Paired-subset gates are not complete-set scores. Failures are reported, never hidden.",
    }


def _run_record(run: Run) -> dict[str, Any]:
    return {
        "path": str(run.path),
        "status": run.summary.get("status"),
        "all_selected_succeeded": run.summary.get("all_selected_succeeded"),
        "per_image_records": len(run.rows),
    }


def _run_directory(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.is_dir():
        return path
    if path.name == "summary.json":
        return path.parent
    raise ValueError(f"Expected an evaluation directory or summary.json, got {path}.")


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload
