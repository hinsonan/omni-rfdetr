"""Teacher-gap report for held-out relative depth.

Published Depth Anything tables are not pass/fail thresholds. Omni crops,
ground truth, alignment and input size differ from those papers, and the
evaluator records that explicitly. The fair ceiling for this student is the
DA3MONO-LARGE teacher run with ``omni eval depth --model da3`` under the same
protocol file.

"Close" means the student is within the engineering allowances below on every
gate the verification plan names: AbsRel, δ1 and DA-2K pair accuracy. A frozen
2.73M decoder is not expected to beat that teacher.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Relative gap for lower-is-better metrics: (student - teacher) / |teacher|.
# Absolute drop for higher-is-better metrics: teacher - student.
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

LITERATURE = {
    "depth_anything_v2": {
        "citation": "Yang et al., Depth Anything V2, arXiv:2406.09414",
        "da2k": (
            "Author-protocol pairwise accuracy is the headline relative-depth number "
            "(Small through Giant land in the mid-to-high 90s). Copy the paper table "
            "before quoting a cell; do not treat an Omni pair_accuracy as that number."
        ),
        "training": (
            "V2 trains a synthetic-data teacher, pseudo-labels a large unlabeled real set, "
            "then distills students with a scale-shift invariant loss and gradient matching."
        ),
    },
    "depth_anything_v3": {
        "citation": "Lin et al., Depth Anything 3, arXiv:2511.10647",
        "teacher": "depth-anything/DA3MONO-LARGE",
        "note": (
            "DA3's monocular model predicts depth rather than disparity and outperforms V2 "
            "on the authors' monocular benchmark. Omni already stores the reciprocal as "
            "inverse depth. The comparable V3 target is that teacher on this protocol, "
            "not a copied paper table."
        ),
    },
    "comparable": False,
}


def protocol_identity(protocol: dict[str, Any]) -> dict[str, Any]:
    """Fields that change the meaning of a score."""
    kitti = protocol.get("kitti") or {}
    nyuv2 = protocol.get("nyuv2") or {}
    return {
        "version": protocol.get("version"),
        "alignment": protocol.get("alignment"),
        "kitti_crop": kitti.get("crop"),
        "kitti_split": kitti.get("split"),
        "nyuv2_crop": nyuv2.get("crop"),
        "ranges_m": protocol.get("ranges_m"),
    }


def load_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def compare_to_teacher(
    student: dict[str, Any],
    teacher: dict[str, Any],
    student_protocol: dict[str, Any],
    teacher_protocol: dict[str, Any],
) -> dict[str, Any]:
    """Return a JSON-safe gap report. ``passed`` is false when any gate misses."""
    left, right = protocol_identity(student_protocol), protocol_identity(teacher_protocol)
    if left != right:
        return {
            "comparable": False,
            "passed": False,
            "publication_ready": False,
            "reason": "Protocols differ; refusing to score a cross-protocol gap.",
            "student_protocol": left,
            "teacher_protocol": right,
            "datasets": {},
            "literature": LITERATURE,
        }
    names = sorted(set(student.get("datasets", {})) & set(teacher.get("datasets", {})))
    if not names:
        return _report(False, False, "No overlapping datasets.", left, {})
    datasets: dict[str, Any] = {}
    passed = True
    publication = True
    for name in names:
        row = _dataset_gap(student["datasets"][name], teacher["datasets"][name])
        datasets[name] = row
        passed = passed and bool(row["passed"])
        publication = publication and bool(row["passed"]) and bool(row["full_benchmark"])
    reason = None if passed else "One or more gate metrics are outside the teacher allowance or incomplete."
    return _report(True, passed, reason, left, datasets, publication_ready=publication and passed)


def _report(
    comparable: bool,
    passed: bool,
    reason: str | None,
    protocol: dict[str, Any],
    datasets: dict[str, Any],
    *,
    publication_ready: bool = False,
) -> dict[str, Any]:
    return {
        "comparable": comparable,
        "passed": passed,
        "publication_ready": publication_ready,
        "reason": reason,
        "protocol": protocol,
        "allowances": {**GATES, **REPORTED},
        "datasets": datasets,
        "literature": LITERATURE,
        "ceiling": "DA3MONO-LARGE under this protocol. Do not expect the student to beat the teacher.",
    }


def _dataset_gap(student: dict[str, Any], teacher: dict[str, Any]) -> dict[str, Any]:
    full = bool(student.get("full_benchmark")) and bool(teacher.get("full_benchmark"))
    student_metrics = student.get("metrics") if student.get("all_selected_succeeded") else None
    teacher_metrics = teacher.get("metrics") if teacher.get("all_selected_succeeded") else None
    if not isinstance(student_metrics, dict) or not isinstance(teacher_metrics, dict):
        return {
            "passed": False,
            "full_benchmark": full,
            "reason": "Primary metrics are null unless every selected image succeeded.",
            "metrics": {},
        }
    keys = [key for key in (*GATES, *REPORTED) if key in student_metrics or key in teacher_metrics]
    metrics = {}
    required = [key for key in GATES if key in student_metrics or key in teacher_metrics]
    if not required:
        return {
            "passed": False,
            "full_benchmark": full,
            "reason": "No gate metric (abs_rel, delta1, pair_accuracy) is present.",
            "metrics": {},
        }
    passed = True
    for key in keys:
        spec = GATES.get(key) or REPORTED[key]
        row = _metric_gap(student_metrics.get(key), teacher_metrics.get(key), spec)
        row["gate"] = key in GATES
        metrics[key] = row
        if row["gate"]:
            passed = passed and bool(row["passed"])
    return {"passed": passed, "full_benchmark": full, "reason": None if passed else "Gate missed.", "metrics": metrics}


def _metric_gap(student: Any, teacher: Any, spec: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(student, (int, float)) or not isinstance(teacher, (int, float)):
        return {"passed": False, "reason": "Missing student or teacher value."}
    student_f, teacher_f = float(student), float(teacher)
    allowance = float(spec["allowance"])
    if spec["direction"] == "lower":
        gap = (student_f - teacher_f) / max(abs(teacher_f), 1e-8)
        return {
            "student": student_f,
            "teacher": teacher_f,
            "direction": "lower",
            "relative_gap": gap,
            "allowance": allowance,
            "passed": gap <= allowance,
        }
    drop = teacher_f - student_f
    return {
        "student": student_f,
        "teacher": teacher_f,
        "direction": "higher",
        "absolute_drop": drop,
        "allowance": allowance,
        "passed": drop <= allowance,
    }


def format_report(report: dict[str, Any]) -> str:
    """Short human-readable gap report for the CLI."""
    lines = [
        f"comparable={report['comparable']} passed={report['passed']} "
        f"publication_ready={report.get('publication_ready', False)}"
    ]
    if report.get("reason"):
        lines.append(str(report["reason"]))
    for name, dataset in report.get("datasets", {}).items():
        lines.append(f"{name}: passed={dataset['passed']} full={dataset.get('full_benchmark')}")
        for key, row in dataset.get("metrics", {}).items():
            if "relative_gap" in row:
                detail = f"relative_gap={row['relative_gap']:.4f}"
            elif "absolute_drop" in row:
                detail = f"absolute_drop={row['absolute_drop']:.4f}"
            else:
                detail = row.get("reason", "incomplete")
            mark = "PASS" if row.get("passed") else "FAIL"
            lines.append(
                f"  {key:16} {mark:4} student={row.get('student', '-')} teacher={row.get('teacher', '-')} "
                f"{detail} allowance={row.get('allowance', '-')}"
            )
    lines.append("Literature tables are orientation only and are not comparable to this protocol.")
    lines.append(LITERATURE["depth_anything_v2"]["citation"])
    lines.append(LITERATURE["depth_anything_v3"]["citation"])
    return "\n".join(lines)
