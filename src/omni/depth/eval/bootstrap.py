"""Paired bootstrap helpers for teacher-gap reports."""

from __future__ import annotations

import random
from typing import Any


def bootstrap_dense(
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
        report[key] = bootstrap_ci(differences, samples=samples, seed=seed)
        if key == "abs_rel" and differences:
            report[key]["student_better_share"] = sum(value < 0 for value in differences) / len(differences)
    return report


def bootstrap_pairs(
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
    return {"pair_accuracy": bootstrap_ci(differences, samples=samples, seed=seed)}


def bootstrap_ci(differences: list[float], *, samples: int, seed: int) -> dict[str, Any]:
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

