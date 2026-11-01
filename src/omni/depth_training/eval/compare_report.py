"""Human-readable teacher-gap report formatting."""

from __future__ import annotations

from typing import Any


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
