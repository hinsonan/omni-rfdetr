"""Evaluation aggregation, run summaries and teacher-gap report formatting."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from omni.depth.eval.config import Selection


def summarize_run(selections: list[Selection], records: list[dict[str, Any]]) -> dict[str, Any]:
    datasets = {}
    for selection in selections:
        name = selection.name
        rows = [r for r in records if r["dataset"] == name]
        successes = sum(r["status"] == "ok" for r in rows)
        selected = len(selection.rows)
        complete = successes == selected
        aggregate = aggregate_dataset(rows, name)
        datasets[name] = {
            "selected_images": selected,
            "manifest_images": selection.manifest_images,
            "benchmark_full_count": selection.benchmark_full_count,
            "successful_images": successes,
            "failed_images": len(rows) - successes,
            "not_attempted_images": selected - len(rows),
            "coverage": successes / selected,
            "all_selected_succeeded": complete,
            "full_benchmark": selected == selection.benchmark_full_count,
            "metrics": aggregate if complete else None,
            "successful_only_metrics": aggregate,
            "failure_counts": dict(Counter(r["error_code"] for r in rows if r["status"] != "ok")),
            "domains": {},
        }
        for domain in sorted({r["domain"] for r in rows}):
            domain_rows = [r for r in rows if r["domain"] == domain]
            datasets[name]["domains"][domain] = {
                "attempted_images": len(domain_rows),
                "successful_images": sum(r["status"] == "ok" for r in domain_rows),
                "successful_only_metrics": aggregate_dataset(domain_rows, name),
            }
        if name == "da2k":
            datasets[name]["expected_pairs"] = sum(len(selection.pairs[r["id"]]) for r in selection.rows)
    return {
        "datasets": datasets,
        "all_selected_succeeded": all(d["all_selected_succeeded"] for d in datasets.values()),
        "warning": "Aligned relative-depth scores use GT-assisted alignment, not metric depth. "
        "Subset results are not full-benchmark results. Do not select checkpoints on held-out scores.",
    }


def aggregate_dataset(records: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    successful = [r for r in records if r["status"] == "ok"]
    if not successful:
        return None
    if name == "da2k":
        pairs = sum(r["result"]["pairs"] for r in successful)
        correct = sum(r["result"]["correct_pairs"] for r in successful)
        return {
            "pair_accuracy": correct / pairs,
            "pairs": pairs,
            "correct_pairs": correct,
            "ties": sum(r["result"]["ties"] for r in successful),
        }
    return {key: float(np.mean([r["result"][key] for r in successful])) for key in successful[0]["result"]}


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
