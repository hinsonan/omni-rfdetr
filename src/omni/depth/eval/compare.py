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
from pathlib import Path
from typing import Any

from omni.depth.eval.config import (
    DENSE_METRICS,
    GATES,
    LITERATURE,
    MIN_PAIRED_COVERAGE,
    MIN_TEACHER_MAGNITUDE,
    REPORTED,
    Run,
)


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
    min_coverage: float = MIN_PAIRED_COVERAGE,
) -> dict[str, Any]:
    """Compare a student run with a same-protocol teacher run.

    Args:
        student: Run being judged.
        teacher: Same-protocol reference run.
        bootstrap: Paired bootstrap resamples; zero disables resampling.
        seed: Seed for the bootstrap draws.
        min_coverage: Minimum paired fraction of each selected benchmark for ``passed``.

    Returns:
        The schema-1 teacher-gap report.

    Raises:
        ValueError: If ``min_coverage`` is outside ``(0, 1]``.
    """
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError("min_coverage must be greater than 0 and at most 1.")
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
            "student": run_record(student),
            "teacher": run_record(teacher),
            "datasets": {},
            "allowances": {**GATES, **REPORTED},
            "literature": LITERATURE,
        }
    names = sorted(set(student.summary.get("datasets", {})) & set(teacher.summary.get("datasets", {})))
    if not names:
        return _report(False, "No overlapping datasets.", left, {}, run_record(student), run_record(teacher))
    datasets: dict[str, Any] = {}
    passed = True
    publication = True
    for name in names:
        row = _compare_dataset(student, teacher, name, bootstrap=bootstrap, seed=seed, min_coverage=min_coverage)
        datasets[name] = row
        passed = passed and bool(row["passed"])
        publication = publication and bool(row["passed"]) and bool(row["publication_ready_dataset"])
    reason = (
        None
        if passed
        else "One or more gates miss the paired teacher allowance, lack paired images, or fall below min_coverage."
    )
    return _report(passed, reason, left, datasets, run_record(student), run_record(teacher), publication)


def _compare_dataset(
    student: Run,
    teacher: Run,
    name: str,
    *,
    bootstrap: int,
    seed: int,
    min_coverage: float,
) -> dict[str, Any]:
    """Score one benchmark and require its paired coverage to meet the minimum.

    Args:
        student: Run being judged.
        teacher: Same-protocol reference run.
        name: Benchmark key such as ``nyuv2``, ``kitti`` or ``da2k``.
        bootstrap: Paired bootstrap resamples; zero disables resampling.
        seed: Seed for the bootstrap draws.
        min_coverage: Minimum paired fraction; below it the dataset cannot pass.

    Returns:
        The scored dataset row with ``paired_coverage``, ``min_coverage`` and
        ``coverage_passed`` recorded; ``passed`` is false when coverage falls short.
    """
    row = _score_dataset(student, teacher, name, bootstrap=bootstrap, seed=seed)
    has_rows = row["source"] == "paired"
    paired_coverage = _paired_coverage(row["coverage"], has_rows, row["complete_both"])
    coverage_passed = paired_coverage >= min_coverage
    row.update(paired_coverage=paired_coverage, min_coverage=min_coverage, coverage_passed=coverage_passed)
    if not coverage_passed:
        message = f"Paired coverage {paired_coverage:.4f} is below min_coverage {min_coverage:.4f}."
        row["passed"] = False
        row["reason"] = message if row["reason"] is None else f"{message} {row['reason']}"
    return row


def _paired_coverage(coverage: dict[str, Any], has_rows: bool, complete_both: bool) -> float:
    """Fraction of selected images that both runs scored for one benchmark.

    Args:
        coverage: Selected, successful and paired counts from ``_coverage``.
        has_rows: Whether the comparison used per-image records (paired) rather than summaries.
        complete_both: Whether both runs recorded every selected image as successful.

    Returns:
        The smaller of the two runs' paired fractions. Summary-only runs with every
        selected image successful count as fully covered.
    """
    if not has_rows and complete_both:
        return 1.0
    if has_rows:
        done = (coverage["paired_images"], coverage["paired_images"])
    else:
        done = (coverage["student_successful"], coverage["teacher_successful"])
    total = (coverage["student_selected"], coverage["teacher_selected"])
    return min(count / selected if selected else 0.0 for count, selected in zip(done, total, strict=True))


def _score_dataset(student: Run, teacher: Run, name: str, *, bootstrap: int, seed: int) -> dict[str, Any]:
    """Score one benchmark on the images both runs finished.

    Args:
        student: Run being judged.
        teacher: Same-protocol reference run.
        name: Benchmark key such as ``nyuv2``, ``kitti`` or ``da2k``.
        bootstrap: Paired bootstrap resamples; zero disables resampling.
        seed: Seed for the bootstrap draws.

    Returns:
        The dataset's report row: coverage, paired metrics, gates and bootstrap.
    """
    student_info = student.summary.get("datasets", {}).get(name, {})
    teacher_info = teacher.summary.get("datasets", {}).get(name, {})
    student_rows = _successful(student.rows, name)
    teacher_rows = _successful(teacher.rows, name)
    paired = sorted(set(student_rows) & set(teacher_rows))
    has_rows = bool(student.rows) and bool(teacher.rows)
    coverage = _coverage(student_info, teacher_info, student_rows, teacher_rows, paired, has_rows)
    base = _base_dataset(student_info, teacher_info, coverage, paired, has_rows)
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
        metrics, keys, bootstrap_report = _paired_da2k(student_rows, teacher_rows, paired, bootstrap, seed)
    else:
        metrics, keys, bootstrap_report = _paired_dense(student_rows, teacher_rows, paired, bootstrap, seed)
    gates, reported, passed = _gate_rows(metrics, keys)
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


def _coverage(
    student_info: dict[str, Any],
    teacher_info: dict[str, Any],
    student_rows: dict[str, Any],
    teacher_rows: dict[str, Any],
    paired: list[str],
    has_rows: bool,
) -> dict[str, Any]:
    """Count selected, successful and paired images for one benchmark.

    Falls back to the counts recorded in ``summary.json`` when a run has no
    per-image rows, so coverage is still reported for old runs.

    Args:
        student_info: Student summary entry for the benchmark.
        teacher_info: Teacher summary entry for the benchmark.
        student_rows: Successfully scored student rows, keyed by sample id.
        teacher_rows: Successfully scored teacher rows, keyed by sample id.
        paired: Sample ids scored by both runs.
        has_rows: Whether both runs provided per-image records at all.

    Returns:
        Selected, successful and paired image counts for each side.
    """
    return {
        "student_selected": int(student_info.get("selected_images", 0)),
        "teacher_selected": int(teacher_info.get("selected_images", 0)),
        "student_successful": len(student_rows) if has_rows else int(student_info.get("successful_images", 0)),
        "teacher_successful": len(teacher_rows) if has_rows else int(teacher_info.get("successful_images", 0)),
        "paired_images": len(paired),
    }


def _base_dataset(
    student_info: dict[str, Any],
    teacher_info: dict[str, Any],
    coverage: dict[str, Any],
    paired: list[str],
    has_rows: bool,
) -> dict[str, Any]:
    """Build the coverage and provenance fields shared by every dataset row.

    Args:
        student_info: Student summary entry for the benchmark.
        teacher_info: Teacher summary entry for the benchmark.
        coverage: Image counts from ``_coverage``.
        paired: Sample ids scored by both runs.
        has_rows: Whether the row is scored from per-image records or primary metrics.

    Returns:
        A row fragment carrying coverage, completeness, per-run metrics and source.
    """
    complete_both = bool(student_info.get("all_selected_succeeded")) and bool(
        teacher_info.get("all_selected_succeeded")
    )
    full_both = bool(student_info.get("full_benchmark")) and bool(teacher_info.get("full_benchmark"))
    return {
        "coverage": coverage,
        "complete_both": complete_both,
        "full_benchmark": full_both,
        "publication_ready_dataset": complete_both and full_both,
        "student_metrics": student_info.get("metrics"),
        "teacher_metrics": teacher_info.get("metrics"),
        "paired_images": len(paired),
        "source": "paired" if has_rows else "primary",
    }


def _paired_dense(
    student_rows: dict[str, Any],
    teacher_rows: dict[str, Any],
    paired: list[str],
    bootstrap: int,
    seed: int,
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Average per-image dense metrics over the paired subset.

    Dense benchmarks are averaged per image and then across images, and the
    bootstrap resamples those same pairs.

    Args:
        student_rows: Successfully scored student rows, keyed by sample id.
        teacher_rows: Successfully scored teacher rows, keyed by sample id.
        paired: Sample ids scored by both runs.
        bootstrap: Paired bootstrap resamples; zero disables resampling.
        seed: Seed for the bootstrap draws.

    Returns:
        A tuple of:

        - ``metrics``: student and teacher means keyed by metric name.
        - ``keys``: gate and reported metrics that dense scoring defines.
        - ``bootstrap``: the paired bootstrap report.
    """
    metrics = {
        "student": {key: _mean_metric([student_rows[item] for item in paired], key) for key in DENSE_METRICS},
        "teacher": {key: _mean_metric([teacher_rows[item] for item in paired], key) for key in DENSE_METRICS},
    }
    keys = [key for key in (*GATES, *REPORTED) if key in DENSE_METRICS]
    report = bootstrap_dense(
        [student_rows[item] for item in paired],
        [teacher_rows[item] for item in paired],
        samples=bootstrap,
        seed=seed,
    )
    return metrics, keys, report


def _paired_da2k(
    student_rows: dict[str, Any],
    teacher_rows: dict[str, Any],
    paired: list[str],
    bootstrap: int,
    seed: int,
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Score DA-2K ordering on the paired subset.

    DA-2K scores total correct pairs over total pairs rather than averaging
    per-image accuracies.

    Args:
        student_rows: Successfully scored student rows, keyed by sample id.
        teacher_rows: Successfully scored teacher rows, keyed by sample id.
        paired: Sample ids scored by both runs.
        bootstrap: Paired bootstrap resamples; zero disables resampling.
        seed: Seed for the bootstrap draws.

    Returns:
        A tuple of:

        - ``metrics``: pair accuracy and pair count for each side.
        - ``keys``: the single gated metric, ``pair_accuracy``.
        - ``bootstrap``: the paired bootstrap report.
    """
    student_pairs = _pair_totals([student_rows[key] for key in paired])
    teacher_pairs = _pair_totals([teacher_rows[key] for key in paired])
    metrics = {
        "student": {"pair_accuracy": student_pairs["pair_accuracy"], "pairs": student_pairs["pairs"]},
        "teacher": {"pair_accuracy": teacher_pairs["pair_accuracy"], "pairs": teacher_pairs["pairs"]},
    }
    report = bootstrap_pairs(
        [student_rows[key] for key in paired],
        [teacher_rows[key] for key in paired],
        samples=bootstrap,
        seed=seed,
    )
    return metrics, ["pair_accuracy"], report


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
    import numpy as np

    values = np.asarray(differences, dtype=np.float64)
    mean = float(values.mean())
    rng = np.random.default_rng(seed)
    count = values.size
    # Resample in chunks to keep peak memory bounded for large pair sets (e.g. DA-2K).
    chunk = max(1, min(samples, 4_000_000 // max(1, count)))
    sample_means: list[np.ndarray] = []
    remaining = samples
    while remaining > 0:
        take = min(chunk, remaining)
        indices = rng.integers(0, count, size=(take, count))
        sample_means.append(values[indices].mean(axis=1))
        remaining -= take
    means = np.sort(np.concatenate(sample_means))
    return {
        "mean_difference": mean,
        "ci95_low": float(means[int(0.025 * samples)]),
        "ci95_high": float(means[max(0, int(0.975 * samples) - 1)]),
    }


def _gate_rows(
    metrics: dict[str, Any], keys: list[str]
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Score each metric pair, requiring at least one gate to pass.

    Args:
        metrics: Paired student and teacher values keyed by metric name.
        keys: Metrics to score, a subset of ``GATES`` and ``REPORTED``.

    Returns:
        A tuple of:

        - ``gates``: gated metrics that both runs recorded.
        - ``reported``: displayed metrics that never gate.
        - ``passed``: whether every gate passed; false when none could be scored.
    """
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
        row = metric_gap(float(value_student), float(value_teacher), spec)
        if key in GATES:
            gates[key] = row
            passed = passed and bool(row["passed"])
        else:
            reported[key] = row
    if not gates:
        passed = False
    return gates, reported, passed


def _from_primary(
    base: dict[str, Any],
    student_info: dict[str, Any],
    teacher_info: dict[str, Any],
) -> dict[str, Any]:
    """Fallback for runs without per-image records; requires complete-set metrics.

    Both sides are scored on the metrics recorded in ``summary.json``, which aggregate a
    run's whole selected set rather than a shared image intersection, so no paired
    bootstrap is possible.

    Args:
        base: Row fragment from ``_base_dataset`` carrying coverage, completeness and provenance.
        student_info: Student summary entry for the benchmark, whose ``metrics`` are complete-set metrics.
        teacher_info: Teacher summary entry for the benchmark, whose ``metrics`` are complete-set metrics.

    Returns:
        The dataset report row: ``paired_metrics`` holding those complete-set metrics,
        plus ``gates``, ``reported`` and an empty ``bootstrap``. ``passed`` is false with
        an explanatory ``reason`` when either side lacks metrics or no gate could be scored.
    """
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
        student_value = student_metrics.get(key)
        teacher_value = teacher_metrics.get(key)
        if student_value is None or teacher_value is None:
            continue
        spec = GATES.get(key) or REPORTED[key]
        row = metric_gap(float(student_value), float(teacher_value), spec)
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
    """Index the successfully scored rows of one benchmark by sample id.

    Args:
        rows: All per-image records of a run, across every benchmark.
        name: Benchmark key to keep.

    Returns:
        Rows whose status is ``ok``, keyed by sample id.
    """
    return {str(row["sample_id"]): row for row in rows if row.get("dataset") == name and row.get("status") == "ok"}


def _mean_metric(rows: list[dict[str, Any]], key: str) -> float | None:
    """Average one metric across the rows that recorded it.

    Args:
        rows: Per-image records of a single run on one benchmark.
        key: Metric name inside each row's ``result`` document.

    Returns:
        The mean over the rows that carry the metric, or ``None`` when none do.
    """
    values = [float(row["result"][key]) for row in rows if key in row.get("result", {})]
    return sum(values) / len(values) if values else None


def _pair_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum DA-2K pair counts across rows.

    Args:
        rows: Per-image records carrying ``correct_pairs``, ``pairs`` and ``ties``.

    Returns:
        Totals plus ``pair_accuracy``, which is zero when no pairs were scored.
    """
    correct = sum(int(row["result"]["correct_pairs"]) for row in rows)
    pairs = sum(int(row["result"]["pairs"]) for row in rows)
    ties = sum(int(row["result"]["ties"]) for row in rows)
    return {"correct_pairs": correct, "pairs": pairs, "ties": ties, "pair_accuracy": correct / pairs if pairs else 0.0}




def _report(
    passed: bool,
    reason: str | None,
    protocol: dict[str, Any],
    datasets: dict[str, Any],
    student: dict[str, Any],
    teacher: dict[str, Any],
    publication_ready: bool = False,
) -> dict[str, Any]:
    """Assemble the teacher-gap document that is printed and written.

    Args:
        passed: Whether every gate passed.
        reason: Explanation stored when the comparison did not pass.
        protocol: Protocol identity both runs were scored under.
        datasets: Per-benchmark rows.
        student: Provenance record for the student run.
        teacher: Provenance record for the teacher run.
        publication_ready: Whether both runs covered every selected image in full benchmarks.

    Returns:
        The schema-1 report, including allowances, literature and the partial-subset warning.
    """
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



def _run_directory(path: Path) -> Path:
    """Resolve an evaluation directory or its ``summary.json`` to the directory.

    Args:
        path: User-supplied run directory or path to ``summary.json``.

    Returns:
        The absolute run directory.

    Raises:
        ValueError: If the path is neither a directory nor a ``summary.json`` file.
    """
    path = path.expanduser().resolve()
    if path.is_dir():
        return path
    if path.name == "summary.json":
        return path.parent
    raise ValueError(f"Expected an evaluation directory or summary.json, got {path}.")


def _load_json(path: Path) -> dict[str, Any]:
    """Read a JSON file that must contain an object.

    Args:
        path: JSON document to parse.

    Returns:
        The parsed mapping.

    Raises:
        ValueError: If the document is valid JSON but not an object.
    """
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def run_record(run: Run) -> dict[str, Any]:
    """Provenance summary for one side of a teacher-gap report."""
    return {
        "path": str(run.path),
        "status": run.summary.get("status"),
        "all_selected_succeeded": run.summary.get("all_selected_succeeded"),
        "per_image_records": len(run.rows),
    }


def metric_gap(student: float, teacher: float, spec: dict[str, Any]) -> dict[str, Any]:
    """Score one student/teacher metric pair against a gate spec.

    ``lower`` gates use a relative gap (``abs_rel`` and friends); ``higher``
    gates use an absolute drop because a relative one explodes near zero.
    """
    allowance = float(spec["allowance"])
    if spec["direction"] == "lower":
        gap = (student - teacher) / max(abs(teacher), MIN_TEACHER_MAGNITUDE)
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
