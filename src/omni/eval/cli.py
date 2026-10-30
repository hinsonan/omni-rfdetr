"""Teacher-gap CLI. Importing this module does not import torch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from omni.eval.reference import compare_to_teacher, format_report, load_json


def add_compare_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "compare",
        help="Score a student depth run against a same-protocol teacher run",
    )
    parser.add_argument("--student", type=Path, required=True, help="summary.json or an eval output directory")
    parser.add_argument("--teacher", type=Path, required=True, help="summary.json or an eval output directory")
    parser.add_argument("--output", type=Path, help="New JSON report path; omitted prints only")


def run_compare(args: argparse.Namespace) -> int:
    try:
        student, student_protocol = _load_run(args.student)
        teacher, teacher_protocol = _load_run(args.teacher)
        report = compare_to_teacher(student, teacher, student_protocol, teacher_protocol)
        print(format_report(report))
        if args.output is not None:
            output = args.output.expanduser().resolve()
            if output.exists():
                raise ValueError(f"Refusing to overwrite {output}.")
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name(output.name + ".tmp")
            temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
            temporary.replace(output)
            print(f"Wrote {output}")
        return 0 if report["passed"] else 1
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
        print(f"Compare error: {error}", file=sys.stderr)
        return 1


def _load_run(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    path = path.expanduser().resolve()
    if path.is_dir():
        summary, protocol = path / "summary.json", path / "protocol.json"
    elif path.name == "summary.json":
        summary, protocol = path, path.with_name("protocol.json")
    else:
        raise ValueError(f"Expected an eval directory or summary.json, got {path}.")
    if not summary.is_file() or not protocol.is_file():
        raise ValueError(f"Need both summary.json and protocol.json beside {path}.")
    return load_json(summary), load_json(protocol)
