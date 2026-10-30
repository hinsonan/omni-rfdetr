"""Teacher-gap CLI. Importing this module does not import torch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from omni.depth_training.eval.compare import compare_runs, format_report, load_run


def add_compare_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "compare",
        help="Score a student depth run against a same-protocol teacher run",
    )
    parser.add_argument("--student", type=Path, required=True, help="Eval output directory or summary.json")
    parser.add_argument("--teacher", type=Path, required=True, help="Eval output directory or summary.json")
    parser.add_argument("--output", type=Path, help="New JSON report path; omitted prints only")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Paired bootstrap resamples (0 disables)")
    parser.add_argument("--seed", type=int, default=42)


def run_compare(args: argparse.Namespace) -> int:
    try:
        if args.bootstrap < 0:
            raise ValueError("--bootstrap must be nonnegative.")
        student = load_run(args.student)
        teacher = load_run(args.teacher)
        report = compare_runs(student, teacher, bootstrap=args.bootstrap, seed=args.seed)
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
