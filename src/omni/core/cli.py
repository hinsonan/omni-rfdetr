"""Shared command-line flags for run artifacts, reporting and resume safety."""

from __future__ import annotations

import argparse
from typing import Any


def add_artifact_arguments(parser: argparse.ArgumentParser) -> None:
    """Add checkpoint retention, background reporting and resume-override flags.

    Args:
        parser: Training subparser to extend.
    """
    parser.add_argument(
        "--keep-checkpoints",
        type=int,
        default=5,
        help="Newest periodic epoch checkpoints to keep at the run top level; "
        "the best epoch is always kept (default 5)",
    )
    parser.add_argument(
        "--keep-best",
        type=int,
        default=1,
        help="Best epochs by validation metric to keep for rollback/restart (default 1: the best checkpoint)",
    )
    parser.add_argument(
        "--no-report", action="store_true", help="Skip the background plot worker (plots can be rebuilt later)"
    )
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help=(
            "Resume even if the collection or precision identity differs; "
            "variant and recipe changes are still refused; recorded in run.json"
        ),
    )


def artifact_options(args: argparse.Namespace) -> dict[str, Any]:
    """Keyword arguments for the trainer from the flags added by ``add_artifact_arguments``.

    Args:
        args: Parsed namespace.

    Returns:
        ``keep_checkpoints``, ``keep_best``, ``report``, ``allow_mismatch`` and
        ``arguments`` — the resolved flag values recorded in ``run.json``.

    Raises:
        ValueError: If ``--keep-checkpoints`` or ``--keep-best`` is below 1.
    """
    if args.keep_checkpoints < 1:
        raise ValueError("--keep-checkpoints must be at least 1.")
    if args.keep_best < 1:
        raise ValueError("--keep-best must be at least 1.")
    return {
        "keep_checkpoints": args.keep_checkpoints,
        "keep_best": args.keep_best,
        "report": not args.no_report,
        "allow_mismatch": args.allow_mismatch,
        "arguments": dict(vars(args)),
    }
