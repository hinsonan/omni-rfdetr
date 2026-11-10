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
        default=3,
        help="Newest periodic epoch checkpoints to keep; the best epoch is always kept (default 3)",
    )
    parser.add_argument(
        "--no-report", action="store_true", help="Skip the background plot worker (plots can be rebuilt later)"
    )
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Resume even if the collection, variant, precision or recipe identity differs; recorded in run.json",
    )


def artifact_options(args: argparse.Namespace) -> dict[str, Any]:
    """Keyword arguments for the trainer from the flags added by ``add_artifact_arguments``.

    Args:
        args: Parsed namespace.

    Returns:
        ``keep_checkpoints``, ``report`` and ``allow_mismatch``.

    Raises:
        ValueError: If ``--keep-checkpoints`` is below 1.
    """
    if args.keep_checkpoints < 1:
        raise ValueError("--keep-checkpoints must be at least 1.")
    return {
        "keep_checkpoints": args.keep_checkpoints,
        "report": not args.no_report,
        "allow_mismatch": args.allow_mismatch,
    }
