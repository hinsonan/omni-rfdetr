"""Top-level ``omni`` CLI: data, training and evaluation entry points.

Importing this module must stay model-free; the subcommand modules import heavy
dependencies only when a command actually runs.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

from omni.depth_training import data_cli, eval_cli, train_cli

MODULES = (data_cli, eval_cli, train_cli)
RUNNERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "data": data_cli.run,
    "eval": eval_cli.run,
    "train": train_cli.run,
}


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    for module in MODULES:
        module.add_parser(subparsers)


def run(args: argparse.Namespace) -> int:
    runner = RUNNERS.get(args.command)
    if runner is None:
        raise ValueError(f"Unknown command: {args.command!r}")
    return runner(args)
