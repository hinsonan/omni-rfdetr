"""Top-level ``omni`` CLI: data, training and evaluation entry points.

Importing this module must stay model-free; the subcommand modules import heavy
dependencies only when a command actually runs.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from types import ModuleType

from omni import doctor as doctor_cli
from omni.data import cli as data_cli
from omni.depth.eval import cli as eval_cli
from omni.depth.training import cli as train_cli
from omni.inference import cli as inference_cli
from omni.models import cli as model_cli

COMMANDS: dict[str, ModuleType] = {
    "data": data_cli,
    "doctor": doctor_cli,
    "eval": eval_cli,
    "inference": inference_cli,
    "model": model_cli,
    "train": train_cli,
}
RUNNERS: dict[str, Callable[[argparse.Namespace], int]] = {name: module.run for name, module in COMMANDS.items()}


def add_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    for module in COMMANDS.values():
        module.add_parser(subparsers)


def run(args: argparse.Namespace) -> int:
    runner = RUNNERS.get(args.command)
    if runner is None:
        raise ValueError(f"Unknown command: {args.command!r}")
    return runner(args)
