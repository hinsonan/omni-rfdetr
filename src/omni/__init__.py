"""Pretrained RF-DETR Seg foundation for omni-rfdetr."""

from __future__ import annotations

from collections.abc import Sequence

__version__ = "0.1.0.dev0"


def main(argv: Sequence[str] | None = None) -> int:
    """Model-free CLI registration; inference commands import models only when run."""
    import argparse

    parser = argparse.ArgumentParser(prog="omni", description="omni-rfdetr")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    from omni.depth_training.cli import add_parser as add_train_parser
    from omni.depth_training.eval_depth import add_parser as add_eval_parser
    from omni.depth_training.generate_data.cli import add_parser, run

    commands = parser.add_subparsers(dest="command")
    add_parser(commands)
    add_eval_parser(commands)
    add_train_parser(commands)
    args = parser.parse_args(argv)
    if args.command == "data":
        return run(args)
    if args.command == "eval":
        from omni.depth_training.eval_depth import run_evaluation

        return run_evaluation(args)
    if args.command == "train":
        from omni.depth_training.cli import run as run_training

        return run_training(args)
    parser.print_help()
    return 0


def __getattr__(name: str) -> type:
    """Load the torch model lazily so version/CLI access stays lightweight."""
    if name == "OmniRFDETR":
        from omni.model import OmniRFDETR

        return OmniRFDETR
    if name == "PromptSupport":
        from omni.prompts import PromptSupport

        return PromptSupport
    if name == "OmniDataset":
        from omni.depth_training.multitask_dataset import OmniDataset

        return OmniDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["OmniRFDETR", "OmniDataset", "PromptSupport", "__version__", "main"]
