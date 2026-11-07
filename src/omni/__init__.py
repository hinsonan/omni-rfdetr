"""Pretrained RF-DETR Seg foundation for omni-rfdetr."""

from __future__ import annotations

from collections.abc import Sequence

__version__ = "0.1.0.dev0"


def main(argv: Sequence[str] | None = None) -> int:
    """Register every subcommand without importing models; they load only when run."""
    import argparse

    parser = argparse.ArgumentParser(prog="omni", description="omni-rfdetr")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    from omni.depth_training.cli import add_parser, run

    commands = parser.add_subparsers(dest="command", required=True)
    add_parser(commands)
    args = parser.parse_args(argv)
    return run(args)


def __getattr__(name: str) -> type:
    """Load the torch model lazily so version/CLI access stays lightweight."""
    if name == "OmniRFDETR":
        from omni.model import OmniRFDETR

        return OmniRFDETR
    if name == "PromptSupport":
        from omni.prompts import PromptSupport

        return PromptSupport
    if name == "OmniDataset":
        from omni.depth_training.training.depth.dataset import OmniDataset

        return OmniDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["OmniRFDETR", "OmniDataset", "PromptSupport", "__version__", "main"]
