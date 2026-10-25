"""Pretrained RF-DETR Seg foundation for omni-rfdetr."""

from __future__ import annotations

from collections.abc import Sequence

__version__ = "0.1.0.dev0"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; data commands do not import torch or load any models."""
    import argparse

    parser = argparse.ArgumentParser(prog="omni", description="omni-rfdetr")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    from omni.data import add_parser, run

    add_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(argv)
    if args.command == "data":
        return run(args)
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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["OmniRFDETR", "PromptSupport", "__version__", "main"]
