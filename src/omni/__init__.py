"""Pretrained RF-DETR Seg foundation for omni-rfdetr."""

from __future__ import annotations

from collections.abc import Sequence

__version__ = "0.1.0.dev0"


def main(argv: Sequence[str] | None = None) -> int:
    """Minimal ``omni`` entry point."""
    import argparse

    parser = argparse.ArgumentParser(prog="omni", description="omni-rfdetr")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.parse_args(argv)
    return 0


def __getattr__(name: str) -> type:
    """Load the torch model lazily so version/CLI access stays lightweight."""
    if name == "OmniRFDETR":
        from omni.model import OmniRFDETR

        return OmniRFDETR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["OmniRFDETR", "__version__", "main"]
