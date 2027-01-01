"""Pretrained RF-DETR Seg foundation for omni-rfdetr."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from typing import Any

__version__ = "0.1.0.dev0"
_LAZY_EXPORTS = {
    "DEFAULT_TEMPLATES": "omni.zero_shot.core.text",
    "LoadedModel": "omni.models.loader",
    "OmniRFDETR": "omni.models.rfdetr",
    "PromptSupport": "omni.models.prompts",
    "OmniDataset": "omni.depth.training.dataset",
    "build_text_bank": "omni.zero_shot.core.text",
    "format_predictions": "omni.models",
    "label_names": "omni.models",
    "load_omni_model": "omni.models.loader",
    "load_omni_checkpoint": "omni.models.loader",
    "build_model_bundle": "omni.models.bundle",
    "load_model_bundle": "omni.models.bundle",
    "prepare_text_support": "omni.models.prompts",
}


def main(argv: Sequence[str] | None = None) -> int:
    """Register every subcommand without importing models; they load only when run."""
    import argparse

    parser = argparse.ArgumentParser(prog="omni", description="omni-rfdetr")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    from omni.cli import add_parser, run

    commands = parser.add_subparsers(dest="command", required=True)
    add_parser(commands)
    args = parser.parse_args(argv)
    return run(args)


def __getattr__(name: str) -> Any:
    """Load the torch model lazily so version/CLI access stays lightweight."""
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


__all__ = [*_LAZY_EXPORTS, "__version__", "main"]
