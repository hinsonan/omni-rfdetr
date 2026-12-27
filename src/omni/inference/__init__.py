"""Inference export and benchmarking for combined OmniRFDETR models."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "RUNTIMES": "omni.inference.benchmark",
    "artifact_path": "omni.inference.export",
    "benchmark_paths": "omni.inference.benchmark",
    "export_paths": "omni.inference.export",
}


def __getattr__(name: str) -> Any:
    """Load torch-dependent inference helpers lazily on attribute access."""
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


__all__ = list(_LAZY_EXPORTS)
