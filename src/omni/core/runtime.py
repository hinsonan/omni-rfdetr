"""Device/precision resolution, native input resolution and runtime provenance shared by all commands.

Hardware (device, precision, variant) is not part of a recipe because it never
changes the numerical objective; the variant only fixes the input grid.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
from collections.abc import Sequence
from typing import Any

NATIVE_RESOLUTION = {
    "seg-nano": 312,
    "seg-small": 384,
    "seg-medium": 432,
    "seg-large": 504,
    "seg-xlarge": 624,
    "seg-2xlarge": 768,
}
MODEL_LIBRARIES = ("rfdetr", "transformers", "torchvision")
DEFAULT_LIBRARIES = ("torch", "numpy", "Pillow", "opencv-python-headless", "omegaconf", "einops", "safetensors")


def resolve_device_precision(device: str, precision: str, *, purpose: str) -> tuple[Any, str]:
    """Resolve ``auto`` and reject unsupported CPU/GPU precision combinations."""
    import torch

    resolved = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    if resolved.type not in {"cuda", "cpu"} or (resolved.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Use an available CUDA device or CPU.")
    value = precision
    if value == "auto":
        if resolved.type == "cuda":
            with torch.cuda.device(resolved):
                value = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            value = "fp32"
    if resolved.type == "cpu" and value != "fp32":
        raise ValueError(f"CPU {purpose} supports fp32 only.")
    if resolved.type == "cuda" and value == "bf16":
        with torch.cuda.device(resolved):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("This GPU does not support BF16; use --precision auto or fp16.")
    return resolved, value


def library_versions(names: Sequence[str] = DEFAULT_LIBRARIES) -> dict[str, str | None]:
    """Record dependency versions so partial resumes cannot mix runtimes silently."""
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def runtime_metadata(device: Any, precision: str, seed: int, cpu_threads: int) -> dict[str, Any]:
    """Runtime fields stored in evaluation and label provenance."""
    import torch

    return {
        "device": str(device),
        "precision": precision,
        "seed": seed,
        "cpu_threads": cpu_threads,
        "libraries": {**library_versions(), **library_versions(MODEL_LIBRARIES)},
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        # Recorded, not asserted: the evaluator disables TF32, the trainer does not.
        "matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }


def fingerprint(module: Any) -> str:
    """Identify exact weights/buffers, including changes after adapter optimization."""
    import torch

    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()
