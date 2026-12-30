"""Training helpers shared by the depth and zero-shot adapters.

Seeding, fit-argument checks, base freezing and fingerprinting, and the
epoch plan are identical for both trainers, so they live here once.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class BatchPlan:
    """Deterministic epoch shape: samples, batches per epoch, optimizer steps total."""

    samples: int
    batches: int
    steps: int


def validate_fit_args(device: torch.device, precision: str) -> None:
    """Reject precision choices the training loop cannot honor.

    Args:
        device: Device training will run on.
        precision: Requested arithmetic mode for the adapter.

    Raises:
        ValueError: If the precision is unknown, or a non-fp32 mode is asked for on CPU.
    """
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be fp32, fp16 or bf16.")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU training supports fp32 only.")


def seed_all(seed: int) -> None:
    """Seed the Python, NumPy and Torch RNGs used by sampling and batching.

    Args:
        seed: Seed applied to ``random``, ``numpy.random`` and Torch's default CPU generator.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def freeze_base(model: nn.Module) -> str | None:
    """Freeze the pretrained base in place and fingerprint it before training.

    The fingerprint is compared every epoch so silent encoder drift fails loudly.

    Args:
        model: Detector whose ``base`` submodule must stay frozen.

    Returns:
        Fingerprint of the base as found, or ``None`` when the model has no base module.

    Raises:
        RuntimeError: If a base parameter is still trainable after freezing.
    """
    base = getattr(model, "base", None)
    if not isinstance(base, nn.Module):
        return None
    from omni.core.runtime import fingerprint

    base_fingerprint = fingerprint(base)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    if any(parameter.requires_grad for parameter in base.parameters()):
        raise RuntimeError("Frozen base still exposes trainable parameters.")
    return base_fingerprint


def submodule(model: nn.Module, name: str) -> nn.Module:
    """``nn.Module.__getattr__`` is untyped; require a real child module."""
    value = getattr(model, name, None)
    if not isinstance(value, nn.Module):
        raise ValueError(f"Model has no {name.replace('_', ' ')}.")
    return value


def assert_base_unchanged(model: nn.Module, expected: str | None) -> None:
    """Verify the frozen base still matches its pre-training fingerprint.

    Args:
        model: Detector whose ``base`` submodule was frozen.
        expected: Fingerprint recorded by ``freeze_base``; ``None`` skips the check.

    Raises:
        RuntimeError: If the base fingerprint changed during training.
    """
    if expected is None:
        return
    base = getattr(model, "base", None)
    if not isinstance(base, nn.Module):
        return
    from omni.core.runtime import fingerprint

    if fingerprint(base) != expected:
        raise RuntimeError("Frozen base changed during training; checkpoint is invalid.")


def seed_worker(worker_id: int, *, seed: int) -> None:
    """Seed Python, NumPy and torch in a data-loader worker from its id.

    Args:
        worker_id: Index assigned by the loader, added to the base seed.
        seed: Base seed derived from the recipe seed and epoch.
    """

    worker_seed = seed + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def require_finite(value: Tensor, label: str) -> None:
    """Fail fast instead of training on a NaN or infinite loss.

    Args:
        value: Scalar tensor just produced by a loss.
        label: Quantity name quoted in the error message.

    Raises:
        ValueError: If the value is not finite.
    """
    if not torch.isfinite(value):
        raise ValueError(f"Non-finite {label}; refusing to continue.")


def set_base_eval(model: nn.Module) -> None:
    """Keep the frozen base in eval mode (BatchNorm/dropout off) every epoch."""
    base = getattr(model, "base", None)
    if isinstance(base, nn.Module):
        base.eval()
