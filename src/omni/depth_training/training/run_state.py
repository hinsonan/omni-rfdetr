"""Run state and artifact writer for one depth-adaptation run."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from omni.depth_training.core.checkpoint import save_depth_head
from omni.depth_training.core.storage import atomic_torch
from omni.depth_training.training.optim import ModelEMA, WarmupCosine
from omni.depth_training.training.recipe import DepthRecipe


@dataclass
class RunState:
    output: Path
    start_epoch: int
    best: float
    best_epoch: int
    history: list[dict[str, Any]] = field(default_factory=list)
    state: dict[str, Any] | None = None
    state_path: Path | None = None


class RunWriter:
    """Own the run directory and write its four artifacts atomically."""

    def __init__(self, state: RunState, recipe: DepthRecipe, provenance: dict[str, Any] | None) -> None:
        self.state = state
        self.recipe = recipe
        self.provenance = provenance

    def append_history(self, row: dict[str, Any]) -> None:
        with (self.state.output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")

    def checkpoint(
        self,
        model: nn.Module,
        head: nn.Module,
        ema: ModelEMA,
        epoch: int,
        best: float,
        stage: str,
        diagnostics: dict[str, float],
    ) -> None:
        metadata = {
            "recipe": self.recipe.to_dict(),
            "epoch": epoch,
            "best_val_loss": best,
            "stage": stage,
            "selection": "EMA collection validation loss; never NYUv2, KITTI, DA-2K or DIODE",
            "weights": "ema",
            "diagnostics": diagnostics,
            "provenance": self.provenance or {},
        }
        with _using_state(head, ema.state_dict()):
            payload = save_depth_head(model, trained=True, metadata=metadata)
        atomic_torch(self.state.output / "depth_head.pt", payload)

    def state_checkpoint(
        self,
        head: nn.Module,
        ema: ModelEMA,
        optimizer: torch.optim.Optimizer,
        scheduler: WarmupCosine,
        epoch: int,
        best: float,
        best_epoch: int,
    ) -> None:
        atomic_torch(
            self.state.output / "training_state.pt",
            {
                "schema": 1,
                "epoch": epoch,
                "best_loss": best,
                "best_epoch": best_epoch,
                "recipe": self.recipe.to_dict(),
                "head": {name: value.detach().cpu().clone() for name, value in head.state_dict().items()},
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "python_random": random.getstate(),
                "torch_rng": torch.get_rng_state(),
            },
        )



@contextmanager
def _using_state(module: nn.Module, state: dict[str, Tensor]) -> Iterator[None]:
    """Temporarily install a shadow state (for example EMA) and always restore it.

    Args:
        module: Module whose parameters and buffers are swapped.
        state: State dict loaded with ``strict=True``; a key or shape mismatch propagates
            from ``load_state_dict``.

    Yields:
        Nothing; the shadow state is active only inside the ``with`` block.
    """
    original = {name: value.detach().clone() for name, value in module.state_dict().items()}
    module.load_state_dict(state, strict=True)
    try:
        yield
    finally:
        module.load_state_dict(original, strict=True)

