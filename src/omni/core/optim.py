"""Shared schedule, EMA and parameter filtering for the task heads.

Adapter projections learn faster than preserved weights, but that split belongs
to each task. This module only keeps what every trainer needs: the recipe shape
the warmup/cosine schedule reads, the EMA shadow and the decay filter. Bias and
normalization parameters never receive weight decay. EMA state stays on the
training device; only checkpoint serialization clones to CPU.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Protocol

import torch
from torch import nn
from torch.nn import Parameter


class ScheduleRecipe(Protocol):
    """Recipe fields the warmup/cosine schedule reads.

    Any task recipe exposing a peak rate, an absolute floor and a warmup share
    satisfies this protocol; the numbers stay task-specific.
    """

    @property
    def lr(self) -> float:
        """Peak learning rate of the reference parameter group."""
        ...

    @property
    def min_lr(self) -> float:
        """Absolute learning-rate floor shared by every parameter group."""
        ...

    @property
    def warmup_fraction(self) -> float:
        """Fraction of optimizer steps spent in linear warmup."""
        ...


class WarmupCosine:
    """Shared warmup/cosine shape applied to each parameter group's own peak rate."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, recipe: ScheduleRecipe) -> None:
        if total_steps < 1:
            raise ValueError("Scheduler needs at least one step.")
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.recipe = recipe
        self.bases = [float(group["lr"]) for group in optimizer.param_groups]
        self.floors = [min(recipe.min_lr / base, 1.0) for base in self.bases]
        self.step_index = 0
        self._apply()

    def scale(self, index: int) -> float:
        warmup = int(self.total_steps * self.recipe.warmup_fraction)
        if self.recipe.warmup_fraction and warmup < 1:
            warmup = 1
        if warmup and index < warmup:
            return (index + 1) / warmup
        span = max(self.total_steps - warmup, 1)
        progress = min(max(index - warmup, 0) / span, 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def _apply(self) -> None:
        """Write the current scheduled rate into every optimizer parameter group.

        Each group keeps its own peak rate from the optimizer and is only scaled
        between that peak and the shared ``min_lr`` floor.
        """
        peak = self.scale(self.step_index)
        for base, floor, group in zip(self.bases, self.floors, self.optimizer.param_groups, strict=True):
            group["lr"] = base * (floor + (1.0 - floor) * peak)

    def step(self) -> None:
        self.step_index += 1
        self._apply()

    def state_dict(self) -> dict[str, int]:
        return {"step_index": self.step_index, "total_steps": self.total_steps}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.step_index = int(state["step_index"])
        if "total_steps" in state:
            self.total_steps = max(int(state["total_steps"]), self.total_steps)
        self._apply()


class ModelEMA:
    """Exponential moving average of the complete head state on the training device."""

    def __init__(self, module: nn.Module, decay: float) -> None:
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1).")
        parameters = list(module.parameters())
        if not parameters:
            raise ValueError("EMA requires a module with parameters.")
        self.decay = decay
        self.num_updates = 0
        self.device = parameters[0].device
        self.shadow = {name: value.detach().to(self.device).clone() for name, value in module.state_dict().items()}

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        state = module.state_dict()
        if state.keys() != self.shadow.keys():
            raise ValueError("EMA state layout changed.")
        self.num_updates += 1
        decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for name, value in state.items():
            current = value.detach()
            shadow = self.shadow[name]
            if torch.is_floating_point(current):
                shadow.mul_(decay).add_(current, alpha=1.0 - decay)
            else:
                shadow.copy_(current)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {name: value.detach().cpu().clone() for name, value in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if state.keys() != self.shadow.keys():
            raise ValueError("EMA checkpoint does not match the module.")
        self.shadow = {name: value.detach().to(self.device).clone() for name, value in state.items()}


def decay_parameter(name: str, parameter: Parameter) -> bool:
    """Whether a parameter is a matrix that may receive weight decay."""
    if parameter.ndim <= 1 or name.endswith(".bias"):
        return False
    lowered = name.lower()
    return "norm" not in lowered and not lowered.endswith(".bn.weight")


def trainable(module: nn.Module) -> Iterator[Parameter]:
    """Yield the parameters that currently require a gradient."""
    return (parameter for parameter in module.parameters() if parameter.requires_grad)
