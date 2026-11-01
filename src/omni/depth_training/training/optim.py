"""Discriminative optimizer, schedule and EMA for the transferred DPT decoder.

Adapter projections (the reassembly and neck convolutions that see RF-DETR's
feature distribution) learn faster than the preserved fusion/head weights. Bias
and normalization parameters never receive weight decay. EMA state stays on the
training device; only checkpoint serialization clones to CPU.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn
from torch.nn import Parameter

from omni.depth_training.training.recipe import DepthRecipe


def adapter_parameter(name: str) -> bool:
    """True for projections that adapt RF-DETR maps into the DA-V2 decoder."""
    return "reassemble" in name or ".convs." in name or name.startswith("neck.convs")


def decay_parameter(name: str, parameter: Parameter) -> bool:
    if parameter.ndim <= 1 or name.endswith(".bias"):
        return False
    lowered = name.lower()
    return "norm" not in lowered and not lowered.endswith(".bn.weight")


def parameter_groups(module: nn.Module, recipe: DepthRecipe) -> list[dict[str, Any]]:
    """Adapter/preserved crossed with decay/no-decay, in deterministic order."""
    peaks = {"adapter": recipe.lr, "preserve": recipe.lr_preserve}
    buckets: dict[tuple[str, bool], list[Parameter]] = {
        (kind, decay): [] for kind in peaks for decay in (True, False)
    }
    for name, parameter in module.named_parameters():
        kind = "adapter" if adapter_parameter(name) else "preserve"
        buckets[(kind, decay_parameter(name, parameter))].append(parameter)
    groups: list[dict[str, Any]] = []
    for (kind, decay), parameters in buckets.items():
        if not parameters:
            continue
        groups.append(
            {
                "params": parameters,
                "lr": peaks[kind],
                "weight_decay": recipe.weight_decay if decay else 0.0,
                "name": f"{kind}_{'decay' if decay else 'no_decay'}",
            }
        )
    if not groups:
        raise ValueError("Depth head has no parameters.")
    return groups


def set_adaptation_stage(module: nn.Module, epoch: int, recipe: DepthRecipe) -> str:
    """Train only adapter projections first, then the full decoder."""
    adapters_only = epoch < recipe.adapt_only_epochs
    trainable_count = 0
    for name, parameter in module.named_parameters():
        parameter.requires_grad = adapter_parameter(name) if adapters_only else True
        trainable_count += int(parameter.requires_grad)
    if trainable_count == 0:
        raise ValueError("Adaptation stage selected no trainable depth-head parameters.")
    return "adapter" if adapters_only else "decoder"


class WarmupCosine:
    """Shared warmup/cosine shape applied to each parameter group's own peak rate."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, recipe: DepthRecipe) -> None:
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
        return {"step_index": self.step_index}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.step_index = int(state["step_index"])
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
        self.device = parameters[0].device
        self.shadow = {name: value.detach().to(self.device).clone() for name, value in module.state_dict().items()}

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        state = module.state_dict()
        if state.keys() != self.shadow.keys():
            raise ValueError("EMA state layout changed.")
        for name, value in state.items():
            current = value.detach()
            shadow = self.shadow[name]
            if torch.is_floating_point(current):
                shadow.mul_(self.decay).add_(current, alpha=1.0 - self.decay)
            else:
                shadow.copy_(current)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {name: value.detach().cpu().clone() for name, value in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        if state.keys() != self.shadow.keys():
            raise ValueError("EMA checkpoint does not match the depth head.")
        self.shadow = {name: value.detach().to(self.device).clone() for name, value in state.items()}


def adamw(module: nn.Module, recipe: DepthRecipe) -> torch.optim.AdamW:
    return torch.optim.AdamW(parameter_groups(module, recipe))


def trainable(module: nn.Module) -> Iterator[Parameter]:
    return (parameter for parameter in module.parameters() if parameter.requires_grad)
