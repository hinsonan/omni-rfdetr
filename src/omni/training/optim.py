"""Discriminative AdamW, warmup-cosine and EMA for the transferred DPT."""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch import nn
from torch.nn import Parameter

from omni.training.recipe import DepthRecipe


def adapter_parameter(name: str) -> bool:
    """New projections that must absorb the RF-DETR feature distribution.

    Fusion and the DPT head keep the transferred Depth Anything solution at a
    lower learning rate. Reassembly and the neck convs are the adapter.
    """
    return "reassemble" in name or ".convs." in name or name.startswith("neck.convs")


def decay_parameter(name: str, parameter: Parameter) -> bool:
    if parameter.ndim <= 1 or name.endswith(".bias"):
        return False
    lowered = name.lower()
    return "norm" not in lowered and not lowered.endswith(".bn.weight")


def parameter_groups(module: nn.Module, recipe: DepthRecipe) -> list[dict[str, object]]:
    """Four groups: adapter/preserve crossed with decay/no-decay. Includes frozen params."""
    buckets: dict[str, list[Parameter]] = {
        "adapter_decay": [],
        "adapter_no_decay": [],
        "preserve_decay": [],
        "preserve_no_decay": [],
    }
    for name, parameter in module.named_parameters():
        kind = "adapter" if adapter_parameter(name) else "preserve"
        decay = "decay" if decay_parameter(name, parameter) else "no_decay"
        buckets[f"{kind}_{decay}"].append(parameter)
    groups: list[dict[str, object]] = []
    for name, params in buckets.items():
        if not params:
            continue
        groups.append(
            {
                "params": params,
                "lr": recipe.lr if name.startswith("adapter") else recipe.lr_preserve,
                "weight_decay": recipe.weight_decay if name.endswith("_decay") and "no_decay" not in name else 0.0,
                "name": name,
            }
        )
    if not groups:
        raise ValueError("Depth head has no parameters.")
    return groups


def set_adaptation_stage(module: nn.Module, epoch: int, recipe: DepthRecipe) -> str:
    """First epochs train only adapter projections; later epochs train the full decoder."""
    adapters_only = epoch < recipe.adapt_only_epochs
    trainable = 0
    for name, parameter in module.named_parameters():
        parameter.requires_grad = adapter_parameter(name) if adapters_only else True
        trainable += int(parameter.requires_grad)
    if trainable == 0:
        raise ValueError("Adaptation stage selected no trainable depth-head parameters.")
    return "adapter" if adapters_only else "decoder"


class WarmupCosine:
    """Scale every group's peak LR. The first optimizer step already uses the warmup LR."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, recipe: DepthRecipe) -> None:
        if total_steps < 1:
            raise ValueError("Scheduler needs at least one step.")
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.recipe = recipe
        self.bases = [float(group["lr"]) for group in optimizer.param_groups]
        self.step_index = 0
        self._apply()

    def scale(self, index: int) -> float:
        warmup = int(self.total_steps * self.recipe.warmup_fraction)
        if self.recipe.warmup_fraction and warmup < 1:
            warmup = 1
        if warmup and index < warmup:
            peak = (index + 1) / warmup
        else:
            span = max(self.total_steps - warmup, 1)
            progress = min(max(index - warmup, 0) / span, 1.0)
            peak = 0.5 * (1.0 + math.cos(math.pi * progress))
        floor = self.recipe.min_lr / self.recipe.lr
        return floor + (1.0 - floor) * peak

    def _apply(self) -> None:
        factor = self.scale(self.step_index)
        for base, group in zip(self.bases, self.optimizer.param_groups, strict=True):
            group["lr"] = base * factor

    def step(self) -> None:
        self.step_index += 1
        self._apply()

    def state_dict(self) -> dict[str, int]:
        return {"step_index": self.step_index}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.step_index = int(state["step_index"])
        self._apply()


class ModelEMA:
    """CPU shadow of floating parameters. Evaluation checkpoints store this shadow."""

    def __init__(self, module: nn.Module, decay: float) -> None:
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1).")
        self.decay = decay
        self.shadow = {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        for name, value in module.state_dict().items():
            current = value.detach().cpu()
            shadow = self.shadow[name]
            if torch.is_floating_point(current):
                shadow.mul_(self.decay).add_(current, alpha=1.0 - self.decay)
            else:
                shadow.copy_(current)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {name: value.clone() for name, value in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.shadow = {name: value.detach().cpu().clone() for name, value in state.items()}


def adamw(module: nn.Module, recipe: DepthRecipe) -> torch.optim.AdamW:
    groups = parameter_groups(module, recipe)
    return torch.optim.AdamW(groups)  # type: ignore[arg-type]


def trainable(module: nn.Module) -> Iterator[Parameter]:
    return (parameter for parameter in module.parameters() if parameter.requires_grad)
