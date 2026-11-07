"""Discriminative optimizer for the transferred DPT decoder.

Adapter projections (the reassembly and neck convolutions that see RF-DETR's
feature distribution) learn faster than the preserved fusion/head weights. Bias
and normalization parameters never receive weight decay; that filter and the
schedule live in ``training.common.optim``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import Parameter

from omni.depth_training.training.common.optim import decay_parameter
from omni.depth_training.training.depth.recipe import DepthRecipe


def adapter_parameter(name: str) -> bool:
    """True for projections that adapt RF-DETR maps into the DA-V2 decoder."""
    return "reassemble" in name or ".convs." in name or name.startswith("neck.convs")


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


def adamw(module: nn.Module, recipe: DepthRecipe) -> torch.optim.AdamW:
    """Build AdamW over the discriminative depth-head parameter groups."""
    return torch.optim.AdamW(parameter_groups(module, recipe))
