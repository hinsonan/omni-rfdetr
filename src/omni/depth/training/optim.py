"""Discriminative optimizer for the transferred DPT decoder.

The depth-only layers and the DPT input projections learn faster than the
preserved fusion/head weights. Bias and normalization parameters never receive
weight decay; that filter and the schedule live in ``omni.core.optim``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn import Parameter

from omni.core.optim import decay_parameter
from omni.depth.training.recipe import DepthRecipe
from omni.models.depth_head import (
    ADAPTER_PREFIX,
    ATTENTION_PREFIX,
    CROSS_STAGE_PREFIX,
    ENCODER_ADAPTER_PREFIX,
    FILM_PREFIX,
    PYRAMID_PREFIX,
    REFINER_PREFIX,
)

#: Prefixes of depth-only layers trained at the adapter learning rate first.
OPTIONAL_PREFIXES = (
    ADAPTER_PREFIX,
    ATTENTION_PREFIX,
    CROSS_STAGE_PREFIX,
    ENCODER_ADAPTER_PREFIX,
    FILM_PREFIX,
    PYRAMID_PREFIX,
    REFINER_PREFIX,
)


def adapter_parameter(name: str) -> bool:
    """Whether a parameter belongs to the depth-only layers or DPT input projections."""
    return name.startswith(OPTIONAL_PREFIXES) or _input_projection(name)


def parameter_groups(module: nn.Module, recipe: DepthRecipe) -> list[dict[str, Any]]:
    """Adapter/preserved crossed with decay/no-decay, in deterministic order."""
    return _parameter_groups(module, recipe, adapter_parameter)


def _parameter_groups(
    module: nn.Module, recipe: DepthRecipe, is_adapter: Callable[[str], bool]
) -> list[dict[str, Any]]:
    """Group head parameters in stable order for the given adapter classification.

    Args:
        module: Depth head whose parameters will be optimized.
        recipe: Peak learning rates and weight decay.
        is_adapter: Name predicate selecting the fast group.

    Returns:
        AdamW parameter groups in checkpoint order.

    Raises:
        ValueError: If the depth head has no parameters.
    """
    peaks = {"adapter": recipe.lr, "preserve": recipe.lr_preserve}
    buckets: dict[tuple[str, bool], list[Parameter]] = {
        (kind, decay): [] for kind in peaks for decay in (True, False)
    }
    for name, parameter in module.named_parameters():
        kind = "adapter" if is_adapter(name) else "preserve"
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
    """Train the depth-only layers and input projections first, then the full head."""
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
    optimizer = torch.optim.AdamW(parameter_groups(module, recipe))
    if any(name.startswith(OPTIONAL_PREFIXES) for name, _ in module.named_parameters()):
        legacy = _parameter_groups(module, recipe, _input_projection)
        optimizer.register_load_state_dict_pre_hook(_restore_groups(legacy))
    return optimizer


def _input_projection(name: str) -> bool:
    """Identify the DPT input projections that were trained during legacy warmup.

    Args:
        name: Parameter name relative to the depth head.

    Returns:
        Whether the parameter belongs to the DPT input projections.
    """
    return "reassemble" in name or ".convs." in name or name.startswith("neck.convs")


def _restore_groups(
    legacy: list[dict[str, Any]],
) -> Callable[[torch.optim.Optimizer, dict[str, Any]], dict[str, Any] | None]:
    """Build a load hook to move saved AdamW moments to the corrected groups.

    Args:
        legacy: Groups in the order used before optional layers got the adapter rate.

    Returns:
        A hook that rewrites recognized legacy group layouts for AdamW loading.
    """

    def restore(optimizer: torch.optim.Optimizer, state: dict[str, Any]) -> dict[str, Any] | None:
        """Remap legacy parameter IDs by parameter identity, preserving their state."""
        saved = state["param_groups"]
        if _group_layout(saved) != _group_layout(legacy):
            return None
        saved_ids = {
            identity: index
            for saved_group, old_group in zip(saved, legacy, strict=True)
            for identity, index in zip(old_group["params"], saved_group["params"], strict=True)
        }
        by_name = {group["name"]: group for group in saved}
        groups = [
            {
                **by_name.get(group["name"], group),
                "params": [saved_ids[parameter] for parameter in group["params"]],
            }
            for group in optimizer.param_groups
        ]
        return {**state, "param_groups": groups}

    return restore


def _group_layout(groups: list[dict[str, Any]]) -> list[tuple[str, int]]:
    """Describe the optimizer layout by its ordered group names and sizes.

    Args:
        groups: Current or checkpoint optimizer parameter groups.

    Returns:
        Group names and parameter counts in optimizer order.
    """
    return [(group.get("name", ""), len(group["params"])) for group in groups]
