"""Synthetic checks for the depth adaptation loop.

No RF-DETR checkpoint, dataset download or benchmark image is used. These probes
verify wiring and invariants; they are not Depth Anything scores.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from omni.depth_training.training.common.optim import ModelEMA, WarmupCosine
from omni.depth_training.training.depth.losses import adaptation_loss, align_positive_scale
from omni.depth_training.training.depth.optim import (
    adapter_parameter,
    parameter_groups,
    set_adaptation_stage,
)
from omni.depth_training.training.depth.recipe import DepthRecipe
from omni.depth_training.training.depth.train import train_depth


def self_check() -> int:
    """Return 0 when loss, optimizer, checkpoint and resume wiring behave."""
    loss_report = _loss_properties()
    _optimizer_properties()
    loop_report = _loop_probe()
    print(
        "self-check passed: positive-scale SSI invariant "
        f"({loss_report['invariant']:.2e}), trimmed scale {loss_report['trim']:.4f} vs "
        f"{loss_report['no_trim']:.4f}, synthetic loop "
        f"({loop_report['start']:.4f} -> {loop_report['end']:.4f}, resumed to "
        f"epoch {loop_report['resumed_epoch']})."
    )
    print("This probes optimization wiring. It is not a Depth Anything benchmark score.")
    return 0


def _loss_properties() -> dict[str, float]:
    """Check the loss invariants and return the values printed by the report.

    Returns:
        The exact-fit ``invariant`` SSI plus the ``trim`` and ``no_trim`` scale estimates.
    """
    recipe = DepthRecipe()
    target = _pattern(48, 64)
    valid = torch.ones_like(target, dtype=torch.bool)
    perfect = 2.5 * target + 0.4
    invariant = recipe.replace(ranking_weight=0.0, order_penalty=0.0)
    first = _check_ssi(perfect, target, valid, invariant)
    _check_penalties(recipe, target, valid, first)
    _check_skip(perfect, target, valid, recipe)
    _check_ranking(recipe, target, valid)
    _check_depth_space(recipe, target, valid)
    plain, trimmed = _check_trimming(target, valid)
    return {"invariant": float(first), "trim": trimmed, "no_trim": plain}


def _check_ssi(perfect: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, recipe: DepthRecipe) -> torch.Tensor:
    """Require the SSI term to ignore a positive affine map of the prediction.

    Args:
        perfect: Prediction that already fits ``target`` exactly.
        target: Inverse-depth label map.
        valid: Boolean mask of supervised pixels.
        recipe: Loss configuration with ranking and the order penalty disabled.

    Returns:
        Total loss of the exact fit, used as the baseline by later checks.

    Raises:
        RuntimeError: If the loss moves under an affine map or is not near zero.
    """
    first = adaptation_loss(perfect, target, valid, recipe).total
    second = adaptation_loss(4.0 * perfect + 0.7, target, valid, recipe).total
    if not torch.allclose(first, second, rtol=1e-4, atol=1e-5):
        raise RuntimeError(f"SSI is not affine-invariant: {float(first)} vs {float(second)}.")
    if float(first) > 1e-3:
        raise RuntimeError(f"An exact positive affine fit should have small SSI, got {float(first)}.")
    return first


def _check_penalties(recipe: DepthRecipe, target: torch.Tensor, valid: torch.Tensor, first: torch.Tensor) -> None:
    """Require constant and reversed maps to score worse than a positive-scale fit.

    Args:
        recipe: Loss configuration with the order penalty enabled.
        target: Inverse-depth label map.
        valid: Boolean mask of supervised pixels.
        first: Baseline loss from ``_check_ssi``.

    Raises:
        RuntimeError: If either degenerate map is not strictly worse than ``first``.
    """
    constant = adaptation_loss(torch.ones_like(target), target, valid, recipe).total
    reversed_map = target.max() + target.min() - target
    reversed_loss = adaptation_loss(reversed_map, target, valid, recipe).total
    if float(constant) <= float(first) or float(reversed_loss) <= float(first):
        raise RuntimeError("Constant or reversed maps were not worse than a positive-scale fit.")


def _check_skip(perfect: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, recipe: DepthRecipe) -> None:
    """Require images below the valid-pixel floor to be skipped, not averaged in.

    Args:
        perfect: Prediction that fits ``target`` exactly.
        target: Inverse-depth label map.
        valid: Boolean mask of supervised pixels.
        recipe: Loss configuration supplying ``min_valid_pixels``.

    Raises:
        RuntimeError: If the sparse image is supervised or not counted as skipped.
    """
    sparse = valid.clone()
    sparse.view(-1)[15:] = False
    skipped = adaptation_loss(perfect, target, sparse, recipe)
    if skipped.supervised != 0 or skipped.skipped != 1:
        raise RuntimeError("Images below the 16-pixel floor must be skipped.")


def _check_ranking(recipe: DepthRecipe, target: torch.Tensor, valid: torch.Tensor) -> None:
    """Require the ordinal term alone to prefer the true order over its reversal.

    Args:
        recipe: Base loss configuration; every other term is zeroed out.
        target: Inverse-depth label map.
        valid: Boolean mask of supervised pixels.

    Raises:
        RuntimeError: If the correct ordering is not scored strictly lower.
    """
    order_recipe = recipe.replace(gradient_weight=0.0, order_penalty=0.0, ssi_trim=0.0, ranking_weight=1.0)
    torch.manual_seed(0)
    correct = adaptation_loss(target, target, valid, order_recipe).total
    torch.manual_seed(0)
    wrong = adaptation_loss(target.max() + target.min() - target, target, valid, order_recipe).total
    if float(correct) >= float(wrong):
        raise RuntimeError("The ordinal term did not prefer the true order.")


def _check_depth_space(recipe: DepthRecipe, target: torch.Tensor, valid: torch.Tensor) -> None:
    """Require the metric-depth variant to produce finite gradients.

    Args:
        recipe: Base loss configuration, re-created with ``space="depth"``.
        target: Inverse-depth label map.
        valid: Boolean mask of supervised pixels.

    Raises:
        RuntimeError: If the backward pass leaves no gradient or a non-finite one.
    """
    depth_recipe = recipe.replace(space="depth")
    prediction = torch.nn.Parameter(target.clone())
    depth_loss = adaptation_loss(F.softplus(prediction), target, valid, depth_recipe).total
    depth_loss.backward()  # type: ignore[no-untyped-call]
    if prediction.grad is None or not torch.isfinite(prediction.grad).all():
        raise RuntimeError("Depth-space loss produced non-finite gradients.")


def _check_trimming(target: torch.Tensor, valid: torch.Tensor) -> tuple[float, float]:
    """Require residual trimming to recover a scale estimate corrupted by outliers.

    Args:
        target: Inverse-depth label map.
        valid: Boolean mask of supervised pixels.

    Returns:
        The untrimmed and trimmed scale estimates of a doubled, partially zeroed map.

    Raises:
        RuntimeError: If trimming keeps every pixel or does not move the scale toward 2.
    """
    heavy = (2.0 * target).clone()
    heavy.view(-1)[: heavy.numel() // 10] = 0.0
    _, _, plain = align_positive_scale(heavy, target, valid, trim=0.0)
    _, kept, trimmed = align_positive_scale(heavy, target, valid, trim=0.2)
    if int(kept.sum()) >= int(valid.sum()):
        raise RuntimeError("Trimming removed no pixels.")
    if abs(trimmed["scale"] - 2.0) >= abs(plain["scale"] - 2.0):
        raise RuntimeError(
            f"Trimming did not improve the scale estimate: {plain['scale']:.4f} -> {trimmed['scale']:.4f}."
        )
    return plain["scale"], trimmed["scale"]


def _optimizer_properties() -> None:
    """Require the expected parameter groups, staging, schedule and EMA behaviour.

    Raises:
        RuntimeError: If any group, stage, schedule point or EMA update is wrong.
    """
    module = _NamedHead()
    neck = module.neck
    reassemble = cast(nn.Conv2d, neck.reassemble_stage)
    head = module.head
    groups = {group["name"]: group for group in parameter_groups(module, DepthRecipe())}
    if groups["adapter_decay"]["lr"] <= groups["preserve_decay"]["lr"]:
        raise RuntimeError("Adapter learning rate must exceed the preserved-head rate.")
    if groups["adapter_no_decay"]["weight_decay"] != 0 or groups["preserve_decay"]["weight_decay"] <= 0:
        raise RuntimeError("Bias/norm parameters must not use weight decay.")
    if set_adaptation_stage(module, 0, DepthRecipe()) != "adapter":
        raise RuntimeError("Epoch 0 should train adapter projections only.")
    if not reassemble.weight.requires_grad or head.weight.requires_grad:
        raise RuntimeError("Adapter-only stage froze the wrong parameters.")
    if set_adaptation_stage(module, 1, DepthRecipe()) != "decoder" or not head.weight.requires_grad:
        raise RuntimeError("Later epochs must unfreeze the full decoder.")
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-4)
    schedule = WarmupCosine(optimizer, 10, DepthRecipe.from_dict({**DepthRecipe().to_dict(), "warmup_fraction": 0.4}))
    first = optimizer.param_groups[0]["lr"]
    schedule.step()
    second = optimizer.param_groups[0]["lr"]
    for _ in range(9):
        schedule.step()
    last = optimizer.param_groups[0]["lr"]
    if not first < second or not last < second:
        raise RuntimeError(f"Warmup-cosine did not rise then fall: {first}, {second}, {last}.")
    before = head.weight.detach().clone()
    ema = ModelEMA(module, 0.5)
    with torch.no_grad():
        head.weight.add_(1)
    ema.update(module)
    shadow = ema.state_dict()["head.weight"]
    if torch.equal(shadow, before) or torch.equal(shadow, head.weight.detach().cpu()):
        raise RuntimeError("EMA did not move partway toward the updated weights.")
    if not adapter_parameter("neck.reassemble_stage.layers.0.weight"):
        raise RuntimeError("Reassembly parameters must be classified as adapters.")


def _loop_probe() -> dict[str, float]:
    """Train the probe for one epoch, resume it for a second, then verify the artifacts.

    Everything runs on CPU inside a temporary directory.

    Returns:
        The first-epoch ``start`` loss, the ``end`` loss after resume and the ``resumed_epoch``.
    """
    base = _probe_recipe()
    model = _Probe()
    train_rows = [_sample(index) for index in range(8)]
    val_rows = [_sample(index, offset=0.25) for index in range(4)]
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "run"
        result = train_depth(model, train_rows, val_rows, base, output, device=torch.device("cpu"))
        start = float(result["history"][0]["train_loss"])
        resumed = train_depth(
            model,
            train_rows,
            val_rows,
            base.replace(epochs=2),
            output,
            device=torch.device("cpu"),
            resume=output,
        )
        _check_probe_artifacts(model, output, result, resumed)
        return {
            "start": start,
            "end": float(resumed["history"][-1]["train_loss"]),
            "resumed_epoch": float(resumed["history"][-1]["epoch"]),
        }


def _probe_recipe() -> DepthRecipe:
    """Return a tiny single-epoch CPU recipe with augmentation disabled.

    Returns:
        The recipe used by ``_loop_probe``.
    """
    return DepthRecipe.from_dict(
        {
            **DepthRecipe().to_dict(),
            "epochs": 1,
            "batch_size": 4,
            "accumulation": 1,
            "workers": 0,
            "photometric": False,
            "horizontal_flip": 0.0,
            "adapt_only_epochs": 0,
            "gradient_scales": 2,
            "ranking_pairs": 64,
            "lr": 1e-2,
            "lr_preserve": 1e-2,
            "val_diagnostics": 2,
        }
    )


def _check_probe_artifacts(
    model: nn.Module, output: Path, result: dict[str, Any], resumed: dict[str, Any]
) -> None:
    """Require the resumed run to append an epoch and leave usable artifacts.

    Args:
        model: Probe module the checkpoint is loaded back into.
        output: Run directory holding the checkpoint and resume state.
        result: Result of the first training call.
        resumed: Result of the resumed training call.

    Raises:
        RuntimeError: If history, checkpoint metadata, resume state or fingerprint is wrong.
    """
    if len(resumed["history"]) != 2:
        raise RuntimeError("Resume did not append the second epoch.")
    if resumed["history"][-1]["epoch"] != 1:
        raise RuntimeError("Resume did not continue from the next epoch.")
    from omni.depth_training.core.checkpoint import load_depth_head

    loaded = load_depth_head(model, output / "depth_head.pt")
    if loaded["training_status"] != "trained":
        raise RuntimeError("Checkpoint roundtrip did not record a trained head.")
    if "EMA collection validation" not in str(loaded["metadata"].get("selection")):
        raise RuntimeError("Checkpoint metadata must document validation-only selection.")
    if not (output / "training_state.pt").is_file():
        raise RuntimeError("Resume state was not written.")
    if not result["base_unchanged"]:
        raise RuntimeError("Probe base fingerprint changed.")


def _pattern(height: int, width: int) -> torch.Tensor:
    """Return a smooth positive synthetic inverse-depth map.

    Args:
        height: Number of rows.
        width: Number of columns.

    Returns:
        A ``(height, width)`` tensor spanning roughly 0.3 to 2.7, larger=nearer.
    """
    y = torch.linspace(0.25, 1.8, height)
    x = torch.linspace(0.4, 1.4, width)
    return y[:, None] * x[None, :] + 0.2


def _sample(index: int, offset: float = 0.0) -> dict[str, object]:
    """Build one synthetic 16x16 sample with a fully valid inverse-depth target.

    Args:
        index: Sample number; each step shifts the target by 0.01.
        offset: Constant added to the target, used to separate the validation split.

    Returns:
        A sample dict with a 3-channel image in [0, 1] and its ``inverse_depth``/``valid_mask`` target.
    """
    target = _pattern(16, 16) + index * 0.01 + offset
    image = (target / target.max()).unsqueeze(0).repeat(3, 1, 1)
    return {
        "image": image.float().clamp(0, 1),
        "targets": {
            "depth": {
                "inverse_depth": target.float(),
                "valid_mask": torch.ones_like(target, dtype=torch.bool),
            }
        },
    }


class _NamedHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.neck = nn.Module()
        self.neck.reassemble_stage = nn.Conv2d(1, 1, 1)
        self.neck.convs = nn.Conv2d(1, 1, 1)
        self.neck.fusion_stage = nn.Conv2d(1, 1, 1)
        self.head = nn.Conv2d(1, 1, 1)
        self.norm = nn.BatchNorm2d(1)


class _Probe(nn.Module):
    """Stand-in with the attributes the schema-1 checkpoint requires."""

    def __init__(self) -> None:
        super().__init__()
        self.variant = "seg-nano"
        self.base = nn.Linear(1, 1)
        self.depth_head = nn.Conv2d(3, 1, 1)
        self.means = (0.485, 0.456, 0.406)
        self.stds = (0.229, 0.224, 0.225)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, images: torch.Tensor, *, tasks: object = ("depth",)) -> dict[str, torch.Tensor]:
        del tasks
        return {"pred_depth": F.softplus(self.depth_head(images))}
