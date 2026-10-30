"""Synthetic checks for the depth loop. No RF-DETR checkpoint and no dataset download."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from omni.training.loop import _run_epoch, fit_depth
from omni.training.losses import adaptation_loss
from omni.training.optim import ModelEMA, WarmupCosine, adapter_parameter, parameter_groups, set_adaptation_stage
from omni.training.recipe import DepthRecipe


def self_check() -> int:
    """Return 0 when the loss, optimizer and a tiny training loop behave."""
    _loss_properties()
    _optimizer_properties()
    report = _loop_probe()
    print(
        "self-check passed: positive-scale SSI, gradient/ordinal penalties, "
        f"discriminative groups, and a synthetic loop ({report['start']:.4f} -> {report['end']:.4f})."
    )
    print("This probes optimization wiring. It is not a Depth Anything benchmark score.")
    return 0


def _loss_properties() -> None:
    recipe = DepthRecipe()
    target = _pattern(48, 64)
    valid = torch.ones_like(target, dtype=torch.bool)
    perfect = 2.5 * target + 0.4
    invariant = DepthRecipe.from_dict({**recipe.to_dict(), "ranking_weight": 0.0, "order_penalty": 0.0})
    first = adaptation_loss(perfect, target, valid, invariant).total
    second = adaptation_loss(4.0 * perfect + 0.7, target, valid, invariant).total
    if not torch.allclose(first, second, rtol=1e-4, atol=1e-5):
        raise RuntimeError(f"SSI is not affine-invariant: {float(first)} vs {float(second)}.")
    if float(first) > 1e-4:
        raise RuntimeError(f"Exact positive affine fit should have near-zero SSI, got {float(first)}.")
    constant = adaptation_loss(torch.ones_like(target), target, valid, recipe).total
    reversed_map = target.max() + target.min() - target
    reversed_loss = adaptation_loss(reversed_map, target, valid, recipe).total
    perfect_loss = adaptation_loss(perfect, target, valid, recipe).total
    if float(constant) <= float(perfect_loss) or float(reversed_loss) <= float(perfect_loss) + 0.05:
        raise RuntimeError("Constant or reversed maps were not worse than a positive-scale fit.")
    sparse = valid.clone()
    sparse.view(-1)[15:] = False
    skipped = adaptation_loss(perfect, target, sparse, recipe)
    if skipped.supervised != 0 or skipped.skipped != 1:
        raise RuntimeError("Images below the 16-pixel floor must be skipped.")
    raw = torch.nn.Parameter(torch.randn_like(target) * 0.1)
    optimizer = torch.optim.Adam([raw], lr=0.05)
    start = None
    for _ in range(30):
        optimizer.zero_grad()
        loss = adaptation_loss(F.softplus(raw), target, valid, recipe).total
        if start is None:
            start = float(loss.detach())
        loss.backward()
        optimizer.step()
    end = float(adaptation_loss(F.softplus(raw), target, valid, recipe).total.detach())
    if start is None or end >= start * 0.85:
        raise RuntimeError(f"Probe loss did not decrease: {start} -> {end}.")


def _optimizer_properties() -> None:
    module = _NamedHead()
    groups = {group["name"]: group for group in parameter_groups(module, DepthRecipe())}
    if groups["adapter_decay"]["lr"] <= groups["preserve_decay"]["lr"]:
        raise RuntimeError("Adapter learning rate must exceed the preserved-head rate.")
    if groups["adapter_no_decay"]["weight_decay"] != 0 or groups["preserve_decay"]["weight_decay"] <= 0:
        raise RuntimeError("Bias/norm parameters must not use weight decay.")
    if set_adaptation_stage(module, 0, DepthRecipe()) != "adapter":
        raise RuntimeError("Epoch 0 should train adapter projections only.")
    if not module.neck.reassemble_stage.weight.requires_grad or module.head.weight.requires_grad:
        raise RuntimeError("Adapter-only stage froze the wrong parameters.")
    if set_adaptation_stage(module, 1, DepthRecipe()) != "decoder" or not module.head.weight.requires_grad:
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
    before = module.head.weight.detach().clone()
    ema = ModelEMA(module, 0.5)
    with torch.no_grad():
        module.head.weight.add_(1)
    ema.update(module)
    shadow = ema.state_dict()["head.weight"]
    if torch.equal(shadow, before) or torch.equal(shadow, module.head.weight.detach().cpu()):
        raise RuntimeError("EMA did not move partway toward the updated weights.")
    if not adapter_parameter("neck.reassemble_stage.layers.0.weight"):
        raise RuntimeError("Reassembly parameters must be classified as adapters.")


def _loop_probe() -> dict[str, float]:
    recipe = DepthRecipe.from_dict(
        {
            **DepthRecipe().to_dict(),
            "epochs": 10,
            "batch_size": 4,
            "accumulation": 1,
            "workers": 0,
            "photometric": False,
            "horizontal_flip": 0.0,
            "ranking_weight": 0.0,
            "adapt_only_epochs": 0,
            "patience": 5,
            "gradient_scales": 2,
            "lr": 1e-2,
            "lr_preserve": 1e-2,
        }
    )
    model = _Probe()
    initial_head = {name: value.detach().clone() for name, value in model.depth_head.state_dict().items()}
    train_rows = [_sample(index, 0.15) for index in range(8)]
    val_rows = [_sample(index, 0.15) for index in range(4)]
    with tempfile.TemporaryDirectory() as directory:
        result = fit_depth(
            model,
            train_rows,
            val_rows,
            recipe,
            Path(directory) / "run",
            device=torch.device("cpu"),
        )
        start, end = result["history"][0]["val_loss"], result["history"][-1]["val_loss"]
        trained_head = {name: value.detach().clone() for name, value in model.depth_head.state_dict().items()}
        if all(torch.equal(value, initial_head[name]) for name, value in trained_head.items()):
            raise RuntimeError("Synthetic training loop did not update the depth head.")
        from omni.eval_depth import load_depth_checkpoint

        loaded = load_depth_checkpoint(model, Path(directory) / "run" / "depth_head.pt")
        if loaded["training_status"] != "trained":
            raise RuntimeError("Checkpoint roundtrip did not record a trained head.")
        if loaded["metadata"]["selection"].find("EMA collection validation") < 0:
            raise RuntimeError("Checkpoint selection note must forbid benchmark picking.")
        checkpoint_val = _run_epoch(
            model,
            val_rows,
            recipe,
            torch.device("cpu"),
            "fp32",
            result["best_epoch"],
            train=False,
        )
        if abs(checkpoint_val - result["best_loss"]) > 1e-6:
            raise RuntimeError(
                f"Checkpoint weights do not match selected EMA validation loss: "
                f"{checkpoint_val} vs {result['best_loss']}."
            )
    return {"start": start, "end": end}


def _pattern(height: int, width: int) -> torch.Tensor:
    y = torch.linspace(0.25, 1.8, height)
    x = torch.linspace(0.4, 1.4, width)
    return y[:, None] * x[None, :] + 0.2


def _sample(index: int, phase: float) -> dict[str, object]:
    target = _pattern(32, 32) + phase + index * 0.01
    red = target / target.max()
    image = torch.stack((red, red, red))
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
    """Stand-in with the depth-head/base attributes the checkpoint schema requires."""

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
