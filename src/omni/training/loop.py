"""Frozen-encoder depth adaptation. Checkpoints are selected on collection val only."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as tvf  # type: ignore[import-untyped]

from omni.training.losses import adaptation_loss
from omni.training.optim import ModelEMA, WarmupCosine, adamw, set_adaptation_stage, trainable
from omni.training.recipe import DepthRecipe


def fit_depth(
    model: nn.Module,
    train_data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]],
    val_data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]],
    recipe: DepthRecipe,
    output: Path,
    *,
    device: torch.device,
    precision: str = "fp32",
) -> dict[str, Any]:
    """Adapt ``model.depth_head`` and write a schema-1 checkpoint plus history.

    The encoder is not optimized. ``depth_head.pt`` stores EMA weights selected by
    collection validation loss, never by NYUv2, KITTI, DA-2K or DIODE.
    """
    if output.exists():
        raise ValueError(f"Output already exists; choose a fresh directory: {output}")
    if model.depth_head is None:
        raise ValueError("Model has no depth head.")
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be fp32, fp16 or bf16.")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU training supports fp32 only.")
    output.mkdir(parents=True)
    if hasattr(model, "base"):
        for parameter in model.base.parameters():
            parameter.requires_grad_(False)
    model.to(device)
    _seed(recipe.seed)
    history: list[dict[str, Any]] = []
    best = float("inf")
    best_epoch = 0
    stale = 0
    steps = _estimated_steps(train_data, recipe, recipe.epochs)
    optimizer = adamw(model.depth_head, recipe)
    scheduler = WarmupCosine(optimizer, steps, recipe)
    ema = ModelEMA(model.depth_head, recipe.ema_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    (output / "recipe.json").write_text(json.dumps(recipe.to_dict(), indent=2, sort_keys=True) + "\n")
    for epoch in range(recipe.epochs):
        stage = set_adaptation_stage(model.depth_head, epoch, recipe)
        train_loss = _run_epoch(
            model,
            train_data,
            recipe,
            device,
            precision,
            epoch,
            train=True,
            optimizer=optimizer,
            scheduler=scheduler,
            ema=ema,
            scaler=scaler,
        )
        if not math.isfinite(train_loss):
            raise ValueError("Training produced no supervised images; refusing to select a checkpoint.")
        with torch.no_grad():
            with _using_state(model.depth_head, ema.state_dict()):
                val_loss = _run_epoch(model, val_data, recipe, device, precision, epoch, train=False)
        if not math.isfinite(val_loss):
            raise ValueError("Validation produced no supervised images; refusing to fall back to training loss.")
        monitored = val_loss
        improved = monitored < best
        if improved:
            best, best_epoch, stale = monitored, epoch, 0
            _write_checkpoint(model, ema, output / "depth_head.pt", epoch, best, recipe, stage)
        else:
            stale += 1
        row = {
            "epoch": epoch,
            "stage": stage,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "monitored_loss": monitored,
            "best_loss": best,
            "best_epoch": best_epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "improved": improved,
        }
        history.append(row)
        with (output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        print(
            f"epoch {epoch} stage={stage} train={train_loss:.5f} val={val_loss:.5f} "
            f"best={best:.5f} lr={row['lr']:.3e}"
        )
        _write_state(model, ema, scheduler, output / "training_state.pt", epoch, best, recipe)
        if stale >= recipe.patience:
            print(f"Early stop at epoch {epoch}; best collection-val epoch is {best_epoch}.")
            break
    if not (output / "depth_head.pt").is_file():
        raise ValueError("Training produced no supervised images and no checkpoint.")
    return {"history": history, "best_loss": best, "best_epoch": best_epoch, "output": str(output)}


def _run_epoch(
    model: nn.Module,
    data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]],
    recipe: DepthRecipe,
    device: torch.device,
    precision: str,
    epoch: int,
    *,
    train: bool,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: WarmupCosine | None = None,
    ema: ModelEMA | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    model.train(train)
    if hasattr(model, "base"):
        model.base.eval()
    loader = _loader(data, recipe, epoch, train)
    weighted_total = 0.0
    supervised_total = 0
    pending_batches = 0
    pending_samples = 0
    if train:
        assert optimizer is not None and scheduler is not None and ema is not None and scaler is not None
        optimizer.zero_grad(set_to_none=True)
    photometric_generator = torch.Generator().manual_seed(recipe.seed + epoch)
    ranking_seed = recipe.seed + epoch if train else recipe.seed + 10_000
    ranking_generator = torch.Generator(device=device).manual_seed(ranking_seed)
    for batch_index, batch in enumerate(loader):
        if recipe.limit_batches is not None and batch_index >= recipe.limit_batches:
            break
        images, target, valid = _stack(batch, device)
        if train and recipe.photometric:
            images = _photometric(images, recipe, photometric_generator)
        normalized = _normalize(images, model.means, model.stds)
        autocast = device.type == "cuda" and precision != "fp32"
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast):
            output = model(normalized, tasks={"depth"})
            native = _maps(output["pred_depth"])
            upsampled = F.interpolate(
                native.unsqueeze(1), size=target.shape[-2:], mode="bilinear", align_corners=False
            )[:, 0]
            result = adaptation_loss(
                upsampled,
                target,
                valid,
                recipe,
                native=native,
                ranking_generator=ranking_generator,
            )
        if result.supervised == 0:
            continue
        if not torch.isfinite(result.total):
            raise ValueError("Non-finite depth loss; refusing to continue.")
        weighted_total += float(result.total.detach()) * result.supervised
        supervised_total += result.supervised
        if not train:
            continue
        assert optimizer is not None and scheduler is not None and ema is not None and scaler is not None
        scaler.scale(result.total * result.supervised).backward()
        pending_batches += 1
        pending_samples += result.supervised
        if pending_batches == recipe.accumulation:
            _opt_step(model, optimizer, scheduler, ema, recipe, pending_samples, scaler)
            pending_batches = 0
            pending_samples = 0
    if train and pending_batches:
        assert optimizer is not None and scheduler is not None and ema is not None and scaler is not None
        _opt_step(model, optimizer, scheduler, ema, recipe, pending_samples, scaler)
    if supervised_total == 0:
        return float("nan")
    return weighted_total / supervised_total


def _opt_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosine,
    ema: ModelEMA,
    recipe: DepthRecipe,
    supervised_samples: int,
    scaler: torch.amp.GradScaler,
) -> None:
    if supervised_samples < 1:
        raise ValueError("Optimizer step needs supervised images.")
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    for parameter in trainable(model.depth_head):
        if parameter.grad is not None:
            parameter.grad.div_(supervised_samples)
    torch.nn.utils.clip_grad_norm_(tuple(trainable(model.depth_head)), recipe.grad_clip)
    if scaler.is_enabled():
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            optimizer.zero_grad(set_to_none=True)
            return
    else:
        optimizer.step()
    scheduler.step()
    ema.update(model.depth_head)
    optimizer.zero_grad(set_to_none=True)


def _loader(
    data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]],
    recipe: DepthRecipe,
    epoch: int,
    train: bool,
) -> Iterable[list[dict[str, Any]]]:
    if isinstance(data, Dataset):
        source = data
        if recipe.limit_samples is not None:
            source = _Limited(data, recipe.limit_samples)
        if hasattr(source, "set_epoch"):
            source.set_epoch(epoch)
        return DataLoader(
            source,
            batch_size=recipe.batch_size,
            shuffle=train,
            num_workers=recipe.workers,
            collate_fn=getattr(source, "collate_fn", _identity),
            persistent_workers=False,
            generator=torch.Generator().manual_seed(recipe.seed + epoch),
        )
    rows = list(data)
    if recipe.limit_samples is not None:
        rows = rows[: recipe.limit_samples]
    if train:
        order = list(range(len(rows)))
        random.Random(recipe.seed + epoch).shuffle(order)
        rows = [rows[index] for index in order]
    return (rows[start : start + recipe.batch_size] for start in range(0, len(rows), recipe.batch_size))


def _stack(batch: list[dict[str, Any]], device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    images = torch.stack([sample["image"] for sample in batch])
    target = torch.stack([sample["targets"]["depth"]["inverse_depth"] for sample in batch])
    valid = torch.stack([sample["targets"]["depth"]["valid_mask"] for sample in batch])
    if images.ndim != 4 or target.ndim != 3 or valid.shape != target.shape:
        raise ValueError("Expected image [B,3,H,W] and depth/mask [B,H,W] from the collate list.")
    return images.to(device), target.to(device), valid.to(device)


def _normalize(images: Tensor, means: Any, stds: Any) -> Tensor:
    mean = images.new_tensor(means).view(1, -1, 1, 1)
    std = images.new_tensor(stds).view(1, -1, 1, 1)
    return (images - mean) / std


def _photometric(images: Tensor, recipe: DepthRecipe, generator: torch.Generator) -> Tensor:
    adjusted = []
    for image in images:
        brightness = 1.0 + _uniform(generator, recipe.brightness)
        contrast = 1.0 + _uniform(generator, recipe.contrast)
        saturation = 1.0 + _uniform(generator, recipe.saturation)
        hue = _uniform(generator, min(recipe.hue, 0.5))
        image = tvf.adjust_brightness(image, brightness)
        image = tvf.adjust_contrast(image, max(contrast, 0.0))
        image = tvf.adjust_saturation(image, max(saturation, 0.0))
        image = tvf.adjust_hue(image, hue)
        adjusted.append(image.clamp(0, 1))
    return torch.stack(adjusted)


def _uniform(generator: torch.Generator, span: float) -> float:
    if span == 0:
        return 0.0
    return (torch.rand(1, generator=generator).item() * 2.0 - 1.0) * span


def _maps(value: Tensor) -> Tensor:
    if value.ndim == 4 and value.shape[1] == 1:
        return value[:, 0]
    if value.ndim == 3:
        return value
    raise ValueError(f"Depth head must return [B,H,W] or [B,1,H,W], got {tuple(value.shape)}.")


def _estimated_steps(data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]], recipe: DepthRecipe, epochs: int) -> int:
    count = len(data)  # type: ignore[arg-type]
    if recipe.limit_samples is not None:
        count = min(count, recipe.limit_samples)
    batches = max(1, math.ceil(count / recipe.batch_size))
    if recipe.limit_batches is not None:
        batches = min(batches, recipe.limit_batches)
    return max(1, math.ceil(batches / recipe.accumulation) * max(epochs, 1))


def _write_checkpoint(
    model: nn.Module,
    ema: ModelEMA,
    path: Path,
    epoch: int,
    best: float,
    recipe: DepthRecipe,
    stage: str,
) -> None:
    from omni.eval_depth import depth_checkpoint

    with _using_state(model.depth_head, ema.state_dict()):
        payload = depth_checkpoint(
            model,
            trained=True,
            metadata={
                "recipe": recipe.to_dict(),
                "epoch": epoch,
                "best_val_loss": best,
                "stage": stage,
                "selection": "EMA collection validation loss; never NYUv2, KITTI, DA-2K or DIODE",
                "weights": "ema",
            },
        )
    torch.save(payload, path)


@contextmanager
def _using_state(module: nn.Module, state: dict[str, Tensor]) -> Iterator[None]:
    """Temporarily evaluate/write a shadow state without leaving it installed."""
    original = {name: value.detach().clone() for name, value in module.state_dict().items()}
    module.load_state_dict(state, strict=True)
    try:
        yield
    finally:
        module.load_state_dict(original, strict=True)


def _write_state(
    model: nn.Module,
    ema: ModelEMA,
    scheduler: WarmupCosine,
    path: Path,
    epoch: int,
    best: float,
    recipe: DepthRecipe,
) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "best_loss": best,
            "depth_head": {k: v.detach().cpu().clone() for k, v in model.depth_head.state_dict().items()},
            "ema": ema.state_dict(),
            "scheduler_step": scheduler.step_index,
            "recipe": recipe.to_dict(),
        },
        temporary,
    )
    temporary.replace(path)


def _seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _identity(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


class _Limited(Dataset[dict[str, Any]]):
    def __init__(self, base: Dataset[dict[str, Any]], limit: int) -> None:
        self.base = base
        self.limit = min(limit, len(base))

    def __len__(self) -> int:
        return self.limit

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.base[index]

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.base, "set_epoch"):
            self.base.set_epoch(epoch)

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return batch
