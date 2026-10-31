"""Frozen-encoder depth adaptation.

The pretrained detector is never optimized. Every epoch trains the transferred
DPT under the adopted recipe, evaluates the EMA shadow on the collection
validation split, and selects ``depth_head.pt`` by validation loss only. Held-out
NYUv2/KITTI/DA-2K/DIODE images never enter this loop.

A run is resumable: ``training_state.pt`` stores the raw head, EMA shadow,
optimizer moments, schedule position and RNG state. The base fingerprint is
checked before and after, so silent encoder drift fails loudly.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as tvf  # type: ignore[import-untyped]
from tqdm.auto import tqdm  # type: ignore[import-untyped]

from omni.depth_training.losses import adaptation_loss
from omni.depth_training.optim import ModelEMA, WarmupCosine, adamw, set_adaptation_stage, trainable
from omni.depth_training.recipe import DepthRecipe


@dataclass
class EpochStats:
    loss: float
    images: int
    skipped: int
    parts: dict[str, float]
    samples: list[tuple[Tensor, Tensor, Tensor]] = field(default_factory=list)


def fit_depth(
    model: nn.Module,
    train_data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]],
    val_data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]],
    recipe: DepthRecipe,
    output: Path,
    *,
    device: torch.device,
    precision: str = "fp32",
    resume: Path | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Adapt ``model.depth_head`` and return the run summary.

    ``output`` must be a fresh directory unless ``resume`` points at a previous
    run (directory or ``training_state.pt``), in which case ``output`` must be
    that run's directory. Existing checkpoints are never overwritten silently.
    """
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be fp32, fp16 or bf16.")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU training supports fp32 only.")
    head = _submodule(model, "depth_head")
    output = output.expanduser().resolve()
    state: dict[str, Any] | None = None
    state_path: Path | None = None
    if resume is not None:
        state_path = _state_path(resume)
        if not state_path.is_file():
            raise FileNotFoundError(state_path)
        if output != state_path.parent:
            raise ValueError("When resuming, --output must be the run directory containing training_state.pt.")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        _validate_state(state, recipe)
        start_epoch = int(state["epoch"]) + 1
        best = float(state["best_loss"])
        best_epoch = int(state["best_epoch"])
        history = _read_history(output)
    else:
        if output.exists():
            raise ValueError(f"Output already exists; choose a fresh directory: {output}")
        output.mkdir(parents=True)
        start_epoch, best, best_epoch, history = 0, float("inf"), 0, []
        (output / "recipe.json").write_text(json.dumps(recipe.to_dict(), indent=2, sort_keys=True) + "\n")
    if start_epoch >= recipe.epochs:
        raise ValueError(f"Run already reached epoch {start_epoch}; increase --epochs to continue.")

    base = getattr(model, "base", None)
    base_fingerprint: str | None = None
    if isinstance(base, nn.Module):
        from omni.prompts import fingerprint

        base_fingerprint = fingerprint(base)
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        if any(parameter.requires_grad for parameter in base.parameters()):
            raise RuntimeError("Frozen base still exposes trainable parameters.")
    model.to(device)
    _seed(recipe.seed)

    optimizer = adamw(head, recipe)
    scheduler = WarmupCosine(optimizer, _estimated_steps(train_data, recipe, recipe.epochs), recipe)
    ema = ModelEMA(head, recipe.ema_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    if state is not None:
        head.load_state_dict(state["head"], strict=True)
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_random"])
        torch.set_rng_state(state["torch_rng"])

    variant = provenance.get("variant", "unknown") if provenance else "unknown"
    tqdm.write(
        f"Depth training | variant={variant} device={device} precision={precision} "
        f"train={_data_length(train_data)} val={_data_length(val_data)} "
        f"epochs={start_epoch + 1}-{recipe.epochs} "
        f"batch={recipe.batch_size}x{recipe.accumulation} (effective={recipe.effective_batch_size}) "
        f"seed={recipe.seed}"
    )
    tqdm.write(f"Output: {output}")

    for epoch in range(start_epoch, recipe.epochs):
        stage = set_adaptation_stage(head, epoch, recipe)
        started = time.perf_counter()
        train_stats = _run_epoch(
            model,
            head,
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
        if not math.isfinite(train_stats.loss):
            raise ValueError("Training produced no supervised images; refusing to select a checkpoint.")
        with torch.no_grad(), _using_state(head, ema.state_dict()):
            validation = _run_epoch(
                model,
                head,
                val_data,
                recipe,
                device,
                precision,
                epoch,
                train=False,
                diagnostics=recipe.val_diagnostics,
            )
        if not math.isfinite(validation.loss):
            raise ValueError("Validation produced no supervised images; refusing to fall back to training loss.")
        diagnostics = _diagnostics(validation.samples)
        monitored = validation.loss
        improved = monitored < best
        if improved:
            best, best_epoch = monitored, epoch
            _write_checkpoint(
                model,
                head,
                ema,
                output / "depth_head.pt",
                epoch,
                best,
                recipe,
                stage,
                diagnostics,
                provenance,
            )
        lr_adapter = _group_learning_rate(optimizer, "adapter")
        lr_preserve = _group_learning_rate(optimizer, "preserve")
        elapsed = time.perf_counter() - started
        row = {
            "epoch": epoch,
            "stage": stage,
            "train_loss": train_stats.loss,
            "train_images": train_stats.images,
            "train_skipped": train_stats.skipped,
            "val_loss": validation.loss,
            "val_images": validation.images,
            "val_skipped": validation.skipped,
            "monitored_loss": monitored,
            "best_loss": best,
            "best_epoch": best_epoch,
            "improved": improved,
            "lr": lr_adapter,
            "lr_preserve": lr_preserve,
            "diagnostics": diagnostics,
            "parts": train_stats.parts,
            "val_parts": validation.parts,
            "elapsed_seconds": elapsed,
        }
        history.append(row)
        with (output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        tqdm.write(
            f"Epoch {epoch + 1}/{recipe.epochs} stage={stage} "
            f"train_loss={train_stats.loss:.5f} val_loss={validation.loss:.5f} "
            f"best_val_loss={best:.5f}@{best_epoch + 1} improved={improved} "
            f"train_images={train_stats.images} val_images={validation.images} "
            f"train_skipped={train_stats.skipped} val_skipped={validation.skipped} "
            f"lr_adapter={lr_adapter:.3e} lr_preserve={lr_preserve:.3e} elapsed={elapsed:.1f}s"
        )
        tqdm.write(f"  train loss parts: {_format_parts(train_stats.parts)}")
        tqdm.write(f"  val loss parts:   {_format_parts(validation.parts)}")
        if diagnostics:
            tqdm.write(f"  collection-val teacher-label diagnostics: {_format_parts(diagnostics)}")
        _write_state(head, ema, optimizer, scheduler, output / "training_state.pt", epoch, best, best_epoch, recipe)
        if epoch - best_epoch >= recipe.patience:
            tqdm.write(
                f"Early stopping after epoch {epoch + 1}; best collection-validation loss "
                f"was at epoch {best_epoch + 1}."
            )
            break
    if not (output / "depth_head.pt").is_file():
        raise ValueError("Training produced no supervised images and no checkpoint.")
    if base is not None and base_fingerprint is not None:
        from omni.prompts import fingerprint

        if fingerprint(base) != base_fingerprint:
            raise RuntimeError("Frozen base changed during training; checkpoint is invalid.")
    return {
        "history": history,
        "best_loss": best,
        "best_epoch": best_epoch,
        "output": str(output),
        "resumed_from": str(state_path) if state_path is not None else None,
        "base_fingerprint": base_fingerprint,
        "base_unchanged": True,
    }


def _run_epoch(
    model: nn.Module,
    head: nn.Module,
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
    diagnostics: int = 0,
) -> EpochStats:
    model.train(train)
    base = getattr(model, "base", None)
    if isinstance(base, nn.Module):
        base.eval()
    loader = _loader(data, recipe, epoch, train)
    if train:
        if optimizer is None or scheduler is None or ema is None or scaler is None:
            raise ValueError("Training epochs require optimizer, scheduler, EMA and scaler.")
        optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_images = 0
    skipped = 0
    part_totals: dict[str, float] = {}
    samples: list[tuple[Tensor, Tensor, Tensor]] = []
    photometric_generator = torch.Generator().manual_seed(recipe.seed + epoch)
    ranking_generator = torch.Generator(device=device).manual_seed(
        recipe.seed + epoch if train else recipe.seed + 10_000
    )
    pending_batches = 0
    pending_images = 0
    progress = tqdm(
        loader,
        total=_epoch_batch_count(data, recipe),
        desc=f"{'train' if train else 'valid'} {epoch + 1}/{recipe.epochs}",
        unit="batch",
        dynamic_ncols=True,
        leave=False,
    )
    for batch_index, batch in enumerate(progress):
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
                generator=ranking_generator,
            )
        skipped += result.skipped
        if result.supervised:
            if not torch.isfinite(result.total):
                raise ValueError("Non-finite depth loss; refusing to continue.")
            total_loss += float(result.total.detach()) * result.supervised
            total_images += result.supervised
            for key, value in result.parts.items():
                part_totals[key] = part_totals.get(key, 0.0) + value * result.supervised
            if not train:
                if diagnostics and len(samples) < diagnostics:
                    remaining = diagnostics - len(samples)
                    for index in range(min(remaining, upsampled.shape[0])):
                        samples.append(
                            (
                                upsampled[index].detach().float().cpu(),
                                target[index].detach().float().cpu(),
                                valid[index].detach().bool().cpu(),
                            )
                        )
            else:
                assert optimizer is not None and scheduler is not None and ema is not None and scaler is not None
                scaler.scale(result.total * result.supervised).backward()  # type: ignore[no-untyped-call]
                pending_batches += 1
                pending_images += result.supervised
                if pending_batches == recipe.accumulation:
                    _opt_step(head, optimizer, scheduler, ema, recipe, pending_images, scaler)
                    pending_batches = 0
                    pending_images = 0
        progress.set_postfix(
            loss=f"{total_loss / total_images:.4f}" if total_images else "n/a",
            supervised=total_images,
            skipped=skipped,
            refresh=False,
        )
    if train and pending_batches:
        assert optimizer is not None and scheduler is not None and ema is not None and scaler is not None
        _opt_step(head, optimizer, scheduler, ema, recipe, pending_images, scaler)
    if total_images == 0:
        return EpochStats(float("nan"), 0, skipped, {}, samples)
    return EpochStats(
        total_loss / total_images,
        total_images,
        skipped,
        {key: value / total_images for key, value in part_totals.items()},
        samples,
    )


def _opt_step(
    head: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosine,
    ema: ModelEMA,
    recipe: DepthRecipe,
    images: int,
    scaler: torch.amp.GradScaler,
) -> None:
    if images < 1:
        raise ValueError("Optimizer step needs supervised images.")
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    for parameter in trainable(head):
        if parameter.grad is not None:
            parameter.grad.div_(images)
    torch.nn.utils.clip_grad_norm_(tuple(trainable(head)), recipe.grad_clip)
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
    ema.update(head)
    optimizer.zero_grad(set_to_none=True)


def _loader(
    data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]],
    recipe: DepthRecipe,
    epoch: int,
    train: bool,
) -> Iterable[list[dict[str, Any]]]:
    if isinstance(data, Dataset):
        source: Dataset[dict[str, Any]] = data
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
            worker_init_fn=partial(_seed_worker, seed=recipe.seed + epoch) if recipe.workers else None,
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


def _seed_worker(worker_id: int, *, seed: int) -> None:
    import numpy as np

    worker_seed = seed + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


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


def _submodule(model: nn.Module, name: str) -> nn.Module:
    """``nn.Module.__getattr__`` is untyped; require a real child module."""
    value = getattr(model, name, None)
    if not isinstance(value, nn.Module):
        raise ValueError(f"Model has no {name.replace('_', ' ')}.")
    return value


def _estimated_steps(
    data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]],
    recipe: DepthRecipe,
    epochs: int,
) -> int:
    batches = max(1, _epoch_batch_count(data, recipe))
    return max(1, math.ceil(batches / recipe.accumulation) * max(epochs, 1))


def _epoch_batch_count(
    data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]], recipe: DepthRecipe
) -> int:
    count = _data_length(data)
    if recipe.limit_samples is not None:
        count = min(count, recipe.limit_samples)
    batches = math.ceil(count / recipe.batch_size)
    if recipe.limit_batches is not None:
        batches = min(batches, recipe.limit_batches)
    return batches


def _data_length(data: Dataset[dict[str, Any]] | Sequence[dict[str, Any]]) -> int:
    return len(data)  # type: ignore[arg-type]


def _group_learning_rate(optimizer: torch.optim.Optimizer, name: str) -> float:
    for group in optimizer.param_groups:
        if str(group.get("name", "")).startswith(name):
            return float(group["lr"])
    return float(optimizer.param_groups[0]["lr"])


def _format_parts(parts: dict[str, float]) -> str:
    if not parts:
        return "none"
    return " ".join(f"{name}={value:.4f}" for name, value in sorted(parts.items()))


def _state_path(resume: Path) -> Path:
    path = resume.expanduser().resolve()
    return path if path.suffix == ".pt" else path / "training_state.pt"


def _validate_state(state: dict[str, Any], recipe: DepthRecipe) -> None:
    if state.get("schema") != 1:
        raise ValueError("training_state.pt has an unsupported schema.")
    saved = state.get("recipe")
    if not isinstance(saved, dict):
        raise ValueError("training_state.pt is missing its recipe.")
    current = recipe.to_dict()
    if saved == current:
        return
    saved_plan = {key: value for key, value in saved.items() if key != "epochs"}
    current_plan = {key: value for key, value in current.items() if key != "epochs"}
    # Extending the epoch horizon is allowed; changing the objective or optimizer is not.
    if saved_plan != current_plan or recipe.epochs < int(saved.get("epochs", 0)):
        raise ValueError("training_state.pt recipe does not match this run.")


def _read_history(output: Path) -> list[dict[str, Any]]:
    path = output / "history.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _diagnostics(samples: list[tuple[Tensor, Tensor, Tensor]]) -> dict[str, float]:
    """Pseudo-label diagnostics on collection val, using evaluator-style alignment.

    Values compare a prediction with the DA3 teacher label, not with benchmark
    ground truth. They are reported for monitoring only and never select a checkpoint.
    """
    if not samples:
        return {}
    import numpy as np

    from omni.depth_training.depth_metrics import EvaluationError, aligned_metrics

    totals: dict[str, float] = {}
    counted = 0
    failures = 0
    for prediction, target, valid in samples:
        inverse = prediction.numpy().astype(np.float64)
        target_np = target.numpy().astype(np.float64)
        mask = valid.numpy().astype(bool)
        mask &= np.isfinite(target_np) & (target_np > 0)
        if int(mask.sum()) < 16:
            failures += 1
            continue
        pseudo_depth = 1.0 / np.clip(target_np, 1e-6, None)
        try:
            metrics, _, _ = aligned_metrics(inverse, pseudo_depth, mask, (1e-4, 1e6))
        except EvaluationError:
            failures += 1
            continue
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
        counted += 1
    if counted == 0:
        return {"images": 0.0, "failures": float(failures)}
    return {
        "images": float(counted),
        "failures": float(failures),
        **{key: value / counted for key, value in totals.items()},
    }


@contextmanager
def _using_state(module: nn.Module, state: dict[str, Tensor]) -> Iterator[None]:
    """Temporarily install a shadow state (for example EMA) and always restore it."""
    original = {name: value.detach().clone() for name, value in module.state_dict().items()}
    module.load_state_dict(state, strict=True)
    try:
        yield
    finally:
        module.load_state_dict(original, strict=True)


def _write_checkpoint(
    model: nn.Module,
    head: nn.Module,
    ema: ModelEMA,
    path: Path,
    epoch: int,
    best: float,
    recipe: DepthRecipe,
    stage: str,
    diagnostics: dict[str, float],
    provenance: dict[str, Any] | None,
) -> None:
    from omni.depth_training.eval_depth import depth_checkpoint

    metadata = {
        "recipe": recipe.to_dict(),
        "epoch": epoch,
        "best_val_loss": best,
        "stage": stage,
        "selection": "EMA collection validation loss; never NYUv2, KITTI, DA-2K or DIODE",
        "weights": "ema",
        "diagnostics": diagnostics,
        "provenance": provenance or {},
    }
    with _using_state(head, ema.state_dict()):
        payload = depth_checkpoint(model, trained=True, metadata=metadata)
    _save_atomic(path, payload)


def _write_state(
    head: nn.Module,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosine,
    path: Path,
    epoch: int,
    best: float,
    best_epoch: int,
    recipe: DepthRecipe,
) -> None:
    _save_atomic(
        path,
        {
            "schema": 1,
            "epoch": epoch,
            "best_loss": best,
            "best_epoch": best_epoch,
            "recipe": recipe.to_dict(),
            "head": {name: value.detach().cpu().clone() for name, value in head.state_dict().items()},
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "python_random": random.getstate(),
            "torch_rng": torch.get_rng_state(),
        },
    )


def _save_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _identity(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


class _Limited(Dataset[dict[str, Any]]):
    def __init__(self, base: Dataset[dict[str, Any]], limit: int) -> None:
        self.base = base
        self.limit = min(limit, len(base))  # type: ignore[arg-type]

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
