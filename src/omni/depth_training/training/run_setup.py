"""Run setup, resume and logging helpers for depth adaptation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm.auto import tqdm  # type: ignore[import-untyped]

from omni.depth_training.training.epoch_utils import EpochSummary
from omni.depth_training.training.recipe import DepthRecipe
from omni.depth_training.training.run_state import RunState


def _validate_fit_args(device: torch.device, precision: str) -> None:
    """Reject precision choices the training loop cannot honor.

    Args:
        device: Device training will run on.
        precision: Requested arithmetic mode for the depth head.

    Raises:
        ValueError: If the precision is unknown, or a non-fp32 mode is asked for on CPU.
    """
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be fp32, fp16 or bf16.")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU training supports fp32 only.")


def _open_run(output: Path, recipe: DepthRecipe, resume: Path | None) -> RunState:
    """Create a fresh run directory or reopen an existing one.

    Args:
        output: Run directory to create, or the directory being resumed.
        recipe: Recipe recorded with the run.
        resume: Previous run directory or its ``training_state.pt``; ``None`` starts fresh.

    Returns:
        Run state positioned at the first epoch still to be trained.
    """
    if resume is None:
        return _fresh_run(output, recipe)
    return _resume_run(output, recipe, resume)


def _fresh_run(output: Path, recipe: DepthRecipe) -> RunState:
    """Create the run directory and persist the recipe before training starts.

    Args:
        output: Directory to create; it must not exist yet.
        recipe: Recipe written to ``recipe.json``.

    Returns:
        Run state at epoch 0 with no best checkpoint yet.

    Raises:
        ValueError: If the directory already exists.
    """
    output = output.expanduser().resolve()
    if output.exists():
        raise ValueError(f"Output already exists; choose a fresh directory: {output}")
    output.mkdir(parents=True)
    (output / "recipe.json").write_text(json.dumps(recipe.to_dict(), indent=2, sort_keys=True) + "\n")
    return RunState(output=output, start_epoch=0, best=float("inf"), best_epoch=0)


def _resume_run(output: Path, recipe: DepthRecipe, resume: Path) -> RunState:
    """Restore run state from ``training_state.pt`` of a previous run.

    Args:
        output: Run directory to continue; must be the directory holding the state file.
        recipe: Recipe the saved state must still agree with.
        resume: Previous run directory or its ``training_state.pt``.

    Returns:
        Run state positioned after the last finished epoch, with the best loss and history loaded.

    Raises:
        FileNotFoundError: If the state file is missing.
        ValueError: If ``output`` is not that run's directory or the recipe no longer matches.
    """
    state_path = _state_path(resume)
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    output = output.expanduser().resolve()
    if output != state_path.parent:
        raise ValueError("When resuming, --output must be the run directory containing training_state.pt.")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    _validate_state(state, recipe)
    return RunState(
        output=output,
        start_epoch=int(state["epoch"]) + 1,
        best=float(state["best_loss"]),
        best_epoch=int(state["best_epoch"]),
        history=_read_history(output),
        state=state,
        state_path=state_path,
    )


def _freeze_base(model: nn.Module) -> str | None:
    """Freeze the pretrained base in place and fingerprint it before training.

    The fingerprint is compared every epoch so silent encoder drift fails loudly.

    Args:
        model: Detector whose ``base`` submodule must stay frozen.

    Returns:
        Fingerprint of the base as found, or ``None`` when the model has no base module.

    Raises:
        RuntimeError: If a base parameter is still trainable after freezing.
    """
    base = getattr(model, "base", None)
    if not isinstance(base, nn.Module):
        return None
    from omni.prompts import fingerprint

    base_fingerprint = fingerprint(base)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    if any(parameter.requires_grad for parameter in base.parameters()):
        raise RuntimeError("Frozen base still exposes trainable parameters.")
    return base_fingerprint


def _assert_base_unchanged(model: nn.Module, expected: str | None) -> None:
    """Verify the frozen base still matches its pre-training fingerprint.

    Args:
        model: Detector whose ``base`` submodule was frozen.
        expected: Fingerprint recorded by ``_freeze_base``; ``None`` skips the check.

    Raises:
        RuntimeError: If the base fingerprint changed during training.
    """
    if expected is None:
        return
    base = getattr(model, "base", None)
    if not isinstance(base, nn.Module):
        return
    from omni.prompts import fingerprint

    if fingerprint(base) != expected:
        raise RuntimeError("Frozen base changed during training; checkpoint is invalid.")


def _log_epoch(
    recipe: DepthRecipe,
    row: dict[str, Any],
    train_stats: EpochSummary,
    validation: EpochSummary,
    diagnostics: dict[str, float],
    lr_adapter: float,
    lr_preserve: float,
    elapsed: float,
) -> None:
    """Print one epoch's losses, supervision counts, learning rates and diagnostics.

    Args:
        recipe: Recipe supplying the epoch horizon.
        row: History record already appended for this epoch.
        train_stats: Training summary for the epoch.
        validation: Collection-validation summary for the epoch.
        diagnostics: Teacher-label diagnostics; omitted from the output when empty.
        lr_adapter: Current learning rate of the adapter parameter groups.
        lr_preserve: Current learning rate of the preserve parameter groups.
        elapsed: Wall-clock seconds spent in the epoch.
    """
    tqdm.write(
        f"Epoch {row['epoch'] + 1}/{recipe.epochs} stage={row['stage']} "
        f"train_loss={train_stats.loss:.5f} val_loss={validation.loss:.5f} "
        f"best_val_loss={row['best_loss']:.5f}@{row['best_epoch'] + 1} improved={row['improved']} "
        f"train_images={train_stats.images} val_images={validation.images} "
        f"train_skipped={train_stats.skipped} val_skipped={validation.skipped} "
        f"lr_adapter={lr_adapter:.3e} lr_preserve={lr_preserve:.3e} elapsed={elapsed:.1f}s"
    )
    tqdm.write(f"  train loss parts: {_format_parts(train_stats.loss_parts)}")
    tqdm.write(f"  val loss parts:   {_format_parts(validation.loss_parts)}")
    if diagnostics:
        tqdm.write(f"  collection-val teacher-label diagnostics: {_format_parts(diagnostics)}")


def _submodule(model: nn.Module, name: str) -> nn.Module:
    """``nn.Module.__getattr__`` is untyped; require a real child module."""
    value = getattr(model, name, None)
    if not isinstance(value, nn.Module):
        raise ValueError(f"Model has no {name.replace('_', ' ')}.")
    return value


def _group_learning_rate(optimizer: torch.optim.Optimizer, role: str) -> float:
    """Learning rate of the group for ``role`` ("adapter" or "preserve").

    Heads without adapter projections have only ``preserve_*`` groups, so the
    adapter rate is reported as the preserve rate rather than a made-up value.
    """
    for group in optimizer.param_groups:
        if str(group.get("name", "")).startswith(role):
            return float(group["lr"])
    if role == "adapter":
        return _group_learning_rate(optimizer, "preserve")
    raise ValueError(f"No optimizer parameter group for role {role!r}.")


def _format_parts(parts: dict[str, float]) -> str:
    """Render named loss components as one sorted ``name=value`` line.

    Args:
        parts: Loss component totals or means keyed by name.

    Returns:
        Space-separated ``name=value`` pairs, or ``"none"`` when there are no parts.
    """
    if not parts:
        return "none"
    return " ".join(f"{name}={value:.4f}" for name, value in sorted(parts.items()))


def _state_path(resume: Path) -> Path:
    """Resolve the ``training_state.pt`` path for a resume argument.

    Args:
        resume: Run directory, or a path already naming the state file.

    Returns:
        The state file path, whether or not it exists yet.
    """
    path = resume.expanduser().resolve()
    return path if path.suffix == ".pt" else path / "training_state.pt"


def _validate_state(state: dict[str, Any], recipe: DepthRecipe) -> None:
    """Check that a saved state still describes the run being started.

    Extending the epoch horizon is allowed; changing the objective or optimizer is not.

    Args:
        state: Document loaded from ``training_state.pt``.
        recipe: Recipe of the run that is about to continue.

    Raises:
        ValueError: If the schema is unknown, the recipe is missing or it no longer matches.
    """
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
    """Load previously written history rows so a resumed run keeps one log.

    Args:
        output: Run directory holding ``history.jsonl``.

    Returns:
        Parsed rows in file order, or an empty list when the file does not exist.
    """
    path = output / "history.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]



def _seed(seed: int) -> None:
    """Seed the Python and Torch RNGs used by sampling and augmentation.

    Args:
        seed: Seed applied to ``random`` and to Torch's default CPU generator.
    """
    random.seed(seed)
    torch.manual_seed(seed)
