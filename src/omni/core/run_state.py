"""Shared run state: open or resume a run and write its generic artifacts.

Every task trainer owns the same directory contract: ``recipe.json`` before the
first epoch, one JSON object per line in ``history.jsonl``, and a
``training_state.pt`` holding the raw head, EMA, optimizer, schedule and RNG.
The task-specific checkpoint is written by each trainer; this module never
imports a task head.
"""

from __future__ import annotations

import json
import random
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import torch
from torch import Tensor, nn

from omni.core.artifacts import (
    CHECKPOINT_DIR,
    RESUME_MUTABLE_RECIPE_KEYS,
    TRAINING_STATE,
    best_head_path,
    best_task_head_path,
    checkpoint_path,
    read_history,
    state_checkpoint_path,
    training_state_path,
    write_json,
)
from omni.core.optim import ModelEMA, WarmupCosine
from omni.core.storage import atomic_torch
from omni.core.worker import JOBS


class RunRecipe(Protocol):
    """Recipe fields the shared run state persists and compares on resume."""

    @property
    def epochs(self) -> int:
        """Epoch horizon recorded with the run."""
        ...

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe recipe payload."""
        ...


@dataclass
class RunState:
    output: Path
    start_epoch: int
    best: float
    best_epoch: int
    history: list[dict[str, Any]] = field(default_factory=list)
    state: dict[str, Any] | None = None
    state_path: Path | None = None


def load_training_state(path: Path) -> dict[str, Any]:
    """Load a schema-1 training state document without unpickling objects.

    Args:
        path: ``training_state.pt`` to read.

    Returns:
        The validated state document.

    Raises:
        ValueError: If the document is not a schema-1 mapping.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("schema") != 1:
        raise ValueError("training_state.pt has an unsupported schema.")
    return cast(dict[str, Any], state)


def open_run(output: Path, resume: Path | None, recipe: RunRecipe) -> RunState:
    """Create a fresh run directory or reopen an existing one.

    Args:
        output: Run directory to create, or the directory being resumed.
        resume: Previous run directory or its ``training_state.pt``; ``None`` starts fresh.
        recipe: Recipe recorded with the run.

    Returns:
        Run state positioned at the first epoch still to be trained.
    """
    if resume is None:
        return _fresh_run(output, recipe)
    return _resume_run(output, resume, recipe)


def _fresh_run(output: Path, recipe: RunRecipe) -> RunState:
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


def _resume_run(output: Path, resume: Path, recipe: RunRecipe) -> RunState:
    """Restore run state from ``training_state.pt`` or a per-epoch state snapshot.

    When resuming from an earlier checkpoint (rollback) or after a crash mid-commit,
    history rows and job files beyond ``state["epoch"]`` are truncated so the run
    continues cleanly from ``state["epoch"] + 1``.

    Args:
        output: Run directory to continue; must be the directory holding the run.
        resume: Previous run directory, its ``training_state.pt``, or an
            ``epoch-NNNN.pt`` checkpoint (top level, or legacy ``checkpoints/``).
        recipe: Recipe the saved state must still agree with.

    Returns:
        Run state positioned after the restored epoch, with the best loss and history loaded.

    Raises:
        FileNotFoundError: If the state file is missing.
        ValueError: If ``output`` is not that run's directory or the recipe no longer matches.
    """
    state_path = resume_state_path(resume)
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    output = output.expanduser().resolve()
    if output != _run_dir_from_state_path(state_path):
        raise ValueError("When resuming, --output must be the run directory containing training_state.pt.")
    state = load_training_state(state_path)
    _validate_state(state, recipe)
    resumed_epoch = int(state["epoch"])
    history = _truncate_history(output, resumed_epoch)
    _truncate_jobs(output, resumed_epoch)
    current_recipe = recipe.to_dict()
    if state["recipe"] != current_recipe:
        write_json(output / "recipe.json", current_recipe)
    root_state = training_state_path(output)
    if state_path != root_state:
        _copy_atomic(state_path, root_state)
    return RunState(
        output=output,
        start_epoch=resumed_epoch + 1,
        best=float(state["best_loss"]),
        best_epoch=int(state["best_epoch"]),
        history=history,
        state=state,
        state_path=state_path,
    )


def resume_state_path(resume: Path) -> Path:
    """Resolve the training state path for a resume argument.

    Args:
        resume: Run directory, ``training_state.pt``, or an ``epoch-NNNN.pt``
            checkpoint under ``checkpoints/`` (or at the top level of a run
            written by the intermediate flat layout).

    Returns:
        The state file path, whether or not it exists yet.
    """
    path = resume.expanduser().resolve()
    if path.suffix != ".pt":
        canonical = training_state_path(path)
        if canonical.is_file():
            return canonical
        legacy = path / TRAINING_STATE
        return legacy if legacy.is_file() else canonical
    if path.name.startswith("epoch-"):
        epoch_tag = path.stem.split("-")[1]
        return path.parent / f"state-{epoch_tag}.pt"
    return path


def _run_dir_from_state_path(state_path: Path) -> Path:
    """Return the run root directory owning ``state_path``.

    Args:
        state_path: Resolved ``checkpoints/training_state.pt``,
            ``checkpoints/epoch-NNNN/state-NNNN.pt`` or ``checkpoints/best_model/``
            file (top-level files of a flat-layout run resolve to that run
            directory too).

    Returns:
        The run root directory.
    """
    for ancestor in state_path.parents:
        if ancestor.name == CHECKPOINT_DIR:
            return ancestor.parent
    return state_path.parent


def _copy_atomic(source: Path, destination: Path) -> None:
    """Copy a file to ``destination`` atomically via a temporary sibling.

    Args:
        source: Existing file to copy.
        destination: Target path to replace.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def _truncate_history(output: Path, max_epoch: int) -> list[dict[str, Any]]:
    """Load ``history.jsonl`` and drop any rows beyond ``max_epoch``.

    Args:
        output: Run directory holding ``history.jsonl``.
        max_epoch: Highest epoch index to retain.

    Returns:
        Retained history rows in file order.
    """
    rows = read_history(output)
    kept = [row for row in rows if int(row.get("epoch", -1)) <= max_epoch]
    if len(kept) != len(rows):
        path = output / "history.jsonl"
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in kept))
        temporary.replace(path)
    return kept


def _truncate_jobs(output: Path, max_epoch: int) -> None:
    """Remove job files beyond ``max_epoch`` and ``final.json`` on rollback/resume.

    Args:
        output: Run directory holding ``jobs/``.
        max_epoch: Highest epoch index to retain.
    """
    jobs_dir = output / JOBS
    if not jobs_dir.is_dir():
        return
    (jobs_dir / "final.json").unlink(missing_ok=True)
    for job in jobs_dir.glob("epoch-*.json"):
        if int(job.stem.split("-")[1]) > max_epoch:
            job.unlink()


def restore_best_head(output: Path, filename: str, best_epoch: int) -> None:
    """Restore both best-checkpoint copies from its per-epoch snapshot when available.

    Writes ``checkpoints/best_model/best_model.pt`` and the task-named
    ``checkpoints/best_model/<filename>`` with identical contents.

    Args:
        output: Run directory holding the checkpoints.
        filename: Task head filename (``DEPTH_HEAD`` or ``DETECTION_HEAD``).
        best_epoch: Best epoch recorded by the resumed state.
    """
    snapshot = checkpoint_path(output, best_epoch)
    if not snapshot.is_file():
        # Earlier layouts: files directly under checkpoints/, then at the run top level.
        snapshot = output / CHECKPOINT_DIR / f"epoch-{best_epoch:04d}.pt"
    if not snapshot.is_file():
        snapshot = output / f"epoch-{best_epoch:04d}.pt"
    if snapshot.is_file():
        _copy_atomic(snapshot, best_head_path(output))
        _copy_atomic(snapshot, best_task_head_path(output, filename))


def _validate_state(state: dict[str, Any], recipe: RunRecipe) -> None:
    """Check that a saved state still describes the run being started.

    Continuation settings may change; the optimization plan itself must still match.

    Args:
        state: Document loaded from ``training_state.pt``.
        recipe: Recipe of the run that is about to continue.

    Raises:
        ValueError: If the recipe is missing or it no longer matches.
    """
    saved = state.get("recipe")
    if not isinstance(saved, dict):
        raise ValueError("training_state.pt is missing its recipe.")
    current = recipe.to_dict()
    if saved == current:
        return
    saved_plan = {key: value for key, value in saved.items() if key not in RESUME_MUTABLE_RECIPE_KEYS}
    current_plan = {key: value for key, value in current.items() if key not in RESUME_MUTABLE_RECIPE_KEYS}
    # Only continuation policy is mutable; the optimization plan remains fixed.
    if saved_plan != current_plan or recipe.epochs < int(saved.get("epochs", 0)):
        raise ValueError("training_state.pt recipe does not match this run.")


def append_history(state: RunState, row: dict[str, Any]) -> None:
    """Append one JSON history row to the run directory.

    Args:
        state: Run state naming the output directory.
        row: JSON-safe record for one finished epoch.
    """
    with (state.output / "history.jsonl").open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def save_training_state(
    output: Path,
    recipe: RunRecipe,
    head: nn.Module,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosine,
    *,
    epoch: int,
    best_loss: float,
    best_epoch: int,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    """Write the resumable state: head, EMA, optimizer, schedule, scaler and RNG.

    Args:
        output: Run directory that receives ``training_state.pt``.
        recipe: Recipe recorded with the state.
        head: Raw task head being trained.
        ema: EMA shadow of the head.
        optimizer: Optimizer whose moments are saved.
        scheduler: Warmup/cosine schedule position.
        epoch: Zero-based index of the epoch just finished.
        best_loss: Best validation loss so far.
        best_epoch: Zero-based epoch of the best validation loss.
        scaler: FP16 gradient scaler; its state is saved only when it is enabled.
    """
    payload = {
        "schema": 1,
        "epoch": epoch,
        "best_loss": best_loss,
        "best_epoch": best_epoch,
        "recipe": recipe.to_dict(),
        "head": {name: value.detach().cpu().clone() for name, value in head.state_dict().items()},
        "ema": ema.state_dict(),
        "ema_updates": ema.num_updates,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else {},
        "python_random": random.getstate(),
        "numpy_rng": _pack_numpy_rng(np.random.get_state()),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    atomic_torch(training_state_path(output), payload)
    atomic_torch(state_checkpoint_path(output, epoch), payload)


def restore_rng(state: dict[str, Any]) -> None:
    """Restore Python, NumPy, CPU and CUDA RNG streams saved by ``save_training_state``.

    Args:
        state: Document loaded from ``training_state.pt``. Missing streams are skipped
            so states written before these fields existed still load.
    """
    random.setstate(state["python_random"])
    if "numpy_rng" in state:
        np.random.set_state(_unpack_numpy_rng(state["numpy_rng"]))
    torch.set_rng_state(state["torch_rng"])
    if state.get("cuda_rng") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def _pack_numpy_rng(state: Any) -> dict[str, Any]:
    """Convert NumPy's legacy RNG tuple into weights-only-loadable values.

    Args:
        state: Legacy tuple returned by ``numpy.random.get_state``.

    Returns:
        A mapping of plain lists and scalars.
    """
    name, keys, position, has_gauss, cached = state
    return {
        "name": str(name),
        "keys": [int(key) for key in keys],
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }


def _unpack_numpy_rng(packed: dict[str, Any]) -> tuple[Any, ...]:
    """Rebuild the tuple accepted by ``numpy.random.set_state``.

    Args:
        packed: Mapping produced by ``_pack_numpy_rng``.

    Returns:
        The legacy RNG state tuple.
    """
    keys = np.asarray(packed["keys"], dtype=np.uint32)
    return (packed["name"], keys, packed["position"], packed["has_gauss"], packed["cached_gaussian"])



@contextmanager
def using_state(module: nn.Module, state: dict[str, Tensor]) -> Iterator[None]:
    """Temporarily install a shadow state (for example EMA) and always restore it.

    The original tensors are kept on CPU, so the swap adds no GPU memory.

    Args:
        module: Module whose parameters and buffers are swapped.
        state: State dict loaded with ``strict=True``; a key or shape mismatch propagates
            from ``load_state_dict``.

    Yields:
        Nothing; the shadow state is active only inside the ``with`` block.
    """
    original = {name: value.detach().to("cpu", copy=True) for name, value in module.state_dict().items()}
    module.load_state_dict(state, strict=True)
    try:
        yield
    finally:
        module.load_state_dict(original, strict=True)
