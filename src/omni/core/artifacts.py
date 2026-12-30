"""Run artifacts shared by every task trainer: manifest, atomic JSON, fingerprints, memory counters and retention.

Nothing here touches the model. ``torch`` is imported lazily, so the manifest and
retention helpers stay usable from the CPU-only report worker.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omni.core.storage import sha256, unique_temp

MANIFEST = "run.json"
HISTORY = "history.jsonl"
TRAINING_STATE = "training_state.pt"
#: Filename of a run's best checkpoint inside its own ``best_model/`` directory.
BEST_MODEL = "best_model.pt"
#: Directory under ``checkpoints/`` holding the best checkpoint (both trainers).
BEST_MODEL_DIR = "best_model"
#: Task-named copy of the best checkpoint, saved beside ``best_model/`` under ``checkpoints/``.
DEPTH_HEAD = "depth_head.pt"
DETECTION_HEAD = "detection_head.pt"
#: Subdirectory holding every model file of a run: per-epoch checkpoints, their
#: paired resume states, the best head and the latest training state.
CHECKPOINT_DIR = "checkpoints"
# Recipe fields that may change without changing the trained run identity.
RESUME_MUTABLE_RECIPE_KEYS = ("epochs", "patience", "selection_metric")


def write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically: temporary file, fsync, then rename.

    Args:
        path: Destination file.
        payload: JSON-safe value; NaN and infinity are rejected.
    """
    temporary = unique_temp(path)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_json(path: Path) -> Any:
    """Read a JSON document written by ``write_json``.

    Args:
        path: File to read.

    Returns:
        The parsed value.
    """
    return json.loads(path.read_text())


def read_history(output: Path) -> list[dict[str, Any]]:
    """Load the per-epoch history rows of a run in file order.

    Args:
        output: Run directory holding ``history.jsonl``.

    Returns:
        One dict per finished epoch; empty when the file is missing.
    """
    path = output / HISTORY
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(payload: Any) -> str:
    """Return the SHA-256 of a canonical JSON encoding.

    Args:
        payload: JSON-serializable value; ``default=str`` renders paths and enums.

    Returns:
        Hex digest that is stable across key order.
    """
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def json_safe(payload: Any) -> Any:
    """Convert argparse-shaped data into primitives ``json.dumps`` accepts.

    Args:
        payload: Nested mapping, sequence, path, scalar or arbitrary object.

    Returns:
        The same shape with paths as strings, tuples as lists and anything else
        as its ``str`` form.
    """
    if isinstance(payload, dict):
        return {str(key): json_safe(value) for key, value in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [json_safe(value) for value in payload]
    if isinstance(payload, Path):
        return str(payload)
    if payload is None or isinstance(payload, (bool, int, float, str)):
        return payload
    return str(payload)


def command_state(argv: Sequence[str] | None = None, *, cwd: Path | None = None) -> dict[str, Any]:
    """Describe the launching command so a run can be replayed without guessing.

    The tokens are recorded verbatim; ``line`` is the same argv shell-quoted into
    one copy-pasteable command. ``cwd`` matters because relative paths in the
    arguments are resolved against it. ``python -m omni`` reports its module file
    as ``argv[0]``, so the record rewrites that back into the replayable form.

    Args:
        argv: Tokens to record; ``sys.argv`` when omitted.
        cwd: Working directory; the process's current directory when omitted.

    Returns:
        ``{"argv": [...], "line": "...", "cwd": "..."}``.
    """
    tokens = _replayable([str(token) for token in (sys.argv if argv is None else argv)])
    return {"argv": tokens, "line": shlex.join(tokens), "cwd": str((cwd or Path.cwd()).resolve())}


def _replayable(tokens: list[str]) -> list[str]:
    """Rewrite an ``__main__.py`` entry point into the ``python -m`` form that runs it.

    Args:
        tokens: Raw process argv.

    Returns:
        The same tokens, except that a module entry point becomes ``python -m <package>``.
    """
    if tokens and Path(tokens[0]).name == "__main__.py":
        return ["python", "-m", Path(tokens[0]).parent.name, *tokens[1:]]
    return tokens



def code_fingerprint(paths: Sequence[Path]) -> str:
    """Hash the contents of ``paths`` in a path-independent, deterministic order.

    A fingerprint covers every module that can change the artifact, not just the file
    that happened to call ``Path(__file__)``. The value stays a single SHA256 hex string.

    Args:
        paths: Source files that produce the artifact.

    Returns:
        Hex digest over the sorted per-file digests.
    """
    digests = sorted(sha256(Path(path)) for path in paths)
    return hashlib.sha256("\n".join(digests).encode()).hexdigest()


def run_identity(
    *, variant: str | None, precision: str, recipe: dict[str, Any], provenance: dict[str, Any] | None
) -> dict[str, Any]:
    """Describe what a run was trained on, for resume checks.

    The collection path is excluded: the same data mounted elsewhere, for example
    on a different RunPod volume, is still the same collection. The image-directory
    root **is** included, because a different directory is a different dataset.

    Args:
        variant: Native-resolution variant being trained.
        precision: Requested arithmetic mode.
        recipe: JSON-safe recipe payload.
        provenance: Collection or image-directory provenance block, or ``None``.

    Returns:
        Identity fields compared on resume.
    """
    collection = dict((provenance or {}).get("collection") or {})
    collection.pop("path", None)
    images = dict((provenance or {}).get("images") or {})
    images.pop("cache", None)
    identity_payload: dict[str, Any] = {
        "collection": collection,
        "data": (provenance or {}).get("data"),
        "images": images,
    }
    if provenance and any(key in provenance for key in ("dataset", "class_split", "text_bank")):
        dataset = dict(provenance.get("dataset") or {})
        dataset.pop("path", None)
        class_split = dict(provenance.get("class_split") or {})
        class_split.pop("path", None)
        identity_payload["dataset"] = dataset
        identity_payload["class_split"] = class_split
        identity_payload["text_bank"] = provenance.get("text_bank")
        identity_payload["resolution"] = provenance.get("resolution")
    # These settings affect continuation policy, not the optimization plan itself.
    return {
        "variant": variant,
        "precision": precision,
        "recipe_sha256": _recipe_digest(recipe, RESUME_MUTABLE_RECIPE_KEYS),
        "collection_sha256": digest(identity_payload),
    }


def _recipe_digest(recipe: dict[str, Any], excluded: tuple[str, ...]) -> str:
    """Hash the recipe fields included in a run's identity."""
    return digest({key: value for key, value in recipe.items() if key not in excluded})


def environment_state(device: Any) -> dict[str, Any]:
    """Record the software and hardware a run executed on.

    Args:
        device: Torch device used for training.

    Returns:
        Versions, device name and memory, and CPU count.
    """
    import torch

    cuda = device.type == "cuda"
    properties = torch.cuda.get_device_properties(device) if cuda else None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "gpu_name": properties.name if properties is not None else None,
        "gpu_memory_mb": properties.total_memory // 2**20 if properties is not None else None,
        "cpu_count": os.cpu_count(),
    }


def git_state(directory: Path) -> dict[str, Any]:
    """Record the repository commit and whether the working tree is dirty.

    Args:
        directory: Directory inside the repository to inspect.

    Returns:
        Commit, dirty flag and modified paths (capped), or ``available: false`` outside git.
    """
    try:
        commit = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(directory), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return {"available": False}
    return {
        "available": True,
        "commit": commit,
        "dirty": bool(status),
        "modified": [line[3:] for line in status[:200]],
    }


def start_manifest(
    output: Path,
    *,
    identity: dict[str, Any],
    environment: dict[str, Any],
    provenance: dict[str, Any] | None = None,
    arguments: dict[str, Any] | None = None,
    command: dict[str, Any] | None = None,
) -> None:
    """Write ``run.json`` once, when a fresh run starts.

    ``identity`` is what a resume compares; ``provenance`` is the audit record of
    what the run actually read, kept verbatim so the split and cache identity can be
    recovered later without trusting files that may have changed since. ``arguments``
    and ``command`` are the audit record of how the run was launched: the resolved
    flag values and the replayable command line.

    Args:
        output: Fresh run directory.
        identity: Identity fields from ``run_identity``.
        environment: Hardware and software block from ``environment_state``.
        provenance: Collection or image-directory provenance block, or ``None``.
        arguments: Resolved CLI flags, e.g. ``vars(args)``; non-JSON values are stringified.
        command: Record from ``command_state``; the current process's argv when omitted.
    """
    write_json(
        output / MANIFEST,
        {
            "schema": 1,
            "status": "running",
            "created_utc": _now(),
            "command": json_safe(command or command_state()),
            "arguments": json_safe(arguments or {}),
            "git": git_state(Path.cwd()),
            "identity": identity,
            "identity_sha256": digest(identity),
            "environment": environment,
            "provenance": provenance or {},
            "resume_overrides": [],
        },
    )


def update_manifest(output: Path, **fields: Any) -> None:
    """Update top-level fields of ``run.json``.

    Args:
        output: Run directory holding ``run.json``.
        **fields: JSON-safe values to set.
    """
    path = output / MANIFEST
    payload = read_json(path)
    payload.update(fields)
    write_json(path, payload)


def verify_resume(
    output: Path, identity: dict[str, Any], *, allow_mismatch: bool, saved_recipe: dict[str, Any] | None = None
) -> None:
    """Refuse to resume a run whose recorded identity differs, unless explicitly allowed.

    Args:
        output: Run directory being resumed.
        identity: Identity of the resume request.
        allow_mismatch: Permit differences; each one is recorded in ``resume_overrides``.
        saved_recipe: Recipe from the resume checkpoint, used to verify older recipe hashes.

    Raises:
        ValueError: If ``run.json`` is missing or the identity differs without ``allow_mismatch``.
    """
    path = output / MANIFEST
    if not path.is_file():
        raise ValueError("Cannot verify this run's provenance: run.json is missing.")
    manifest = read_json(path)
    recorded = manifest.get("identity", {})
    upgraded = _upgrade_recipe_identity(recorded, identity, saved_recipe)
    differences = {
        key: {"recorded": upgraded.get(key), "requested": identity.get(key)}
        for key in sorted(set(upgraded) | set(identity))
        if upgraded.get(key) != identity.get(key)
    }
    if differences:
        if not allow_mismatch:
            raise ValueError(f"Resume identity differs from the original run: {', '.join(differences)}.")
        manifest["resume_overrides"].append({"utc": _now(), "command": command_state(), "differences": differences})
    if upgraded != recorded:
        manifest.update(identity=upgraded, identity_sha256=digest(upgraded))
    if differences or upgraded != recorded:
        write_json(path, manifest)


def _upgrade_recipe_identity(
    recorded: dict[str, Any], requested: dict[str, Any], saved_recipe: dict[str, Any] | None
) -> dict[str, Any]:
    """Translate a proven epochs-only hash after matching the saved optimization plan."""
    old_hash = recorded.get("recipe_sha256")
    new_hash = requested.get("recipe_sha256")
    if (
        old_hash != new_hash
        and saved_recipe is not None
        and old_hash == _recipe_digest(saved_recipe, ("epochs",))
        and new_hash == _recipe_digest(saved_recipe, RESUME_MUTABLE_RECIPE_KEYS)
    ):
        return {**recorded, "recipe_sha256": new_hash}
    return recorded


def epoch_checkpoint_dir(output: Path, epoch: int) -> Path:
    """Path of one epoch's own directory inside ``checkpoints/``.

    Args:
        output: Run directory.
        epoch: Zero-based epoch index.

    Returns:
        ``checkpoints/epoch-NNNN``.
    """
    return output / CHECKPOINT_DIR / f"epoch-{epoch:04d}"


def checkpoint_path(output: Path, epoch: int) -> Path:
    """Path of the immutable per-epoch checkpoint in its own directory.

    Args:
        output: Run directory.
        epoch: Zero-based epoch index.

    Returns:
        ``checkpoints/epoch-NNNN/epoch-NNNN.pt``.
    """
    return epoch_checkpoint_dir(output, epoch) / f"epoch-{epoch:04d}.pt"


def state_checkpoint_path(output: Path, epoch: int) -> Path:
    """Path of the per-epoch resumable training state snapshot in its own directory.

    Args:
        output: Run directory.
        epoch: Zero-based epoch index.

    Returns:
        ``checkpoints/epoch-NNNN/state-NNNN.pt``.
    """
    return epoch_checkpoint_dir(output, epoch) / f"state-{epoch:04d}.pt"


def best_head_path(output: Path) -> Path:
    """Path of a run's best checkpoint in its own ``best_model/`` directory.

    Args:
        output: Run directory.

    Returns:
        ``checkpoints/best_model/best_model.pt``.
    """
    return output / CHECKPOINT_DIR / BEST_MODEL_DIR / BEST_MODEL


def best_task_head_path(output: Path, filename: str) -> Path:
    """Path of the task-named copy of the best checkpoint inside ``best_model/``.

    The best payload is saved twice with identical contents: as
    ``best_model/best_model.pt`` and under its task name
    (``depth_head.pt`` or ``detection_head.pt``) in the same directory.

    Args:
        output: Run directory.
        filename: Task head filename (``DEPTH_HEAD`` or ``DETECTION_HEAD``).

    Returns:
        ``checkpoints/best_model/<filename>``.
    """
    return output / CHECKPOINT_DIR / BEST_MODEL_DIR / filename


def epoch_task_head_path(output: Path, epoch: int, filename: str) -> Path:
    """Path of the task-named copy of one epoch's checkpoint in its own directory.

    Args:
        output: Run directory.
        epoch: Zero-based epoch index.
        filename: Task head filename (``DEPTH_HEAD`` or ``DETECTION_HEAD``).

    Returns:
        ``checkpoints/epoch-NNNN/<filename>``.
    """
    return epoch_checkpoint_dir(output, epoch) / filename


def training_state_path(output: Path) -> Path:
    """Path of the latest resumable training state inside ``checkpoints/``.

    Args:
        output: Run directory.

    Returns:
        ``checkpoints/training_state.pt``.
    """
    return output / CHECKPOINT_DIR / TRAINING_STATE


def top_best_epochs(
    history: Sequence[dict[str, Any]],
    *,
    keep_best: int,
    metric: str = "monitored_loss",
    higher_is_better: bool = False,
) -> set[int]:
    """Select the top ``keep_best`` epochs from ``history`` by validation metric.

    Args:
        history: Recorded per-epoch history rows.
        keep_best: Maximum number of top epochs to protect; must be at least 1.
        metric: History key to rank epochs by.
        higher_is_better: Whether larger values of ``metric`` are better.

    Returns:
        Set of epoch indices for the top ``keep_best`` epochs.

    Raises:
        ValueError: If ``keep_best`` is below 1.
    """
    if keep_best < 1:
        raise ValueError("keep_best must be at least 1.")
    by_epoch: dict[int, float] = {}
    for row in history:
        if "epoch" not in row or metric not in row or row.get("guard_rejected"):
            continue
        value = row[metric]
        if isinstance(value, bool) or value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            by_epoch[int(row["epoch"])] = number
    ranked = sorted(by_epoch.items(), key=lambda item: item[1], reverse=higher_is_better)
    return {epoch for epoch, _ in ranked[:keep_best]}


def prune_checkpoints(output: Path, *, keep_last: int, protected: Iterable[int]) -> list[int]:
    """Delete periodic checkpoints beyond the newest ``keep_last``, keeping protected epochs.

    Removes each pruned epoch's whole ``checkpoints/epoch-NNNN/`` directory (model,
    its task-named copy and paired state). Per-epoch files left by earlier layouts —
    directly under ``checkpoints/`` or at the run top level — are pruned by the same
    rule, so resuming such a run stays bounded. The ``best_model/`` directory (which
    holds both best copies) and the latest training state are never touched.

    Args:
        output: Run directory.
        keep_last: Number of newest checkpoints to keep; must be at least 1.
        protected: Epochs never removed (for example the best epochs).

    Returns:
        Epochs whose checkpoint files were removed, ascending.

    Raises:
        ValueError: If ``keep_last`` is below 1.
    """
    if keep_last < 1:
        raise ValueError("keep_last must be at least 1.")
    flat_directories = [output, output / CHECKPOINT_DIR]
    epochs = sorted(
        {
            int(path.stem.split("-")[1])
            for directory in flat_directories
            for path in directory.glob("epoch-*.pt")
        }
        | {
            int(path.parent.name.split("-")[1])
            for path in (output / CHECKPOINT_DIR).glob("epoch-*/epoch-*.pt")
        }
    )
    keep = set(epochs[-keep_last:]) | set(protected)
    removed = [epoch for epoch in epochs if epoch not in keep]
    for epoch in removed:
        shutil.rmtree(epoch_checkpoint_dir(output, epoch), ignore_errors=True)
        for directory in flat_directories:
            (directory / f"epoch-{epoch:04d}.pt").unlink(missing_ok=True)
            (directory / f"state-{epoch:04d}.pt").unlink(missing_ok=True)
    for directory in flat_directories:
        for state_file in directory.glob("state-*.pt"):
            if int(state_file.stem.split("-")[1]) not in keep:
                state_file.unlink()
    return removed


def memory_peak(device: Any) -> dict[str, float]:
    """Peak CUDA memory since the last reset, in MiB. Empty on CPU.

    Args:
        device: Torch device the epoch ran on.

    Returns:
        ``peak_gpu_allocated_mb`` and ``peak_gpu_reserved_mb`` on CUDA, else ``{}``.
    """
    import torch

    if device.type != "cuda":
        return {}
    return {
        "peak_gpu_allocated_mb": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_gpu_reserved_mb": torch.cuda.max_memory_reserved(device) / 2**20,
    }


def reset_memory_peak(device: Any) -> None:
    """Reset CUDA peak counters so the next epoch reports its own peak.

    Args:
        device: Torch device the epoch will run on; a no-op on CPU.
    """
    import torch

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _now() -> str:
    """UTC timestamp in ISO-8601 with a Z suffix.

    Returns:
        The current time.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
