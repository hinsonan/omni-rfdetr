"""Layered data-root paths and name-or-path resolution.

The data root holds five layers: ``raw/``, ``selections/``, ``labels/``,
``datasets/`` and ``runs/``. Every helper here only computes a location; it
never creates one, so a typo in a name fails before a command writes anything.
"""

from __future__ import annotations

import difflib
from pathlib import Path, PurePosixPath

from omni.core.artifacts import CHECKPOINT_DIR

#: Top-level layers of a data root, in pipeline order.
LAYERS = ("raw", "selections", "labels", "datasets", "runs")


def raw_dir(root: Path, dataset: str, version: str) -> Path:
    """Return the immutable source directory for one dataset version."""
    return _layer(root, "raw") / dataset / version


def selection_dir(root: Path, dataset: str, name: str) -> Path:
    """Return the directory holding one selection manifest."""
    return _layer(root, "selections") / dataset / name


def label_set_dir(root: Path, task: str, name: str) -> Path:
    """Return the directory holding one task's per-image labels."""
    return _layer(root, "labels") / task / name


def dataset_dir(root: Path, task: str, name: str) -> Path:
    """Return the directory holding one assembled dataset."""
    return _layer(root, "datasets") / task / name


def run_dir(root: Path, task: str, name: str) -> Path:
    """Return the output directory for one training or evaluation run."""
    return _layer(root, "runs") / task / name


def resolve_selection(root: Path, value: str | Path) -> Path:
    """Resolve a selection name or existing path to its ``manifest.json``.

    Args:
        root: Data root holding the ``selections/`` layer.
        value: Existing file or directory, or a name such as
            ``coco/train-train-3500-seed42``.

    Returns:
        The selection's manifest path.

    Raises:
        ValueError: If the name is unsafe or no matching manifest exists.
    """
    return _resolve(root, value, "selections", "manifest.json", "selection")


def resolve_label_set(root: Path, value: str | Path) -> Path:
    """Resolve a depth label-set name or existing path to its manifest.

    Args:
        root: Data root holding the ``labels/depth/`` layer.
        value: Existing file or directory, or a label-set name such as
            ``pilot-v3``.

    Returns:
        The label set's ``manifest.json`` path.

    Raises:
        ValueError: If the name is unsafe or no matching manifest exists.
    """
    return _resolve(root, value, "labels/depth", "manifest.json", "label set")


def resolve_dataset(root: Path, value: str | Path, task: str = "depth") -> Path:
    """Resolve a dataset name or existing path to its top-level JSON file.

    Args:
        root: Data root holding the ``datasets/`` layer.
        value: Existing file or directory, or a dataset name such as
            ``pilot-v3``.
        task: Task layer to search; every split-folder dataset uses ``dataset.json``.

    Returns:
        The dataset's top-level JSON path.

    Raises:
        ValueError: If the name is unsafe or no matching dataset exists.
    """
    return _resolve(root, value, f"datasets/{task}", "dataset.json", "dataset")


def data_root(path: Path) -> Path:
    """Return the nearest ancestor that holds any layered data directory.

    Args:
        path: File or directory anywhere inside a data root.

    Returns:
        The containing data root, or the starting directory when no ancestor
        holds a known layer.
    """
    start = path.expanduser()
    if start.is_file() or (not start.is_dir() and start.suffix):
        start = start.parent
    for candidate in (start, *start.parents):
        if any((candidate / layer).is_dir() for layer in LAYERS):
            return candidate
    return start


def _layer(root: Path, name: str) -> Path:
    """Return one top-level layer directory under a data root."""
    return root.expanduser() / name


def _as_file(path: Path, filename: str) -> Path:
    """Return the expected file inside an existing directory or the file itself."""
    return path / filename if path.is_dir() else path


def _resolve(root: Path, value: str | Path, layer: str, filename: str, noun: str) -> Path:
    """Resolve a layer entry by existing path, relative name, or close match."""
    candidate = Path(value).expanduser()
    if candidate.exists():
        return _as_file(candidate, filename)
    relative = PurePosixPath(str(value))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe {noun} reference: {value!r}")
    base = _layer(root, layer)
    direct = base.joinpath(*relative.parts) / filename
    if direct.is_file():
        return direct
    if len(relative.parts) == 1:
        matches = sorted(path for path in base.glob(f"*/{relative.name}/{filename}") if path.is_file())
        if len(matches) == 1:
            return matches[0]
    closest = _closest_names(base, filename, str(value))
    hint = f"; closest existing: {', '.join(closest)}" if closest else ""
    raise ValueError(f"Unknown {noun} {value!r} under {base}{hint}")


def _closest_names(base: Path, filename: str, value: str) -> list[str]:
    """List existing layer entries whose names resemble a missing reference."""
    if not base.is_dir():
        return []
    names = sorted(
        path.parent.relative_to(base).as_posix() for path in base.rglob(filename) if path.is_file()
    )
    query = PurePosixPath(value).name
    matches = difflib.get_close_matches(query, names, n=5)
    if matches:
        return matches
    by_leaf = {PurePosixPath(name).name: name for name in names}
    return [by_leaf[match] for match in difflib.get_close_matches(query, list(by_leaf), n=5)]


def resolve_run_output(output: Path | None, resume: Path | None) -> Path:
    """Resolve the run directory, which a resume pins.

    Both trainers treat ``--output`` and ``--resume`` identically: a resume
    fixes the directory to the one holding ``checkpoints/training_state.pt``
    (or the run root when resuming from a ``checkpoints/epoch-NNNN.pt`` or
    ``state-NNNN.pt`` checkpoint, or a top-level checkpoint of a flat-layout
    run), and an explicit ``--output`` must agree with it.

    Args:
        output: Requested run directory, or ``None`` when only resuming.
        resume: Previous run directory, its ``training_state.pt``, or an
            ``epoch-NNNN.pt`` checkpoint.

    Returns:
        The absolute run directory.

    Raises:
        ValueError: If no directory can be derived, or ``--output`` disagrees
            with ``--resume``.
    """
    if resume is not None:
        run = Path(resume).expanduser().resolve()
        if run.is_dir() or run.suffix != ".pt":
            resume_dir = run
        else:
            resume_dir = run.parent
            for ancestor in run.parents:
                if ancestor.name == CHECKPOINT_DIR:
                    resume_dir = ancestor.parent
                    break
        if output is not None and Path(output).expanduser().resolve() != resume_dir:
            raise ValueError("--output must equal the directory containing --resume.")
        return resume_dir
    if output is None:
        raise ValueError("Training requires --output (or --resume).")
    return Path(output).expanduser().resolve()
