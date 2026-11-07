"""Torch-free run-directory resolution shared by the depth and detect CLIs."""

from __future__ import annotations

from pathlib import Path


def resolve_run_output(output: Path | None, resume: Path | None) -> Path:
    """Resolve the run directory, which a resume pins.

    Both trainers treat ``--output`` and ``--resume`` identically: a resume
    fixes the directory to the one holding ``training_state.pt``, and an
    explicit ``--output`` must agree with it.

    Args:
        output: Requested run directory, or ``None`` when only resuming.
        resume: Previous run directory or its ``training_state.pt``.

    Returns:
        The absolute run directory.

    Raises:
        ValueError: If no directory can be derived, or ``--output`` disagrees
            with ``--resume``.
    """
    if resume is not None:
        run = Path(resume).expanduser().resolve()
        resume_dir = run if run.is_dir() or run.suffix != ".pt" else run.parent
        if output is not None and Path(output).expanduser().resolve() != resume_dir:
            raise ValueError("--output must equal the directory containing --resume.")
        return resume_dir
    if output is None:
        raise ValueError("Training requires --output (or --resume).")
    return Path(output).expanduser().resolve()
