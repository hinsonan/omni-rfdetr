"""Background report worker: renders plots after each committed epoch, CPU only.

The worker is a spawned process that never imports torch or touches CUDA. It reads
``history.jsonl`` and ``jobs/`` only, so it cannot slow the GPU or change the run.
If it falls behind, older epochs are marked ``skipped`` and the newest is rendered;
the final epoch is never superseded.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue as queue_module
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from omni.training.common.artifacts import read_json, write_json
from omni.training.common.plots import render_plots

JOBS = "jobs"
REPORTS = "reports"
TERMINAL = frozenset({"done", "failed", "skipped"})


def plan_batch(pending: Sequence[int]) -> tuple[int | None, list[int]]:
    """Choose the epoch to render from a backlog, and the older epochs it supersedes.

    Args:
        pending: Epochs waiting to be rendered, in any order.

    Returns:
        The newest epoch (``None`` when nothing is pending) and the other distinct
        epochs, ascending, that will be marked skipped.
    """
    if not pending:
        return None, []
    newest = max(pending)
    return newest, sorted({epoch for epoch in pending if epoch != newest})


class ReportWorker:
    """Owns the background process that renders plots for one run."""

    def __init__(self, output: Path) -> None:
        """Bind the worker to a run directory without starting it.

        Args:
            output: Run directory whose ``history.jsonl`` and ``jobs/`` the worker reads.
        """
        self._output = output
        self._requests: Any = None
        self._process: Any = None
        self._warned = False

    def start(self) -> None:
        """Start the worker process. Uses ``spawn`` so CUDA state is never forked."""
        context = mp.get_context("spawn")
        self._requests = context.Queue()
        self._process = context.Process(
            target=_serve, args=(str(self._output), self._requests), name="omni-report-worker", daemon=True
        )
        self._process.start()

    def submit(self, epoch: int) -> None:
        """Ask the worker to render the given committed epoch.

        Args:
            epoch: Zero-based epoch whose job file has been written.
        """
        if self._process is None:
            return
        if not self._process.is_alive():
            if not self._warned:
                warnings.warn(
                    "Report worker is not running; plots will be regenerated after the run.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned = True
            return
        self._requests.put(epoch)

    def close(self, timeout: float = 600.0) -> dict[int, str]:
        """Drain the queue, stop the worker and report every epoch's status.

        Args:
            timeout: Seconds to wait for the worker before terminating it.

        Returns:
            Status string per epoch that has a status file.
        """
        if self._process is not None:
            if self._process.is_alive():
                self._requests.put(None)
                self._process.join(timeout)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(10)
                warnings.warn("Report worker did not finish in time and was terminated.", RuntimeWarning, stacklevel=2)
        return _statuses(self._output)


def _serve(output: str, requests: Any) -> None:
    """Worker loop: render the newest pending epoch, skip superseded ones, stop on ``None``.

    Args:
        output: Run directory as a string (the child receives picklable arguments only).
        requests: Queue of epoch integers; ``None`` requests shutdown after the backlog.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = Path(output)
    pending = _unfinished_epochs(root)
    while True:
        message = requests.get()
        stopping = message is None
        if message is not None:
            pending.append(message)
        while not stopping:
            try:
                message = requests.get_nowait()
            except queue_module.Empty:
                break
            if message is None:
                stopping = True
            else:
                pending.append(message)
        newest, superseded = plan_batch(pending)
        for epoch in superseded:
            _set_status(root, epoch, "skipped", reason="superseded by a newer epoch")
        if newest is not None:
            _render(root, newest)
        pending = []
        if stopping:
            return


def _render(root: Path, epoch: int) -> None:
    """Render plots for one epoch and record the outcome; never raises.

    Args:
        root: Run directory.
        epoch: Epoch being reported.
    """
    _set_status(root, epoch, "running")
    try:
        files = render_plots(root)
    except Exception as error:
        _set_status(root, epoch, "failed", reason=f"{type(error).__name__}: {error}")
    else:
        _set_status(root, epoch, "done", plots=[path.name for path in files])


def _set_status(root: Path, epoch: int, status: str, **fields: Any) -> None:
    """Write ``reports/epoch-NNNN/status.json`` atomically.

    Args:
        root: Run directory.
        epoch: Epoch the status describes.
        status: One of ``running``, ``done``, ``failed`` or ``skipped``.
        **fields: Extra JSON-safe details such as the failure reason.
    """
    directory = root / REPORTS / f"epoch-{epoch:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "status.json", {"epoch": epoch, "status": status, **fields})


def _unfinished_epochs(root: Path) -> list[int]:
    """Epochs with a job file but no terminal status, so a restarted worker picks them up.

    Args:
        root: Run directory.

    Returns:
        Ascending epochs still to render.
    """
    result = []
    for job in sorted((root / JOBS).glob("epoch-*.json")):
        epoch = int(job.stem.split("-")[1])
        status = _read_status(root, epoch)
        if status not in TERMINAL:
            result.append(epoch)
    return result


def _read_status(root: Path, epoch: int) -> str | None:
    """Status string for an epoch, or ``None`` when no status file exists.

    Args:
        root: Run directory.
        epoch: Epoch to read.

    Returns:
        The recorded status.
    """
    path = root / REPORTS / f"epoch-{epoch:04d}" / "status.json"
    if not path.is_file():
        return None
    return str(read_json(path)["status"])


def _statuses(root: Path) -> dict[int, str]:
    """Every epoch's recorded status.

    Args:
        root: Run directory.

    Returns:
        Mapping from epoch to status string.
    """
    result: dict[int, str] = {}
    for path in sorted((root / REPORTS).glob("epoch-*/status.json")):
        record = read_json(path)
        result[int(record["epoch"])] = str(record["status"])
    return result
