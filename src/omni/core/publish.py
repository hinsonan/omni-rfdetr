"""The commit point after each epoch: job file, worker handoff, retention and finish.

Trainers call ``commit`` only after the epoch checkpoint and ``training_state.pt``
are on disk. The job file is written last, so a crash before it leaves a state the
worker and resume both ignore.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from omni.core.artifacts import (
    CHECKPOINT_DIR,
    prune_checkpoints,
    update_manifest,
    write_json,
)
from omni.core.worker import JOBS, ReportWorker


class EpochPublisher:
    """Writes epoch jobs, hands them to the report worker and keeps checkpoints bounded."""

    def __init__(self, output: Path, *, keep_checkpoints: int, reporter: ReportWorker | None) -> None:
        """Bind to a run directory.

        Args:
            output: Run directory.
            keep_checkpoints: Newest periodic checkpoints to keep; the best epoch is always kept.
            reporter: Started report worker, or ``None`` to skip background reporting.
        """
        if keep_checkpoints < 1:
            raise ValueError("keep_checkpoints must be at least 1.")
        self._output = output
        self._keep = keep_checkpoints
        self._reporter = reporter

    def commit(
        self,
        epoch: int,
        *,
        history_rows: int,
        best_epoch: int,
        protected: Iterable[int] | None = None,
    ) -> list[int]:
        """Publish one finished epoch and prune old checkpoints.

        Args:
            epoch: Zero-based epoch just finished; its checkpoint and history row exist.
            history_rows: Number of history rows on disk, recorded in the job.
            best_epoch: Epoch of the best validation metric, protected from pruning.
            protected: Additional epochs to protect from pruning (for example top-k best).

        Returns:
            Epochs whose periodic checkpoints were deleted.
        """
        write_json(
            self._output / JOBS / f"epoch-{epoch:04d}.json",
            {
                "schema": 1,
                "epoch": epoch,
                "history_rows": history_rows,
                "best_epoch": best_epoch,
                "checkpoint": f"{CHECKPOINT_DIR}/epoch-{epoch:04d}/epoch-{epoch:04d}.pt",
            },
        )
        if self._reporter is not None:
            self._reporter.submit(epoch)
        keep_protected = set(protected) if protected is not None else set()
        keep_protected.add(best_epoch)
        return prune_checkpoints(self._output, keep_last=self._keep, protected=keep_protected)

    def finish(self, *, status: str, final_epoch: int | None, best_epoch: int | None) -> dict[str, Any]:
        """Stop the worker, record the final state and update ``run.json``.

        Args:
            status: ``completed``, ``interrupted`` or ``failed``.
            final_epoch: Last epoch that finished, or ``None`` if none did.
            best_epoch: Best epoch by validation loss, or ``None``.

        Returns:
            Per-epoch report statuses from the worker.
        """
        write_json(
            self._output / JOBS / "final.json",
            {"schema": 1, "status": status, "final_epoch": final_epoch, "best_epoch": best_epoch},
        )
        reports = self._reporter.close() if self._reporter is not None else {}
        ordered = {str(epoch): value for epoch, value in sorted(reports.items())}
        if (self._output / "run.json").is_file():
            update_manifest(
                self._output,
                status=status,
                final_epoch=final_epoch,
                best_epoch=best_epoch,
                report_statuses=ordered,
            )
        return ordered
