"""Parallel asset downloads: budget accounting, determinism and checkpointing."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from omni.core.storage import Budget
from omni.data.subset import SubsetWriter, fetch_images


def _samples() -> list[dict[str, Any]]:
    """Build independent sample rows in a fixed submission order."""
    return [
        {
            "id": index,
            "image_key": f"fixture:{index}",
            "url": f"https://example.invalid/{index}.jpg",
            "path": f"raw/fixture/v1/{index:02d}.jpg",
        }
        for index in range(12)
    ]


def _writer(root: Path, samples: list[dict[str, Any]]) -> SubsetWriter:
    """Build a writer whose budget covers the temporary root."""
    root.mkdir(parents=True, exist_ok=True)
    budget = Budget(root, 1_000_000, 1_000_000, 0)
    return SubsetWriter(root, "selections/fixture", {"samples": samples}, budget)


def _stub_download(
    source: Any, relative: str, budget: Budget, *, attempts: int = 3, verbose: bool = True
) -> dict[str, Any]:
    """Write deterministic bytes for one relative path and return its receipt."""
    del source, attempts, verbose
    path = budget.root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = relative.encode()
    path.write_bytes(payload)
    budget.spend(transferred=len(payload), stored=len(payload))
    return {"path": relative, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def test_spend_and_check_stay_consistent_under_concurrency(tmp_path: Path) -> None:
    budget = Budget(tmp_path, 100_000, 10_000_000, 0)
    threads, calls, amount = 8, 400, 3
    barrier = threading.Barrier(threads)

    def spend_many() -> None:
        """Charge the budget from one worker thread."""
        barrier.wait()
        for _ in range(calls):
            budget.spend(transferred=amount, stored=amount)

    workers = [threading.Thread(target=spend_many) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    total = threads * calls * amount
    assert budget.transferred == total
    assert budget.stored == total
    assert budget.transfer_allowance() == 100_000 - total
    budget.check(10_000_000 - total)
    budget.check(100_000 - total, network=True)
    with pytest.raises(ValueError):
        budget.check(10_000_000 - total + 1)
    with pytest.raises(ValueError):
        budget.check(100_000 - total + 1, network=True)


def test_parallel_fetch_publishes_the_same_manifest_as_sequential(tmp_path: Path) -> None:
    sequential = _writer(tmp_path / "sequential", _samples())
    parallel = _writer(tmp_path / "parallel", _samples())
    with patch("omni.data.subset.download", _stub_download):
        fetch_images(sequential, workers=1)
        fetch_images(parallel, workers=4)

    assert parallel.manifest == sequential.manifest
    assert all(sample["status"] == "complete" for sample in parallel.manifest["samples"])
    for sample in parallel.manifest["samples"]:
        assert (parallel.budget.root / sample["path"]).is_file()
    with pytest.raises(ValueError):
        fetch_images(parallel, workers=0)


def test_checkpoints_publish_completed_samples_to_disk(tmp_path: Path) -> None:
    writer = _writer(tmp_path, _samples()[:4])
    with patch("omni.data.subset.download", _stub_download):
        fetch_images(writer, workers=2, checkpoint_every=2)

    assert writer.path.is_file()
    manifest = json.loads(writer.path.read_text())
    assert len(manifest["samples"]) == 4
    assert all(sample["status"] == "complete" for sample in manifest["samples"])
    assert writer.manifest == manifest
    with pytest.raises(ValueError):
        fetch_images(writer, checkpoint_every=0)


def test_failure_marks_the_sample_missing_and_reraises(tmp_path: Path) -> None:
    def failing_download(
        source: Any, relative: str, budget: Budget, *, attempts: int = 3, verbose: bool = True
    ) -> dict[str, Any]:
        """Fail immediately, standing in for an unreachable source."""
        del source, relative, budget, attempts, verbose
        raise OSError("boom")

    writer = _writer(tmp_path, _samples()[:4])
    with patch("omni.data.subset.download", failing_download), pytest.raises(OSError):
        fetch_images(writer, workers=2)

    assert writer.manifest["samples"][0]["status"] == "missing"
    assert "boom" in writer.manifest["samples"][0]["error"]
