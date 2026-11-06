"""Parallel asset downloads: budget accounting, determinism and checkpointing."""

from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from omni.depth_training.core.storage import Budget
from omni.depth_training.data.subset import SubsetWriter, fetch_images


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


class BudgetTest(unittest.TestCase):
    def test_spend_and_check_stay_consistent_under_concurrency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omni-budget-") as temporary:
            budget = Budget(Path(temporary), 100_000, 10_000_000, 0)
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
            self.assertEqual(budget.transferred, total)
            self.assertEqual(budget.stored, total)
            self.assertEqual(budget.transfer_allowance(), 100_000 - total)
            budget.check(10_000_000 - total)
            budget.check(100_000 - total, network=True)
            with self.assertRaises(ValueError):
                budget.check(10_000_000 - total + 1)
            with self.assertRaises(ValueError):
                budget.check(100_000 - total + 1, network=True)


class FetchImagesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-downloads-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_parallel_fetch_publishes_the_same_manifest_as_sequential(self) -> None:
        sequential = _writer(self.root / "sequential", _samples())
        parallel = _writer(self.root / "parallel", _samples())
        with patch("omni.depth_training.data.subset.download", _stub_download):
            fetch_images(sequential, workers=1)
            fetch_images(parallel, workers=4)

        self.assertEqual(parallel.manifest, sequential.manifest)
        self.assertTrue(all(sample["status"] == "complete" for sample in parallel.manifest["samples"]))
        for sample in parallel.manifest["samples"]:
            self.assertTrue((parallel.budget.root / sample["path"]).is_file())

    def test_checkpoints_publish_completed_samples_to_disk(self) -> None:
        writer = _writer(self.root, _samples()[:4])
        with patch("omni.depth_training.data.subset.download", _stub_download):
            fetch_images(writer, workers=2, checkpoint_every=2)

        self.assertTrue(writer.path.is_file())
        manifest = json.loads(writer.path.read_text())
        self.assertEqual(len(manifest["samples"]), 4)
        self.assertTrue(all(sample["status"] == "complete" for sample in manifest["samples"]))
        self.assertEqual(writer.manifest, manifest)

    def test_failure_marks_the_sample_missing_and_reraises(self) -> None:
        def failing_download(
            source: Any, relative: str, budget: Budget, *, attempts: int = 3, verbose: bool = True
        ) -> dict[str, Any]:
            """Fail immediately, standing in for an unreachable source."""
            del source, relative, budget, attempts, verbose
            raise OSError("boom")

        writer = _writer(self.root, _samples()[:4])
        with patch("omni.depth_training.data.subset.download", failing_download):
            with self.assertRaises(OSError):
                fetch_images(writer, workers=2)

        self.assertEqual(writer.manifest["samples"][0]["status"], "missing")
        self.assertIn("boom", writer.manifest["samples"][0]["error"])

    def test_non_positive_settings_are_rejected(self) -> None:
        writer = _writer(self.root, _samples()[:1])
        with self.assertRaises(ValueError):
            fetch_images(writer, workers=0)
        with self.assertRaises(ValueError):
            fetch_images(writer, checkpoint_every=0)


if __name__ == "__main__":
    unittest.main()
