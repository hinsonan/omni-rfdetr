"""Run artifacts: manifest, retention, resume identity, plots, background worker and end-to-end trainer output."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from factories import ProbeModel, probe_recipe, sample
from test_zero_shot_training import _ProbeModel, _recipe, _sample, _text_bank

from omni.depth.training.train import train_depth
from omni.training.common.artifacts import (
    checkpoint_path,
    prune_checkpoints,
    run_identity,
    start_manifest,
    verify_resume,
    write_json,
)
from omni.training.common.plots import render_plots
from omni.training.common.publish import EpochPublisher
from omni.training.common.worker import TERMINAL, ReportWorker, plan_batch
from omni.zero_shot.training.train import train_zero_shot

CPU = torch.device("cpu")


def _history_row(epoch: int, **extra: object) -> dict[str, object]:
    row: dict[str, object] = {
        "epoch": epoch,
        "train_loss": 1.0 / (epoch + 1),
        "val_loss": 1.1 / (epoch + 1),
        "parts": {"ssi": 0.5 / (epoch + 1)},
        "val_parts": {"ssi": 0.6 / (epoch + 1)},
        "lr": 1e-4,
        "lr_preserve": 5e-6,
        "train_images": 4,
        "train_skipped": 0,
        "val_images": 2,
        "val_skipped": 0,
        "elapsed_seconds": 1.5,
        "improved": epoch == 0,
        "diagnostics": {"abs_rel": 0.1 / (epoch + 1)},
    }
    row.update(extra)
    return row


def _write_run(output: Path, rows: list[dict[str, object]]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    for index in range(len(rows)):
        write_json(output / "jobs" / f"epoch-{index:04d}.json", {"epoch": index, "history_rows": index + 1})


class AtomicJsonTest(unittest.TestCase):
    def test_creates_parents_and_rejects_non_finite_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "value.json"
            write_json(path, {"a": 1})
            self.assertEqual(json.loads(path.read_text()), {"a": 1})
            self.assertFalse(path.with_name("value.json.tmp").exists())
            with self.assertRaises(ValueError):
                write_json(path, {"bad": math.nan})


class RetentionTest(unittest.TestCase):
    def test_keeps_newest_and_protected_epochs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "checkpoints").mkdir()
            for epoch in range(6):
                checkpoint_path(output, epoch).write_bytes(b"x")
            removed = prune_checkpoints(output, keep_last=2, protected={1})
            self.assertEqual(removed, [0, 2, 3])
            remaining = sorted(path.name for path in (output / "checkpoints").iterdir())
            self.assertEqual(remaining, ["epoch-0001.pt", "epoch-0004.pt", "epoch-0005.pt"])

    def test_rejects_zero_retention_and_missing_directory_is_noop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(prune_checkpoints(Path(directory), keep_last=3, protected=()), [])
            with self.assertRaises(ValueError):
                prune_checkpoints(Path(directory), keep_last=0, protected=())

    def test_publisher_rejects_zero_retention(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                EpochPublisher(Path(directory), keep_checkpoints=0, reporter=None)


class IdentityTest(unittest.TestCase):
    def test_epoch_horizon_and_collection_path_do_not_change_identity(self) -> None:
        base = probe_recipe(epochs=2).to_dict()
        extended = probe_recipe(epochs=5).to_dict()
        first = run_identity(
            variant="seg-nano", precision="fp32", recipe=base, provenance={"collection": {"path": "/a", "counts": 3}}
        )
        moved = run_identity(
            variant="seg-nano",
            precision="fp32",
            recipe=extended,
            provenance={"collection": {"path": "/b", "counts": 3}},
        )
        self.assertEqual(first, moved)

    def test_precision_or_counts_change_identity(self) -> None:
        recipe = probe_recipe().to_dict()
        base = run_identity(variant="seg-nano", precision="fp32", recipe=recipe, provenance=None)
        other_precision = run_identity(variant="seg-nano", precision="fp16", recipe=recipe, provenance=None)
        other_counts = run_identity(
            variant="seg-nano", precision="fp32", recipe=recipe, provenance={"collection": {"counts": {"train": 9}}}
        )
        self.assertNotEqual(base, other_precision)
        self.assertNotEqual(base, other_counts)

    def test_resume_refuses_mismatch_and_records_explicit_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            output.mkdir()
            recipe = probe_recipe().to_dict()
            recorded = run_identity(variant="seg-nano", precision="fp32", recipe=recipe, provenance=None)
            start_manifest(output, identity=recorded, environment={"python": "test"})
            changed = dict(recorded, precision="fp16")
            with self.assertRaisesRegex(ValueError, "precision"):
                verify_resume(output, changed, allow_mismatch=False)
            verify_resume(output, recorded, allow_mismatch=False)
            verify_resume(output, changed, allow_mismatch=True)
            manifest = json.loads((output / "run.json").read_text())
            self.assertEqual(len(manifest["resume_overrides"]), 1)
            self.assertEqual(manifest["resume_overrides"][0]["differences"]["precision"]["requested"], "fp16")

    def test_resume_requires_a_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "run.json is missing"):
                verify_resume(Path(directory), {}, allow_mismatch=False)


class BatchPlanTest(unittest.TestCase):
    def test_newest_renders_and_older_are_superseded(self) -> None:
        self.assertEqual(plan_batch([]), (None, []))
        self.assertEqual(plan_batch([3]), (3, []))
        self.assertEqual(plan_batch([1, 4, 2, 4]), (4, [1, 2]))


class PlotTest(unittest.TestCase):
    def test_no_history_renders_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(render_plots(Path(directory)), [])

    def test_depth_rows_render_loss_parts_rates_supervision_and_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows = [_history_row(epoch) for epoch in range(3)]
            (output / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            names = {path.name for path in render_plots(output)}
            self.assertTrue({"loss.png", "loss_parts.png", "learning_rate.png", "supervision.png"} <= names)
            self.assertTrue({"timing.png", "diagnostics.png"} <= names)
            self.assertNotIn("memory.png", names)
            self.assertNotIn("metric.png", names)
            self.assertFalse(list((output / "plots").glob(".*.tmp.png")))

    def test_gpu_memory_and_zero_shot_metric_render_only_when_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows = [
                {"epoch": epoch, "train_loss": 1.0, "val_map50": 0.1 * epoch, "seconds": 2.0,
                 "peak_gpu_allocated_mb": 1000.0 + epoch, "peak_gpu_reserved_mb": 1200.0}
                for epoch in range(2)
            ]
            (output / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            names = {path.name for path in render_plots(output)}
            self.assertTrue({"metric.png", "timing.png", "memory.png"} <= names)
            self.assertNotIn("diagnostics.png", names)


class WorkerTest(unittest.TestCase):
    def test_worker_renders_every_committed_epoch_or_supersedes_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            rows = [_history_row(epoch) for epoch in range(4)]
            _write_run(output, rows)
            worker = ReportWorker(output)
            worker.start()
            for epoch in range(4):
                worker.submit(epoch)
            statuses = worker.close(timeout=120)
            self.assertEqual(sorted(statuses), [0, 1, 2, 3])
            self.assertTrue(set(statuses.values()) <= TERMINAL)
            self.assertEqual(statuses[3], "done")
            self.assertTrue((output / "plots" / "loss.png").is_file())

    def test_render_failure_is_recorded_and_worker_keeps_running(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            output.mkdir()
            (output / "history.jsonl").write_text("{not json\n")
            write_json(output / "jobs" / "epoch-0000.json", {"epoch": 0})
            worker = ReportWorker(output)
            worker.start()
            worker.submit(0)
            statuses = worker.close(timeout=120)
            self.assertEqual(statuses, {0: "failed"})
            failure = json.loads((output / "reports" / "epoch-0000" / "status.json").read_text())
            self.assertIn("JSONDecodeError", failure["reason"])

    def test_unfinished_jobs_are_picked_up_after_a_restart(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            _write_run(output, [_history_row(0), _history_row(1)])
            write_json(output / "reports" / "epoch-0000" / "status.json", {"epoch": 0, "status": "done"})
            worker = ReportWorker(output)
            worker.start()
            statuses = worker.close(timeout=120)
            self.assertEqual(statuses, {0: "done", 1: "done"})


class TrainerArtifactTest(unittest.TestCase):
    def test_run_writes_manifest_snapshots_retention_plots_and_full_resume_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            train_depth(
                ProbeModel(),
                [sample(index) for index in range(4)],
                [sample(index) for index in range(2)],
                probe_recipe(epochs=4, patience=10),
                output,
                device=CPU,
                keep_checkpoints=2,
                provenance={"collection": {"counts": {"train": 4}}, "variant": "seg-nano"},
            )
            manifest = json.loads((output / "run.json").read_text())
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["final_epoch"], 3)
            self.assertEqual(len(manifest["identity_sha256"]), 64)
            self.assertIn("torch", manifest["environment"])

            kept = sorted(path.name for path in (output / "checkpoints").iterdir())
            rows = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
            best = max(row["epoch"] for row in rows if row["improved"])
            self.assertEqual(kept, sorted({f"epoch-{e:04d}.pt" for e in {2, 3, best}}))

            self.assertEqual(len(list((output / "jobs").glob("epoch-*.json"))), 4)
            self.assertEqual(json.loads((output / "jobs" / "final.json").read_text())["status"], "completed")
            statuses = {
                json.loads(path.read_text())["epoch"]: json.loads(path.read_text())["status"]
                for path in (output / "reports").glob("epoch-*/status.json")
            }
            self.assertEqual(sorted(statuses), [0, 1, 2, 3])
            self.assertEqual(statuses[3], "done")
            self.assertTrue((output / "plots" / "loss.png").is_file())

            state = torch.load(output / "training_state.pt", map_location="cpu", weights_only=True)
            self.assertIn("numpy_rng", state)
            self.assertIn("cuda_rng", state)
            self.assertIn("scaler", state)

    def test_zero_shot_run_writes_the_same_artifact_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            data = [_sample(0), _sample(1)]
            train_zero_shot(
                _ProbeModel(), data, data, _text_bank(("cat", "dog")), _recipe(batch_size=1, epochs=2),
                output, device=CPU, keep_checkpoints=1,
            )
            self.assertEqual(json.loads((output / "run.json").read_text())["status"], "completed")
            self.assertTrue((output / "detection_head.pt").is_file())
            self.assertEqual(len(list((output / "checkpoints").glob("epoch-*.pt"))), 2)
            self.assertEqual(len(list((output / "jobs").glob("epoch-*.json"))), 2)
            self.assertTrue((output / "plots" / "metric.png").is_file())

    def test_no_report_runs_without_a_worker(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            train_depth(
                ProbeModel(),
                [sample(index) for index in range(4)],
                [sample(index) for index in range(2)],
                probe_recipe(epochs=1),
                output,
                device=CPU,
                report=False,
            )
            self.assertFalse((output / "plots").exists())
            self.assertFalse((output / "reports").exists())
            self.assertEqual(json.loads((output / "run.json").read_text())["status"], "completed")

    def test_resume_with_changed_identity_is_refused_then_allowed_with_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            model = ProbeModel()
            train_rows = [sample(index) for index in range(4)]
            val_rows = [sample(index) for index in range(2)]
            train_depth(
                model, train_rows, val_rows, probe_recipe(epochs=1), output, device=CPU, report=False,
                provenance={"collection": {"counts": {"train": 4}}},
            )
            changed = {"collection": {"counts": {"train": 99}}}
            with self.assertRaisesRegex(ValueError, "collection_sha256"):
                train_depth(
                    model, train_rows, val_rows, probe_recipe(epochs=2), output, device=CPU,
                    resume=output, report=False, provenance=changed,
                )
            train_depth(
                model, train_rows, val_rows, probe_recipe(epochs=2), output, device=CPU,
                resume=output, report=False, provenance=changed, allow_mismatch=True,
            )
            manifest = json.loads((output / "run.json").read_text())
            self.assertEqual(len(manifest["resume_overrides"]), 1)
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["final_epoch"], 1)

if __name__ == "__main__":
    unittest.main()
