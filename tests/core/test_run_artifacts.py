"""Run artifacts: manifest, retention, resume identity, plots, background worker and end-to-end trainer output."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from factories import (
    ProbeModel,
    ZeroShotProbeModel,
    probe_recipe,
    sample,
    zero_shot_recipe,
    zero_shot_sample,
    zero_shot_text_bank,
)

from omni.core.artifacts import (
    checkpoint_path,
    command_state,
    digest,
    prune_checkpoints,
    run_identity,
    start_manifest,
    state_checkpoint_path,
    top_best_epochs,
    verify_resume,
    write_json,
)
from omni.core.paths import resolve_run_output
from omni.core.plots import render_plots
from omni.core.publish import EpochPublisher
from omni.core.worker import TERMINAL, ReportWorker, plan_batch
from omni.depth.training.train import train_depth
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
                checkpoint_path(output, epoch).parent.mkdir(parents=True, exist_ok=True)
                checkpoint_path(output, epoch).write_bytes(b"x")
                state_checkpoint_path(output, epoch).write_bytes(b"s")
            removed = prune_checkpoints(output, keep_last=2, protected={1})
            self.assertEqual(removed, [0, 2, 3])
            remaining = sorted(
                [path.name for path in (output / "checkpoints").glob("epoch-*/epoch-*.pt")]
                + [path.name for path in (output / "checkpoints").glob("epoch-*/state-*.pt")]
            )
            self.assertEqual(
                remaining,
                [
                    "epoch-0001.pt",
                    "epoch-0004.pt",
                    "epoch-0005.pt",
                    "state-0001.pt",
                    "state-0004.pt",
                    "state-0005.pt",
                ],
            )

    def test_prune_also_removes_flat_top_level_leftovers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "checkpoints").mkdir()
            for epoch in range(4):
                # Intermediate flat layout: per-epoch files at the run top level.
                (output / f"epoch-{epoch:04d}.pt").write_bytes(b"flat")
                (output / f"state-{epoch:04d}.pt").write_bytes(b"flat")
                checkpoint_path(output, epoch).parent.mkdir(parents=True, exist_ok=True)
                checkpoint_path(output, epoch).write_bytes(b"x")
                state_checkpoint_path(output, epoch).write_bytes(b"s")
            removed = prune_checkpoints(output, keep_last=2, protected=set())
            self.assertEqual(removed, [0, 1])
            self.assertEqual(
                sorted(path.name for path in (output / "checkpoints").glob("epoch-*") if path.is_dir()),
                ["epoch-0002", "epoch-0003"],
            )
            self.assertEqual(
                sorted(path.name for path in output.glob("epoch-*.pt")), ["epoch-0002.pt", "epoch-0003.pt"]
            )

    def test_top_best_epochs_selects_best_five_for_min_and_max_metrics(self) -> None:
        rows = [
            {"epoch": 0, "monitored_loss": 0.9, "val_map50": 0.1},
            {"epoch": 1, "monitored_loss": 0.4, "val_map50": 0.6},
            {"epoch": 2, "monitored_loss": 0.8, "val_map50": 0.2},
            {"epoch": 3, "monitored_loss": 0.2, "val_map50": 0.8},
            {"epoch": 4, "monitored_loss": 0.5, "val_map50": 0.5},
            {"epoch": 5, "monitored_loss": 0.7, "val_map50": 0.3},
            {"epoch": 6, "monitored_loss": 0.1, "val_map50": 0.9},
            {"epoch": 7, "monitored_loss": 0.3, "val_map50": 0.7},
        ]
        self.assertEqual(top_best_epochs(rows, keep_best=5, metric="monitored_loss"), {6, 3, 7, 1, 4})
        self.assertEqual(
            top_best_epochs(rows, keep_best=5, metric="val_map50", higher_is_better=True), {6, 3, 7, 1, 4}
        )

    def test_rejects_zero_retention_and_missing_directory_is_noop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(prune_checkpoints(Path(directory), keep_last=3, protected=()), [])
            with self.assertRaises(ValueError):
                prune_checkpoints(Path(directory), keep_last=0, protected=())

    def test_publisher_rejects_zero_retention(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                EpochPublisher(Path(directory), keep_checkpoints=0, reporter=None)


class CommandRecordTest(unittest.TestCase):
    def test_command_line_is_replayable_and_keeps_argv(self) -> None:
        record = command_state(["omni", "train", "depth", "--images", "/data/my frames"], cwd=Path("/tmp"))
        self.assertEqual(record["argv"][3:], ["--images", "/data/my frames"])
        self.assertIn("'/data/my frames'", record["line"])
        self.assertEqual(record["cwd"], "/tmp")

    def test_module_entry_point_is_rewritten_for_replay(self) -> None:
        record = command_state(["/repo/src/omni/__main__.py", "train", "depth"])
        self.assertEqual(record["argv"], ["python", "-m", "omni", "train", "depth"])

    def test_manifest_records_command_and_resolved_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            output.mkdir()
            start_manifest(
                output,
                identity={"variant": "seg-nano"},
                environment={"python": "test"},
                arguments={"epochs": 2, "output": Path(directory) / "run", "images": None},
                command=command_state(["omni", "train", "depth", "--images", "/data"]),
            )
            manifest = json.loads((output / "run.json").read_text())
            self.assertEqual(manifest["command"]["argv"][:3], ["omni", "train", "depth"])
            self.assertEqual(manifest["command"]["line"].split()[0], "omni")
            self.assertEqual(manifest["arguments"]["epochs"], 2)
            self.assertIsInstance(manifest["arguments"]["output"], str)
            self.assertIsNone(manifest["arguments"]["images"])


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

    def test_resume_mutable_recipe_fields_do_not_change_identity(self) -> None:
        base = probe_recipe(epochs=3, patience=4, selection_metric="val_abs_rel").to_dict()
        changed = probe_recipe(epochs=8, patience=1, selection_metric="val_delta1").to_dict()
        first = run_identity(variant="seg-nano", precision="fp32", recipe=base, provenance=None)
        second = run_identity(variant="seg-nano", precision="fp32", recipe=changed, provenance=None)
        self.assertEqual(first, second)

        for field, value in (("lr", 0.02), ("gradient_weight", 3.0)):
            altered = probe_recipe(epochs=3, patience=4, selection_metric="val_abs_rel").replace(**{field: value})
            identity = run_identity(
                variant="seg-nano", precision="fp32", recipe=altered.to_dict(), provenance=None
            )
            with self.subTest(field=field):
                self.assertNotEqual(first, identity)

    def test_precision_or_counts_change_identity(self) -> None:
        recipe = probe_recipe().to_dict()
        base = run_identity(variant="seg-nano", precision="fp32", recipe=recipe, provenance=None)
        other_precision = run_identity(variant="seg-nano", precision="fp16", recipe=recipe, provenance=None)
        other_counts = run_identity(
            variant="seg-nano", precision="fp32", recipe=recipe, provenance={"collection": {"counts": {"train": 9}}}
        )
        self.assertNotEqual(base, other_precision)
        self.assertNotEqual(base, other_counts)

    def test_legacy_resume_upgrades_only_a_matching_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            original = probe_recipe(epochs=3, patience=4, selection_metric="val_abs_rel").to_dict()
            changed = probe_recipe(epochs=8, patience=1, selection_metric="val_loss")
            identity = run_identity(variant="seg-nano", precision="fp32", recipe=changed.to_dict(), provenance=None)
            legacy = {**identity, "recipe_sha256": digest({k: v for k, v in original.items() if k != "epochs"})}
            start_manifest(output, identity=legacy, environment={})

            different_recipe = run_identity(
                variant="seg-nano", precision="fp32", recipe=changed.replace(lr=0.02).to_dict(), provenance=None
            )
            with self.assertRaisesRegex(ValueError, "recipe_sha256"):
                verify_resume(output, different_recipe, allow_mismatch=False, saved_recipe=original)
            with self.assertRaisesRegex(ValueError, "precision"):
                verify_resume(output, dict(identity, precision="fp16"), allow_mismatch=False, saved_recipe=original)
            self.assertEqual(json.loads((output / "run.json").read_text())["identity"], legacy)

            verify_resume(output, identity, allow_mismatch=False, saved_recipe=original)
            manifest = json.loads((output / "run.json").read_text())
            self.assertEqual(manifest["identity"], identity)
            self.assertEqual(manifest["identity_sha256"], digest(identity))
            self.assertEqual(manifest["resume_overrides"], [])
            verify_resume(output, identity, allow_mismatch=False, saved_recipe=changed.to_dict())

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
                keep_best=1,
                provenance={"collection": {"counts": {"train": 4}}, "variant": "seg-nano"},
                arguments={"epochs": 4, "output": output, "images": None},
            )
            manifest = json.loads((output / "run.json").read_text())
            self.assertEqual(manifest["status"], "completed")
            self.assertIn("line", manifest["command"])
            self.assertEqual(manifest["arguments"]["epochs"], 4)
            self.assertEqual(manifest["arguments"]["output"], str(output))
            self.assertIsNone(manifest["arguments"]["images"])
            self.assertEqual(manifest["final_epoch"], 3)
            self.assertEqual(len(manifest["identity_sha256"]), 64)
            self.assertIn("torch", manifest["environment"])

            kept = sorted(
                [path.name for path in (output / "checkpoints").glob("epoch-*/epoch-*.pt")]
                + [path.name for path in (output / "checkpoints").glob("epoch-*/state-*.pt")]
            )
            self.assertTrue((output / "checkpoints").is_dir())
            rows = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
            best = max(row["epoch"] for row in rows if row["improved"])
            expected_epochs = sorted({2, 3, best})
            self.assertEqual(
                kept,
                sorted(
                    [f"epoch-{e:04d}.pt" for e in expected_epochs]
                    + [f"state-{e:04d}.pt" for e in expected_epochs]
                ),
            )

            self.assertEqual(len(list((output / "jobs").glob("epoch-*.json"))), 4)
            job0 = json.loads((output / "jobs" / "epoch-0000.json").read_text())
            self.assertEqual(job0["checkpoint"], "checkpoints/epoch-0000/epoch-0000.pt")
            self.assertEqual(json.loads((output / "jobs" / "final.json").read_text())["status"], "completed")
            statuses = {
                json.loads(path.read_text())["epoch"]: json.loads(path.read_text())["status"]
                for path in (output / "reports").glob("epoch-*/status.json")
            }
            self.assertEqual(sorted(statuses), [0, 1, 2, 3])
            self.assertEqual(statuses[3], "done")
            self.assertTrue((output / "plots" / "loss.png").is_file())

            state = torch.load(
                output / "checkpoints" / "training_state.pt", map_location="cpu", weights_only=True
            )
            self.assertIn("numpy_rng", state)
            self.assertIn("cuda_rng", state)
            self.assertIn("scaler", state)

    def test_zero_shot_run_writes_the_same_artifact_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            data = [zero_shot_sample(0), zero_shot_sample(1)]
            train_zero_shot(
                ZeroShotProbeModel(), data, data, zero_shot_text_bank(("cat", "dog")),
                zero_shot_recipe(batch_size=1, epochs=2),
                output, device=CPU, keep_checkpoints=1,
            )
            self.assertEqual(json.loads((output / "run.json").read_text())["status"], "completed")
            self.assertTrue((output / "checkpoints" / "best_model" / "best_model.pt").is_file())
            self.assertTrue((output / "checkpoints" / "best_model" / "detection_head.pt").is_file())
            self.assertEqual(len(list((output / "checkpoints").glob("epoch-*/detection_head.pt"))), 2)
            self.assertEqual(len(list((output / "checkpoints").glob("epoch-*/epoch-*.pt"))), 2)
            self.assertTrue((output / "checkpoints").is_dir())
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

    def test_stores_best_five_checkpoints_and_supports_rollback_restart(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            model = ProbeModel()
            train_rows = [sample(index) for index in range(4)]
            val_rows = [sample(index) for index in range(2)]
            result = train_depth(
                model,
                train_rows,
                val_rows,
                probe_recipe(epochs=7, patience=10),
                output,
                device=CPU,
                keep_checkpoints=1,
                keep_best=5,
                report=False,
            )
            rows = result["history"]
            expected_best_5 = top_best_epochs(rows, keep_best=5, metric="monitored_loss")
            self.assertEqual(len(expected_best_5), 5)
            kept_epochs = {
                int(path.parent.name.split("-")[1])
                for path in (output / "checkpoints").glob("epoch-*/epoch-*.pt")
            }
            kept_states = {
                int(path.parent.name.split("-")[1])
                for path in (output / "checkpoints").glob("epoch-*/state-*.pt")
            }
            self.assertTrue(expected_best_5 <= kept_epochs)
            self.assertEqual(kept_epochs, kept_states)
            self.assertIn(6, kept_epochs)  # Newest periodic checkpoint is also kept.

            # Roll back to an earlier kept checkpoint (e.g. epoch 2 if kept, else earliest kept < 6).
            rollback_epoch = min(kept_epochs)
            self.assertLess(rollback_epoch, 6)
            rollback_ckpt = checkpoint_path(output, rollback_epoch)
            self.assertEqual(resolve_run_output(None, rollback_ckpt), output)
            self.assertEqual(resolve_run_output(output, state_checkpoint_path(output, rollback_epoch)), output)

            restarted = train_depth(
                ProbeModel(),
                train_rows,
                val_rows,
                probe_recipe(epochs=7, patience=10),
                output,
                device=CPU,
                resume=rollback_ckpt,
                keep_checkpoints=1,
                report=False,
            )
            self.assertEqual(len(restarted["history"]), 7)
            self.assertEqual([row["epoch"] for row in restarted["history"]], list(range(7)))
            self.assertEqual(json.loads((output / "run.json").read_text())["status"], "completed")

    def test_zero_shot_rollback_restores_head_and_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            data = [zero_shot_sample(0), zero_shot_sample(1)]
            bank = zero_shot_text_bank(("cat", "dog"))
            train_zero_shot(
                ZeroShotProbeModel(),
                data,
                data,
                bank,
                zero_shot_recipe(batch_size=1, epochs=4, patience=10),
                output,
                device=CPU,
                keep_checkpoints=1,
                keep_best=5,
                report=False,
            )
            rollback_state = state_checkpoint_path(output, 1)
            self.assertTrue(rollback_state.is_file())
            restarted = train_zero_shot(
                ZeroShotProbeModel(),
                data,
                data,
                bank,
                zero_shot_recipe(batch_size=1, epochs=4, patience=10),
                output,
                device=CPU,
                resume=rollback_state,
                keep_checkpoints=1,
                report=False,
            )
            self.assertEqual([row["epoch"] for row in restarted["history"]], [0, 1, 2, 3])
            self.assertEqual(json.loads((output / "run.json").read_text())["status"], "completed")

if __name__ == "__main__":
    unittest.main()
