"""Run artifacts: manifest, retention, resume identity, plots, background worker and end-to-end trainer output."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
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


def _leftover_temporaries(path: Path) -> list[Path]:
    """List temporary siblings left behind for an atomically written target.

    Args:
        path: Final target path whose temporaries are searched for.

    Returns:
        Sibling files named ``<name>.<pid>.<tid>.<hex>.tmp`` that still exist.
    """
    return list(path.parent.glob(f"{path.name}.*.tmp"))


def _write_history(output: Path, rows: list[dict[str, object]]) -> None:
    """Write ``history.jsonl`` with one JSON object per row.

    Args:
        output: Run directory, created when missing.
        rows: History rows to serialize in order.
    """
    output.mkdir(parents=True, exist_ok=True)
    (output / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def _write_run(output: Path, rows: list[dict[str, object]]) -> None:
    """Write a history plus one job file per row, as a finished training run would.

    Args:
        output: Run directory to populate.
        rows: History rows; one ``jobs/epoch-NNNN.json`` is written for each.
    """
    _write_history(output, rows)
    for index in range(len(rows)):
        write_json(output / "jobs" / f"epoch-{index:04d}.json", {"epoch": index, "history_rows": index + 1})


def _seed_checkpoints(output: Path, epochs: range) -> None:
    """Write a model file and a training-state file for each epoch.

    Args:
        output: Run directory whose ``checkpoints/`` tree is populated.
        epochs: Epoch numbers to write.
    """
    for epoch in epochs:
        checkpoint_path(output, epoch).parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path(output, epoch).write_bytes(b"x")
        state_checkpoint_path(output, epoch).write_bytes(b"s")


def _kept_names(output: Path) -> list[str]:
    """List the epoch and state checkpoint file names still kept.

    Args:
        output: Run directory holding ``checkpoints/``.

    Returns:
        Sorted file names of kept model and training-state checkpoints.
    """
    checkpoints = output / "checkpoints"
    return sorted(
        [path.name for path in checkpoints.glob("epoch-*/epoch-*.pt")]
        + [path.name for path in checkpoints.glob("epoch-*/state-*.pt")]
    )


def _rows(count: int) -> list[dict[str, Any]]:
    """Return ``count`` synthetic depth samples.

    Args:
        count: Number of samples to build.

    Returns:
        Samples accepted by the probe depth trainer.
    """
    return [sample(index) for index in range(count)]


def _identity(recipe: dict[str, Any], *, precision: str = "fp32", provenance: dict[str, Any] | None = None) -> dict:
    """Compute the seg-nano run identity for a recipe.

    Args:
        recipe: Serialized recipe to fingerprint.
        precision: Numeric precision recorded in the identity.
        provenance: Optional provenance block folded into the identity.

    Returns:
        The identity dictionary produced by ``run_identity``.
    """
    return run_identity(variant="seg-nano", precision=precision, recipe=recipe, provenance=provenance)


def _read_manifest(output: Path) -> dict[str, Any]:
    """Load the ``run.json`` manifest of a run directory.

    Args:
        output: Run directory.

    Returns:
        The parsed manifest.
    """
    return json.loads((output / "run.json").read_text())


def test_write_json_creates_parents_and_leaves_no_temporary(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "value.json"
    write_json(path, {"a": 1})
    assert json.loads(path.read_text()) == {"a": 1}
    assert _leftover_temporaries(path) == []
    with pytest.raises(ValueError):
        write_json(path, {"bad": math.nan})
    assert _leftover_temporaries(path) == []


def test_prune_keeps_newest_and_protected_epochs(tmp_path: Path) -> None:
    _seed_checkpoints(tmp_path, range(6))
    removed = prune_checkpoints(tmp_path, keep_last=2, protected={1})
    assert removed == [0, 2, 3]
    assert _kept_names(tmp_path) == [
        "epoch-0001.pt",
        "epoch-0004.pt",
        "epoch-0005.pt",
        "state-0001.pt",
        "state-0004.pt",
        "state-0005.pt",
    ]


def test_prune_also_removes_flat_top_level_leftovers(tmp_path: Path) -> None:
    for epoch in range(4):
        # Intermediate flat layout: per-epoch files at the run top level.
        (tmp_path / f"epoch-{epoch:04d}.pt").write_bytes(b"flat")
        (tmp_path / f"state-{epoch:04d}.pt").write_bytes(b"flat")
    _seed_checkpoints(tmp_path, range(4))
    removed = prune_checkpoints(tmp_path, keep_last=2, protected=set())
    assert removed == [0, 1]
    assert sorted(path.name for path in (tmp_path / "checkpoints").glob("epoch-*") if path.is_dir()) == [
        "epoch-0002",
        "epoch-0003",
    ]
    assert sorted(path.name for path in tmp_path.glob("epoch-*.pt")) == ["epoch-0002.pt", "epoch-0003.pt"]


def test_empty_history_renders_no_plots(tmp_path: Path) -> None:
    assert render_plots(tmp_path) == []


def test_top_best_epochs_selects_best_five_for_min_and_max_metrics() -> None:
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
    assert top_best_epochs(rows, keep_best=5, metric="monitored_loss") == {6, 3, 7, 1, 4}
    assert top_best_epochs(rows, keep_best=5, metric="val_map50", higher_is_better=True) == {6, 3, 7, 1, 4}


def test_prune_rejects_zero_retention_and_missing_directory_is_noop(tmp_path: Path) -> None:
    assert prune_checkpoints(tmp_path, keep_last=3, protected=()) == []
    with pytest.raises(ValueError):
        prune_checkpoints(tmp_path, keep_last=0, protected=())


def test_publisher_rejects_zero_retention(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        EpochPublisher(tmp_path, keep_checkpoints=0, reporter=None)


def test_command_line_is_replayable_and_keeps_argv() -> None:
    record = command_state(["omni", "train", "depth", "--images", "/data/my frames"], cwd=Path("/tmp"))
    assert record["argv"][3:] == ["--images", "/data/my frames"]
    assert "'/data/my frames'" in record["line"]
    assert record["cwd"] == "/tmp"


def test_module_entry_point_is_rewritten_for_replay() -> None:
    record = command_state(["/repo/src/omni/__main__.py", "train", "depth"])
    assert record["argv"] == ["python", "-m", "omni", "train", "depth"]


def test_resume_mutable_recipe_fields_do_not_change_identity() -> None:
    base = probe_recipe(epochs=3, patience=4, selection_metric="val_abs_rel").to_dict()
    changed = probe_recipe(epochs=8, patience=1, selection_metric="val_delta1").to_dict()
    first = _identity(base)
    assert first == _identity(changed)
    with_path = _identity(base, provenance={"collection": {"path": "/a", "counts": 3}})
    moved = _identity(base, provenance={"collection": {"path": "/b", "counts": 3}})
    assert with_path == moved


@pytest.mark.parametrize(("field", "value"), [("lr", 0.02), ("gradient_weight", 3.0)])
def test_resume_recipe_content_fields_change_identity(field: str, value: float) -> None:
    base = probe_recipe(epochs=3, patience=4, selection_metric="val_abs_rel")
    altered = base.replace(**{field: value})
    assert _identity(base.to_dict()) != _identity(altered.to_dict())


def test_precision_or_counts_change_identity() -> None:
    recipe = probe_recipe().to_dict()
    base = _identity(recipe)
    assert base != _identity(recipe, precision="fp16")
    assert base != _identity(recipe, provenance={"collection": {"counts": {"train": 9}}})


def test_legacy_resume_upgrades_only_a_matching_recipe(tmp_path: Path) -> None:
    original = probe_recipe(epochs=3, patience=4, selection_metric="val_abs_rel").to_dict()
    changed = probe_recipe(epochs=8, patience=1, selection_metric="val_loss")
    identity = _identity(changed.to_dict())
    legacy = {**identity, "recipe_sha256": digest({k: v for k, v in original.items() if k != "epochs"})}
    start_manifest(tmp_path, identity=legacy, environment={})

    different_recipe = _identity(changed.replace(lr=0.02).to_dict())
    with pytest.raises(ValueError, match="recipe_sha256"):
        verify_resume(tmp_path, different_recipe, allow_mismatch=False, saved_recipe=original)
    with pytest.raises(ValueError, match="precision"):
        verify_resume(tmp_path, dict(identity, precision="fp16"), allow_mismatch=False, saved_recipe=original)
    assert _read_manifest(tmp_path)["identity"] == legacy

    verify_resume(tmp_path, identity, allow_mismatch=False, saved_recipe=original)
    manifest = _read_manifest(tmp_path)
    assert manifest["identity"] == identity
    assert manifest["identity_sha256"] == digest(identity)
    assert manifest["resume_overrides"] == []
    verify_resume(tmp_path, identity, allow_mismatch=False, saved_recipe=changed.to_dict())


def test_resume_refuses_mismatch_and_records_explicit_override(tmp_path: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    recorded = _identity(probe_recipe().to_dict())
    start_manifest(output, identity=recorded, environment={"python": "test"})
    changed = dict(recorded, precision="fp16")
    with pytest.raises(ValueError, match="precision"):
        verify_resume(output, changed, allow_mismatch=False)
    verify_resume(output, recorded, allow_mismatch=False)
    verify_resume(output, changed, allow_mismatch=True)
    overrides = _read_manifest(output)["resume_overrides"]
    assert len(overrides) == 1
    assert overrides[0]["differences"]["precision"]["requested"] == "fp16"


def test_resume_requires_a_manifest(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run.json is missing"):
        verify_resume(tmp_path, {}, allow_mismatch=False)


def test_batch_plan_renders_newest_and_supersedes_older() -> None:
    assert plan_batch([]) == (None, [])
    assert plan_batch([3]) == (3, [])
    assert plan_batch([1, 4, 2, 4]) == (4, [1, 2])


def test_depth_rows_render_loss_parts_rates_supervision_and_diagnostics(tmp_path: Path) -> None:
    _write_history(tmp_path, [_history_row(epoch) for epoch in range(3)])
    names = {path.name for path in render_plots(tmp_path)}
    assert {"loss.png", "loss_parts.png", "learning_rate.png", "supervision.png"} <= names
    assert {"timing.png", "diagnostics.png", "validation_metrics.png"} <= names
    assert (tmp_path / "validation" / "epoch-0000" / "metrics.png").is_file()
    assert "memory.png" not in names
    assert "metric.png" not in names
    for name in names:
        assert _leftover_temporaries(tmp_path / "plots" / name) == []


def test_gpu_memory_and_zero_shot_metric_render_only_when_recorded(tmp_path: Path) -> None:
    rows = [
        {
            "epoch": epoch,
            "train_loss": 1.0 - 0.1 * epoch,
            "val_loss": 1.2 - 0.1 * epoch,
            "val_map50": 0.1 * (epoch + 1),
            "val_map50_95": 0.06 * (epoch + 1),
            "val_ap75": 0.05 * (epoch + 1),
            "val_apc": 0.04 * (epoch + 1),
            "val_apf": 0.08 * (epoch + 1),
            "lr": 1e-3,
            "ema_temperature": 14.0 + epoch,
            "ema_logit_bias": -4.6 + 0.1 * epoch,
            "train_match_rate": 0.7 + 0.05 * epoch,
            "val_match_rate": 0.65 + 0.05 * epoch,
            "unmatched_gt": 20 - epoch,
            "val_unmatched_gt": 10 - epoch,
            "improved": True,
            "seconds": 2.0,
            "peak_gpu_allocated_mb": 1000.0 + epoch,
            "peak_gpu_reserved_mb": 1200.0,
        }
        for epoch in range(2)
    ]
    _write_history(tmp_path, rows)
    names = {path.name for path in render_plots(tmp_path)}
    assert {
        "loss.png",
        "metric.png",
        "lvis_base_ap.png",
        "calibration.png",
        "matching.png",
        "learning_rate.png",
        "timing.png",
        "memory.png",
    } <= names
    assert "diagnostics.png" not in names
    assert "validation_metrics.png" not in names
    assert not (tmp_path / "validation").exists()


def test_worker_renders_every_committed_epoch_or_supersedes_it(tmp_path: Path) -> None:
    output = tmp_path / "run"
    _write_run(output, [_history_row(epoch) for epoch in range(4)])
    worker = ReportWorker(output)
    worker.start()
    for epoch in range(4):
        worker.submit(epoch)
    statuses = worker.close(timeout=120)
    assert sorted(statuses) == [0, 1, 2, 3]
    assert set(statuses.values()) <= TERMINAL
    assert statuses[3] == "done"
    assert (output / "plots" / "loss.png").is_file()


def test_render_failure_is_recorded_and_worker_keeps_running(tmp_path: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    (output / "history.jsonl").write_text("{not json\n")
    write_json(output / "jobs" / "epoch-0000.json", {"epoch": 0})
    worker = ReportWorker(output)
    worker.start()
    worker.submit(0)
    assert worker.close(timeout=120) == {0: "failed"}
    failure = json.loads((output / "reports" / "epoch-0000" / "status.json").read_text())
    assert "JSONDecodeError" in failure["reason"]


def test_unfinished_jobs_are_picked_up_after_a_restart(tmp_path: Path) -> None:
    output = tmp_path / "run"
    _write_run(output, [_history_row(0), _history_row(1)])
    write_json(output / "reports" / "epoch-0000" / "status.json", {"epoch": 0, "status": "done"})
    worker = ReportWorker(output)
    worker.start()
    assert worker.close(timeout=120) == {0: "done", 1: "done"}


def test_run_writes_manifest_snapshots_retention_plots_and_full_resume_state(tmp_path: Path) -> None:
    output = tmp_path / "run"
    with patch.object(sys, "argv", ["omni", "train", "depth", "--images", "/data"]):
        train_depth(
            ProbeModel(),
            _rows(4),
            _rows(2),
            probe_recipe(epochs=4, patience=10),
            output,
            device=CPU,
            keep_checkpoints=2,
            keep_best=1,
            provenance={"collection": {"counts": {"train": 4}}, "variant": "seg-nano"},
            arguments={"epochs": 4, "output": output, "images": None},
        )
    manifest = _read_manifest(output)
    assert manifest["status"] == "completed"
    assert "line" in manifest["command"]
    assert manifest["command"]["argv"][:3] == ["omni", "train", "depth"]
    assert manifest["arguments"]["epochs"] == 4
    assert manifest["arguments"]["output"] == str(output)
    assert manifest["arguments"]["images"] is None
    assert manifest["final_epoch"] == 3
    assert len(manifest["identity_sha256"]) == 64
    assert "torch" in manifest["environment"]

    rows = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
    best = max(row["epoch"] for row in rows if row["improved"])
    expected_epochs = sorted({2, 3, best})
    assert (output / "checkpoints").is_dir()
    assert _kept_names(output) == sorted(
        [f"epoch-{e:04d}.pt" for e in expected_epochs] + [f"state-{e:04d}.pt" for e in expected_epochs]
    )

    assert len(list((output / "jobs").glob("epoch-*.json"))) == 4
    job0 = json.loads((output / "jobs" / "epoch-0000.json").read_text())
    assert job0["checkpoint"] == "checkpoints/epoch-0000/epoch-0000.pt"
    assert json.loads((output / "jobs" / "final.json").read_text())["status"] == "completed"
    statuses = {
        json.loads(path.read_text())["epoch"]: json.loads(path.read_text())["status"]
        for path in (output / "reports").glob("epoch-*/status.json")
    }
    assert sorted(statuses) == [0, 1, 2, 3]
    assert statuses[3] == "done"
    assert (output / "plots" / "loss.png").is_file()

    state = torch.load(output / "checkpoints" / "training_state.pt", map_location="cpu", weights_only=True)
    assert {"numpy_rng", "cuda_rng", "scaler"} <= set(state)


def test_zero_shot_run_writes_the_same_artifact_layout(tmp_path: Path) -> None:
    output = tmp_path / "run"
    data = [zero_shot_sample(0), zero_shot_sample(1)]
    train_zero_shot(
        ZeroShotProbeModel(), data, data, zero_shot_text_bank(("cat", "dog")),
        zero_shot_recipe(batch_size=1, epochs=2),
        output, device=CPU, keep_checkpoints=1,
    )
    assert json.loads((output / "run.json").read_text())["status"] == "completed"
    assert (output / "checkpoints" / "best_model" / "best_model.pt").is_file()
    assert (output / "checkpoints" / "best_model" / "detection_head.pt").is_file()
    history = [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]
    best_map50 = max(row["val_map50"] for row in history)
    best_epoch = next(row["epoch"] for row in history if row["val_map50"] == best_map50)
    expected_checkpoints = 2 if best_epoch == 0 else 1
    assert len(list((output / "checkpoints").glob("epoch-*/detection_head.pt"))) == expected_checkpoints
    assert len(list((output / "checkpoints").glob("epoch-*/epoch-*.pt"))) == expected_checkpoints
    assert (output / "checkpoints").is_dir()
    assert len(list((output / "jobs").glob("epoch-*.json"))) == 2
    assert (output / "plots" / "metric.png").is_file()


def test_no_report_runs_without_a_worker(tmp_path: Path) -> None:
    output = tmp_path / "run"
    train_depth(
        ProbeModel(), _rows(4), _rows(2), probe_recipe(epochs=1), output, device=CPU, report=False,
    )
    assert not (output / "plots").exists()
    assert not (output / "reports").exists()
    assert _read_manifest(output)["status"] == "completed"


def test_resume_with_changed_identity_is_refused_then_allowed_with_record(tmp_path: Path) -> None:
    output = tmp_path / "run"
    model = ProbeModel()
    train_rows, val_rows = _rows(4), _rows(2)
    train_depth(
        model, train_rows, val_rows, probe_recipe(epochs=1), output, device=CPU, report=False,
        provenance={"collection": {"counts": {"train": 4}}},
    )
    changed = {"collection": {"counts": {"train": 99}}}
    with pytest.raises(ValueError, match="collection_sha256"):
        train_depth(
            model, train_rows, val_rows, probe_recipe(epochs=2), output, device=CPU,
            resume=output, report=False, provenance=changed,
        )
    train_depth(
        model, train_rows, val_rows, probe_recipe(epochs=2), output, device=CPU,
        resume=output, report=False, provenance=changed, allow_mismatch=True,
    )
    manifest = _read_manifest(output)
    assert len(manifest["resume_overrides"]) == 1
    assert manifest["status"] == "completed"
    assert manifest["final_epoch"] == 1


def test_stores_best_five_checkpoints_and_supports_rollback_restart(tmp_path: Path) -> None:
    output = tmp_path / "run"
    train_rows, val_rows = _rows(4), _rows(2)
    result = train_depth(
        ProbeModel(),
        train_rows,
        val_rows,
        probe_recipe(epochs=7, patience=10),
        output,
        device=CPU,
        keep_checkpoints=1,
        keep_best=5,
        report=False,
    )
    expected_best_5 = top_best_epochs(result["history"], keep_best=5, metric="monitored_loss")
    assert len(expected_best_5) == 5
    kept_epochs = {int(path.parent.name.split("-")[1]) for path in (output / "checkpoints").glob("epoch-*/epoch-*.pt")}
    kept_states = {int(path.parent.name.split("-")[1]) for path in (output / "checkpoints").glob("epoch-*/state-*.pt")}
    assert expected_best_5 <= kept_epochs
    assert kept_epochs == kept_states
    assert 6 in kept_epochs  # Newest periodic checkpoint is also kept.

    # Roll back to an earlier kept checkpoint (e.g. epoch 2 if kept, else earliest kept < 6).
    rollback_epoch = min(kept_epochs)
    assert rollback_epoch < 6
    rollback_ckpt = checkpoint_path(output, rollback_epoch)
    assert resolve_run_output(None, rollback_ckpt) == output
    assert resolve_run_output(output, state_checkpoint_path(output, rollback_epoch)) == output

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
    assert [row["epoch"] for row in restarted["history"]] == list(range(7))
    assert _read_manifest(output)["status"] == "completed"


def test_zero_shot_rollback_restores_head_and_restarts(tmp_path: Path) -> None:
    output = tmp_path / "run"
    data = [zero_shot_sample(0), zero_shot_sample(1)]
    bank = zero_shot_text_bank(("cat", "dog"))
    recipe = zero_shot_recipe(batch_size=1, epochs=4, patience=10)
    train_zero_shot(
        ZeroShotProbeModel(), data, data, bank, recipe, output,
        device=CPU, keep_checkpoints=1, keep_best=5, report=False,
    )
    rollback_state = state_checkpoint_path(output, 1)
    assert rollback_state.is_file()
    restarted = train_zero_shot(
        ZeroShotProbeModel(), data, data, bank, recipe, output,
        device=CPU, resume=rollback_state, keep_checkpoints=1, report=False,
    )
    assert [row["epoch"] for row in restarted["history"]] == [0, 1, 2, 3]
    assert _read_manifest(output)["status"] == "completed"
