"""Run-local image split snapshot reuse through the depth CLI."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from factories import ProbeModel

from omni import main
from omni.data import image_source
from omni.data.split_snapshot import SPLIT_SNAPSHOT
from omni.depth.training import cli
from omni.depth.training.epoch import EpochSummary
from omni.depth.training.train import train_depth


@pytest.fixture
def command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """Set up a synthetic CLI run without a model or training loop."""
    root = tmp_path / "images"
    root.mkdir()
    (root / "train.jpg").write_bytes(b"train")
    (root / "valid.jpg").write_bytes(b"valid-image")
    holdout = tmp_path / "holdout.txt"
    holdout.write_text("valid.jpg\n")
    output = tmp_path / "run"
    grouped_resume = output / "checkpoints" / "epoch-0001" / "state-0001.pt"

    def train(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        """Leave a fake checkpoint file so the resume resolves to the run."""
        grouped_resume.parent.mkdir(parents=True, exist_ok=True)
        if kwargs["on_run_ready"] is not None:
            kwargs["on_run_ready"]()
        grouped_resume.touch()
        return {"best_loss": 0.5, "best_epoch": 0}

    trainer = Mock(side_effect=train)
    monkeypatch.setattr(cli, "_device_precision", lambda args: (torch.device("cpu"), "fp32"))
    monkeypatch.setattr(cli, "_depth_layout", lambda args: (False, 0))
    monkeypatch.setattr("omni.model.OmniRFDETR", Mock())
    monkeypatch.setattr("omni.depth.training.train.train_depth", trainer)
    argv = ["train", "depth", "--images", str(root), "--allow-low-disk"]
    return root, holdout, output, grouped_resume, argv, trainer


@pytest.mark.parametrize("explicit", [False, True])
def test_resume_reuses_rows_and_provenance(command, monkeypatch: pytest.MonkeyPatch, explicit: bool) -> None:
    root, holdout, output, resume, argv, trainer = command
    if explicit:
        split = root.parent / "explicit"
        image_source.write_split(split, ["train.jpg"], ["valid.jpg"], {"image_root": root})
        argv += ["--split", str(split)]
    else:
        argv += ["--holdout", str(holdout)]
    assert main([*argv, "--output", str(output)]) == 0
    assert (output / SPLIT_SNAPSHOT).is_file()
    original = trainer.call_args.kwargs["provenance"]

    stat = Path.stat

    def no_source_stat(path: Path, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        """Fail if preparation stats any source image."""
        assert path not in {root / "train.jpg", root / "valid.jpg"}
        return stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", no_source_stat)
        scan = Mock(side_effect=AssertionError("unexpected image tree scan"))
        patch.setattr(image_source, "scan_image_directory", scan)
        assert main([*argv, "--resume", str(resume)]) == 0
    assert trainer.call_args.kwargs["provenance"] == original


def test_verify_bytes_restores_current_stats_without_ignoring_explicit_split(command) -> None:
    root, _holdout, output, resume, argv, trainer = command
    split = root.parent / "explicit"
    image_source.write_split(split, ["train.jpg"], ["valid.jpg"], {"image_root": root})
    argv += ["--split", str(split)]
    assert main([*argv, "--output", str(output)]) == 0
    original = trainer.call_args.kwargs["provenance"]["images"]
    (root / "train.jpg").write_bytes(b"different-size")
    (root / "new.jpg").write_bytes(b"unlisted")
    assert main([*argv, "--resume", str(resume), "--verify-bytes"]) == 0
    current = trainer.call_args.kwargs["provenance"]["images"]
    assert current["stat_sha256"] != original["stat_sha256"]
    assert current["train_txt_sha256"] == original["train_txt_sha256"]
    assert current["counts"] == {"train": 1, "valid": 1}


def test_interrupted_images_run_keeps_snapshot_for_early_checkpoint(command, monkeypatch: pytest.MonkeyPatch) -> None:
    _root, holdout, output, _resume, argv, _trainer = command
    snapshot = output / SPLIT_SNAPSHOT
    monkeypatch.setattr("omni.model.OmniRFDETR", Mock(return_value=ProbeModel()))
    monkeypatch.setattr("omni.depth.training.train.train_depth", train_depth)
    interrupt = True

    def train_and_validate(*args):  # noqa: ANN002, ANN202
        """Simulate a completed first epoch and interruption during the second."""
        recorded = json.loads((output / "run.json").read_text())["provenance"]["images"]
        assert json.loads(snapshot.read_text())["stat_sha256"] == recorded["stat_sha256"]
        if interrupt and args[-1] == 1:
            raise KeyboardInterrupt
        summary = EpochSummary(loss=1.0, images=1, skipped=0, loss_parts={})
        return summary, summary

    monkeypatch.setattr("omni.depth.training.train._train_and_validate", train_and_validate)
    argv += ["--holdout", str(holdout), "--epochs", "2", "--no-report"]
    with pytest.raises(KeyboardInterrupt):
        main([*argv, "--output", str(output)])
    checkpoint = output / "checkpoints" / "epoch-0000" / "state-0000.pt"
    assert checkpoint.is_file()
    assert json.loads((output / "run.json").read_text())["status"] == "interrupted"

    interrupt = False
    scan = Mock(side_effect=AssertionError("unexpected image tree scan"))
    monkeypatch.setattr(image_source, "scan_image_directory", scan)
    assert main([*argv, "--resume", str(checkpoint)]) == 0
    assert json.loads((output / "run.json").read_text())["status"] == "completed"


def test_preflight_failure_leaves_no_snapshot(command, monkeypatch: pytest.MonkeyPatch) -> None:
    _root, holdout, output, _resume, argv, trainer = command
    monkeypatch.setattr(cli, "_preflight_disk", Mock(side_effect=ValueError("low disk")))
    assert main([*argv, "--holdout", str(holdout), "--output", str(output)]) == 1
    trainer.assert_not_called()
    assert not output.exists()


def test_resume_rejects_head_layout_before_rescanning(command, monkeypatch: pytest.MonkeyPatch) -> None:
    _root, holdout, _output, resume, argv, trainer = command
    monkeypatch.setattr(cli, "_depth_layout", Mock(side_effect=ValueError("bad resume head layout")))
    scan = Mock(side_effect=AssertionError("unexpected image tree scan"))
    monkeypatch.setattr(image_source, "scan_image_directory", scan)
    assert main([*argv, "--holdout", str(holdout), "--resume", str(resume)]) == 1
    scan.assert_not_called()
    trainer.assert_not_called()


@pytest.mark.parametrize("bypass", ["--rescan", "--verify-bytes", "changed-split"])
def test_resume_refreshes_rows_when_snapshot_cannot_be_used(command, bypass: str) -> None:
    root, holdout, output, resume, argv, trainer = command
    argv += ["--holdout", str(holdout)]
    assert main([*argv, "--output", str(output)]) == 0
    original = trainer.call_args.kwargs["provenance"]["images"]["stat_sha256"]
    snapshot = output / SPLIT_SNAPSHOT
    extra = []
    if bypass == "changed-split":
        split = Path(f"{root}.cache") / "splits"
        (split / "train.txt").write_text("different.jpg\n")
    else:
        extra.append(bypass)
    (root / "train.jpg").write_bytes(b"different-size")
    assert main([*argv, "--resume", str(resume), *extra]) == 0
    assert trainer.call_args.kwargs["provenance"]["images"]["stat_sha256"] != original
    assert snapshot.is_file()


@pytest.mark.parametrize("bypass", ["legacy", "corrupt"])
def test_resume_reuses_split_index_when_snapshot_cannot_be_used(
    command, monkeypatch: pytest.MonkeyPatch, bypass: str
) -> None:
    root, holdout, output, resume, argv, trainer = command
    argv += ["--holdout", str(holdout)]
    assert main([*argv, "--output", str(output)]) == 0
    snapshot = output / SPLIT_SNAPSHOT
    if bypass == "legacy":
        snapshot.unlink()
    else:
        snapshot.write_text("{")
    (root / "train.jpg").write_bytes(b"different-size")
    scan = Mock(side_effect=AssertionError("unexpected image tree scan"))
    monkeypatch.setattr(image_source, "scan_image_directory", scan)
    assert main([*argv, "--resume", str(resume)]) == 0
    scan.assert_not_called()
    train_data = trainer.call_args.args[1]
    assert train_data.refreshed == 0
    train_data.missing([0])
    assert train_data.refreshed == 1


def test_fresh_run_with_a_split_index_refreshes_a_changed_image(
    command, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh run on a cached split adopts a changed image instead of aborting."""
    root, holdout, output, _resume, argv, trainer = command
    assert main([*argv, "--holdout", str(holdout), "--output", str(output)]) == 0
    cache_split = Path(f"{root}.cache") / "splits"
    assert (cache_split / "rows.idx").is_file()
    (root / "train.jpg").write_bytes(b"different-size")

    fresh = output.parent / "fresh-run"
    fresh.mkdir()
    scan = Mock(side_effect=AssertionError("unexpected image tree scan"))
    monkeypatch.setattr(image_source, "scan_image_directory", scan)
    assert main([*argv, "--split", str(cache_split), "--output", str(fresh)]) == 0
    scan.assert_not_called()
    train_data = trainer.call_args.args[1]
    assert train_data.refreshed == 0
    train_data.missing([0])
    assert train_data.refreshed == 1


def test_explicit_split_is_read_only_while_cache_split_gets_an_index(command) -> None:
    root, holdout, output, _resume, argv, _trainer = command
    split = root.parent / "explicit"
    image_source.write_split(split, ["train.jpg"], ["valid.jpg"], {"image_root": root})
    assert main([*argv, "--split", str(split), "--output", str(output)]) == 0
    assert not (split / "rows.idx").exists()
    assert main([*argv, "--holdout", str(holdout), "--output", str(output)]) == 0
    assert (Path(f"{root}.cache") / "splits" / "rows.idx").is_file()


@pytest.mark.parametrize("change", ["changed", "missing", "outside"])
def test_snapshot_source_is_verified_on_first_use(command, change: str) -> None:
    root, holdout, output, resume, argv, trainer = command
    source = root / "train.jpg"
    inside = root / "source.bin"
    source.rename(inside)
    source.symlink_to(inside)
    if change == "outside":
        split = root.parent / "explicit"
        image_source.write_split(split, ["train.jpg"], ["valid.jpg"], {"image_root": root})
        argv += ["--split", str(split)]
    else:
        argv += ["--holdout", str(holdout)]
    assert main([*argv, "--output", str(output)]) == 0
    if change == "changed":
        inside.write_bytes(b"different-size")
    elif change == "missing":
        source.unlink()
    else:
        outside = root.parent / "source.bin"
        shutil.copy2(inside, outside)
        source.unlink()
        source.symlink_to(outside)
    assert main([*argv, "--resume", str(resume)]) == 0
    train_data = trainer.call_args.args[1]
    expected = "escapes its root" if change == "outside" else "changed or is missing"
    with pytest.raises(ValueError, match=expected):
        train_data.missing([0])
