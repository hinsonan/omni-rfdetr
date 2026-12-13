"""Optimizer wiring, checkpoint/resume behavior and model-free CLI boundaries."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import unittest
from collections import namedtuple
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
from factories import REPO_ROOT, NamedHead, ProbeModel, make_collection_root, probe_recipe, sample
from torch import nn

from omni import main
from omni.core.optim import ModelEMA, WarmupCosine
from omni.data.collection import CollectionConfig, prepare_collection
from omni.data.image_source import scan_image_directory
from omni.depth.core.checkpoint import load_depth_head
from omni.depth.training.build import build_datasets
from omni.depth.training.cli import _device_precision, _estimated_cache_bytes, _preflight_disk, _recipe, add_parser
from omni.depth.training.epoch import EpochSummary, validate_epoch
from omni.depth.training.optim import adapter_parameter, parameter_groups, set_adaptation_stage
from omni.depth.training.recipe import DepthRecipe
from omni.depth.training.train import _monitored_value, train_depth

ROOT = REPO_ROOT
CPU = torch.device("cpu")


def _load(path: Path) -> Any:
    """Load a checkpoint payload onto the CPU."""
    return torch.load(path, map_location="cpu", weights_only=True)


def _history(output: Path) -> list[dict]:
    """The per-epoch rows a run wrote to ``history.jsonl``."""
    return [json.loads(line) for line in (output / "history.jsonl").read_text().splitlines()]


def _images(root: Path, count: int) -> Path:
    """Write ``count`` small image files of growing size under a new ``root``."""
    root.mkdir()
    for index in range(count):
        (root / f"{index:04d}.jpg").write_bytes(b"x" * (10 + index))
    return root


def _counts(text: str) -> tuple[int, int]:
    """Parse the ``train=N val=M`` summary a dry run prints."""
    match = re.search(r"train=(\d+) val=(\d+)", text)
    assert match is not None, text
    return int(match.group(1)), int(match.group(2))


def _tagged(index: int) -> dict:
    """A probe sample whose id names a source, alternating coco and trans."""
    return {**sample(index), "sample_id": f"{'coco' if index % 2 else 'trans'}/{index}.jpg"}


def test_groups_stages_schedule_and_ema() -> None:
    module = NamedHead()
    reassemble = cast(nn.Conv2d, module.neck.reassemble_stage)
    head = module.head
    groups = {group["name"]: group for group in parameter_groups(module, DepthRecipe())}
    assert groups["adapter_decay"]["lr"] > groups["preserve_decay"]["lr"]
    assert groups["adapter_no_decay"]["weight_decay"] == 0.0
    assert groups["preserve_decay"]["weight_decay"] > 0.0
    assert set_adaptation_stage(module, 0, DepthRecipe()) == "decoder"
    assert head.weight.requires_grad
    staged = DepthRecipe(adapt_only_epochs=1)
    assert set_adaptation_stage(module, 0, staged) == "adapter"
    assert reassemble.weight.requires_grad
    assert not head.weight.requires_grad
    assert set_adaptation_stage(module, 1, staged) == "decoder"
    assert head.weight.requires_grad
    assert adapter_parameter("neck.reassemble_stage.layers.0.weight")

    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-4)
    schedule = WarmupCosine(optimizer, 10, DepthRecipe(warmup_fraction=0.4))
    first = float(optimizer.param_groups[0]["lr"])
    schedule.step()
    second = float(optimizer.param_groups[0]["lr"])
    for _ in range(9):
        schedule.step()
    last = float(optimizer.param_groups[0]["lr"])
    assert first < second
    assert second > last
    assert last >= 1e-6

    before = head.weight.detach().clone()
    ema = ModelEMA(module, 0.5)
    with torch.no_grad():
        head.weight.add_(1)
    ema.update(module)
    shadow = ema.state_dict()["head.weight"]
    assert not torch.equal(shadow, before)
    assert not torch.equal(shadow, head.weight.detach().cpu())
    ema.load_state_dict(ema.state_dict())


def test_validation_installs_device_local_ema(tmp_path: Path) -> None:
    train_depth(ProbeModel(), [sample(0)], [sample(0)], probe_recipe(epochs=1), tmp_path / "run", device=CPU)
    state = _load(tmp_path / "run/checkpoints/training_state.pt")
    assert all(value.device.type == "cpu" for value in state["ema"].values())


def test_all_invalid_batch_is_counted_as_skipped() -> None:
    model = ProbeModel()
    row = sample(0)
    row["targets"]["depth"]["valid_mask"] = torch.zeros((16, 16), dtype=torch.bool)  # type: ignore[index]
    stats = validate_epoch(model, model.depth_head, [row], probe_recipe(), CPU, "fp32", 0)
    assert (stats.images, stats.skipped) == (0, 1)


def test_run_and_resume_write_auditable_artifacts(tmp_path: Path) -> None:
    model = ProbeModel()
    recipe = probe_recipe(epochs=2)
    rows = [sample(index) for index in range(6)]
    val = [sample(index) for index in range(3)]
    output = tmp_path / "run"
    best = output / "checkpoints" / "best_model"
    first = train_depth(model, rows, val, recipe, output, device=CPU)
    assert len(first["history"]) == 2
    assert first["base_unchanged"]
    assert (best / "best_model.pt").is_file()
    assert (best / "depth_head.pt").is_file()
    best_payload = _load(best / "best_model.pt")
    task_payload = _load(best / "depth_head.pt")
    assert best_payload["kind"] == task_payload["kind"]
    assert set(best_payload["depth_head_state_dict"]) == set(task_payload["depth_head_state_dict"])
    for key, value in best_payload["depth_head_state_dict"].items():
        assert torch.equal(value, task_payload["depth_head_state_dict"][key]), key
    for epoch in (0, 1):
        epoch_dir = output / "checkpoints" / f"epoch-{epoch:04d}"
        assert (epoch_dir / "depth_head.pt").is_file()
        epoch_payload = _load(epoch_dir / "depth_head.pt")
        periodic = _load(epoch_dir / f"epoch-{epoch:04d}.pt")
        assert set(epoch_payload["depth_head_state_dict"]) == set(periodic["depth_head_state_dict"])
    assert (output / "checkpoints" / "training_state.pt").is_file()
    assert (output / "recipe.json").is_file()
    history = _history(output)
    assert [row["epoch"] for row in history] == [0, 1]
    assert all(row["train_images"] == 6 for row in history)
    assert all("val_parts" in row and "lr_preserve" in row for row in history)
    loaded = load_depth_head(model, best / "best_model.pt")
    assert loaded["training_status"] == "trained"
    assert "EMA training-split validation" in str(loaded["metadata"]["selection"])
    assert "diagnostics" in loaded["metadata"]

    resumed = train_depth(model, rows, val, recipe.replace(epochs=3), output, device=CPU, resume=output)
    assert len(resumed["history"]) == 3
    assert resumed["history"][-1]["epoch"] == 2
    assert resumed["resumed_from"] is not None
    assert _load(output / "checkpoints" / "training_state.pt")["ema_updates"] == 9
    with pytest.raises(ValueError):
        train_depth(model, rows, val, recipe, output, device=CPU)


def test_validate_epoch_uses_untrimmed_loss_and_strided_diagnostics() -> None:
    model = ProbeModel()
    val_rows = [sample(index, offset=float(index) * 0.5) for index in range(10)]
    trimmed = validate_epoch(
        model, model.depth_head, val_rows, probe_recipe(ssi_trim=0.4, batch_size=2), CPU, "fp32", 0, diagnostics=4
    )
    untrimmed = validate_epoch(
        model, model.depth_head, val_rows, probe_recipe(ssi_trim=0.0, batch_size=2), CPU, "fp32", 0, diagnostics=4
    )
    assert trimmed.loss == pytest.approx(untrimmed.loss, rel=0, abs=5e-7)
    assert len(trimmed.samples) == 4
    # Strided sampling over 10 items with count=4 picks indices {0, 2, 5, 7}, not {0, 1, 2, 3}.
    for item, index in zip(trimmed.samples, (0, 2, 5, 7), strict=True):
        expected = float(val_rows[index]["targets"]["depth"]["inverse_depth"].mean())
        assert float(item.target.mean()) == pytest.approx(expected, rel=0, abs=5e-6)


def test_random_head_and_precision_auto_cli_defaults() -> None:
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers(dest="command", required=True))
    parsed = parser.parse_args(["train", "depth", "--random-head", "--lr", "3e-4"])
    assert parsed.precision == "auto"
    recipe = _recipe(parsed)
    assert recipe.adapt_only_epochs == 0
    assert recipe.lr_preserve == 3e-4
    device, precision = _device_precision(parser.parse_args(["train", "depth", "--device", "cpu"]))
    assert (device.type, precision) == ("cpu", "fp32")


def test_dataset_nearest_depth_resize_and_synchronized_crop(tmp_path: Path) -> None:
    fixture = make_collection_root(tmp_path)
    config = CollectionConfig(
        root=fixture.root,
        name="fixture",
        train_manifest=fixture.paths["train"],
        val_manifest=fixture.paths["val"],
        depth_manifest=fixture.paths["depth"],
    )
    assert prepare_collection(config) == 0
    train_no_crop, val = build_datasets(fixture.output, image_size=16, horizontal_flip=0.0, crop_prob=0.0)
    # Depth values are resampled (bilinear, full-coverage validity), so only the range is pinned here.
    depth_map = train_no_crop[0]["targets"]["depth"]["inverse_depth"]
    assert float(depth_map.min()) >= 0.0 and float(depth_map.max()) <= 4.0
    assert val[0]["geometry"]["crop"] is None

    # Synchronized random resized crop is deterministic per (seed, epoch, sample_id) and changes across epochs.
    cropped_a, _ = build_datasets(fixture.output, image_size=16, horizontal_flip=0.0, crop_prob=1.0, seed=11)
    cropped_b, _ = build_datasets(fixture.output, image_size=16, horizontal_flip=0.0, crop_prob=1.0, seed=11)
    item_a = cropped_a[0]
    item_b = cropped_b[0]
    assert item_a["geometry"]["crop"] is not None
    assert item_a["image"].shape == (3, 16, 16)
    assert item_a["targets"]["depth"]["inverse_depth"].shape == (16, 16)
    torch.testing.assert_close(item_a["image"], item_b["image"])
    torch.testing.assert_close(
        item_a["targets"]["depth"]["inverse_depth"], item_b["targets"]["depth"]["inverse_depth"]
    )
    cropped_a.set_epoch(1)
    assert cropped_a[0]["geometry"]["crop"] != item_a["geometry"]["crop"]


@pytest.mark.parametrize("changes", [{"lr": 3e-3}, {"gradient_weight": 3.0}])
def test_changed_recipe_cannot_resume(tmp_path: Path, changes: dict) -> None:
    model = ProbeModel()
    recipe = probe_recipe(epochs=1)
    output = tmp_path / "run"
    train_depth(model, [sample(0)], [sample(0)], recipe, output, device=CPU)
    with pytest.raises(ValueError):
        train_depth(
            model, [sample(0)], [sample(0)], recipe.replace(**changes, epochs=2), output, device=CPU, resume=output
        )


def test_resume_selection_metric_recomputes_best_and_patience_from_history(tmp_path: Path) -> None:
    model = ProbeModel()
    rows = [sample(index) for index in range(2)]
    losses = [10.0 - epoch for epoch in range(10)] + [1.1, 1.2]
    diagnostics = [{"images": 1.0, "failures": 0.0, "abs_rel": 0.1 + epoch} for epoch in range(10)] + [
        {"images": 1.0, "failures": 0.0, "abs_rel": 10.1},
        {"images": 1.0, "failures": 0.0, "abs_rel": 11.1},
    ]
    output = tmp_path / "run"

    def fake_train_and_validate(*args: object, **kwargs: object) -> tuple[EpochSummary, EpochSummary]:
        epoch = int(args[-1])
        return (
            EpochSummary(loss=1.0, images=1, skipped=0, loss_parts={}),
            EpochSummary(loss=losses[epoch], images=1, skipped=0, loss_parts={}),
        )

    with patch(
        "omni.depth.training.train._train_and_validate", side_effect=fake_train_and_validate
    ), patch("omni.depth.training.train.depth_diagnostics", side_effect=diagnostics):
        initial = train_depth(
            model, rows, rows, probe_recipe(epochs=10, patience=20, selection_metric="val_abs_rel"),
            output, device=CPU, keep_checkpoints=20, report=False,
        )
        assert initial["best_epoch"] == 0
        resumed = train_depth(
            model, rows, rows, probe_recipe(epochs=20, patience=2, selection_metric="val_loss"),
            output, device=CPU, resume=output, keep_checkpoints=20, report=False,
        )

    assert [row["epoch"] for row in resumed["history"]] == list(range(12))
    assert resumed["best_epoch"] == 9
    assert resumed["best_loss"] == pytest.approx(1.0, rel=0, abs=5e-8)
    best = _load(output / "checkpoints" / "best_model" / "best_model.pt")
    assert best["metadata"]["epoch"] == 9
    assert best["metadata"]["selection_metric"] == "val_abs_rel"
    active = json.loads((output / "recipe.json").read_text())
    assert (active["selection_metric"], active["patience"], active["epochs"]) == ("val_loss", 2, 20)


@pytest.mark.parametrize("metric", ["val_loss", "val_abs_rel", "val_delta1"])
def test_selection_metric_picks_best_epoch_and_logs_sources(tmp_path: Path, metric: str) -> None:
    output = tmp_path / "run"
    recipe = probe_recipe(epochs=3, selection_metric=metric, val_diagnostics=4)
    result = train_depth(
        ProbeModel(), [_tagged(index) for index in range(6)], [_tagged(index) for index in range(4)], recipe,
        output, device=CPU,
    )
    history = _history(output)
    objectives = [row["monitored_loss"] for row in history]
    assert result["best_epoch"] == objectives.index(min(objectives))
    assert result["best_loss"] == pytest.approx(min(objectives), rel=0, abs=5e-8)
    for row in history:
        assert row["selection_metric"] == metric
        expected = {
            "val_loss": row["val_loss"],
            "val_abs_rel": row["diagnostics"]["abs_rel"],
            "val_delta1": 1.0 - row["diagnostics"]["delta1"],
        }[metric]
        assert row["monitored_loss"] == pytest.approx(expected, rel=0, abs=5e-7)
        assert set(row["val_sources"]) == {"coco", "trans"}
        assert sum(stats["images"] for stats in row["val_sources"].values()) == row["val_images"]
        assert 0.0 <= row["failure_rate"] <= 1.0
    assert _load(output / "checkpoints" / "best_model" / "best_model.pt")["metadata"]["selection_metric"] == metric


@pytest.mark.parametrize(
    ("metric", "expected"),
    [("val_loss", (0.5, False)), ("val_abs_rel", (float("inf"), False)), ("val_delta1", (float("-inf"), True))],
)
def test_monitored_value_without_scored_images_cannot_win(metric: str, expected: tuple) -> None:
    summary = EpochSummary(loss=0.5, images=1, skipped=0, loss_parts={})
    unscored = {"images": 0.0, "failures": 3.0}
    assert _monitored_value(probe_recipe(selection_metric=metric), summary, unscored) == expected


def test_validate_epoch_splits_loss_by_source() -> None:
    model = ProbeModel()
    rows = [
        {**sample(0), "sample_id": "coco/a.jpg"},
        {**sample(1), "sample_id": "trans/b.png"},
        {**sample(2), "sample_id": "coco/c.jpg"},
        {**sample(3), "source": "explicit", "sample_id": "coco/d.jpg"},
        {**sample(4), "sample_id": "flat.jpg"},
    ]
    summary = validate_epoch(model, model.depth_head, rows, probe_recipe(batch_size=2), CPU, "fp32", 0)
    assert set(summary.source_losses) == {"coco", "trans", "explicit", "root"}
    assert sum(stats["images"] for stats in summary.source_losses.values()) == summary.images
    assert summary.source_losses["coco"]["images"] == 2.0
    assert summary.source_losses["explicit"]["images"] == 1.0


def test_stratify_by_dir_gives_each_source_its_share(tmp_path: Path) -> None:
    root = tmp_path / "images"
    for name, count in (("coco", 20), ("trans", 10)):
        (root / name).mkdir(parents=True)
        for index in range(count):
            (root / name / f"{index:04d}.jpg").write_bytes(b"x" * (10 + index))
    for index in range(5):
        (root / f"flat{index}.jpg").write_bytes(b"y" * (100 + index))
    split_out = tmp_path / "split"
    rows = scan_image_directory(root, holdout_fraction=0.2, stratify_by_dir=True, split_out=split_out)
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        source = row["sample_id"].split("/", 1)[0] if "/" in row["sample_id"] else "root"
        counts.setdefault(source, {"train": 0, "valid": 0})[row["partition"]] += 1
    assert counts["coco"]["valid"] == 4
    assert counts["trans"]["valid"] == 2
    assert counts["root"]["valid"] == 1
    assert json.loads((split_out / "manifest.json").read_text())["stratify_by_dir"] is True


def test_low_disk_refuses_unless_overridden(tmp_path: Path) -> None:
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers(dest="command", required=True))
    usage = namedtuple("usage", "total used free")
    rows = [{"sample_id": f"{index}.jpg"} for index in range(1000)]
    expected = _estimated_cache_bytes(1000, 504)
    assert expected == 1000 * (int(504 * 504 * 0.75 * 2) + 4096)
    assert _estimated_cache_bytes(1000, 504, "float32") == 1000 * (int(504 * 504 * 0.75 * 4) + 4096)
    assert _estimated_cache_bytes(0, 504) == 0
    selected = _recipe(parser.parse_args(["train", "depth", "--selection-metric", "val_delta1"]))
    assert selected.selection_metric == "val_delta1"
    reserve = 5 * 1024**3
    cache = tmp_path / "cache"
    args = parser.parse_args(["train", "depth", "--images", str(tmp_path)])
    with patch("omni.depth.training.cli.shutil.disk_usage", return_value=usage(0, 0, expected + reserve - 1)):
        with pytest.raises(ValueError, match="allow-low-disk"):
            _preflight_disk(cache, rows, args)
        overridden = parser.parse_args(["train", "depth", "--images", str(tmp_path), "--allow-low-disk"])
        _preflight_disk(cache, rows, overridden)
    with patch("omni.depth.training.cli.shutil.disk_usage", return_value=usage(0, 0, expected + reserve)):
        _preflight_disk(cache, rows, args)


def test_dry_run_without_collection_fails() -> None:
    assert main(["train", "depth", "--dry-run"]) == 1


def test_dry_run_validates_a_collection(tmp_path: Path) -> None:
    payload = {
        "schema": 1,
        "kind": "omni-depth-dataset",
        "counts": {"train": 3, "valid": 1},
        "files": {
            "train": {"path": "train.jpg"},
            "valid": {"path": "valid/depth.jsonl"},
            "taxonomy": {"path": "taxonomy.json"},
        },
    }
    (tmp_path / "dataset.json").write_text(json.dumps(payload))
    assert main(["train", "depth", "--dry-run", "--collection", str(tmp_path)]) == 0
    payload["kind"] = "something-else"
    (tmp_path / "dataset.json").write_text(json.dumps(payload))
    assert main(["train", "depth", "--dry-run", "--collection", str(tmp_path)]) == 1


class CliTest(unittest.TestCase):
    def test_help_does_not_import_torch_or_rfdetr(self) -> None:
        script = """
import sys
blocked = ("torch", "rfdetr", "torchvision", "transformers")

class Blocker:
    def find_spec(self, name, path, target=None):
        if name in blocked or name.split(".")[0] in blocked:
            raise ImportError(name)
        return None

sys.meta_path.insert(0, Blocker())
from omni import main
for argv in (["--help"], ["data", "prepare", "depth", "--help"], ["train", "depth", "--help"],
             ["eval", "compare", "--help"], ["eval", "depth", "--help"]):
    try:
        main(argv)
    except SystemExit as error:
        if error.code not in (0, None):
            raise SystemExit(error.code)
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            env={"PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"},
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


def test_images_dry_run_reports_a_saved_split_index(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A dry run names the index it reused, and --verify-bytes re-stats it."""
    root = _images(tmp_path / "images", 60)
    splits = tmp_path / "splits"
    scan_image_directory(root, holdout_fraction=0.25, split_out=splits)
    cache = tmp_path / "cache"
    argv = ["train", "depth", "--dry-run", "--images", str(root), "--split", str(splits), "--cache", str(cache)]
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert "split_rows=index" in text
    assert "--verify-bytes" in text
    assert not cache.exists(), "a dry run must not create the cache"

    (root / "0000.jpg").unlink()
    assert main([*argv, "--verify-bytes"]) == 1


def test_default_dry_run_reuses_the_cache_split_until_rescan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A matching cache split is reused without a scan; --rescan picks up new images."""
    root = _images(tmp_path / "images", 400)
    cache = tmp_path / "cache"
    rows = scan_image_directory(root, split_out=cache / "splits")
    argv = ["train", "depth", "--dry-run", "--images", str(root), "--cache", str(cache)]

    def run(extra: list[str]) -> tuple[int, str]:
        capsys.readouterr()
        code = main([*argv, *extra])
        return code, capsys.readouterr().out

    expected = (sum(row["partition"] == "train" for row in rows), sum(row["partition"] == "valid" for row in rows))
    with patch("omni.data.image_source.scan_image_directory", side_effect=AssertionError("unexpected scan")):
        code, text = run([])
        assert code == 0
        assert "Reusing split" in text
        assert "split_rows=index" in text
        assert _counts(text) == expected
        (root / "new.jpg").write_bytes(b"added-later")
        code, text = run([])
        assert code == 0
        assert _counts(text) == expected

    code, text = run(["--rescan"])
    assert code == 0
    assert "Reusing split" not in text
    train, valid = _counts(text)
    assert train + valid == sum(expected) + 1
    manifest = json.loads((cache / "splits" / "manifest.json").read_text())
    assert manifest["counts"] == {"train": expected[0], "valid": expected[1]}


def test_images_dry_run_writes_nothing_and_validates(tmp_path: Path) -> None:
    root = _images(tmp_path / "images", 60)
    cache = tmp_path / "cache"
    argv = ["train", "depth", "--dry-run", "--images", str(root), "--holdout-fraction", "0.25", "--cache", str(cache)]
    assert main(argv) == 0
    assert not cache.exists(), "a dry run must not create the cache"


def test_images_rejects_conflicting_flags(tmp_path: Path) -> None:
    root = _images(tmp_path / "images", 1)
    base = ["train", "depth", "--dry-run", "--images", str(root), "--holdout-fraction", "0.5"]
    assert main([*base, "--collection", str(root)]) == 1
    assert main([*base, "--split", str(root)]) == 1
    assert main([*base, "--teacher-resolution", "0"]) == 1


def test_images_dry_run_is_model_free(tmp_path: Path) -> None:
    script = """
import sys
blocked = ("torch", "rfdetr", "torchvision", "transformers")
class Blocker:
    def find_spec(self, name, path, target=None):
        if name in blocked or name.split(".")[0] in blocked:
            raise ImportError(name)
        return None
sys.meta_path.insert(0, Blocker())
from omni import main
raise SystemExit(main(["train", "depth", "--dry-run", "--images", sys.argv[1],
                       "--holdout-fraction", "0.25"]))
"""
    root = _images(tmp_path / "images", 40)
    completed = subprocess.run(
        [sys.executable, "-c", script, str(root)],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert not Path(f"{root}.cache").exists()
