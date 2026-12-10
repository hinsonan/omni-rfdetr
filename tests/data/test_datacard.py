"""Datacard rendering: the recorded recipe and the commands that reproduce it."""

from __future__ import annotations

from typing import Any

from omni.data.datacard import depth_datacard, detection_datacard


def _metadata(**extra: Any) -> dict[str, Any]:
    """Build the minimal ``dataset.json`` payload a depth card needs.

    Args:
        **extra: Top-level fields to override or add.

    Returns:
        A metadata mapping with a small train/valid split and a label recipe.
    """
    metadata: dict[str, Any] = {
        "name": "coco-depth",
        "kind": "omni-depth-dataset",
        "schema": 2,
        "storage": "symlink",
        "counts": {"train": 10, "valid": 2},
        "depth_recipe": {
            "teacher": "da3",
            "model_revision": "abc123def4567890",
            "label_size": 312,
            "storage_dtype": "float16",
            "precision": "fp16",
            "process_res": 504,
            "sky_threshold": 0.3,
        },
        "teacher": {},
        "split_recipe": {"val_fraction": 0.1, "seed": 42},
        "inputs": [{"path": "selections/coco/train-full", "sha256": "f" * 64}],
    }
    metadata.update(extra)
    return metadata


def test_auto_label_commands_reproduce_the_label_recipe() -> None:
    """Re-labelling rebuilds the same cache, so the teacher settings must be on the command."""
    text = depth_datacard(_metadata(), {"train_val_overlap": 0}).decode()
    assert "--auto-label" in text
    for flag in ("--process-res 504", "--label-size 312", "--storage-dtype float16", "--precision fp16"):
        assert flag in text
    assert "--sky-threshold 0.3" in text


def test_a_label_set_does_not_restate_a_recipe_it_cannot_change() -> None:
    """With a label set the teacher never runs, so its flags would be misleading."""
    metadata = _metadata(inputs=[{"path": "labels/depth/coco/recipe.json", "sha256": "e" * 64}])
    text = depth_datacard(metadata, {"train_val_overlap": 0}).decode()
    assert "--label-set coco" in text
    assert "--process-res" not in text


def test_explicit_validation_selection_is_not_printed_as_a_fraction() -> None:
    """An explicit val selection has no val_fraction; the card must not claim ``val_fraction=None``."""
    metadata = _metadata(split_recipe={"val_fraction": None, "seed": 42})
    text = depth_datacard(
        metadata, {"train_val_overlap": 0}, selections={"val": "coco/dev-300-seed42"}
    ).decode()
    assert "explicit validation selection" in text
    assert "--val-selection coco/dev-300-seed42" in text
    assert "val_fraction=None" not in text


def test_detection_card_points_at_the_audit_and_the_training_command() -> None:
    """The published detection card names the checks and the command that consume it."""
    document = {
        "name": "zsd",
        "protocol": "zsd",
        "counts": {"train": 4, "valid": 1, "test": 2},
        "splits": {"train": {"role": "base"}, "valid": {"role": "selection"}, "test": {"role": "novel"}},
        "sources": {"base": {"selection": "coco/base", "dataset": "coco", "manifest_sha256": "a" * 64}},
        "annotation_coverage": {},
        "split_recipe": {"val_fraction": 0.1},
    }
    text = detection_datacard(document, {"base": ["dog"], "novel": ["zebra"]}).decode()
    assert "omni data audit --root \"$OMNI_DATA_HOME\" --name zsd" in text
    assert "omni train detect --root \"$OMNI_DATA_HOME\" --dataset zsd --dry-run" in text


def test_detection_card_with_explicit_valid_selection_names_it() -> None:
    """With a separate valid source there is no val_fraction to print."""
    document = {
        "name": "zsd",
        "protocol": "zsd",
        "counts": {"train": 4, "valid": 1},
        "splits": {"train": {"role": "base-train"}, "valid": {"role": "base-valid"}},
        "sources": {
            "base": {"selection": "coco/base", "dataset": "coco", "manifest_sha256": "a" * 64},
            "valid": {"selection": "coco/dev", "dataset": "coco", "manifest_sha256": "b" * 64},
        },
        "annotation_coverage": {},
        "split_recipe": {"val_fraction": None, "seed": 42},
    }
    text = detection_datacard(document, {"base": ["dog"], "novel": []}).decode()
    assert "explicit validation selection" in text
    assert "val_fraction=None" not in text
