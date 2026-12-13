"""CLI contract for ``omni train detect`` and ``omni eval detect``.

Every fixture is synthetic and CPU-only: no weights are downloaded, and both
dry-run tests assert that no output directory is created.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from factories import REPO_ROOT
from PIL import Image

from omni import main

BASE_CLASSES = ["person", "cat", "dog"]
ROWS = 20
TRAIN_ROWS = 17
VALID_ROWS = ROWS - TRAIN_ROWS


def _write_train_dataset(root: Path, *, with_test: bool = False, with_few_shot: bool = False) -> Path:
    """Write a schema-2 detection dataset with fixed base train/valid splits.

    Args:
        root: Temporary data root.
        with_test: Include one novel test image when true.
        with_few_shot: Include disjoint support and query indexes when true.

    Returns:
        The dataset directory holding ``dataset.json``.
    """
    dataset_dir = root / "datasets/detection/demo"
    dataset_dir.mkdir(parents=True)
    classes = BASE_CLASSES + ["bench"]
    (dataset_dir / "classes.json").write_text(json.dumps({
        "schema": 1, "base": BASE_CLASSES, "novel": ["bench"], "synonyms": {},
        "excluded": [], "counts": {"base": len(BASE_CLASSES), "novel": 1},
        "category_ids": {name: index + 1 for index, name in enumerate(classes)},
    }))
    splits = {"train": range(TRAIN_ROWS), "valid": range(TRAIN_ROWS, ROWS)}
    if with_test or with_few_shot:
        splits["test"] = range(ROWS, ROWS + (2 if with_few_shot else 1))
    for split, indices in splits.items():
        _write_split(dataset_dir, split, indices, classes)
    if with_few_shot:
        test_rows = [json.loads(line) for line in (dataset_dir / "test.jsonl").read_text().splitlines()]
        support = {**test_rows[0], "partition": "support", "support_classes": ["bench"]}
        query = {**test_rows[1], "partition": "query"}
        (dataset_dir / "support.jsonl").write_text(json.dumps(support) + "\n")
        (dataset_dir / "query.jsonl").write_text(json.dumps(query) + "\n")
    files = {
        path.relative_to(dataset_dir).as_posix(): {
            "path": path.relative_to(dataset_dir).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
        for path in dataset_dir.rglob("*") if path.is_file()
    }
    (dataset_dir / "dataset.json").write_text(json.dumps({
        "schema": 2, "kind": "omni-detection-dataset", "task": "detection",
        "name": "demo", "protocol": "fsod" if with_few_shot else "zsd", "storage": "copy",
        "class_split": "classes.json", "shots": 1 if with_few_shot else None,
        "counts": {**{split: len(indices) for split, indices in splits.items()},
                   **({"support": 1, "query": 1} if with_few_shot else {})},
        "splits": {split: {"index": f"{split}.jsonl", "role": "novel-test" if split == "test"
                           else f"base-{split}"} for split in splits},
        "annotation_coverage": {"generalized_test": False}, "files": files,
    }))
    return dataset_dir


def _write_split(dataset_dir: Path, split: str, indices: range, classes: list[str]) -> None:
    """Write a split's images, Omni index and matching COCO annotations.

    Args:
        dataset_dir: Dataset directory owning the split.
        split: Published split name.
        indices: Unique synthetic image numbers.
        classes: Ordered category names.
    """
    directory = dataset_dir / split
    directory.mkdir()
    rows: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for index in indices:
        image_id = index + 1
        image_path = directory / f"{index}.png"
        Image.new("RGB", (16, 16), (index * 10, 20, 30)).save(image_path)
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        class_id = len(BASE_CLASSES) if split == "test" else 0
        box = {"class": classes[class_id], "class_id": class_id, "bbox": [0, 0, 8, 8],
               "iscrowd": False, "annotation_id": image_id}
        rows.append({
            "sample_id": f"demo:{index}", "partition": split,
            "image": {"id": image_id, "path": f"{split}/{image_path.name}", "sha256": digest,
                      "bytes": image_path.stat().st_size, "width": 16, "height": 16},
            "targets": {"detection": {"boxes": [box]}},
        })
        images.append({"id": image_id, "file_name": image_path.name, "width": 16, "height": 16})
        annotations.append({"id": image_id, "image_id": image_id, "category_id": class_id + 1,
                            "bbox": [0, 0, 8, 8], "area": 64, "iscrowd": 0})
    (dataset_dir / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (directory / "_annotations.coco.json").write_text(json.dumps({
        "images": images, "annotations": annotations,
        "categories": [{"id": index + 1, "name": name} for index, name in enumerate(classes)],
    }))


def _write_eval_dataset(root: Path) -> tuple[Path, Path]:
    """Write explicit base and novel test splits plus a checkpoint file.

    Args:
        root: Temporary data root.

    Returns:
        The dataset directory and an existing (empty) checkpoint path.
    """
    dataset_dir = _write_train_dataset(root, with_test=True)
    checkpoint = root / "detection_head.pt"
    checkpoint.write_bytes(b"")
    return dataset_dir, checkpoint


def _main_captured(argv: list[str]) -> tuple[int, str, str]:
    """Run ``main`` in-process and capture what it printed.

    Args:
        argv: Arguments after the program name.

    Returns:
        The exit code, stdout and stderr.
    """
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def test_dry_run_prints_counts_and_creates_no_output(tmp_path: Path) -> None:
    _write_train_dataset(tmp_path)
    output = tmp_path / "runs/detection/demo"
    code, printed, _ = _main_captured([
        "train", "detect", "--root", str(tmp_path), "--dataset", "demo", "--output", str(output), "--dry-run",
    ])
    assert code == 0
    assert not output.exists()
    assert "dataset=demo" in printed
    assert "protocol=zsd" in printed
    assert f"images={ROWS}" in printed
    assert f"classes={len(BASE_CLASSES)}" in printed
    assert f"published split: train={TRAIN_ROWS} valid={VALID_ROWS}" in printed
    assert "epochs=10" in printed
    assert "effective_batch=8" in printed


def test_config_is_overridden_by_explicit_flags(tmp_path: Path) -> None:
    _write_train_dataset(tmp_path)
    config = tmp_path / "recipe.json"
    config.write_text(json.dumps({"epochs": 3, "batch_size": 4, "val_fraction": 0.0}))
    code, printed, _ = _main_captured([
        "train", "detect", "--root", str(tmp_path), "--dataset", "demo", "--config", str(config),
        "--epochs", "5", "--dry-run",
    ])
    assert code == 0
    assert "epochs=5" in printed
    assert "effective_batch=4" in printed
    assert f"published split: train={TRAIN_ROWS} valid={VALID_ROWS}" in printed


def test_eval_dry_run_validates_partitions_and_writes_nothing(tmp_path: Path) -> None:
    _dataset_dir, checkpoint = _write_eval_dataset(tmp_path)
    output = tmp_path / "runs/eval/demo"
    code, printed, _ = _main_captured([
        "eval", "detect", "--root", str(tmp_path), "--dataset", "demo", "--checkpoint", str(checkpoint),
        "--output", str(output), "--dry-run",
    ])
    assert code == 0
    assert not output.exists()
    assert "dataset=demo" in printed
    assert "test: 1 rows" in printed


def test_both_dry_runs_are_model_free_in_fresh_process(tmp_path: Path) -> None:
    _, checkpoint = _write_eval_dataset(tmp_path)
    script = textwrap.dedent(
        """
        import sys
        from omni import main
        root, checkpoint = sys.argv[1:]
        assert main(['train', 'detect', '--root', root, '--dataset', 'demo', '--dry-run']) == 0
        assert main(['eval', 'detect', '--root', root, '--dataset', 'demo', '--checkpoint', checkpoint,
                     '--output', root + '/run', '--dry-run']) == 0
        assert 'torch' not in sys.modules
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(checkpoint)], cwd=REPO_ROOT,
        env={"PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"},
        text=True, capture_output=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert not (tmp_path / "run").exists()


def test_copied_dataset_stays_loadable_after_moving_away_from_root(tmp_path: Path) -> None:
    destination = tmp_path / "destination"
    destination.mkdir()
    copied = destination / "standalone"
    dataset = _write_train_dataset(tmp_path / "source")
    shutil.copytree(dataset, copied)
    code, _, _ = _main_captured(["train", "detect", "--root", str(destination), "--dataset", str(copied), "--dry-run"])
    assert code == 0
    assert not (destination / "runs").exists()


@pytest.mark.parametrize(
    "name", ["classes.json", "train.jsonl", "valid.jsonl", "test.jsonl", "support.jsonl", "query.jsonl"]
)
def test_tampered_class_and_partition_indexes_fail_before_use(tmp_path: Path, name: str) -> None:
    dataset = _write_train_dataset(tmp_path, with_few_shot=True)
    target = dataset / name
    target.write_bytes(target.read_bytes() + b" ")
    code, _, err = _main_captured(["train", "detect", "--root", str(tmp_path), "--dataset", "demo", "--dry-run"])
    assert code == 1
    assert f"checksum mismatch: {name}" in err
    assert not (tmp_path / "runs").exists()


def test_eval_dry_run_rejects_tampered_novel_test_index(tmp_path: Path) -> None:
    dataset, checkpoint = _write_eval_dataset(tmp_path)
    path = dataset / "test.jsonl"
    path.write_bytes(path.read_bytes() + b" ")
    output = tmp_path / "eval"
    code, _, err = _main_captured([
        "eval", "detect", "--root", str(tmp_path), "--dataset", "demo", "--checkpoint", str(checkpoint),
        "--output", str(output), "--dry-run",
    ])
    assert code == 1
    assert "checksum mismatch: test.jsonl" in err
    assert not output.exists()


@pytest.mark.parametrize(
    ("storage", "external", "succeeds"),
    [("copy", False, False), ("copy", True, False), ("symlink", False, True), ("symlink", True, False)],
)
def test_storage_paths_are_confined_even_when_bytes_match(
    tmp_path: Path, storage: str, external: bool, succeeds: bool
) -> None:
    root = tmp_path / "root"
    dataset = _write_train_dataset(root)
    document_path = dataset / "dataset.json"
    document = json.loads(document_path.read_text())
    document["storage"] = storage
    document_path.write_text(json.dumps(document))
    image = dataset / "train/0.png"
    target = (tmp_path / "external.png") if external else (root / "raw/source.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(image.read_bytes())
    image.unlink()
    image.symlink_to(os.path.relpath(target, image.parent))
    code, _, err = _main_captured(["train", "detect", "--root", str(root), "--dataset", "demo", "--dry-run"])
    assert code == (0 if succeeds else 1), err
    if not succeeds:
        assert ("symlink" if storage == "copy" else "escaping") in err
    assert not (root / "runs").exists()


def test_symlinked_split_directory_is_rejected(tmp_path: Path) -> None:
    dataset = _write_train_dataset(tmp_path)
    moved = tmp_path / "elsewhere"
    (dataset / "train").rename(moved)
    (dataset / "train").symlink_to(moved, target_is_directory=True)
    code, _, err = _main_captured(["train", "detect", "--root", str(tmp_path), "--dataset", "demo", "--dry-run"])
    assert code == 1
    assert "symlinked image directory" in err


def test_symlinked_index_is_rejected_even_with_matching_bytes(tmp_path: Path) -> None:
    dataset = _write_train_dataset(tmp_path)
    index = dataset / "classes.json"
    target = tmp_path / "outside-classes.json"
    target.write_bytes(index.read_bytes())
    index.unlink()
    index.symlink_to(target)
    code, _, err = _main_captured(["train", "detect", "--root", str(tmp_path), "--dataset", "demo", "--dry-run"])
    assert code == 1
    assert "unsafe generated dataset index" in err


def test_traversal_is_rejected_even_with_matching_index_receipt(tmp_path: Path) -> None:
    dataset = _write_train_dataset(tmp_path)
    index = dataset / "train.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    rows[0]["image"]["path"] = "train/../../outside.png"
    index.write_text("".join(json.dumps(row) + "\n" for row in rows))
    document_path = dataset / "dataset.json"
    document = json.loads(document_path.read_text())
    document["files"]["train.jsonl"].update(
        sha256=hashlib.sha256(index.read_bytes()).hexdigest(), bytes=index.stat().st_size
    )
    document_path.write_text(json.dumps(document))
    code, _, err = _main_captured(["train", "detect", "--root", str(tmp_path), "--dataset", "demo", "--dry-run"])
    assert code == 1
    assert "unsafe" in err


def test_known_novel_boxes_warn_without_claiming_closed_world_safety(tmp_path: Path) -> None:
    dataset = _write_train_dataset(tmp_path)
    document_path = dataset / "dataset.json"
    document = json.loads(document_path.read_text())
    document["annotation_coverage"]["known_novel_boxes_in_base"] = 2
    document_path.write_text(json.dumps(document))
    code, _, err = _main_captured(["train", "detect", "--root", str(tmp_path), "--dataset", "demo", "--dry-run"])
    assert code == 0
    assert "2 annotated novel-class boxes" in err
    assert "excluded from base targets" in err
    assert "not guaranteed closed-world" in err
