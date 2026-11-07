"""CLI contract for ``omni train detect`` and ``omni eval detect``.

Every fixture is synthetic and CPU-only: no weights are downloaded, and both
dry-run tests assert that no output directory is created.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any

from factories import REPO_ROOT
from PIL import Image

from omni import main
from omni.depth_training.cli import add_parser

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


def _parser() -> argparse.ArgumentParser:
    """Build the ``omni`` parser without running a command.

    Returns:
        The parser holding every registered subcommand.
    """
    parser = argparse.ArgumentParser(prog="omni")
    commands = parser.add_subparsers(dest="command", required=True)
    add_parser(commands)
    return parser


class HelpTest(unittest.TestCase):
    def test_detect_help_exits_zero_without_importing_torch(self) -> None:
        script = textwrap.dedent(
            """
            import sys

            from omni import main
            from omni.depth_training.cli import add_parser  # noqa: F401

            for argv in (["train", "detect", "--help"], ["eval", "detect", "--help"]):
                try:
                    main(argv)
                except SystemExit as error:
                    if error.code not in (0, None):
                        raise
            assert "torch" not in sys.modules, "the detect CLI imported torch"
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            env={"PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"},
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--dataset", completed.stdout)


class TrainDryRunTest(unittest.TestCase):
    def test_dry_run_prints_counts_and_creates_no_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_train_dataset(root)
            output = root / "runs/detection/demo"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "train",
                        "detect",
                        "--root",
                        str(root),
                        "--dataset",
                        "demo",
                        "--output",
                        str(output),
                        "--dry-run",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertFalse(output.exists())
            printed = stdout.getvalue()
            self.assertIn("dataset=demo", printed)
            self.assertIn("protocol=zsd", printed)
            self.assertIn(f"images={ROWS}", printed)
            self.assertIn(f"classes={len(BASE_CLASSES)}", printed)
            self.assertIn(f"published split: train={TRAIN_ROWS} valid={VALID_ROWS}", printed)
            self.assertIn("epochs=10", printed)
            self.assertIn("effective_batch=8", printed)

    def test_config_is_overridden_by_explicit_flags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_train_dataset(root)
            config = root / "recipe.json"
            config.write_text(json.dumps({"epochs": 3, "batch_size": 4, "val_fraction": 0.0}))
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "train",
                        "detect",
                        "--root",
                        str(root),
                        "--dataset",
                        "demo",
                        "--config",
                        str(config),
                        "--epochs",
                        "5",
                        "--dry-run",
                    ]
                )
            self.assertEqual(code, 0)
            printed = stdout.getvalue()
            self.assertIn("epochs=5", printed)
            self.assertIn("effective_batch=4", printed)
            self.assertIn(f"published split: train={TRAIN_ROWS} valid={VALID_ROWS}", printed)


class EvalDryRunTest(unittest.TestCase):
    def test_dry_run_validates_partitions_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _dataset_dir, checkpoint = _write_eval_dataset(root)
            output = root / "runs/eval/demo"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "eval",
                        "detect",
                        "--root",
                        str(root),
                        "--dataset",
                        "demo",
                        "--checkpoint",
                        str(checkpoint),
                        "--output",
                        str(output),
                        "--dry-run",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertFalse(output.exists())
            printed = stdout.getvalue()
            self.assertIn("dataset=demo", printed)
            self.assertIn("test: 1 rows", printed)

    def test_both_dry_runs_are_model_free_in_fresh_process(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, checkpoint = _write_eval_dataset(root)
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
                [sys.executable, "-c", script, str(root), str(checkpoint)], cwd=REPO_ROOT,
                env={"PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"},
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertFalse((root / "run").exists())


class DatasetSafetyTest(unittest.TestCase):
    def test_copied_dataset_stays_loadable_after_moving_away_from_root(self) -> None:
        with tempfile.TemporaryDirectory() as destination:
            copied = Path(destination) / "standalone"
            with tempfile.TemporaryDirectory() as source:
                dataset = _write_train_dataset(Path(source))
                shutil.copytree(dataset, copied)
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                result = main(["train", "detect", "--root", destination, "--dataset", str(copied), "--dry-run"])
            self.assertEqual(result, 0)
            self.assertFalse((Path(destination) / "runs").exists())

    def test_tampered_class_and_partition_indexes_fail_before_use(self) -> None:
        for name in ("classes.json", "train.jsonl", "valid.jsonl", "test.jsonl", "support.jsonl", "query.jsonl"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                dataset = _write_train_dataset(root, with_few_shot=True)
                target = dataset / name
                target.write_bytes(target.read_bytes() + b" ")
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                    result = main(["train", "detect", "--root", str(root), "--dataset", "demo", "--dry-run"])
                self.assertEqual(result, 1)
                self.assertIn(f"checksum mismatch: {name}", stderr.getvalue())
                self.assertFalse((root / "runs").exists())

    def test_eval_dry_run_rejects_tampered_novel_test_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, checkpoint = _write_eval_dataset(root)
            path = dataset / "test.jsonl"
            path.write_bytes(path.read_bytes() + b" ")
            output = root / "eval"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                result = main(["eval", "detect", "--root", str(root), "--dataset", "demo", "--checkpoint",
                               str(checkpoint), "--output", str(output), "--dry-run"])
            self.assertEqual(result, 1)
            self.assertIn("checksum mismatch: test.jsonl", stderr.getvalue())
            self.assertFalse(output.exists())

    def test_storage_paths_are_confined_even_when_bytes_match(self) -> None:
        for storage, external, succeeds in (("copy", False, False), ("copy", True, False),
                                            ("symlink", False, True), ("symlink", True, False)):
            with self.subTest(storage=storage, external=external), tempfile.TemporaryDirectory() as directory:
                base = Path(directory)
                root = base / "root"
                dataset = _write_train_dataset(root)
                document_path = dataset / "dataset.json"
                document = json.loads(document_path.read_text())
                document["storage"] = storage
                document_path.write_text(json.dumps(document))
                image = dataset / "train/0.png"
                target = (base / "external.png") if external else (root / "raw/source.png")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(image.read_bytes())
                image.unlink()
                image.symlink_to(os.path.relpath(target, image.parent))
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                    result = main(["train", "detect", "--root", str(root), "--dataset", "demo", "--dry-run"])
                self.assertEqual(result, 0 if succeeds else 1, stderr.getvalue())
                if not succeeds:
                    self.assertIn("symlink" if storage == "copy" else "escaping", stderr.getvalue())
                self.assertFalse((root / "runs").exists())

    def test_symlinked_split_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = _write_train_dataset(root)
            moved = root / "elsewhere"
            (dataset / "train").rename(moved)
            (dataset / "train").symlink_to(moved, target_is_directory=True)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                result = main(["train", "detect", "--root", str(root), "--dataset", "demo", "--dry-run"])
            self.assertEqual(result, 1)
            self.assertIn("symlinked image directory", stderr.getvalue())

    def test_symlinked_index_is_rejected_even_with_matching_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = _write_train_dataset(root)
            index = dataset / "classes.json"
            target = root / "outside-classes.json"
            target.write_bytes(index.read_bytes())
            index.unlink()
            index.symlink_to(target)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                result = main(["train", "detect", "--root", str(root), "--dataset", "demo", "--dry-run"])
            self.assertEqual(result, 1)
            self.assertIn("unsafe generated dataset index", stderr.getvalue())

    def test_traversal_is_rejected_even_with_matching_index_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = _write_train_dataset(root)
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
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                result = main(["train", "detect", "--root", str(root), "--dataset", "demo", "--dry-run"])
            self.assertEqual(result, 1)
            self.assertIn("unsafe", stderr.getvalue())

    def test_known_novel_boxes_warn_without_claiming_closed_world_safety(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = _write_train_dataset(root)
            document_path = dataset / "dataset.json"
            document = json.loads(document_path.read_text())
            document["annotation_coverage"]["known_novel_boxes_in_base"] = 2
            document_path.write_text(json.dumps(document))
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                result = main(["train", "detect", "--root", str(root), "--dataset", "demo", "--dry-run"])
            self.assertEqual(result, 0)
            self.assertIn("2 annotated novel-class boxes", stderr.getvalue())
            self.assertIn("excluded from base targets", stderr.getvalue())
            self.assertIn("not guaranteed closed-world", stderr.getvalue())


class ParserDefaultsTest(unittest.TestCase):
    def test_train_detect_requires_dataset_and_matches_plan(self) -> None:
        parser = _parser()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(main(["train", "detect"]), 1)
        self.assertIn("--dataset is required", stderr.getvalue())
        args = parser.parse_args(["train", "detect", "--dataset", "demo"])
        self.assertEqual(args.train_command, "detect")
        self.assertEqual(args.variant, "seg-nano")
        self.assertEqual(args.precision, "fp32")
        self.assertEqual(args.device, "auto")
        self.assertFalse(args.self_check)
        self.assertFalse(args.dry_run)

    def test_train_self_check_needs_no_dataset(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["train", "detect", "--self-check"]), 0)

    def test_eval_detect_requires_inputs_and_defaults_to_zsd(self) -> None:
        parser = _parser()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["eval", "detect", "--dataset", "demo", "--output", "run"])
        args = parser.parse_args(
            [
                "eval",
                "detect",
                "--dataset",
                "demo",
                "--checkpoint",
                "head.pt",
                "--output",
                "run",
            ]
        )
        self.assertEqual(args.eval_command, "detect")
        self.assertEqual(args.mode, "zsd")
        self.assertEqual(args.alpha, 0.5)
        self.assertEqual(args.support_aggregate, "per_image")
        self.assertEqual(args.threshold, 0.0)
        self.assertEqual(args.nms_iou, 0.5)
        self.assertEqual(args.top_k, 100)
        self.assertEqual(args.precision, "auto")
        self.assertIsNone(args.shots)
        self.assertFalse(args.generalized)


if __name__ == "__main__":
    unittest.main()
