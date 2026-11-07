"""CLI contract for ``omni train detect`` and ``omni eval detect``.

Every fixture is synthetic and CPU-only: no weights are downloaded, and both
dry-run tests assert that no output directory is created.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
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
from omni.depth_training.training.zero_shot.dataset import deterministic_split

BASE_CLASSES = ["person", "cat", "dog"]
ROWS = 20


def _write_train_dataset(root: Path) -> Path:
    """Write a synthetic base-only detection dataset.

    Args:
        root: Temporary data root.

    Returns:
        The dataset directory holding ``dataset.json``.
    """
    dataset_dir = root / "datasets/detection/demo"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "classes.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "base": BASE_CLASSES,
                "novel": ["bench"],
                "synonyms": {},
                "excluded": [],
                "counts": {"base": len(BASE_CLASSES), "novel": 1},
            }
        )
    )
    rows = [_row(f"demo:{index}", "base", f"raw/demo/{index}.png") for index in range(ROWS)]
    (dataset_dir / "base.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (dataset_dir / "dataset.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "kind": "omni-detection-dataset",
                "name": "demo",
                "protocol": "zsd",
                "class_split": "classes.json",
                "counts": {"base": ROWS, "novel": 0},
                "files": {
                    "base.jsonl": {
                        "path": "datasets/detection/demo/base.jsonl",
                        "sha256": "0" * 64,
                        "bytes": 1,
                    }
                },
            }
        )
    )
    return dataset_dir


def _write_eval_dataset(root: Path) -> tuple[Path, Path]:
    """Write a synthetic novel partition plus the checkpoint file.

    Args:
        root: Temporary data root.

    Returns:
        The dataset directory and an existing (empty) checkpoint path.
    """
    dataset_dir = root / "datasets/detection/demo"
    dataset_dir.mkdir(parents=True)
    image_path = root / "raw/demo/1.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (16, 16), (10, 20, 30)).save(image_path)
    (dataset_dir / "novel.jsonl").write_text(
        json.dumps(_row("demo:1", "novel", "raw/demo/1.png")) + "\n"
    )
    (dataset_dir / "classes.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "base": BASE_CLASSES,
                "novel": ["bench"],
                "synonyms": {},
                "excluded": [],
                "counts": {"base": len(BASE_CLASSES), "novel": 1},
            }
        )
    )
    (dataset_dir / "dataset.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "kind": "omni-detection-dataset",
                "name": "demo",
                "protocol": "zsd",
                "class_split": "classes.json",
                "counts": {"base": 0, "novel": 1},
                "files": {
                    "novel.jsonl": {
                        "path": "datasets/detection/demo/novel.jsonl",
                        "sha256": "0" * 64,
                        "bytes": 1,
                    }
                },
            }
        )
    )
    checkpoint = root / "detection_head.pt"
    checkpoint.write_bytes(b"")
    return dataset_dir, checkpoint


def _row(sample_id: str, partition: str, image: str) -> dict[str, Any]:
    """Build one synthetic detection partition row.

    Args:
        sample_id: Stable row identity used by the deterministic split.
        partition: Partition name recorded on the row.
        image: Root-relative image path.

    Returns:
        A row accepted by the dataset readers and the split helper.
    """
    return {
        "sample_id": sample_id,
        "partition": partition,
        "image": {"path": image, "sha256": "0" * 64, "width": 16, "height": 16},
        "targets": {
            "detection": {
                "annotation_set": "synthetic",
                "boxes": [{"class": "person", "class_id": 0, "bbox": [0, 0, 8, 8], "iscrowd": False}],
            }
        },
    }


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
            rows = [
                json.loads(line)
                for line in (root / "datasets/detection/demo/base.jsonl").read_text().splitlines()
                if line.strip()
            ]
            train, val = deterministic_split(rows, 0.1)
            printed = stdout.getvalue()
            self.assertIn("dataset=demo", printed)
            self.assertIn("protocol=zsd", printed)
            self.assertIn(f"images={ROWS}", printed)
            self.assertIn(f"classes={len(BASE_CLASSES)}", printed)
            self.assertIn(f"train={len(train)} val={len(val)}", printed)
            self.assertIn("epochs=10", printed)
            self.assertIn("effective_batch=8", printed)

    def test_config_is_overridden_by_explicit_flags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_train_dataset(root)
            config = root / "recipe.json"
            config.write_text(json.dumps({"epochs": 3, "val_fraction": 0.0}))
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
            self.assertIn("val_fraction=0", printed)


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
            self.assertIn("novel: 1 rows", printed)


class ParserDefaultsTest(unittest.TestCase):
    def test_train_detect_requires_dataset_and_matches_plan(self) -> None:
        parser = _parser()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["train", "detect"])
        args = parser.parse_args(["train", "detect", "--dataset", "demo"])
        self.assertEqual(args.train_command, "detect")
        self.assertEqual(args.variant, "seg-nano")
        self.assertEqual(args.precision, "fp32")
        self.assertEqual(args.device, "auto")
        self.assertFalse(args.self_check)
        self.assertFalse(args.dry_run)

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
