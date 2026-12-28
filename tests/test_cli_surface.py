"""CLI surface contract: help is model-free, and ``--dry-run`` writes nothing.

Each help row runs in a fresh interpreter, so ``torch`` can only be absent when
the command path never imported it. Each dry-run row runs against a root that
does not exist yet; a row passes only when the process exits with the documented
code and the root was not created.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from factories import REPO_ROOT

from omni import main

SRC = REPO_ROOT / "src"

_HELP_SCRIPT = """
import runpy, sys
sys.argv = ["omni", *sys.argv[1:]]
try:
    runpy.run_module("omni", run_name="__main__")
finally:
    print("torch_imported=" + str("torch" in sys.modules), file=sys.stderr)
"""

# (arguments, text the help output must contain)
HELP_CASES = [
    (["--help"], "usage: omni"),
    (["data", "--help"], "usage: omni data"),
    (["data", "fetch", "--help"], "--profile"),
    (["data", "prepare", "--help"], "standard"),
    (["train", "--help"], "detect"),
    (["eval", "--help"], "detect"),
    (["train", "depth", "--help"], "--collection"),
    (["eval", "depth", "--help"], "--benchmarks"),
    (["train", "detect", "--help"], "--dataset"),
    (["eval", "detect", "--help"], "--checkpoint"),
    (["data", "view", "--help"], "--root"),
    (["inference", "--help"], "export"),
    (["inference", "export", "--help"], "--dynamic-batch"),
    (["inference", "benchmark", "--help"], "--runtimes"),
    (["model", "--help"], "upload"),
    (["model", "merge", "--help"], "--onnx"),
    (["model", "adapter", "--help"], "--checkpoint"),
    (["model", "upload", "--help"], "--repo-id"),
]

# (arguments without --root/--dry-run, documented exit code). ``{root}`` expands to the fresh root.
DRY_RUN_CASES = [
    (["data", "fetch", "--profile", "smoke"], 0),
    (["data", "prepare", "standard", "--name", "x", "--train-selection", "nope", "--val-fraction", "0.1"], 1),
    (["data", "prepare", "depth", "--name", "x", "--train-selection", "nope", "--val-fraction", "0.1",
      "--auto-label"], 1),
    (["data", "prepare", "detection", "--name", "x", "--base-selection", "nope"], 1),
    (["train", "depth", "--collection", "nope", "--output", "{root}/runs/depth"], 1),
    (["train", "depth", "--images", "{root}/missing-images", "--output", "{root}/runs/depth"], 1),
    (["eval", "depth", "--allow-untrained", "--output", "{root}/runs/eval"], 1),
    (["train", "detect", "--dataset", "nope", "--output", "{root}/runs/detect"], 1),
    (["eval", "detect", "--dataset", "nope", "--checkpoint", "{root}/head.pt", "--output", "{root}/runs/eval"], 1),
]


def _case_id(value: object) -> str:
    """Render a parametrized argument list or exit code as a readable test id.

    Args:
        value: Argument list, or the expected exit code.

    Returns:
        The joined arguments, or the code as text.
    """
    return " ".join(value) if isinstance(value, list) else str(value)


def _run_help(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    """Run ``omni`` in a fresh interpreter and report whether torch was imported.

    Args:
        arguments: Arguments after the program name.

    Returns:
        The finished process; its stderr ends with ``torch_imported=<bool>``.
    """
    return subprocess.run(
        [sys.executable, "-c", _HELP_SCRIPT, *arguments],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(("arguments", "expected"), HELP_CASES, ids=_case_id)
def test_help_exits_zero_without_importing_torch(arguments: list[str], expected: str) -> None:
    completed = _run_help(arguments)
    assert completed.returncode == 0, completed.stderr
    assert expected in completed.stdout
    assert "torch_imported=False" in completed.stderr


def test_data_list_is_model_free_and_succeeds() -> None:
    assert main(["data", "list"]) == 0


@pytest.mark.parametrize(("arguments", "code"), DRY_RUN_CASES, ids=_case_id)
def test_dry_run_exits_as_documented_and_writes_nothing(tmp_path: Path, arguments: list[str], code: int) -> None:
    root = tmp_path / "root"
    expanded = [argument.format(root=root) for argument in arguments]
    completed = subprocess.run(
        [sys.executable, "-m", "omni", *expanded, "--root", str(root), "--dry-run"],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == code, completed.stderr
    assert not root.exists()


def test_train_detect_without_dataset_is_rejected_before_any_work(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["train", "detect"]) == 1
    assert "--dataset is required" in capsys.readouterr().err


def test_eval_detect_without_checkpoint_is_a_parser_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["eval", "detect", "--dataset", "demo", "--output", str(tmp_path / "run")])
    assert raised.value.code == 2
