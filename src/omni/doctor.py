"""``omni doctor``: lightweight, model-free environment checks.

The checks inspect Python, installed packages, CUDA, the data root and disk
space without downloading weights or loading a model. An optional ``--bundle``
verifies a packaged model bundle's manifest and file hashes.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Any

#: Default Omni data root when ``OMNI_DATA_HOME`` is unset.
DEFAULT_DATA_HOME = "~/.cache/omni-rfdetr/data"
MIN_PYTHON = (3, 10)
DISK_FAIL_BYTES = 1 * 1024**3
DISK_WARN_BYTES = 10 * 1024**3

#: ``(import name, distribution name)`` pairs required for the core package.
REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("rfdetr", "rfdetr"),
)

#: Alternate distribution names for modules published under another wheel name.
DISTRIBUTION_ALIASES: dict[str, tuple[str, ...]] = {"onnxruntime": ("onnxruntime-gpu",)}

#: Optional extras declared in ``pyproject.toml`` and their import names.
OPTIONAL_EXTRAS: dict[str, tuple[tuple[str, str], ...]] = {
    "data": (("h5py", "h5py"), ("scipy", "scipy")),
    "pseudo": (
        ("omegaconf", "omegaconf"),
        ("einops", "einops"),
        ("addict", "addict"),
        ("cv2", "opencv-python-headless"),
    ),
    "viewer": (("gradio", "gradio"), ("matplotlib", "matplotlib")),
    "train": (
        ("pycocotools", "pycocotools"),
        ("scipy", "scipy"),
        ("tensorboard", "tensorboard"),
        ("torchmetrics", "torchmetrics"),
    ),
    "eval": (
        ("pycocotools", "pycocotools"),
        ("scipy", "scipy"),
        ("pandas", "pandas"),
        ("torchmetrics", "torchmetrics"),
    ),
    "depth": (("transformers", "transformers"),),
    "export": (
        ("onnx", "onnx"),
        ("onnxruntime", "onnxruntime"),
        ("onnxconverter_common", "onnxconverter-common"),
    ),
    "openvino": (("openvino", "openvino"), ("nncf", "nncf")),
    "viz": (("matplotlib", "matplotlib"), ("pandas", "pandas")),
}


@dataclass(frozen=True)
class CheckResult:
    """One pass, warn or fail result printed by ``omni doctor``."""

    name: str
    status: str
    detail: str


def add_parser(subparsers: Any) -> None:
    """Register the model-free environment diagnostic command.

    Args:
        subparsers: Top-level argparse subparser group.
    """
    parser = subparsers.add_parser(
        "doctor",
        help="Check Python, imports, CUDA, data root and optional model bundle (no weights loaded)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help=f"Data root to check (default: $OMNI_DATA_HOME or {DEFAULT_DATA_HOME})",
    )
    parser.add_argument("--bundle", type=Path, help="Optional model bundle folder or model.json to verify")


def run(args: argparse.Namespace) -> int:
    """Print every environment check and return nonzero when a required check fails.

    Args:
        args: Parsed command-line arguments.

    Returns:
        ``0`` when no check failed, ``1`` otherwise.
    """
    root, source = _resolve_data_root(args.data_root)
    checks = [
        _python_check(),
        *_package_checks(),
        _cuda_check(),
        _data_root_check(root, source),
        _disk_check(root),
    ]
    if args.bundle is not None:
        checks.append(_bundle_check(args.bundle))
    return _report(checks)


def _resolve_data_root(value: Path | None) -> tuple[Path, str]:
    """Resolve the checked data root and name where it came from."""
    if value is not None:
        raw, source = value, "--data-root"
    elif os.environ.get("OMNI_DATA_HOME"):
        raw, source = Path(os.environ["OMNI_DATA_HOME"]), "OMNI_DATA_HOME"
    else:
        raw, source = Path(DEFAULT_DATA_HOME), "default"
    return raw.expanduser().resolve(), source


def _python_check(version: tuple[int, ...] | None = None) -> CheckResult:
    """Check the Python version against the supported minimum.

    Args:
        version: Optional ``(major, minor, ...)`` tuple for tests; defaults to the running Python.

    Returns:
        The Python version check result.
    """
    if version is not None:
        info: tuple[int, ...] = tuple(version)
    else:
        info = (sys.version_info.major, sys.version_info.minor, sys.version_info.micro)
    current = ".".join(str(part) for part in info[:3])
    required = f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}"
    if info[:2] >= MIN_PYTHON:
        return CheckResult("python", "pass", f"Python {current} (requires >= {required})")
    return CheckResult("python", "fail", f"Python {current} is too old; requires >= {required}")


def _package_checks() -> list[CheckResult]:
    """Check required imports and each optional extra group.

    Returns:
        One result for the required packages and one per optional extra.
    """
    results = [_package_group_check("required imports", REQUIRED_PACKAGES, required=True)]
    for extra, packages in OPTIONAL_EXTRAS.items():
        results.append(
            _package_group_check(
                f"extra '{extra}'",
                packages,
                required=False,
                hint=f"pip install -e '.[{extra}]'",
            )
        )
    return results


def _package_group_check(
    label: str,
    packages: Sequence[tuple[str, str]],
    *,
    required: bool,
    hint: str = "pip install -e .",
) -> CheckResult:
    """Check one group of ``(import, distribution)`` packages.

    Args:
        label: Group label shown in the result.
        packages: Package pairs to check.
        required: Whether missing packages fail rather than warn.
        hint: Install command shown when packages are missing.

    Returns:
        A pass result with versions, or a warning/failure naming missing imports.
    """
    missing = [module for module, _distribution in packages if not _installed(module)]
    if missing:
        status = "fail" if required else "warn"
        return CheckResult(label, status, f"missing {', '.join(missing)}; install with {hint}")
    versions = ", ".join(f"{module} {_version(distribution) or 'unknown'}" for module, distribution in packages)
    return CheckResult(label, "pass", versions)


def _installed(module: str) -> bool:
    """Return whether a module is importable without importing it."""
    try:
        return find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _version(distribution: str) -> str | None:
    """Return an installed distribution version, or ``None`` when absent."""
    for name in (distribution, *DISTRIBUTION_ALIASES.get(distribution, ())):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def _cuda_check() -> CheckResult:
    """Check CUDA availability and supported half-precision types."""
    available, detail = _probe_cuda()
    return CheckResult("cuda", "pass" if available else "warn", detail)


def _probe_cuda() -> tuple[bool, str]:
    """Report whether CUDA is available, its devices and fp16/bf16 support.

    Returns:
        ``(available, detail)``; ``available`` is false when torch is missing or CUDA is absent.
    """
    if not _installed("torch"):
        return False, "torch is not installed"
    try:
        import torch
    except ImportError as error:
        return False, f"torch could not be imported: {error}"
    if not torch.cuda.is_available():
        return False, "CUDA is not available; CPU workflows work, GPU training needs a CUDA build"
    devices: list[str] = []
    fp16 = False
    bf16 = False
    for index in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(index)
        major, minor = torch.cuda.get_device_capability(index)
        fp16 = fp16 or (major, minor) >= (5, 3)
        bf16 = bf16 or (major, minor) >= (8, 0)
        devices.append(f"{name} (sm_{major}{minor})")
    detail = f"{len(devices)} device(s): {', '.join(devices)}; fp16={fp16} bf16={bf16}"
    return True, detail


def _data_root_check(root: Path, source: str) -> CheckResult:
    """Check the selected data root exists or can be created.

    Args:
        root: Resolved data root.
        source: Where the root came from (``--data-root``, ``OMNI_DATA_HOME`` or default).

    Returns:
        Pass when the root is a directory, warn when it does not exist yet, fail when it is a file.
    """
    if root.exists() and not root.is_dir():
        return CheckResult("data root", "fail", f"{source}: {root} exists but is not a directory")
    if root.is_dir():
        return CheckResult("data root", "pass", f"{source}: {root} (exists)")
    return CheckResult("data root", "warn", f"{source}: {root} does not exist yet; data commands create it")


def _disk_check(root: Path) -> CheckResult:
    """Check free disk space on the filesystem that will hold the data root.

    Args:
        root: Data root whose nearest existing ancestor is inspected.

    Returns:
        Pass for ample space, warn below the recommended reserve, fail below the minimum.
    """
    free = _disk_free(root)
    if free is None:
        return CheckResult("disk space", "warn", f"could not determine free space for {root}")
    detail = f"{_format_gib(free)} free for {root}"
    if free < DISK_FAIL_BYTES:
        return CheckResult("disk space", "fail", f"{detail}; at least {_format_gib(DISK_FAIL_BYTES)} required")
    if free < DISK_WARN_BYTES:
        return CheckResult("disk space", "warn", f"{detail}; below {_format_gib(DISK_WARN_BYTES)} recommended")
    return CheckResult("disk space", "pass", detail)


def _disk_free(path: Path) -> int | None:
    """Return free bytes on the filesystem holding ``path`` or its nearest existing ancestor.

    Args:
        path: Path to inspect, which may not exist.

    Returns:
        Free bytes, or ``None`` when the filesystem cannot be queried.
    """
    target = _nearest_existing(path)
    if target is None:
        return None
    try:
        return int(shutil.disk_usage(target).free)
    except OSError:
        return None


def _nearest_existing(path: Path) -> Path | None:
    """Return ``path`` or its closest existing ancestor."""
    candidate = path
    while True:
        if candidate.exists():
            return candidate
        if candidate.parent == candidate:
            return None
        candidate = candidate.parent


def _format_gib(value: int) -> str:
    """Format a byte count in GiB for doctor output."""
    return f"{value / 2**30:.1f} GiB"


def _bundle_check(bundle: Path) -> CheckResult:
    """Verify an optional model bundle manifest and its file hashes.

    Args:
        bundle: Bundle folder or ``model.json`` path.

    Returns:
        Pass when every listed file verifies, fail otherwise.
    """
    try:
        from omni.models.bundle import read_bundle_manifest, verify_bundle_files

        root = bundle.expanduser().resolve()
        manifest = read_bundle_manifest(root)
        if root.is_file():
            root = root.parent
        verify_bundle_files(root, manifest)
    except (OSError, ValueError, ImportError) as error:
        return CheckResult("model bundle", "fail", str(error))
    files = len(manifest.get("files") or [])
    return CheckResult(
        "model bundle",
        "pass",
        f"{manifest.get('name', root.name)}: {files} file(s) verified at {root}",
    )


def _report(checks: Sequence[CheckResult]) -> int:
    """Print each check and a pass/warn/fail summary.

    Args:
        checks: Check results in display order.

    Returns:
        ``1`` when any check failed, else ``0``.
    """
    for check in checks:
        print(f"{check.status.upper():<4} {check.name}: {check.detail}")
    passed = sum(check.status == "pass" for check in checks)
    warned = sum(check.status == "warn" for check in checks)
    failed = sum(check.status == "fail" for check in checks)
    print(f"Summary: {passed} passed, {warned} warned, {failed} failed")
    return 1 if failed else 0
