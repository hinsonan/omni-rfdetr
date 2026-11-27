#!/usr/bin/env python3
"""Verify that a Hugging Face dataset repository holds a complete depth upload.

The repository listing is compared against the same local files that
``scripts/upload_depth_labels.py`` selects for the chosen layout, so both agree
on the repository paths:

``labels``
    Label files, recipes, manifests and dataset metadata.
``dataset``
    A self-contained ``--storage copy`` dataset directory used as the repo root.
``shards``
    A tar-shard pack produced by ``pack_depth_dataset.py``.

``auto`` prefers a shard pack when one exists, then reads ``storage`` from
``dataset.json``.

Every expected name is checked. Sizes are spot-checked on a small sample because
listing metadata for a six-figure file count is expensive; a wrong size means a
truncated or corrupt object.

Usage:
    export HF_TOKEN=hf_...
    python scripts/verify_depth_upload.py --root /workspace/omni-data \
        --name coco-depth-full --repo-id you/omni-depth-coco --layout auto
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

#: How many times to re-list the repository before giving up.
DEFAULT_ATTEMPTS = 30
#: Seconds between listing attempts.
DEFAULT_DELAY = 10.0
#: Number of files whose remote size is compared with the local size.
SIZE_SAMPLES = 8


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Depth label set and dataset name, e.g. coco-depth-full.")
    parser.add_argument("--repo-id", required=True, help="Hugging Face dataset repo, e.g. user/omni-depth-coco.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("OMNI_DATA_HOME", "omni-depth-full")),
        help="Omni data root (default: $OMNI_DATA_HOME or ./omni-depth-full).",
    )
    parser.add_argument(
        "--layout",
        choices=("auto", "labels", "dataset", "shards"),
        default="auto",
        help="Upload layout to verify; auto prefers a shard pack, then dataset.json (default: auto).",
    )
    parser.add_argument(
        "--pack-dir",
        type=Path,
        default=None,
        help="Tar-shard pack directory for --layout shards (default: <root>/exports/<name>).",
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=DEFAULT_ATTEMPTS,
        help=f"Repository listings to try before failing (default: {DEFAULT_ATTEMPTS}).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY,
        help=f"Seconds between listings (default: {DEFAULT_DELAY}).",
    )
    return parser.parse_args(argv)


def _load_uploader() -> ModuleType:
    """Import ``upload_depth_labels.py`` by path so both scripts share one path mapping.

    Returns:
        The imported uploader module.

    Raises:
        SystemExit: If the sibling script cannot be loaded.
    """
    path = Path(__file__).resolve().with_name("upload_depth_labels.py")
    spec = importlib.util.spec_from_file_location("_omni_upload_depth_labels", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_layout(dataset: Path, pack: Path, layout: str) -> str:
    """Resolve ``auto`` to the layout that is present locally.

    Args:
        dataset: Published ``datasets/depth/<name>`` directory.
        pack: Tar-shard pack directory.
        layout: Requested layout, possibly ``auto``.

    Returns:
        ``shards``, ``labels`` or ``dataset``.

    Raises:
        SystemExit: If ``auto`` is requested and neither a pack nor ``dataset.json`` exists.
    """
    if layout != "auto":
        return layout
    if (pack / "manifest.json").is_file():
        return "shards"
    document = dataset / "dataset.json"
    try:
        metadata = json.loads(document.read_text())
    except (OSError, ValueError) as error:
        raise SystemExit(
            f"Cannot read {document} and no shard pack was found at {pack}: {error}\n"
            "Pass --layout labels, --layout dataset or --layout shards."
        ) from error
    return "dataset" if metadata.get("storage") == "copy" else "labels"


def _expected_files(
    uploader: ModuleType, root: Path, name: str, layout: str, pack_dir: Path | None
) -> tuple[list[Path], Path]:
    """Return the files the uploader would upload, and their repository base.

    Args:
        uploader: Imported ``upload_depth_labels`` module.
        root: Omni data root.
        name: Depth label set and dataset name.
        layout: Resolved layout.
        pack_dir: Tar-shard pack directory, or ``None`` for the default.

    Returns:
        A pair of the local files and the base directory used for repository paths.
    """
    return uploader.upload_manifest(root, name, layout, pack_dir)


def _sample(files: list[Path], base: Path) -> list[Path]:
    """Pick metadata files plus evenly spread samples for the size check.

    Args:
        files: Every expected file.
        base: Directory the repository paths are relative to.

    Returns:
        At most ``SIZE_SAMPLES`` distinct files.
    """
    metadata = {
        path
        for path in files
        if path.relative_to(base).as_posix() in {"dataset.json", "_omni_assets.json", "DATACARD.md", "README.md"}
    }
    if len(files) <= SIZE_SAMPLES * 25:
        return sorted(metadata | set(files))
    step = (len(files) - 1) / (SIZE_SAMPLES - 1)
    picked = {files[round(index * step)] for index in range(SIZE_SAMPLES)}
    return sorted(metadata | picked)


def _size_problems(api: Any, repo_id: str, sample: list[Path], base: Path) -> list[str]:
    """Compare the remote size of each sampled file with its local size.

    Args:
        api: Authenticated ``HfApi`` instance.
        repo_id: Hugging Face dataset repository ID.
        sample: Files to check.
        base: Directory the repository paths are relative to.

    Returns:
        One message per missing or size-mismatched file.
    """
    relative = [path.relative_to(base).as_posix() for path in sample]
    infos = api.get_paths_info(repo_id, relative, repo_type="dataset")
    remote = {getattr(info, "path", None): getattr(info, "size", None) for info in infos}
    problems: list[str] = []
    for path, repo_path in zip(sample, relative, strict=True):
        size = remote.get(repo_path)
        local = path.stat().st_size
        if size is None:
            problems.append(f"{repo_path}: missing from the repository file listing")
        elif size != local:
            problems.append(f"{repo_path}: remote {size} bytes, local {local} bytes")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Poll the repository until every expected file is present, then exit 0.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        Process exit status. Non-zero means the upload is not verified complete.
    """
    args = _parse_args(argv)
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("Set HF_TOKEN to a token that can read the repository.", file=sys.stderr)
        return 1

    from huggingface_hub import HfApi

    uploader = _load_uploader()
    root = args.root.expanduser().resolve()
    dataset = root / "datasets" / "depth" / args.name
    pack = (args.pack_dir or root / "exports" / args.name).expanduser().resolve()
    layout = _resolve_layout(dataset, pack, args.layout)
    files, base = _expected_files(uploader, root, args.name, layout, args.pack_dir)
    expected = {path.relative_to(base).as_posix() for path in files}
    sample = _sample(files, base)
    print(f"Data root: {root}")
    print(f"Repository: {args.repo_id} (dataset)")
    print(f"Layout: {layout}; expecting {len(expected)} file(s), checking {len(sample)} size(s)")

    api = HfApi(token=token)
    for attempt in range(1, args.attempts + 1):
        try:
            remote = set(api.list_repo_files(args.repo_id, repo_type="dataset"))
        except Exception as error:  # network or permission failure: retry, then report
            print(f"Attempt {attempt}/{args.attempts}: cannot list {args.repo_id}: {error}")
            remote = None
        if remote is not None:
            missing = sorted(expected - remote)
            if missing:
                print(
                    f"Attempt {attempt}/{args.attempts}: {len(missing)} of {len(expected)} "
                    f"file(s) missing, first: {missing[:3]}"
                )
            else:
                try:
                    problems = _size_problems(api, args.repo_id, sample, base)
                except Exception as error:  # transient HTTP or listing failure: retry
                    print(f"Attempt {attempt}/{args.attempts}: names complete, size check failed: {error}")
                    problems = [str(error)]
                if not problems:
                    print(f"Verified complete: all {len(expected)} expected files are in {args.repo_id}.")
                    return 0
                for problem in problems[:5]:
                    print(f"  {problem}")
        if attempt < args.attempts:
            time.sleep(args.delay)

    print(
        f"Verification failed after {args.attempts} attempt(s): the upload of {args.name} is not complete.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
