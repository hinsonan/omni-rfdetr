#!/usr/bin/env python3
"""Upload a depth label set and its metadata to a Hugging Face dataset repo.

Uploads only what is needed to rebuild the collection on another machine:
label files, recipes and manifests, the selection manifests, and the top-level
collection metadata. Image assets are symlinks into raw/ and are never uploaded.

Files go up in batched commits of about ``--batch-gb`` each. Rerunning the same
command skips files already in the repo, so an interrupted upload resumes.

Usage:
    export HF_TOKEN=hf_...   # write token from https://huggingface.co/settings/tokens
    python scripts/upload_depth_labels.py --name coco-depth-full --repo-id you/omni-depth-coco --dry-run
    python scripts/upload_depth_labels.py --name coco-depth-full --repo-id you/omni-depth-coco
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
from pathlib import Path


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Depth label set and collection name, e.g. coco-depth-full.")
    parser.add_argument("--repo-id", required=True, help="Target dataset repo, e.g. user/omni-depth-coco.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("OMNI_DATA_HOME", "omni-depth-full")),
        help="Omni data root (default: $OMNI_DATA_HOME or ./omni-depth-full).",
    )
    parser.add_argument("--private", action="store_true", help="Create the repo as private (default: public).")
    parser.add_argument("--batch-gb", type=float, default=5.0, help="Approximate size of each commit (default: 5).")
    parser.add_argument("--dry-run", action="store_true", help="List what would be uploaded; upload nothing.")
    return parser.parse_args(argv)


def _patterns(name: str) -> list[str]:
    """Return the relative path globs that make up an uploadable label set.

    Args:
        name: Depth label set and collection name.

    Returns:
        Glob patterns relative to the data root.
    """
    return [
        f"labels/depth/{name}/*",
        "selections/*/*/manifest.json",
        f"datasets/depth/{name}/*.json",
        f"datasets/depth/{name}/*.jsonl",
        f"datasets/depth/{name}/DATACARD.md",
    ]


def _select_files(root: Path, patterns: list[str]) -> list[Path]:
    """List regular files under ``root`` matching any pattern, skipping symlinks.

    Args:
        root: Omni data root.
        patterns: Relative glob patterns from ``_patterns``.

    Returns:
        Sorted absolute file paths.
    """
    found: set[Path] = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if any(fnmatch.fnmatch(relative, pattern) for pattern in patterns):
            found.add(path)
    return sorted(found)


def _size_gb(paths: list[Path]) -> float:
    """Return the total size of ``paths`` in GB.

    Args:
        paths: Files to measure.

    Returns:
        Size in gigabytes (10^9 bytes).
    """
    return sum(path.stat().st_size for path in paths) / 1e9


def _batches(paths: list[Path], batch_gb: float) -> list[list[Path]]:
    """Split files into consecutive groups of about ``batch_gb`` each.

    Args:
        paths: Files in upload order.
        batch_gb: Target size of each group in GB.

    Returns:
        Non-empty groups covering every path once.
    """
    groups: list[list[Path]] = []
    current: list[Path] = []
    size = 0.0
    for path in paths:
        current.append(path)
        size += path.stat().st_size / 1e9
        if size >= batch_gb:
            groups.append(current)
            current, size = [], 0.0
    if current:
        groups.append(current)
    return groups


def _check_inputs(root: Path, name: str) -> None:
    """Fail early if the label set or the collection metadata is missing.

    Args:
        root: Omni data root.
        name: Depth label set and collection name.

    Raises:
        SystemExit: If required directories or files are absent.
    """
    labels = root / "labels" / "depth" / name
    dataset_doc = root / "datasets" / "depth" / name / "dataset.json"
    required = (labels / "recipe.json", labels / "manifest.json", labels / "labels", dataset_doc)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(
            f"Missing required path(s) under data root {root}:\n  "
            + "\n  ".join(missing)
            + "\nPass --root or set OMNI_DATA_HOME to the directory that holds labels/ and datasets/."
        )


def _upload(args: argparse.Namespace, root: Path, files: list[Path]) -> int:
    """Upload the files that are not yet in the repo, one commit per batch.

    Args:
        args: Parsed command-line arguments.
        root: Omni data root.
        files: Every file selected for upload.

    Returns:
        Process exit status.
    """
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("Set HF_TOKEN to a write-scoped Hugging Face token.", file=sys.stderr)
        return 1

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    api.create_repo(args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)
    remote = set(api.list_repo_files(args.repo_id, repo_type="dataset"))
    pending = [path for path in files if path.relative_to(root).as_posix() not in remote]
    batches = _batches(pending, args.batch_gb)
    print(f"Already in repo: {len(files) - len(pending)} files. Uploading {len(pending)} in {len(batches)} commit(s).")
    for index, batch in enumerate(batches, start=1):
        operations = [
            CommitOperationAdd(path_in_repo=path.relative_to(root).as_posix(), path_or_fileobj=str(path))
            for path in batch
        ]
        api.create_commit(
            repo_id=args.repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message=f"Upload {args.name} batch {index}/{len(batches)}",
        )
        print(f"Commit {index}/{len(batches)}: {len(batch)} files, {_size_gb(batch):.2f} GB")
    print(f"Uploaded to https://huggingface.co/datasets/{args.repo_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Validate the label set, then upload it (or list it with ``--dry-run``).

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        Process exit status.
    """
    args = _parse_args(argv)
    root = args.root.expanduser().resolve()
    _check_inputs(root, args.name)
    files = _select_files(root, _patterns(args.name))
    npz = sum(1 for path in files if path.suffix == ".npz")
    print(f"Data root: {root}")
    print(f"Files: {len(files)} ({npz} label .npz), {_size_gb(files):.2f} GB")
    if args.dry_run:
        for path in files[:20]:
            print(f"  {path.relative_to(root)}")
        if len(files) > 20:
            print(f"  ... {len(files) - 20} more")
        print("Dry run: nothing uploaded.")
        return 0
    return _upload(args, root, files)


if __name__ == "__main__":
    raise SystemExit(main())
