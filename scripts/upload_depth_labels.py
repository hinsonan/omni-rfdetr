#!/usr/bin/env python3
"""Upload a depth dataset to a Hugging Face dataset repository.

Two layouts are supported:

``--layout labels`` (default)
    Upload the label files, recipes, manifests and dataset metadata needed to
    rebuild the collection. Image assets are symlinks into ``raw/`` and are not
    uploaded.

``--layout dataset``
    Upload a self-contained dataset published with ``--storage copy`` as the
    repository root, including RGB images and pseudo-depth labels. The download
    is directly usable by ``omni train depth --collection``.

``--layout shards``
    Upload a pack produced by ``pack_depth_dataset.py``: tar shards, a manifest
    with their SHA-256 digests, an extractor and a README. This keeps a full
    copy inside Hugging Face's file limits and is the recommended public layout.

New repositories are **public** by default; pass ``--private`` only to stage a
private copy. Files are grouped into commits bounded by bytes and file count,
except that one file larger than the bound (a tar shard) is uploaded alone.
Rerunning the same command skips files already in the repository, so an
interrupted upload resumes.

Usage:
    export HF_TOKEN=hf_...   # write token from https://huggingface.co/settings/tokens
    python scripts/upload_depth_labels.py --name coco-depth-full \
        --repo-id you/omni-depth-coco --layout labels --dry-run
    python scripts/upload_depth_labels.py --name coco-depth-full \
        --repo-id you/omni-depth-coco --layout shards
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

#: Conservative default below the documented 1 GB regular-file commit payload.
DEFAULT_BATCH_GB = 0.9
#: Conservative default to keep each commit's operation list small.
DEFAULT_MAX_FILES = 1500
#: Hugging Face recommends fewer than 100k files per repo and 10k per folder.
REPO_FILE_WARNING = 100_000
FOLDER_FILE_WARNING = 10_000


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Depth label set and dataset name, e.g. coco-depth-full.")
    parser.add_argument("--repo-id", required=True, help="Target dataset repo, e.g. user/omni-depth-coco.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("OMNI_DATA_HOME", "omni-depth-full")),
        help="Omni data root (default: $OMNI_DATA_HOME or ./omni-depth-full).",
    )
    parser.add_argument(
        "--layout",
        choices=("labels", "dataset", "shards"),
        default="labels",
        help="Upload labels and metadata, a self-contained copy dataset as the repo root, or a tar-shard pack.",
    )
    parser.add_argument(
        "--pack-dir",
        type=Path,
        default=None,
        help="Tar-shard pack directory for --layout shards (default: <root>/exports/<name>).",
    )
    parser.add_argument("--private", action="store_true", help="Create the repo as private (default: public).")
    parser.add_argument(
        "--batch-gb",
        type=float,
        default=DEFAULT_BATCH_GB,
        help=f"Approximate maximum bytes per commit (default: {DEFAULT_BATCH_GB}).",
    )
    parser.add_argument(
        "--max-files-per-commit",
        type=int,
        default=DEFAULT_MAX_FILES,
        help=f"Maximum files per commit (default: {DEFAULT_MAX_FILES}).",
    )
    parser.add_argument("--num-threads", type=int, default=8, help="Concurrent upload threads per commit (default: 8).")
    parser.add_argument("--no-readme", action="store_true", help="Do not generate a root README for dataset layout.")
    parser.add_argument("--dry-run", action="store_true", help="List what would be uploaded; upload nothing.")
    return parser.parse_args(argv)


def _patterns(name: str) -> list[str]:
    """Return the relative path globs that make up an uploadable label set.

    Args:
        name: Depth dataset name.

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


def _dataset_files(dataset: Path, *, allow_symlink: bool = False) -> list[Path]:
    """List every regular file in a self-contained dataset directory.

    Entries are classified from the directory entry type, so listing a
    symlink-mode publication does not follow every link; on a network mount that
    would cost one metadata request per asset.

    Args:
        dataset: Published ``datasets/depth/<name>`` directory.
        allow_symlink: Accept a symlink-mode dataset, whose assets resolve inside
            the data root. Only the shard packer uses this, because it copies the
            resolved bytes into the archive.

    Returns:
        Sorted absolute file paths, rooted at ``dataset``.

    Raises:
        SystemExit: If the dataset contains symlinks and is therefore not a copy.
    """
    files: list[Path] = []
    links: list[Path] = []
    for path, is_link in _walk_entries(dataset):
        if is_link:
            links.append(path)
        else:
            files.append(path)
    if links and not allow_symlink:
        raise SystemExit(
            f"Dataset is not self-contained: {len(links)} symlink(s), first: {links[0]}\n"
            "Republish it with `omni data prepare depth ... --storage copy` and upload again."
        )
    return sorted(files + links if allow_symlink else files)


def _walk_entries(directory: Path) -> Iterator[tuple[Path, bool]]:
    """Yield every non-directory entry under ``directory`` with its link status.

    Args:
        directory: Directory to walk.

    Yields:
        ``(path, is_symlink)`` pairs, in filesystem order.
    """
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                yield from _walk_entries(Path(entry.path))
            elif entry.is_symlink():
                yield Path(entry.path), True
            elif entry.is_file(follow_symlinks=False):
                yield Path(entry.path), False


def _size_gb(paths: list[Path]) -> float:
    """Return the total size of ``paths`` in GB.

    Args:
        paths: Files to measure.

    Returns:
        Size in gigabytes (10^9 bytes).
    """
    return sum(path.stat().st_size for path in paths) / 1e9


def _batches(paths: list[Path], batch_gb: float, max_files: int) -> list[list[Path]]:
    """Split files into consecutive groups bounded by bytes and file count.

    A single file larger than ``batch_gb`` (a tar shard) forms its own group,
    because a commit cannot split one file across payloads.

    Args:
        paths: Files in upload order.
        batch_gb: Approximate maximum size of each group in GB.
        max_files: Maximum number of files in each group.

    Returns:
        Non-empty groups covering every path once.

    Raises:
        ValueError: If either bound is not positive.
    """
    if batch_gb <= 0:
        raise ValueError("--batch-gb must be positive.")
    if max_files <= 0:
        raise ValueError("--max-files-per-commit must be positive.")
    groups: list[list[Path]] = []
    current: list[Path] = []
    size = 0.0
    for path in paths:
        current.append(path)
        size += path.stat().st_size / 1e9
        if size >= batch_gb or len(current) >= max_files:
            groups.append(current)
            current, size = [], 0.0
    if current:
        groups.append(current)
    return groups


def _check_labels_inputs(root: Path, name: str) -> None:
    """Fail early if the label set or the collection metadata is missing.

    Args:
        root: Omni data root.
        name: Depth label set and dataset name.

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


def _check_dataset_inputs(dataset: Path, *, allow_symlink: bool = False) -> None:
    """Fail early unless ``dataset`` is a complete publication of the right mode.

    Args:
        dataset: Published ``datasets/depth/<name>`` directory.
        allow_symlink: Accept a symlink-mode publication, whose assets still
            resolve inside the data root. Only the shard packer sets it.

    Raises:
        SystemExit: If metadata is absent, malformed, or declares the wrong
            storage mode.
    """
    dataset_doc = dataset / "dataset.json"
    receipt = dataset / "_omni_assets.json"
    missing = [str(path) for path in (dataset_doc, receipt) if not path.is_file()]
    if missing:
        raise SystemExit("Missing dataset metadata:\n  " + "\n  ".join(missing))
    try:
        metadata = json.loads(dataset_doc.read_text())
        payload = json.loads(receipt.read_text())
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot read dataset metadata under {dataset}: {error}") from error
    if metadata.get("kind") != "omni-depth-dataset":
        raise SystemExit(f"Expected an omni-depth-dataset, found kind={metadata.get('kind')!r}.")
    accepted = {"copy", "symlink"} if allow_symlink else {"copy"}
    if metadata.get("storage") not in accepted or payload.get("storage") not in accepted:
        raise SystemExit(
            "Dataset is not self-contained: dataset.json/_omni_assets.json do not declare storage='copy'.\n"
            "Republish it with `omni data prepare depth ... --storage copy` before uploading --layout dataset."
        )


def _pack_dir(root: Path, name: str, pack_dir: Path | None) -> Path:
    """Resolve the tar-shard pack directory for one dataset.

    Args:
        root: Omni data root.
        name: Depth dataset name.
        pack_dir: Explicit pack directory, or ``None`` for the default.

    Returns:
        The resolved pack directory.
    """
    return (pack_dir or root / "exports" / name).expanduser().resolve()


def _check_shard_inputs(pack: Path, name: str) -> dict:
    """Validate a tar-shard pack and return its manifest.

    Args:
        pack: Directory produced by ``pack_depth_dataset.py``.
        name: Depth dataset name the pack must belong to.

    Returns:
        The parsed manifest.

    Raises:
        SystemExit: If files are missing, the manifest is invalid, or a shard
            does not match its recorded size.
    """
    required = (pack / "manifest.json", pack / "README.md", pack / "extract_dataset.py", pack / ".gitattributes")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(
            "Missing tar-shard pack file(s):\n  "
            + "\n  ".join(missing)
            + f"\nRun `python3 scripts/pack_depth_dataset.py --root <root> --name {name} --repo-id <repo>` first."
        )
    try:
        manifest = json.loads((pack / "manifest.json").read_text())
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot read {pack / 'manifest.json'}: {error}") from error
    if manifest.get("kind") != "omni-depth-shards" or manifest.get("schema") != 1:
        raise SystemExit("Pack manifest is not an omni-depth-shards manifest (schema 1).")
    if manifest.get("name") != name:
        raise SystemExit(f"Pack is for {manifest.get('name')!r}, not {name!r}.")
    entries = manifest.get("shards") or []
    if not entries:
        raise SystemExit("Pack manifest lists no shards.")
    for entry in entries:
        relative = entry.get("path", "")
        parts = Path(relative).parts
        if not relative or Path(relative).is_absolute() or ".." in parts or "\\" in relative:
            raise SystemExit(f"Unsafe shard path in manifest: {relative!r}")
        shard = pack / relative
        if not shard.is_file():
            raise SystemExit(f"Missing shard: {shard}")
        if shard.stat().st_size != entry.get("bytes"):
            raise SystemExit(
                f"Shard size mismatch for {shard}: {shard.stat().st_size} bytes, manifest says {entry.get('bytes')}."
            )
    return manifest


def _pack_files(pack: Path) -> list[Path]:
    """List every regular file in a tar-shard pack.

    Args:
        pack: Validated pack directory.

    Returns:
        Sorted absolute file paths.

    Raises:
        SystemExit: If the pack contains symlinks.
    """
    links = sorted(path for path in pack.rglob("*") if path.is_symlink())
    if links:
        raise SystemExit(f"Pack contains symlink(s), first: {links[0]}")
    return sorted(path for path in pack.rglob("*") if path.is_file())


def _readme_bytes(repo_id: str, name: str, dataset: Path) -> bytes:
    """Build a root README from the dataset card and a short usage section.

    Args:
        repo_id: Hugging Face dataset repository ID.
        name: Depth dataset name.
        dataset: Published dataset directory containing ``DATACARD.md``.

    Returns:
        UTF-8 encoded README bytes.
    """
    card = dataset / "DATACARD.md"
    head = card.read_text(encoding="utf-8") if card.is_file() else f"# {name}\n"
    usage = f"""
## Using this dataset

This repository is a self-contained Omni depth dataset published with
`--storage copy`. `train/` and `valid/` contain the RGB images and pseudo-depth
arrays, and `dataset.json` is the entry point.

```bash
hf download {repo_id} --repo-type dataset --local-dir {name}
omni train depth --collection {name} --dry-run
omni train depth --collection {name} --output runs/{name}
```

`_omni_assets.json` records the SHA-256 of every published file. Targets are
relative inverse-depth pseudo-labels from DA3, not metric ground truth.
"""
    return (head.rstrip() + "\n" + usage).encode("utf-8")


def _repo_relative(path: Path, base: Path) -> str:
    """Return the path relative to the upload base as a POSIX string.

    Args:
        path: File inside ``base``.
        base: Data root for labels layout, dataset directory for dataset layout.

    Returns:
        Repository-relative POSIX path.
    """
    return path.relative_to(base).as_posix()


def _warn_limits(files: list[Path], base: Path) -> None:
    """Print warnings when the selected layout exceeds Hugging Face guidance.

    Args:
        files: Files selected for upload.
        base: Root used to group files into folders.
    """
    if len(files) > REPO_FILE_WARNING:
        print(
            f"Warning: {len(files):,} files exceeds the recommended {REPO_FILE_WARNING:,} per repo; "
            "consider tar-sharded packaging or a private repo."
        )
    folders: dict[str, int] = {}
    for path in files:
        parent = path.relative_to(base).parent.as_posix()
        folders[parent] = folders.get(parent, 0) + 1
    if folders:
        folder, count = max(folders.items(), key=lambda item: item[1])
        if count > FOLDER_FILE_WARNING:
            print(
                f"Warning: {count:,} files in '{folder or '.'}' exceeds the recommended "
                f"{FOLDER_FILE_WARNING:,} per folder."
            )


def _upload(args: argparse.Namespace, files: list[Path], base: Path) -> int:
    """Upload files that are not yet in the repository, one bounded commit per batch.

    Args:
        args: Parsed command-line arguments.
        files: Every file selected for upload.
        base: Base directory for repository-relative paths; the dataset directory
            for ``--layout dataset`` and the data root for ``--layout labels``.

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
    if args.layout == "dataset" and not args.no_readme and "README.md" not in remote:
        api.create_commit(
            repo_id=args.repo_id,
            repo_type="dataset",
            operations=[
                CommitOperationAdd(
                    path_in_repo="README.md",
                    path_or_fileobj=_readme_bytes(args.repo_id, args.name, base),
                )
            ],
            commit_message=f"Add {args.name} dataset card",
        )
        print("Uploaded README.md from DATACARD.md")
    pending = [path for path in files if _repo_relative(path, base) not in remote]
    batches = _batches(pending, args.batch_gb, args.max_files_per_commit)
    print(f"Already in repo: {len(files) - len(pending)} files. Uploading {len(pending)} in {len(batches)} commit(s).")
    for index, batch in enumerate(batches, start=1):
        print(f"Commit {index}/{len(batches)}: {len(batch)} files, {_size_gb(batch):.2f} GB")
        operations = [
            CommitOperationAdd(path_in_repo=_repo_relative(path, base), path_or_fileobj=str(path)) for path in batch
        ]
        api.create_commit(
            repo_id=args.repo_id,
            repo_type="dataset",
            operations=operations,
            commit_message=f"Upload {args.name} batch {index}/{len(batches)}",
            num_threads=args.num_threads,
        )
    print(f"Uploaded to https://huggingface.co/datasets/{args.repo_id}")
    return 0


def upload_manifest(
    root: Path, name: str, layout: str, pack_dir: Path | None = None, *, allow_symlink: bool = False
) -> tuple[list[Path], Path]:
    """Select the files one upload layout publishes, with their repository base.

    Other tooling (for example ``verify_depth_upload.py``) uses this to compare a
    repository against exactly what an upload would have sent.

    Args:
        root: Omni data root.
        name: Depth label set and dataset name.
        layout: ``labels``, ``dataset`` or ``shards``.
        pack_dir: Tar-shard pack directory, or ``None`` for ``<root>/exports/<name>``.
        allow_symlink: Accept symlink assets in the ``dataset`` layout. The packer
            passes it because it stores the resolved bytes.

    Returns:
        The selected files and the base directory for repository-relative paths.

    Raises:
        SystemExit: If the inputs required by the layout are missing or invalid.
    """
    if layout == "shards":
        pack = _pack_dir(root, name, pack_dir)
        _check_shard_inputs(pack, name)
        return _pack_files(pack), pack
    dataset = root / "datasets" / "depth" / name
    if layout == "dataset":
        _check_dataset_inputs(dataset, allow_symlink=allow_symlink)
        return _dataset_files(dataset, allow_symlink=allow_symlink), dataset
    _check_labels_inputs(root, name)
    return _select_files(root, _patterns(name)), root


def main(argv: list[str] | None = None) -> int:
    """Validate the selected layout, then upload it (or list it with ``--dry-run``).

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        Process exit status.
    """
    args = _parse_args(argv)
    root = args.root.expanduser().resolve()
    files, base = upload_manifest(root, args.name, args.layout, args.pack_dir)
    npz = sum(1 for path in files if path.suffix == ".npz")
    described = {
        "labels": "data-root paths",
        "dataset": "dataset directory",
        "shards": "tar-shard pack",
    }[args.layout]
    print(f"Data root: {root}")
    print(f"Repository: {args.repo_id} ({'private' if args.private else 'public'})")
    print(f"Layout: {args.layout} ({described})")
    if args.layout == "shards":
        pack = _pack_dir(root, args.name, args.pack_dir)
        pack_repo = json.loads((pack / "manifest.json").read_text()).get("repo_id")
        if pack_repo != args.repo_id:
            print(f"Warning: the pack README targets {pack_repo}, but uploading to {args.repo_id}.")
    print(f"Files: {len(files)} ({npz} label .npz), {_size_gb(files):.2f} GB")
    _warn_limits(files, base)
    batches = _batches(files, args.batch_gb, args.max_files_per_commit)
    print(f"Commits: {len(batches)} at <= {args.batch_gb} GB and <= {args.max_files_per_commit} files")
    if args.layout == "dataset" and not args.no_readme:
        print("README.md would be generated from DATACARD.md when missing.")
    if args.dry_run:
        for path in files[:20]:
            print(f"  {_repo_relative(path, base)}")
        if len(files) > 20:
            print(f"  ... {len(files) - 20} more")
        print("Dry run: nothing uploaded.")
        return 0
    return _upload(args, files, base)


if __name__ == "__main__":
    raise SystemExit(main())
