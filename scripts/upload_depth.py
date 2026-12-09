#!/usr/bin/env python3
"""Pack an image directory and its teacher cache into tar shards and push them to Hugging Face.

A depth dataset is now two things: a directory of images and the teacher cache that
labels it. Both go into one dataset repository as tar shards, because a warm cache is
tens of thousands of small files and repositories handle a handful of large files far
better than a directory tree.

The cache is keyed on the *absolute* image root, so the consumer must mount the images
at the same path the producer used. The script enforces that instead of shipping a
cache that will silently miss every entry on the other side.

Usage:
    HF_TOKEN=hf_... python scripts/upload_depth.py \\
        --images /data/frames --cache /data/frames.cache \\
        --repo-id you/omni-depth-coco

    # Rehearse without uploading:
    python scripts/upload_depth.py --images /data/frames --dry-run

Consumer side:
    hf download you/omni-depth-coco --repo-type dataset --local-dir omni-depth-coco
    python omni-depth-coco/extract_dataset.py --output /data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

#: Read size for hashing and copying.
CHUNK = 1024 * 1024
#: Directories and suffixes that never belong in a published shard.
SKIP_NAMES = {"__pycache__", "tmp"}
SKIP_SUFFIXES = (".lock", ".tmp", ".pyc")


def main(argv: list[str] | None = None) -> int:
    """Run the packer and optional upload.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        Process exit status.
    """
    args = _parse_args(argv)
    images = args.images.expanduser().resolve()
    if not images.is_dir():
        raise SystemExit(f"--images is not a directory: {images}")
    cache = _resolve_cache(args, images)
    if cache is not None:
        _check_cache_root(cache, images)
    sources = [("images", images)] + ([("cache", cache)] if cache is not None else [])
    files = list(_iter_payload(sources))
    if not files:
        raise SystemExit("Nothing to pack: the selected directories are empty.")
    total = sum(item[2] for item in files)
    print(f"Packing {len(files)} file(s), {total / 2**30:.2f} GiB from {images}")
    if cache is not None:
        print(f"Cache: {cache}")

    if args.dry_run:
        for top, relative, size, _path in files[:10]:
            print(f"  {top}/{relative} ({size / 1024:.0f} KiB)")
        print(f"  ... {max(0, len(files) - 10)} more")
        print(f"Would write shards to {args.out} and upload to {args.repo_id}.")
        return 0

    staging = _staging_dir(args)
    shards = _write_shards(files, staging, args.shard_gb)
    manifest = {
        "schema": 1,
        "kind": "omni-depth-shards",
        "name": args.repo_id.split("/")[-1],
        "repo_id": args.repo_id,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "image_root": str(images),
        "dataset_bytes": total,
        "dataset_files": len(files),
        "shards": shards,
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _copy_extractor(staging)
    (staging / "README.md").write_text(_readme(args.repo_id, images, cache, manifest))
    print(f"Wrote {len(shards)} shard(s), {total / 2**30:.2f} GiB, to {staging}")

    if args.repo_id:
        _upload(staging, args.repo_id, args.private)
    else:
        print("No --repo-id given; the shards are local only.")
    print("\nConsumer side:")
    print(f"  hf download {args.repo_id or '<repo>'} --repo-type dataset --local-dir omni-depth")
    print("  python omni-depth/extract_dataset.py --output <parent of image root>")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True, help="Image directory to publish.")
    parser.add_argument(
        "--cache", type=Path, help="Teacher cache; defaults to the sibling <images>.cache when present."
    )
    parser.add_argument("--repo-id", default="", help="Hugging Face dataset repo, e.g. user/omni-depth-coco.")
    parser.add_argument("--private", action="store_true", help="Create the repository private.")
    parser.add_argument("--out", type=Path, help="Staging directory; defaults to <images>.export.")
    parser.add_argument("--shard-gb", type=float, default=2.0, help="Target size of one tar shard (default: 2).")
    parser.add_argument("--no-extract-copy", action="store_true", help="Do not bundle extract_dataset.py.")
    parser.add_argument("--dry-run", action="store_true", help="List what would be packed; write and upload nothing.")
    return parser.parse_args(argv)


def _resolve_cache(args: argparse.Namespace, images: Path) -> Path | None:
    """Pick the cache directory to publish.

    Args:
        args: Parsed arguments.
        images: Resolved image directory.

    Returns:
        The cache directory, or ``None`` when there is none to ship.
    """
    if args.cache is not None:
        cache = args.cache.expanduser().resolve()
        if not cache.is_dir():
            raise SystemExit(f"--cache is not a directory: {cache}")
        return cache
    sibling = Path(f"{images}.cache")
    return sibling if sibling.is_dir() else None


def _check_cache_root(cache: Path, images: Path) -> None:
    """Refuse to ship a cache that was keyed to a different absolute image root.

    Args:
        cache: Cache directory.
        images: Image directory being published.

    Raises:
        SystemExit: If the recorded root differs, because every key would miss.
    """
    index = cache / "index.json"
    if not index.is_file():
        raise SystemExit(f"{cache} has no index.json; run one training pass before publishing it.")
    recorded = json.loads(index.read_text()).get("image_root")
    if recorded != str(images):
        raise SystemExit(
            f"Cache was built for image root {recorded!r}, not {str(images)!r}.\n"
            "Cache keys include the absolute root, so the published cache would miss every entry.\n"
            "Publish it only if the consumer mounts the images at the same path, or re-label there."
        )


def _iter_payload(sources: list[tuple[str, Path]]) -> Iterator[tuple[str, str, int, Path]]:
    """Yield every publishable file, deterministically and without following symlinks.

    Args:
        sources: ``(name, directory)`` pairs that become top-level shard directories.

    Yields:
        ``(top, relative, size, path)`` per regular file, sorted per source.
    """
    for top, root in sources:
        found: list[tuple[str, int, Path]] = []
        for directory, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(name for name in dirnames if name not in SKIP_NAMES)
            for name in sorted(filenames):
                if name.endswith(SKIP_SUFFIXES):
                    continue
                path = Path(directory) / name
                if path.is_symlink() or not path.is_file():
                    continue
                found.append((path.relative_to(root).as_posix(), path.stat().st_size, path))
        for relative, size, path in sorted(found):
            yield top, relative, size, path


def _staging_dir(args: argparse.Namespace) -> Path:
    """Create an empty staging directory unless a dry run is requested.

    Args:
        args: Parsed arguments.

    Returns:
        The staging directory.
    """
    images = args.images.expanduser().resolve()
    staging = (args.out or Path(f"{images}.export")).expanduser().resolve()
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    return staging


def _write_shards(
    files: list[tuple[str, str, int, Path]], staging: Path, shard_gb: float
) -> list[dict[str, object]]:
    """Write deterministic tar shards and return their manifest entries.

    Args:
        files: ``(top, relative, size, path)`` payload tuples.
        staging: Directory receiving ``shard-XXXX.tar``.
        shard_gb: Target size of one shard in gigabytes.

    Returns:
        Manifest entries with ``path``, ``bytes``, ``sha256`` and ``files``.
    """
    limit = int(max(0.001, shard_gb) * 2**30)
    shards: list[dict[str, object]] = []
    index = 0
    archive: tarfile.TarFile | None = None
    current = 0
    counted = 0
    for top, relative, size, path in files:
        if archive is None or (counted and current + size > limit):
            if archive is not None:
                archive.close()
                shards.append(_shard_entry(staging, index, counted))
            index += 1
            archive = tarfile.open(staging / f"shard-{index:04d}.tar", "w")
            current, counted = 0, 0
        _add_regular(archive, path, f"{top}/{relative}", size)
        current += size
        counted += 1
    if archive is not None:
        archive.close()
        shards.append(_shard_entry(staging, index, counted))
    return shards


def _add_regular(archive: tarfile.TarFile, path: Path, arcname: str, size: int) -> None:
    """Add one file to a shard as a regular entry, dereferencing any symlink.

    Args:
        archive: Open tar archive.
        path: Source file.
        arcname: Member name inside the shard.
        size: File size in bytes.
    """
    info = tarfile.TarInfo(arcname)
    info.size = size
    info.mode = 0o644
    info.mtime = int(path.stat().st_mtime)
    with path.open("rb") as source:
        archive.addfile(info, source)


def _shard_entry(staging: Path, index: int, files: int) -> dict[str, object]:
    """Describe one finished shard for the manifest.

    Args:
        staging: Staging directory.
        index: 1-based shard number.
        files: Number of members written.

    Returns:
        A manifest entry.
    """
    path = staging / f"shard-{index:04d}.tar"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest(), "files": files}


def _copy_extractor(staging: Path) -> None:
    """Bundle the extractor beside the shards so the repo is self-unpacking.

    Args:
        staging: Staging directory.
    """
    source = Path(__file__).resolve().parent / "extract_dataset.py"
    if source.is_file():
        shutil.copyfile(source, staging / "extract_dataset.py")


def _readme(repo_id: str, images: Path, cache: Path | None, manifest: dict[str, object]) -> str:
    """Render the repository card.

    Args:
        repo_id: Target repository.
        images: Image directory that was packed.
        cache: Cache directory that was packed, or ``None``.
        manifest: Manifest written beside the shards.

    Returns:
        Markdown text.
    """
    parts = [
        f"# {repo_id}",
        "",
        "An Omni depth dataset: an image directory and, when present, the DA3 teacher cache that labels it.",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Images | `{images}` |",
        f"| Cache | `{cache}` |" if cache is not None else "| Cache | none |",
        f"| Files | {manifest['dataset_files']} |",
        f"| Bytes | {manifest['dataset_bytes']} |",
        f"| Shards | {len(manifest['shards'])} |",
        f"| Image root at pack time | `{manifest['image_root']}` |",
        "",
        "## Use",
        "",
        "```bash",
        f"hf download {repo_id} --repo-type dataset --local-dir omni-depth",
        "python omni-depth/extract_dataset.py --output /data",
        "```",
        "",
        "Cache keys include the absolute image root, so extract to the same path the producer",
        "used, or the first epoch will re-label everything.",
        "",
    ]
    return "\n".join(parts)


def _upload(staging: Path, repo_id: str, private: bool) -> None:
    """Create the repository and upload the staging directory.

    Args:
        staging: Directory holding shards, manifest, extractor and card.
        repo_id: Target repository.
        private: Whether to create it private.
    """
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("Set HF_TOKEN to a write-scoped token before uploading.")
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(staging),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Publish image directory and teacher cache as shards",
    )
    print(f"Uploaded {staging} to https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    sys.exit(main())
