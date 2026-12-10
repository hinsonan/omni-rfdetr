#!/usr/bin/env python3
"""Extract an Omni depth dataset published as tar shards.

The repository holds tar shards, a ``manifest.json`` with their SHA-256
digests, and this script. Every shard's size and digest are verified before any
file is written, and members are restricted to regular files with safe relative
paths.

Usage:
    hf download you/omni-depth-coco --repo-type dataset --local-dir omni-depth
    python omni-depth/extract_dataset.py --output /data
    omni train depth --images /data/images --cache /data/images.cache --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath

#: Read size for hashing and extraction.
CHUNK = 1024 * 1024


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Pack manifest (default: manifest.json beside this script).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Directory to extract into (default: the dataset name from the manifest).",
    )
    parser.add_argument("--force", action="store_true", help="Extract over a non-empty output directory.")
    parser.add_argument("--verify-only", action="store_true", help="Check the shards without extracting.")
    return parser.parse_args(argv)


def _load_manifest(path: Path) -> dict:
    """Read and sanity-check the shard manifest.

    Args:
        path: Manifest file.

    Returns:
        The parsed manifest.

    Raises:
        SystemExit: If the manifest is absent, unreadable or not a shard pack.
    """
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot read {path}: {error}") from error
    if manifest.get("kind") != "omni-depth-shards" or manifest.get("schema") != 1:
        raise SystemExit(f"{path} is not an omni-depth-shards manifest (schema 1).")
    if not manifest.get("shards"):
        raise SystemExit(f"{path} lists no shards.")
    return manifest


def _member_path(name: str) -> PurePosixPath:
    """Validate a tar member name and return it as a relative path.

    Args:
        name: Member name from the archive.

    Returns:
        The member path relative to the extraction root.

    Raises:
        SystemExit: If the name is absolute, escapes the root, or uses backslashes.
    """
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts:
        raise SystemExit(f"Refusing unsafe archive member: {name!r}")
    return path


def _verify_shard(path: Path, entry: dict) -> None:
    """Verify one shard's size and SHA-256 against the manifest.

    Args:
        path: Shard file.
        entry: Manifest entry for the shard.

    Raises:
        SystemExit: If the file is missing or does not match the manifest.
    """
    if not path.is_file():
        raise SystemExit(f"Missing shard: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    size = path.stat().st_size
    expected = entry.get("bytes")
    if size != expected:
        raise SystemExit(f"Shard size mismatch for {path.name}: {size} bytes, manifest says {expected}.")
    if digest.hexdigest() != entry.get("sha256"):
        raise SystemExit(f"Shard checksum mismatch for {path.name}.")


def _extract_shard(path: Path, output: Path) -> int:
    """Extract one verified shard, rejecting links and unsafe members.

    Args:
        path: Verified shard file.
        output: Extraction root.

    Returns:
        Number of regular files written.

    Raises:
        SystemExit: If a member is a link, device, or unsafe path.
    """
    written = 0
    with tarfile.open(path, "r") as archive:
        for member in archive:
            relative = _member_path(member.name)
            if member.isdir():
                continue
            if not member.isfile():
                raise SystemExit(f"Refusing non-regular archive member: {member.name!r}")
            target = output.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise SystemExit(f"Cannot read archive member: {member.name!r}")
            with source, target.open("wb") as handle:
                shutil.copyfileobj(source, handle, CHUNK)
            target.chmod(0o644)
            written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    """Verify every shard, then extract the dataset.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        Process exit status.
    """
    args = _parse_args(argv)
    pack = Path(__file__).resolve().parent
    manifest_path = (args.manifest or pack / "manifest.json").expanduser().resolve()
    manifest = _load_manifest(manifest_path)
    output = (args.output or Path(manifest["name"])).expanduser().resolve()

    if output.exists() and not output.is_dir():
        raise SystemExit(f"Output path exists and is not a directory: {output}")
    if not args.verify_only and output.is_dir() and any(output.iterdir()) and not args.force:
        raise SystemExit(f"Output directory is not empty: {output}\nPass --force to extract over it.")

    shards = manifest["shards"]
    total = 0
    for index, entry in enumerate(shards, start=1):
        path = manifest_path.parent / entry["path"]
        print(f"Verifying shard {index}/{len(shards)}: {entry['path']} ({entry['bytes'] / 1e9:.2f} GB)")
        _verify_shard(path, entry)
        total += entry.get("files", 0)
    print(f"Verified {len(shards)} shard(s), {manifest.get('dataset_bytes', 0) / 1e9:.2f} GB.")

    if args.verify_only:
        print("Verify-only: nothing extracted.")
        return 0

    extracted = 0
    for index, entry in enumerate(shards, start=1):
        print(f"Extracting shard {index}/{len(shards)}: {entry['path']}")
        extracted += _extract_shard(manifest_path.parent / entry["path"], output)

    expected = manifest.get("dataset_files")
    if expected is not None and extracted != expected:
        raise SystemExit(f"Extracted {extracted} files, manifest says {expected}.")

    print(f"Extracted {extracted} file(s) into {output}")
    images = output / "images"
    cache = output / "cache"
    split_flag = f" --split {output / 'splits'}" if (output / "splits").is_dir() else ""
    print("Next steps:")
    print(f"  omni train depth --images {images} --cache {cache}{split_flag} --dry-run")
    print(f"  omni train depth --images {images} --cache {cache}{split_flag} --output runs/{manifest['name']}")
    if cache.is_dir():
        print("The cache was keyed to the producer's image root; extract to that same path to reuse it.")
    else:
        print("No cache was shipped; the first epoch labels locally and fills the cache beside the images.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
