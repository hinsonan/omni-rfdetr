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

    # Images only (no cache), with the split lists and a browsable preview:
    HF_TOKEN=hf_... python scripts/upload_depth.py \\
        --images /data/frames --without-cache --splits /data/frames.cache/splits \\
        --preview-rows 1000 --repo-id you/omni-depth-coco

    # Rehearse without uploading, or stage a verified pack to upload later:
    python scripts/upload_depth.py --images /data/frames --dry-run
    python scripts/upload_depth.py --images /data/frames --repo-id you/omni-depth-coco --no-upload

Consumer side:
    hf download you/omni-depth-coco --repo-type dataset --local-dir omni-depth-coco
    python omni-depth-coco/extract_dataset.py --output /data
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shlex
import shutil
import sys
import tarfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    if args.preview_rows < 0:
        raise SystemExit("--preview-rows must not be negative.")
    images = args.images.expanduser().resolve()
    if not images.is_dir():
        raise SystemExit(f"--images is not a directory: {images}")
    cache = _resolve_cache(args, images)
    if cache is not None:
        _check_cache_root(cache, images)
    splits_dir = _resolve_splits(args)
    overrides = _portable_splits(splits_dir)
    sources = [("images", images)] + ([("cache", cache)] if cache is not None else [])
    sources += [("splits", splits_dir)] if splits_dir is not None else []
    files = list(_iter_payload(sources, overrides))
    if not files:
        raise SystemExit("Nothing to pack: the selected directories are empty.")
    _check_split_coverage(splits_dir, files, images)
    total = sum(item[2] for item in files)
    print(f"Packing {len(files)} file(s), {total / 2**30:.2f} GiB from {images}")
    if cache is not None:
        print(f"Cache: {cache}")

    if args.dry_run:
        for top, relative, size, _path in files[:10]:
            print(f"  {top}/{relative} ({size / 1024:.0f} KiB)")
        print(f"  ... {max(0, len(files) - 10)} more")
        if args.preview_rows:
            source = "cache" if cache is not None else ("labels" if args.preview_labels else "RGB only")
            print(f"Would write a preview of {args.preview_rows} row(s) (depth source: {source}).")
        print(f"Would write shards to {args.out} and upload to {args.repo_id}.")
        return 0

    staging = _staging_dir(args)
    shards = _write_shards(files, staging, args.shard_gb, overrides)
    preview = (
        _write_preview(args, staging, files, images, cache, splits_dir) if args.preview_rows > 0 else None
    )
    manifest = {
        "schema": 1,
        "kind": "omni-depth-shards",
        "name": args.repo_id.split("/")[-1],
        "repo_id": args.repo_id,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": shlex.join(sys.argv if argv is None else ["upload_depth.py", *argv]),
        "image_root": str(images),
        "cache_root": str(cache) if cache is not None else None,
        "includes_cache": cache is not None,
        "includes_splits": splits_dir is not None,
        "preview": preview,
        "dataset_bytes": total,
        "dataset_files": len(files),
        "shards": shards,
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _copy_extractor(staging)
    summary = _summarise(files, cache, splits_dir)
    (staging / "README.md").write_text(_readme(args.repo_id, cache, manifest, summary, preview))
    print(f"Wrote {len(shards)} shard(s), {total / 2**30:.2f} GiB, to {staging}")

    if args.repo_id and not args.no_upload:
        _upload(staging, args.repo_id, args.private)
    elif args.repo_id:
        print(f"Staged for {args.repo_id}; upload skipped (--no-upload).")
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
    parser.add_argument(
        "--without-cache",
        action="store_true",
        help="Pack images only, even when a sibling cache exists. The consumer's first epoch labels locally.",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        help="Split directory holding train.txt/val.txt, packed as a top-level splits/ tree "
        "whose manifest is rewritten portable so any extracted image root can read it.",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=0,
        help="Write preview/dataset-preview.parquet with this many evenly spaced train samples (0 disables).",
    )
    parser.add_argument(
        "--preview-labels",
        type=Path,
        help="Directory of <image-stem>.npz labels used to render preview depth when no cache is packed.",
    )
    parser.add_argument("--repo-id", default="", help="Hugging Face dataset repo, e.g. user/omni-depth-coco.")
    parser.add_argument("--private", action="store_true", help="Create the repository private.")
    parser.add_argument("--out", type=Path, help="Staging directory; defaults to <images>.export.")
    parser.add_argument("--shard-gb", type=float, default=2.0, help="Target size of one tar shard (default: 2).")
    parser.add_argument("--no-extract-copy", action="store_true", help="Do not bundle extract_dataset.py.")
    parser.add_argument("--dry-run", action="store_true", help="List what would be packed; write and upload nothing.")
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="Stage the pack, recording --repo-id, but upload nothing. Verify the shards first, then upload.",
    )
    return parser.parse_args(argv)


def _resolve_cache(args: argparse.Namespace, images: Path) -> Path | None:
    """Pick the cache directory to publish.

    Args:
        args: Parsed arguments.
        images: Resolved image directory.

    Returns:
        The cache directory, or ``None`` when there is none to ship.
    """
    if args.without_cache:
        if args.cache is not None:
            raise SystemExit("--cache and --without-cache cannot be used together.")
        return None
    if args.cache is not None:
        cache = args.cache.expanduser().resolve()
        if not cache.is_dir():
            raise SystemExit(f"--cache is not a directory: {cache}")
        return cache
    sibling = Path(f"{images}.cache")
    return sibling if sibling.is_dir() else None


def _resolve_splits(args: argparse.Namespace) -> Path | None:
    """Pick the split directory to pack as a top-level ``splits/`` tree.

    Args:
        args: Parsed arguments.

    Returns:
        The splits directory, or ``None`` when none was requested.

    Raises:
        SystemExit: If the directory or its ``train.txt`` does not exist.
    """
    if args.splits is None:
        return None
    splits = args.splits.expanduser().resolve()
    if not (splits / "train.txt").is_file():
        raise SystemExit(f"--splits {splits} has no train.txt; expected a split directory.")
    return splits


def _portable_splits(splits_dir: Path | None) -> dict[Path, bytes]:
    """Return a rewritten splits manifest that any extracted image root can read.

    A scan records the absolute root it walked, and a published dataset cannot
    require that: consumers extract to their own path. The packed manifest keeps
    that root as provenance, adds ``portable: true`` so
    :func:`omni.data.image_source.read_split` accepts any root, and carries
    digests recomputed from the lists actually being packed.

    Args:
        splits_dir: Split directory being packed, or ``None``.

    Returns:
        Overrides keyed by source path, holding the packed ``manifest.json`` bytes.
    """
    if splits_dir is None:
        return {}
    path = splits_dir / "manifest.json"
    document: dict[str, Any] = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file()
        else {"kind": "omni-image-split", "version": 1}
    )
    document["portable"] = True
    document["counts"] = {
        "train": _line_count(splits_dir / "train.txt"),
        "valid": _line_count(splits_dir / "val.txt"),
    }
    document["train_txt_sha256"] = _file_digest(splits_dir / "train.txt")
    document["val_txt_sha256"] = _file_digest(splits_dir / "val.txt")
    return {path: (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()}


def _check_split_coverage(
    splits_dir: Path | None, files: list[tuple[str, str, int, Path]], images: Path
) -> None:
    """Refuse a split directory whose lists name images this pack does not carry.

    A published split is a promise about the packed payload. Checking it here costs
    one pass over two text lists and turns a consumer-side failure, after a long
    download, into a refusal before the first shard is written.

    Args:
        splits_dir: Split directory being packed, or ``None``.
        files: Packed payload entries of ``(top, relative, size, path)``.
        images: Image root the payload was walked from.

    Raises:
        SystemExit: If a list names an unpacked path, or a path is in both lists.
    """
    if splits_dir is None:
        return
    packed = {relative for top, relative, _size, _path in files if top == "images"}
    lists: dict[str, list[str]] = {}
    for name in ("train.txt", "val.txt"):
        text = (splits_dir / name).read_text(encoding="utf-8")
        lists[name] = [line.strip() for line in text.splitlines() if line.strip()]
    missing = [path for paths in lists.values() for path in paths if path not in packed]
    if missing:
        raise SystemExit(
            f"--splits {splits_dir} names {len(missing)} image(s) that {images} does not contain, "
            f"e.g. {missing[:3]}. Pack the images or rescan the split."
        )
    overlap = set(lists["train.txt"]) & set(lists["val.txt"])
    if overlap:
        raise SystemExit(
            f"--splits {splits_dir} lists {len(overlap)} image(s) in both train.txt and val.txt, "
            f"e.g. {sorted(overlap)[:3]}."
        )
    unassigned = packed - set(lists["train.txt"]) - set(lists["val.txt"])
    if unassigned:
        print(
            f"Warning: {len(unassigned)} packed image(s) are in neither split, "
            f"e.g. {sorted(unassigned)[:3]}."
        )


def _file_digest(path: Path) -> str:
    """Return the SHA-256 hex digest of one file.

    Args:
        path: File to hash.

    Returns:
        The hex digest, or ``""`` when the file is absent.
    """
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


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


def _iter_payload(
    sources: list[tuple[str, Path]], overrides: dict[Path, bytes] | None = None
) -> Iterator[tuple[str, str, int, Path]]:
    """Yield every publishable file, deterministically and without following symlinks.

    Args:
        sources: ``(name, directory)`` pairs that become top-level shard directories.
        overrides: Replacement bytes keyed by source path; their length is the
            size reported, so an overridden file is packed with its new content.

    Yields:
        ``(top, relative, size, path)`` per regular file, sorted per source.
    """
    replacements = overrides or {}
    for top, root in sources:
        found: list[tuple[str, int, Path]] = []
        for directory, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(name for name in dirnames if name not in SKIP_NAMES)
            for name in sorted(filenames):
                if name.endswith(SKIP_SUFFIXES):
                    continue
                path = Path(directory) / name
                if path not in replacements and (path.is_symlink() or not path.is_file()):
                    continue
                size = len(replacements[path]) if path in replacements else path.stat().st_size
                found.append((path.relative_to(root).as_posix(), size, path))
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
    files: list[tuple[str, str, int, Path]],
    staging: Path,
    shard_gb: float,
    overrides: dict[Path, bytes] | None = None,
) -> list[dict[str, object]]:
    """Write deterministic tar shards and return their manifest entries.

    Args:
        files: ``(top, relative, size, path)`` payload tuples.
        staging: Directory receiving ``shard-XXXX.tar``.
        shard_gb: Target size of one shard in gigabytes.
        overrides: Replacement bytes keyed by source path.

    Returns:
        Manifest entries with ``path``, ``bytes``, ``sha256`` and ``files``.
    """
    replacements = overrides or {}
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
        _add_regular(archive, path, f"{top}/{relative}", size, replacements.get(path))
        current += size
        counted += 1
    if archive is not None:
        archive.close()
        shards.append(_shard_entry(staging, index, counted))
    return shards


def _add_regular(
    archive: tarfile.TarFile, path: Path, arcname: str, size: int, content: bytes | None = None
) -> None:
    """Add one file to a shard as a regular entry, dereferencing any symlink.

    Args:
        archive: Open tar archive.
        path: Source file.
        arcname: Member name inside the shard.
        size: File size in bytes.
        content: Replacement bytes to pack instead of the file's own content.
    """
    info = tarfile.TarInfo(arcname)
    info.size = size
    info.mode = 0o644
    info.mtime = int(path.stat().st_mtime)
    if content is not None:
        archive.addfile(info, io.BytesIO(content))
        return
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


def _readme(
    repo_id: str,
    cache: Path | None,
    manifest: dict[str, Any],
    summary: dict[str, Any],
    preview: dict[str, Any] | None = None,
) -> str:
    """Render the repository card from the packed payload and the cache's own records.

    The card describes what was actually packed: counts come from the payload, and
    the teacher, cache schema and split recipe come from ``index.json`` and the split
    manifest, so the card cannot drift from the data beside it.

    Args:
        repo_id: Target repository.
        cache: Cache directory that was packed, or ``None``.
        manifest: Manifest written beside the shards.
        summary: Payload counts and the cache/split records read from disk.
        preview: Preview record from ``_write_preview``, or ``None``.

    Returns:
        Markdown text.
    """
    images_info = summary["images"]
    title = repo_id or str(manifest.get("name") or "omni-depth")
    has_cache = cache is not None
    lines: list[str] = []
    if preview:
        lines += [
            "---",
            "configs:",
            "  - config_name: preview",
            "    data_files:",
            "      - split: train",
            "        path: preview/*.parquet",
            "---",
            "",
        ]
    intro = (
        "An Omni depth dataset: an image directory and the DA3 teacher cache that labels it."
        if has_cache
        else "An Omni depth dataset: an image directory. No teacher cache is shipped, so the "
        "first training epoch labels locally and fills a cache beside the images."
    )
    lines += [
        f"# {title}",
        "",
        intro,
        "Files are packed into `shard-XXXX.tar`; `manifest.json` records each shard's size",
        "and SHA-256, and `extract_dataset.py` verifies both before writing anything.",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Images | {images_info['files']} files, {images_info['bytes'] / 2**30:.2f} GiB |",
        f"| Image root at pack time | `{manifest['image_root']}` |",
        f"| Shards | {len(manifest['shards'])} |",
        f"| Packed files | {manifest['dataset_files']} ({manifest['dataset_bytes'] / 2**30:.2f} GiB) |",
    ]
    index: dict[str, Any] = summary.get("index") or {}
    if index:
        teacher = index.get("teacher") or {}
        lines += [
            f"| Cache schema | `{index.get('schema')}` (`{index.get('key_version')}`, `{index.get('dtype')}`) |",
            f"| Cache entries | {summary.get('entries', 0)} |",
            f"| Teacher | `{teacher.get('model')}` (`{str(teacher.get('revision'))[:12]}`) |",
            f"| Teacher precision / preprocess | `{teacher.get('precision')}` / `{index.get('preprocess')}` |",
            f"| Sky threshold | `{teacher.get('sky_threshold')}` |",
            f"| Teacher code revision | `{str(teacher.get('code_revision'))[:12]}` |",
        ]
    if not index:
        lines.append("| Cache | none shipped (images only) |")
    split: dict[str, Any] = summary.get("split") or {}
    if split:
        counts = split.get("counts") or {}
        lines.append(f"| Split | train `{counts.get('train')}` / valid `{counts.get('valid')}` |")
        if split.get("seed") is not None:
            lines.append(
                f"| Split recipe | `seed={split.get('seed')}`, `holdout_fraction={split.get('holdout_fraction')}` |"
            )
    elif has_cache:
        lines.append("| Split | not yet written (the cache holds no `splits/manifest.json`) |")
    else:
        lines.append("| Split | none shipped; a deterministic holdout is written on first training |")
    if preview:
        depth_note = (
            "plus an 8-bit render of its depth label (display only, never a training target)"
            if preview.get("with_depth")
            else "RGB only; no labels were available to render"
        )
        lines += [
            "",
            "## Preview",
            "",
            f"`preview/dataset-preview.parquet` holds {preview['rows']} evenly spaced train samples, "
            f"{depth_note}, so the dataset viewer on this page can render pairs without downloading the shards.",
            "",
        ]
    lines += [
        "",
        "## Use",
        "",
        "```bash",
        f"hf download {title} --repo-type dataset --local-dir omni-depth",
        "python omni-depth/extract_dataset.py --output /data",
        "```",
        "",
    ]
    if has_cache:
        lines += [
            "Cache keys include the absolute image root, so extract to the same path the producer",
            "used, or the first epoch will re-label everything.",
            "",
        ]
    else:
        lines += [
            "No cache is shipped: the first epoch runs the DA3 teacher and fills a cache beside",
            "the images; later epochs are pure disk reads.",
            "",
        ]
    if index:
        cache_root = manifest.get("cache_root") or f"{manifest['image_root']}.cache"
        lines += [
            "## Train on the warm cache",
            "",
            "```bash",
            f"omni train depth --images {manifest['image_root']} --cache {cache_root} \\",
            "    --variant seg-nano --epochs 10 --output runs/depth/<name>",
            "```",
            "",
            "The first epoch reads the cache instead of running the teacher; the variant only",
            "changes the student grid, so one cache serves every variant.",
            "",
        ]
    elif not has_cache:
        split_flag = " --split <extract>/splits" if manifest.get("includes_splits") else ""
        lines += [
            "## Train (cold cache)",
            "",
            "```bash",
            f"omni train depth --images <extract>/images --cache <extract>/images.cache{split_flag} \\",
            "    --variant seg-nano --epochs 10 --output runs/depth/<name>",
            "```",
            "",
        ]
        if manifest.get("includes_splits"):
            lines += [
                "`splits/` lists relative paths and is portable: it names the producer's own partition and",
                "applies to whatever image root you extract to, so no re-scan is needed.",
                "",
            ]
    return "\n".join(lines)


def _summarise(
    files: list[tuple[str, str, int, Path]], cache: Path | None, splits_dir: Path | None = None
) -> dict[str, Any]:
    """Count the packed payload and read the cache index and split records.

    Args:
        files: ``(top, relative, size, path)`` payload tuples.
        cache: Cache directory that was packed, or ``None``.
        splits_dir: Top-level splits directory that was packed, or ``None``.

    Returns:
        Image counts, cache-entry count, and the parsed ``index.json`` and split
        manifest when they exist. A packed top-level ``splits/`` supplies the
        split counts even when no cache is shipped.
    """
    images_info = {"files": 0, "bytes": 0}
    entries = 0
    for top, relative, size, _path in files:
        if top == "images":
            images_info["files"] += 1
            images_info["bytes"] += size
        elif relative.startswith("entries/") and relative.endswith(".npz"):
            entries += 1
    summary: dict[str, Any] = {"images": images_info, "entries": entries}
    if cache is not None:
        index = cache / "index.json"
        if index.is_file():
            summary["index"] = json.loads(index.read_text())
        split = cache / "splits" / "manifest.json"
        if split.is_file():
            summary["split"] = json.loads(split.read_text())
    if splits_dir is not None:
        manifest_file = splits_dir / "manifest.json"
        if manifest_file.is_file():
            summary["split"] = json.loads(manifest_file.read_text())
        else:
            summary["split"] = {
                "counts": {
                    "train": _line_count(splits_dir / "train.txt"),
                    "valid": _line_count(splits_dir / "val.txt"),
                }
            }
    return summary


def _line_count(path: Path) -> int:
    """Count non-empty lines of a split list.

    Args:
        path: Split list file.

    Returns:
        The number of non-empty lines, or 0 when the file is absent.
    """
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text().splitlines() if line.strip())



def _write_preview(
    args: argparse.Namespace,
    staging: Path,
    files: list[tuple[str, str, int, Path]],
    images: Path,
    cache: Path | None,
    splits_dir: Path | None,
) -> dict[str, Any]:
    """Write ``preview/dataset-preview.parquet`` and return its manifest record.

    Samples are evenly spaced over the train list (or over every packed image when
    no split list is available). Depth comes from the packed cache when there is
    one, else from ``--preview-labels``; with neither, the preview is RGB only.

    Args:
        args: Parsed arguments.
        staging: Directory receiving ``preview/``.
        files: ``(top, relative, size, path)`` payload tuples.
        images: Resolved image directory.
        cache: Cache directory that was packed, or ``None``.
        splits_dir: Top-level splits directory that was packed, or ``None``.

    Returns:
        Manifest record with path, row count, byte size and depth availability.

    Raises:
        SystemExit: If a depth source was configured but no sample carried a label.
    """
    candidates = _preview_candidates(files, cache, splits_dir, args.preview_rows)
    depth_for, kind = _depth_lookup(images, cache, args.preview_labels)
    rows: list[dict[str, Any]] = []
    for relative, path in candidates:
        if len(rows) >= args.preview_rows:
            break
        row: dict[str, Any] = {
            "key": relative,
            "split": "train",
            "image": path.read_bytes(),
            "depth": None,
            "depth_valid_fraction": None,
        }
        if depth_for is not None:
            label = depth_for(relative)
            if label is None or not label.is_file():
                continue
            row["depth"], row["depth_valid_fraction"] = _render_depth(label)
        rows.append(row)
    with_depth = kind != "none"
    if with_depth and not rows:
            raise SystemExit(
                "No preview sample had a depth label from the configured source "
                f"({kind}); check --cache/--preview-labels, or drop --preview-rows."
            )
    path = staging / "preview" / "dataset-preview.parquet"
    _write_parquet(rows, path, with_depth)
    print(f"Preview: {len(rows):,} row(s), {path.stat().st_size / 1e6:.1f} MB (depth source: {kind})")
    return {
        "path": path.relative_to(staging).as_posix(),
        "rows": len(rows),
        "bytes": path.stat().st_size,
        "split": "train",
        "with_depth": with_depth,
    }


def _preview_candidates(
    files: list[tuple[str, str, int, Path]], cache: Path | None, splits_dir: Path | None, rows: int
) -> list[tuple[str, Path]]:
    """Pick evenly spaced preview samples from the train list or the whole image tree.

    Args:
        files: ``(top, relative, size, path)`` payload tuples.
        cache: Cache directory that was packed, or ``None``.
        splits_dir: Top-level splits directory that was packed, or ``None``.
        rows: Maximum number of samples to keep.

    Returns:
        ``(relative path, image path)`` pairs stride-first, then the remainder in
        dataset order, so a caller can stop once it has enough complete samples.
    """
    images = {relative: path for top, relative, _size, path in files if top == "images"}
    train_file = None
    for base in (splits_dir, (cache / "splits") if cache is not None else None):
        if base is not None and (base / "train.txt").is_file():
            train_file = base / "train.txt"
            break
    if train_file is not None:
        listed = [line.strip() for line in train_file.read_text().splitlines() if line.strip()]
        pool = [relative for relative in listed if relative in images]
    else:
        pool = sorted(images)
    if not pool:
        return []
    step = max(1, len(pool) // max(1, rows))
    head = pool[::step]
    seen = set(head)
    ordered = head + [relative for relative in pool if relative not in seen]
    return [(relative, images[relative]) for relative in ordered]


def _depth_lookup(
    images: Path, cache: Path | None, labels_dir: Path | None
) -> tuple[Any, str]:
    """Resolve a preview depth source into a relpath-to-label-path lookup.

    Args:
        images: Resolved image directory (the cache keys are rooted here).
        cache: Cache directory that was packed, or ``None``.
        labels_dir: ``--preview-labels`` directory, or ``None``.

    Returns:
        ``(lookup, kind)`` where kind is ``cache``, ``labels`` or ``none`` and
        lookup is ``None`` for the last.
    """
    if cache is not None:
        try:
            from omni.data.teacher_cache import CacheSpec
        except ImportError as error:
            raise SystemExit(
                "Preview depth from the cache needs the omni package; run from a repo "
                "checkout with omni installed, or pass --preview-labels instead."
            ) from error
        index = json.loads((cache / "index.json").read_text())
        teacher = index.get("teacher") or {}
        spec = CacheSpec(
            root=images,
            cache=cache,
            teacher_revision=str(teacher.get("revision", "")),
            code_revision=str(teacher.get("code_revision", "")),
            teacher_precision=str(teacher.get("precision", "bf16")),
            sky_threshold=float(teacher.get("sky_threshold", 0.3)),
            preprocess=str(index.get("preprocess", "da3-upper-bound-308")),
            storage_dtype=str(index.get("dtype", "float16")),
        )
        return (lambda relative: spec.path_for(spec.key_for(relative))), "cache"
    if labels_dir is not None:
        root = labels_dir.expanduser().resolve()
        by_stem = {path.stem: path for path in sorted(root.rglob("*.npz"))}
        return (lambda relative: by_stem.get(Path(relative).stem)), "labels"
    return None, "none"


def _render_depth(path: Path) -> tuple[bytes, float]:
    """Render one label ``.npz`` as an 8-bit PNG (inferno when available, else grayscale).

    Both label shapes are accepted: the cache's ``depth`` array and the published
    collection's ``inverse_depth`` with an optional ``valid_mask``. Invalid pixels
    render black; valid values scale by their 99th percentile.

    Args:
        path: Label file.

    Returns:
        The encoded PNG and the fraction of pixels carrying a valid label.
    """
    import numpy as np
    from PIL import Image

    with np.load(path, allow_pickle=False) as label:
        if "depth" in label:
            depth = np.asarray(label["depth"], dtype=np.float32)
            valid = np.asarray(label["valid_mask"], dtype=bool) if "valid_mask" in label else depth > 0
        else:
            depth = np.asarray(label["inverse_depth"], dtype=np.float32)
            valid = np.asarray(label["valid_mask"], dtype=bool) if "valid_mask" in label else depth > 0
    valid = valid & np.isfinite(depth) & (depth > 0)
    fraction = float(valid.mean()) if valid.size else 0.0
    ramp = np.zeros(depth.shape, dtype=np.float32)
    if valid.any():
        ceiling = float(np.percentile(depth[valid], 99.0))
        ceiling = ceiling if ceiling > 0 else float(depth[valid].max())
        ramp = np.clip(depth / ceiling, 0.0, 1.0)
    rgb = np.rint(_colormap(ramp) * 255.0).astype(np.uint8)
    rgb[~valid] = 0
    buffer = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue(), fraction


def _colormap(values: Any) -> Any:
    """Map ``[0, 1]`` floats to RGB through inferno when matplotlib is available.

    Args:
        values: Array of floats in ``[0, 1]``.

    Returns:
        An ``(..., 3)`` float array in ``[0, 1]``.
    """
    import numpy as np

    try:
        from matplotlib import colormaps
    except ImportError:
        return np.repeat(values[..., None], 3, axis=-1)
    return np.asarray(colormaps["inferno"](values))[..., :3]


def _write_parquet(rows: list[dict[str, Any]], path: Path, with_depth: bool) -> None:
    """Write preview rows as Parquet with Hugging Face image struct columns.

    The schema also carries the ``huggingface`` metadata document, which is what
    tells the dataset viewer that a ``struct<bytes, path>`` column is an image
    rather than anonymous binary. Without it the page lists byte arrays.

    Args:
        rows: Preview rows holding raw image bytes and optional depth renders.
        path: Destination Parquet file.
        with_depth: Whether to include the depth and valid-fraction columns.

    Raises:
        SystemExit: If pyarrow is not installed.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise SystemExit("Install the preview dependency: pip install pyarrow") from error

    image_type = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])
    fields = [pa.field("key", pa.string()), pa.field("split", pa.string()), pa.field("image", image_type)]
    data: dict[str, Any] = {
        "key": pa.array([row["key"] for row in rows], pa.string()),
        "split": pa.array([row["split"] for row in rows], pa.string()),
        "image": pa.array([{"bytes": row["image"], "path": None} for row in rows], image_type),
    }
    if with_depth:
        fields += [pa.field("depth", image_type), pa.field("depth_valid_fraction", pa.float32())]
        data["depth"] = pa.array([{"bytes": row["depth"], "path": None} for row in rows], image_type)
        data["depth_valid_fraction"] = pa.array(
            [row["depth_valid_fraction"] for row in rows], pa.float32()
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(fields, metadata=_viewer_metadata(fields))
    table = pa.table(data, schema=schema)
    pq.write_table(table, path, row_group_size=min(100, len(rows) or 1), write_page_index=True)


def _viewer_metadata(fields: list[Any]) -> dict[bytes, bytes]:
    """Describe the preview columns to Hugging Face so the viewer renders images.

    Args:
        fields: Arrow fields of the preview table, in column order.

    Returns:
        Parquet schema metadata holding the ``huggingface`` feature document.

    Raises:
        SystemExit: If a column type has no viewer feature mapping.
    """
    import pyarrow as pa

    features: dict[str, dict[str, str]] = {}
    for field in fields:
        if pa.types.is_struct(field.type):
            features[field.name] = {"_type": "Image"}
        elif pa.types.is_string(field.type):
            features[field.name] = {"dtype": "string", "_type": "Value"}
        elif pa.types.is_float32(field.type):
            features[field.name] = {"dtype": "float32", "_type": "Value"}
        else:
            raise SystemExit(f"Preview column {field.name!r} has no viewer mapping: {field.type}")
    return {b"huggingface": json.dumps({"info": {"features": features}}).encode("utf-8")}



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
