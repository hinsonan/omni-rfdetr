#!/usr/bin/env python3
"""Pack an image directory and its teacher cache into tar shards and push them to Hugging Face.

A depth dataset is now two things: a directory of images and the teacher cache that
labels it. Both go into one dataset repository as tar shards, because a warm cache is
tens of thousands of small files and repositories handle a handful of large files far
better than a directory tree.

When a cache is shipped it is keyed on the *absolute* image root, so the consumer must
mount the images at the same path the producer used. The script enforces that instead
of shipping a cache that will silently miss every entry on the other side. No
train/val split is packed: the trainer partitions the image directory itself.

Usage:
    HF_TOKEN=hf_... python scripts/upload_depth.py \\
        --images /data/frames --cache /data/frames.cache \\
        --repo-id you/omni-depth-coco

    # Images only (no cache), with a browsable preview:
    HF_TOKEN=hf_... python scripts/upload_depth.py \\
        --images /data/frames --without-cache \\
        --preview-rows 1000 --repo-id you/omni-depth-coco

    # Rehearse without uploading, or stage a verified pack to upload later:
    python scripts/upload_depth.py --images /data/frames --dry-run
    python scripts/upload_depth.py --images /data/frames --repo-id you/omni-depth-coco --no-upload

    # Grow a published pack: new images become new shards, nothing is repacked.
    HF_TOKEN=hf_... python scripts/upload_depth.py \\
        --images /data/more-frames --add-to /data/frames.export --without-cache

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
#: Image suffixes the trainer scans for; other files under the image root are
#: packed but are not counted as images on the card.
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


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
    if args.refresh_card:
        return _refresh_card(args)
    if args.images is None:
        raise SystemExit("--images is required unless --refresh-card is given.")
    images = args.images.expanduser().resolve()
    if not images.is_dir():
        raise SystemExit(f"--images is not a directory: {images}")
    if args.add_to is not None:
        return _add_to_pack(args, images)
    if args.provenance is not None or args.upload_only:
        raise SystemExit("--provenance and --upload-only require --add-to.")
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
        if args.preview_rows:
            source = "cache" if cache is not None else ("labels" if args.preview_labels else "RGB only")
            print(f"Would write a preview of {args.preview_rows} row(s) (depth source: {source}).")
        print(f"Would write shards to {args.out} and upload to {args.repo_id}.")
        return 0

    staging = _staging_dir(args)
    shards = _write_shards(files, staging, args.shard_gb)
    preview = (
        _write_preview(args, staging, files, images, cache) if args.preview_rows > 0 else None
    )
    manifest = {
        "schema": 1,
        "kind": "omni-depth-shards",
        "name": args.repo_id.split("/")[-1] or images.name,
        "repo_id": args.repo_id,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": shlex.join(sys.argv if argv is None else ["upload_depth.py", *argv]),
        "image_root": str(images),
        "cache_root": str(cache) if cache is not None else None,
        "includes_cache": cache is not None,
        "preview": preview,
        "dataset_bytes": total,
        "dataset_files": len(files),
        "shards": shards,
    }
    _apply_card_metadata(manifest, args)
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _copy_extractor(staging)
    summary = _summarise(files, cache)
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
    parser.add_argument("--images", type=Path, help="Image directory to publish; omit only with --refresh-card.")
    parser.add_argument(
        "--cache", type=Path, help="Teacher cache; defaults to the sibling <images>.cache when present."
    )
    parser.add_argument(
        "--without-cache",
        action="store_true",
        help="Pack images only, even when a sibling cache exists. The consumer's first epoch labels locally.",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=0,
        help="Write preview/dataset-preview.parquet with this many evenly spaced samples (0 disables).",
    )
    parser.add_argument(
        "--preview-labels",
        type=Path,
        help="Directory of <image-stem>.npz labels used to render preview depth when no cache is packed.",
    )
    parser.add_argument("--repo-id", default="", help="Hugging Face dataset repo, e.g. user/omni-depth-coco.")
    parser.add_argument("--private", action="store_true", help="Create the repository private.")
    parser.add_argument("--out", type=Path, help="Staging directory; defaults to <images>.export.")
    parser.add_argument(
        "--add-to",
        type=Path,
        help="Append --images to an existing images-only pack as new shards, repacking nothing.",
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        help="Optional provenance.jsonl (from stage_batch.py) recorded beside the pack on --add-to.",
    )
    parser.add_argument(
        "--batch",
        default="",
        help="Batch name for --add-to provenance ledger (defaults to the ledger's batch or directory name).",
    )
    parser.add_argument(
        "--description",
        default="",
        help="Card intro paragraph, stored in the manifest so later additions keep it.",
    )
    parser.add_argument(
        "--base-provenance",
        type=Path,
        help=(
            "JSON file of sources already in the pack ({\"sources\": {...}}), recorded in the manifest "
            "and shown beside the added batches on the card."
        ),
    )
    parser.add_argument(
        "--refresh-card",
        action="store_true",
        help="With --add-to: re-render the card from the manifest and upload only README.md and manifest.json.",
    )
    parser.add_argument(
        "--upload-only",
        action="store_true",
        help="With --add-to, upload the latest staged addition without writing new shards.",
    )
    parser.add_argument("--shard-gb", type=float, default=2.0, help="Target size of one tar shard (default: 2).")
    parser.add_argument("--no-extract-copy", action="store_true", help="Do not bundle extract_dataset.py.")
    parser.add_argument("--dry-run", action="store_true", help="List what would be packed; write and upload nothing.")
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="Stage the pack, recording --repo-id, but upload nothing. Verify the shards first, then upload.",
    )
    return parser.parse_args(argv)


def _add_to_pack(args: argparse.Namespace, images: Path) -> int:
    """Append one image directory to an existing pack as new shards.

    Existing shards are never rewritten: the new files are packed under fresh
    ``shard-XXXX`` names, the manifest's counts and shard list are extended, and the
    card is regenerated from the merged numbers. Files whose member name is already
    in the pack are skipped, so re-running an addition is idempotent. Only the new
    shards, the manifest, the card and the extractor are uploaded.

    Args:
        args: Parsed arguments.
        images: Resolved directory holding only the files to add.

    Returns:
        Process exit status.

    Raises:
        SystemExit: If the pack cannot be extended, or nothing new remains to pack.
    """
    pack, manifest = _addition_target(args, images)
    shards = list(manifest["shards"])
    repo_id = args.repo_id or str(manifest.get("repo_id") or "")
    if args.upload_only:
        if not repo_id:
            raise SystemExit("--upload-only requires --repo-id or a repo_id recorded in manifest.json.")
        additions = manifest.get("additions") or []
        if not additions:
            raise SystemExit("No recorded additions in manifest.json to upload.")
        latest = additions[-1]
        extra = [str(latest["provenance"]), "provenance/index.json"] if latest.get("provenance") else []
        _upload_additions(pack, repo_id, [str(name) for name in latest.get("shards") or []], extra_files=extra)
        return 0

    print(f"Reading {len(shards)} existing shard(s) in {pack}")
    existing, packed_images, packed_image_bytes = _existing_pack_members(pack, shards)
    files = list(_iter_payload([("images", images)]))
    if not files:
        raise SystemExit("Nothing to add: the selected directory is empty.")
    fresh = [item for item in files if f"{item[0]}/{item[1]}" not in existing]
    if fresh != files:
        print(f"Skipping {len(files) - len(fresh)} file(s) already in the pack")
    if not fresh:
        raise SystemExit("Nothing to add: every file is already in the pack.")
    total = sum(item[2] for item in fresh)
    added = [item for item in fresh if Path(item[1]).suffix.lower() in IMAGE_SUFFIXES]
    provenance_map = _load_provenance(args.provenance, added) if args.provenance is not None else None
    print(f"Adding {len(fresh)} file(s), {total / 2**30:.2f} GiB from {images}")

    if args.dry_run:
        for top, relative, size, _path in fresh[:10]:
            print(f"  {top}/{relative} ({size / 1024:.0f} KiB)")
        print(f"  ... {max(0, len(fresh) - 10)} more")
        print(f"Would add shards from shard-{_next_shard_index(shards):04d}.tar to {pack}.")
        return 0

    new_shards = _write_shards(fresh, pack, args.shard_gb, start_index=_next_shard_index(shards))
    now = datetime.now(UTC).isoformat(timespec="seconds")
    manifest["shards"] = shards + new_shards
    manifest["dataset_bytes"] = int(manifest.get("dataset_bytes", 0)) + total
    manifest["dataset_files"] = int(manifest.get("dataset_files", 0)) + len(fresh)
    manifest["updated_utc"] = now
    addition_entry: dict[str, Any] = {
        "image_root": str(images),
        "files": len(fresh),
        "bytes": total,
        "shards": [str(entry["path"]) for entry in new_shards],
        "added_utc": now,
    }
    extra_upload: list[str] = []
    prov_index: dict[str, Any] | None = None
    if provenance_map is not None:
        batch_name, ledger_rel, source_summary, prov_index = _record_provenance(
            pack=pack,
            new_shards=new_shards,
            provenance_map=provenance_map,
            explicit_batch=args.batch,
            fallback_batch=images.parent.name or images.name,
            added_utc=now,
        )
        addition_entry["batch"] = batch_name
        addition_entry["provenance"] = ledger_rel
        addition_entry["sources"] = source_summary
        extra_upload = [ledger_rel, "provenance/index.json"]
    elif (pack / "provenance" / "index.json").is_file():
        prov_index = json.loads((pack / "provenance" / "index.json").read_text(encoding="utf-8"))
    manifest.setdefault("additions", []).append(addition_entry)
    _apply_card_metadata(manifest, args)
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _copy_extractor(pack)
    summary = {
        "images": {
            "files": packed_images + len(added),
            "bytes": packed_image_bytes + sum(item[2] for item in added),
        },
        "provenance": prov_index,
    }
    preview = manifest.get("preview") or None
    (pack / "README.md").write_text(_readme(repo_id, None, manifest, summary, preview))
    print(f"Wrote {len(new_shards)} shard(s), {total / 2**30:.2f} GiB, to {pack}")

    if repo_id and not args.no_upload:
        _upload_additions(pack, repo_id, [str(entry["path"]) for entry in new_shards], extra_files=extra_upload)
    elif repo_id:
        print(f"Staged for {repo_id}; upload skipped (--no-upload).")
    else:
        print("No --repo-id recorded; the shards are local only.")
    print("\nConsumer side:")
    print(f"  hf download {repo_id or '<repo>'} --repo-type dataset --local-dir omni-depth")
    print("  python omni-depth/extract_dataset.py --output <parent of image root>")
    return 0


def _refresh_card(args: argparse.Namespace) -> int:
    """Re-render a pack's card from its manifest and upload only the card and manifest.

    Args:
        args: Parsed arguments carrying ``--add-to``, optional card metadata and ``--no-upload``.

    Returns:
        Process exit status.

    Raises:
        SystemExit: If the pack cannot be read or the upload is not configured.
    """
    if args.add_to is None:
        raise SystemExit("--refresh-card requires --add-to pointing at the pack directory.")
    if args.images is not None:
        raise SystemExit("--refresh-card reads only the pack; drop --images.")
    pack = args.add_to.expanduser().resolve()
    manifest_path = pack / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"{pack} holds no manifest.json; --refresh-card needs an existing pack.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("includes_cache"):
        raise SystemExit("--refresh-card extends images-only packs; repack to change a cache pack.")
    _apply_card_metadata(manifest, args)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    repo_id = args.repo_id or str(manifest.get("repo_id") or "")
    if args.repo_id and manifest.get("repo_id") and args.repo_id != manifest["repo_id"]:
        raise SystemExit(
            f"The pack was created for {manifest['repo_id']!r}, not {args.repo_id!r}."
        )
    index_path = pack / "provenance" / "index.json"
    summary = {
        "images": {"files": int(manifest["dataset_files"]), "bytes": int(manifest["dataset_bytes"])},
        "provenance": json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {},
    }
    (pack / "README.md").write_text(
        _readme(repo_id, None, manifest, summary, manifest.get("preview")), encoding="utf-8"
    )
    print(f"Rewrote the card for {pack} ({summary['images']['files']} file(s)).")
    if args.no_upload:
        print("Upload skipped (--no-upload).")
        return 0
    if not repo_id:
        raise SystemExit("--refresh-card needs --repo-id or a repo_id recorded in manifest.json.")
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("Set HF_TOKEN to a write-scoped token before uploading.")
    from huggingface_hub import HfApi

    api = HfApi()
    for name, message in (
        ("README.md", "Record the base sources and description on the card"),
        ("manifest.json", "Record the base sources and description"),
    ):
        api.upload_file(
            path_or_fileobj=str(pack / name),
            path_in_repo=name,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=message,
        )
    print(f"Uploaded README.md and manifest.json to https://huggingface.co/datasets/{repo_id}")
    return 0


def _apply_card_metadata(manifest: dict[str, Any], args: argparse.Namespace) -> None:
    """Store the supplied card description and base sources in a manifest.

    Args:
        manifest: Manifest mapping modified in place.
        args: Parsed arguments carrying ``--description`` and ``--base-provenance``.

    Raises:
        SystemExit: If the base provenance file is missing or malformed.
    """
    if args.description:
        manifest["description"] = str(args.description)
    if args.base_provenance is None:
        return
    path = args.base_provenance.expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"--base-provenance is not a file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    sources = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(sources, dict) or not sources:
        raise SystemExit('--base-provenance must be a JSON object with a non-empty "sources" mapping.')
    manifest["base_provenance"] = {"sources": sources}


def _addition_target(args: argparse.Namespace, images: Path) -> tuple[Path, dict[str, Any]]:
    """Validate an addition and return the pack it extends with its manifest.

    Args:
        args: Parsed arguments.
        images: Resolved directory holding only the files to add.

    Returns:
        ``(pack, manifest)`` for the existing images-only pack.

    Raises:
        SystemExit: If the flags, the pack or its manifest cannot support an addition.
    """
    pack = args.add_to.expanduser().resolve()
    if args.out is not None and args.out.expanduser().resolve() != pack:
        raise SystemExit("--add-to is the pack directory; --out cannot point somewhere else.")
    if args.cache is not None:
        raise SystemExit(
            "--add-to packs images only; ship a cache by packing the whole image directory."
        )
    if args.preview_rows:
        raise SystemExit(
            "A preview samples the whole pack, which --add-to never reads; re-cut it with a full pack."
        )
    sibling = Path(f"{images}.cache")
    if sibling.is_dir() and not args.without_cache:
        raise SystemExit(
            f"{sibling} exists but --add-to packs images only; pass --without-cache to confirm."
        )
    manifest_path = pack / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"{pack} holds no manifest.json; --add-to needs an existing pack.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("kind") != "omni-depth-shards" or manifest.get("schema") != 1:
        raise SystemExit(f"{manifest_path} is not an omni-depth-shards manifest (schema 1).")
    if manifest.get("includes_cache"):
        raise SystemExit(
            "This pack ships a teacher cache; --add-to extends images-only packs. Repack the "
            "whole image directory instead."
        )
    if not manifest.get("shards"):
        raise SystemExit(f"{manifest_path} lists no shards.")
    if args.repo_id and manifest.get("repo_id") and args.repo_id != manifest["repo_id"]:
        raise SystemExit(
            f"The pack was created for {manifest['repo_id']!r}, not {args.repo_id!r}."
        )
    return pack, manifest



def _existing_pack_members(
    pack: Path, shards: list[dict[str, object]]
) -> tuple[set[str], int, int]:
    """Collect the member names and image totals already inside a pack.

    Args:
        pack: Pack directory holding the shards.
        shards: Shard records from the pack's manifest.

    Returns:
        ``(member names, image files, image bytes)`` across every existing shard.

    Raises:
        SystemExit: If a shard is missing or its size differs from the manifest.
    """
    names: set[str] = set()
    images = 0
    image_bytes = 0
    for entry in shards:
        path = pack / str(entry["path"])
        if not path.is_file():
            raise SystemExit(f"{path} is listed in the manifest but missing.")
        size = path.stat().st_size
        if size != entry["bytes"]:
            raise SystemExit(f"{path} is {size} bytes, but the manifest records {entry['bytes']}.")
        with tarfile.open(path) as archive:
            for member in archive:
                names.add(member.name)
                if member.isfile() and Path(member.name).suffix.lower() in IMAGE_SUFFIXES:
                    images += 1
                    image_bytes += member.size
    return names, images, image_bytes


def _next_shard_index(shards: list[dict[str, object]]) -> int:
    """Return the index for the shard after the highest one a manifest lists.

    Args:
        shards: Shard records from the pack's manifest.

    Returns:
        The next free 1-based shard number.

    Raises:
        SystemExit: If a shard name does not carry a numeric index.
    """
    highest = 0
    for entry in shards:
        try:
            highest = max(highest, int(Path(str(entry["path"])).stem.rsplit("-", 1)[1]))
        except (IndexError, ValueError) as error:
            raise SystemExit(f"Unrecognised shard name in the manifest: {entry['path']}") from error
    return highest + 1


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


def _iter_payload(sources: list[tuple[str, Path]]) -> Iterator[tuple[str, str, int, Path]]:
    """Yield every publishable file, deterministically, without following directory symlinks.

    File symlinks are dereferenced (their target's bytes are packed), because an
    image directory assembled as a symlink farm is still the dataset the trainer
    scans; directory symlinks are not descended into, so a cycle cannot loop.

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
                if not path.is_file():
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
        if any(staging.iterdir()) and not (staging / "manifest.json").is_file() \
                and not list(staging.glob("shard-*.tar")):
            raise SystemExit(
                f"Refusing to clear {staging}: it is not empty and holds no earlier pack "
                "(manifest.json/shard-*.tar). Pass a dedicated --out staging directory."
            )
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    return staging


def _write_shards(
    files: list[tuple[str, str, int, Path]],
    staging: Path,
    shard_gb: float,
    start_index: int = 1,
) -> list[dict[str, object]]:
    """Write deterministic tar shards and return their manifest entries.

    Args:
        files: ``(top, relative, size, path)`` payload tuples.
        staging: Directory receiving ``shard-XXXX.tar``.
        shard_gb: Target size of one shard in gigabytes.
        start_index: Number of the first shard written; ``--add-to`` continues after
            the shards an existing pack already holds.

    Returns:
        Manifest entries with ``path``, ``bytes``, ``sha256`` and ``files``.
    """
    limit = int(max(0.001, shard_gb) * 2**30)
    shards: list[dict[str, object]] = []
    index = start_index - 1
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


def _readme(
    repo_id: str,
    cache: Path | None,
    manifest: dict[str, Any],
    summary: dict[str, Any],
    preview: dict[str, Any] | None = None,
) -> str:
    """Render the repository card from the packed payload and the cache's own records.

    The card describes what was actually packed: counts come from the payload, and
    the teacher and cache schema come from ``index.json``, so the card cannot drift
    from the data beside it. No train/val split is shipped: the trainer partitions
    the image directory itself when it first scans it.

    Args:
        repo_id: Target repository.
        cache: Cache directory that was packed, or ``None``.
        manifest: Manifest written beside the shards.
        summary: Payload counts and the cache record read from disk.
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
    description = str(manifest.get("description") or "").strip()
    intro = (
        description
        if description
        else (
            "An Omni depth dataset: an image directory and the DA3 teacher cache that labels it."
            if has_cache
            else "An Omni depth dataset: an image directory. No teacher cache is shipped, so the "
            "first training epoch labels locally and fills a cache beside the images."
        )
    )
    lines += [
        f"# {title}",
        "",
        intro,
        "",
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
    additions = manifest.get("additions") or []
    if additions:
        files = sum(int(item.get("files", 0)) for item in additions)
        roots = ", ".join(f"`{item.get('image_root')}`" for item in additions)
        lines.append(f"| Additions | {files} file(s) from {roots}, packed as later shards |")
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
    lines.append("| Split | none shipped; the image directory is the whole dataset |")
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
            f"`preview/dataset-preview.parquet` holds {preview['rows']} evenly spaced samples, "
            f"{depth_note}, so the dataset viewer on this page can render pairs without downloading the shards.",
            "",
        ]
    prov_index = summary.get("provenance") or {}
    ledger_sources = prov_index.get("sources") if isinstance(prov_index, dict) else None
    base_sources = (manifest.get("base_provenance") or {}).get("sources") or {}
    prov_sources = {**base_sources, **(ledger_sources or {})}
    if prov_sources:
        lines += [
            "",
            "## Provenance",
            "",
            "| Source | Version | Files | Size | License | Ledgers |",
            "|---|---|---:|---:|---|---|",
        ]
        for source_name in sorted(prov_sources):
            info = prov_sources[source_name]
            versions = ", ".join(sorted(info.get("versions") or ()))
            licenses = ", ".join(sorted(info.get("licenses") or ()))
            ledgers = ", ".join(f"`{p}`" for p in sorted(info.get("ledgers") or ())) or "—"
            size_gib = int(info.get("bytes", 0)) / 2**30
            lines.append(
                f"| `{source_name}` | `{versions}` | {info.get('files', 0)} | "
                f"{size_gib:.2f} GiB | {licenses} | {ledgers} |"
            )
        for source_name in sorted(base_sources):
            dataset = str((base_sources[source_name] or {}).get("dataset") or "")
            note = f"`{source_name}` is the pack's base source"
            if dataset:
                note += f", repacked from `{dataset}`"
            lines.append("")
            lines.append(f"{note}; its images keep the source terms listed above.")
        lines.append("")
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
        lines += [
            "## Train (cold cache)",
            "",
            "```bash",
            "omni train depth --images <extract>/images --cache <extract>/images.cache \\",
            "    --variant seg-nano --epochs 10 --output runs/depth/<name>",
            "```",
            "",
            "The first run scans the image directory, writes a deterministic holdout beside the cache",
            "(`--holdout-fraction`, default `0.05`, or `--holdout <list>` for your own), and labels",
            "with the DA3 teacher; later runs reuse both, so later epochs are pure disk reads.",
            "",
        ]
    return "\n".join(lines)


def _summarise(files: list[tuple[str, str, int, Path]], cache: Path | None) -> dict[str, Any]:
    """Count the packed payload and read the cache's own records.

    Args:
        files: ``(top, relative, size, path)`` payload tuples.
        cache: Cache directory that was packed, or ``None``.

    Returns:
        Image counts, cache-entry count, and the parsed ``index.json`` when a
        cache is shipped.
    """
    images_info = {"files": 0, "bytes": 0}
    entries = 0
    for top, relative, size, _path in files:
        if top == "images" and Path(relative).suffix.lower() in IMAGE_SUFFIXES:
            images_info["files"] += 1
            images_info["bytes"] += size
        elif top == "cache" and relative.startswith("entries/") and relative.endswith(".npz"):
            entries += 1
    summary: dict[str, Any] = {"images": images_info, "entries": entries}
    if cache is not None:
        index = cache / "index.json"
        if index.is_file():
            summary["index"] = json.loads(index.read_text())
    return summary


def _write_preview(
    args: argparse.Namespace,
    staging: Path,
    files: list[tuple[str, str, int, Path]],
    images: Path,
    cache: Path | None,
) -> dict[str, Any]:
    """Write ``preview/dataset-preview.parquet`` and return its manifest record.

    Samples are evenly spaced over the packed images. Depth comes from the packed
    cache when there is one, else from ``--preview-labels``; with neither, the
    preview is RGB only.

    Args:
        args: Parsed arguments.
        staging: Directory receiving ``preview/``.
        files: ``(top, relative, size, path)`` payload tuples.
        images: Resolved image directory.
        cache: Cache directory that was packed, or ``None``.

    Returns:
        Manifest record with path, row count, byte size and depth availability.

    Raises:
        SystemExit: If a depth source was configured but no sample carried a label.
    """
    candidates = _preview_candidates(files, args.preview_rows)
    depth_for, kind = _depth_lookup(images, cache, args.preview_labels)
    rows: list[dict[str, Any]] = []
    for relative, path in candidates:
        if len(rows) >= args.preview_rows:
            break
        row: dict[str, Any] = {
            "key": relative,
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
        "with_depth": with_depth,
    }


def _preview_candidates(
    files: list[tuple[str, str, int, Path]], rows: int
) -> list[tuple[str, Path]]:
    """Pick evenly spaced preview samples from every packed image.

    Args:
        files: ``(top, relative, size, path)`` payload tuples.
        rows: Maximum number of samples to keep.

    Returns:
        ``(relative path, image path)`` pairs stride-first, then the remainder in
        dataset order, so a caller can stop once it has enough complete samples.
    """
    images = {
        relative: path
        for top, relative, _size, path in files
        if top == "images" and Path(relative).suffix.lower() in IMAGE_SUFFIXES
    }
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
    fields = [pa.field("key", pa.string()), pa.field("image", image_type)]
    data: dict[str, Any] = {
        "key": pa.array([row["key"] for row in rows], pa.string()),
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
    packed = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    message = (
        "Publish image directory and teacher cache as shards"
        if packed.get("includes_cache")
        else "Publish image directory as shards (no cache shipped)"
    )
    api.upload_folder(
        folder_path=str(staging),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=message,
    )
    print(f"Uploaded {staging} to https://huggingface.co/datasets/{repo_id}")


def _load_provenance(
    path: Path,
    added_images: list[tuple[str, str, int, Path]],
) -> dict[str, dict[str, Any]]:
    """Read a batch provenance JSONL and verify every new image member is covered.

    Args:
        path: Path to ``provenance.jsonl`` written by ``stage_batch.py``.
        added_images: Fresh image payload tuples about to be packed.

    Returns:
        Mapping from tar member name (``images/...``) to its provenance record.

    Raises:
        SystemExit: If the ledger is missing or omits any image being added.
    """
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise SystemExit(f"Provenance ledger not found: {resolved}")
    by_member: dict[str, dict[str, Any]] = {}
    for line in resolved.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        member = str(row.get("member") or "")
        if member:
            by_member[member] = row
    missing = [f"{top}/{rel}" for top, rel, _, _ in added_images if f"{top}/{rel}" not in by_member]
    if missing:
        raise SystemExit(
            f"Provenance ledger {resolved} is missing {len(missing)} image(s), e.g. {missing[0]!r}."
        )
    return by_member


def _record_provenance(
    *,
    pack: Path,
    new_shards: list[dict[str, object]],
    provenance_map: dict[str, dict[str, Any]],
    explicit_batch: str,
    fallback_batch: str,
    added_utc: str,
) -> tuple[str, str, dict[str, dict[str, Any]], dict[str, Any]]:
    """Fill shard assignments into the batch ledger and update ``provenance/index.json``.

    Args:
        pack: Pack directory receiving ``provenance/<batch>.jsonl`` and ``index.json``.
        new_shards: Newly written shard manifest records.
        provenance_map: Member-to-row provenance mapping.
        explicit_batch: Explicit ``--batch`` flag, if given.
        fallback_batch: Default batch name if neither flag nor ledger specifies one.
        added_utc: ISO timestamp recorded on every row.

    Returns:
        ``(batch_name, ledger_relative_path, per_source_summary, updated_index)``.
    """
    member_to_shard: dict[str, str] = {}
    for entry in new_shards:
        shard_name = str(entry["path"])
        with tarfile.open(pack / shard_name, "r") as archive:
            for member in archive:
                if member.isfile():
                    member_to_shard[member.name] = shard_name
    rows: list[dict[str, Any]] = []
    batch_name = explicit_batch
    for member in sorted(member_to_shard):
        if member not in provenance_map:
            continue
        row = dict(provenance_map[member])
        if not batch_name:
            batch_name = str(row.get("batch") or "")
        row["shard"] = member_to_shard[member]
        row["added_utc"] = added_utc
        rows.append(row)
    batch_name = batch_name or fallback_batch
    prov_dir = pack / "provenance"
    prov_dir.mkdir(parents=True, exist_ok=True)
    ledger_rel = f"provenance/{batch_name}.jsonl"
    with (pack / ledger_rel).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    source_summary: dict[str, dict[str, Any]] = {}
    for row in rows:
        src = str(row.get("source") or "unknown")
        bucket = source_summary.setdefault(src, {"files": 0, "bytes": 0, "versions": set(), "licenses": set()})
        bucket["files"] += 1
        bucket["bytes"] += int(row.get("bytes", 0))
        if row.get("source_version"):
            bucket["versions"].add(str(row["source_version"]))
        if row.get("license"):
            bucket["licenses"].add(str(row["license"]))
    clean_summary = {
        src: {
            "files": info["files"],
            "bytes": info["bytes"],
            "versions": sorted(info["versions"]),
            "licenses": sorted(info["licenses"]),
        }
        for src, info in sorted(source_summary.items())
    }

    index_path = prov_dir / "index.json"
    index: dict[str, Any] = (
        json.loads(index_path.read_text(encoding="utf-8"))
        if index_path.is_file()
        else {"schema": 1, "sources": {}}
    )
    index_sources: dict[str, Any] = index.setdefault("sources", {})
    for src, info in clean_summary.items():
        existing_src = index_sources.setdefault(
            src, {"files": 0, "bytes": 0, "versions": [], "licenses": [], "ledgers": []}
        )
        existing_src["files"] = int(existing_src["files"]) + info["files"]
        existing_src["bytes"] = int(existing_src["bytes"]) + info["bytes"]
        existing_src["versions"] = sorted(set(existing_src["versions"]) | set(info["versions"]))
        existing_src["licenses"] = sorted(set(existing_src["licenses"]) | set(info["licenses"]))
        existing_src["ledgers"] = sorted(set(existing_src["ledgers"]) | {ledger_rel})
    index["updated_utc"] = added_utc
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return batch_name, ledger_rel, clean_summary, index


def _upload_additions(
    pack: Path,
    repo_id: str,
    shards: list[str],
    *,
    extra_files: list[str] | None = None,
) -> None:
    """Upload only the shards an addition wrote, then provenance, manifest, card and extractor.

    Uploading the whole folder would hash every existing shard again; an addition
    changes a handful of files, so each one is sent on its own.

    Args:
        pack: Pack directory holding the newly written files.
        repo_id: Target repository.
        shards: Names of the shards this addition wrote.
        extra_files: Optional extra repo-relative files (such as provenance ledgers).
    """
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("Set HF_TOKEN to a write-scoped token before uploading.")
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    for position, name in enumerate(shards, start=1):
        print(f"Uploading {name} ({position}/{len(shards)})")
        api.upload_file(
            path_or_fileobj=str(pack / name),
            path_in_repo=name,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Add {name}",
        )
    for rel in extra_files or []:
        path = pack / rel
        if path.is_file():
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=rel,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Record provenance {rel}",
            )
    for name, message in (
        ("manifest.json", "Record the added shards"),
        ("README.md", "Update the card for the added images"),
        ("extract_dataset.py", "Refresh the extractor"),
    ):
        path = pack / name
        if path.is_file():
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=name,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=message,
            )
    print(f"Uploaded {len(shards)} new shard(s) to https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    sys.exit(main())
