#!/usr/bin/env python3
"""Pack a self-contained depth dataset into tar shards for public publication.

Hugging Face recommends fewer than 100k files per repository and at most 10k
entries per folder. A full COCO depth copy has roughly 236k files, so publish it
as a handful of multi-gigabyte tar shards instead. Each shard stores
dataset-relative paths, so extraction restores the exact directory published by
``omni data prepare depth --storage copy``.

The pack contains:

``shards/dataset-NNN.tar``
    Dataset files, in sorted path order.
``manifest.json``
    Shard sizes, SHA-256 digests and file counts.
``extract_dataset.py``
    Standalone extractor that verifies every shard before writing.
``README.md``
    Dataset card plus download and extraction commands.
``.gitattributes``
    Marks ``*.tar`` as Git LFS.

A dataset published with ``--storage symlink`` is packed by resolving its links,
so the archive is self-contained. Its ``dataset.json``, ``_omni_assets.json`` and
``DATACARD.md`` are rewritten to record ``storage: "copy"`` and re-hashed, because
the archived dataset really does carry the bytes.

Usage:
    python scripts/pack_depth_dataset.py --root "$OMNI_DATA_HOME" \
        --name coco-depth-full --repo-id you/omni-depth-coco \
        --output "$OMNI_DATA_HOME/exports/coco-depth-full"
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import shutil
import tarfile
from pathlib import Path
from types import ModuleType
from typing import IO, Any

#: Default target size of one tar shard.
DEFAULT_SHARD_GB = 2.0
#: Default free space kept unused on the destination filesystem.
DEFAULT_RESERVE_GB = 10.0
#: Read size while writing tar members.
CHUNK = 1024 * 1024


class _HashingWriter:
    """File wrapper that hashes every byte written through it."""

    def __init__(self, handle: IO[bytes], digest: Any) -> None:
        """Wrap an open binary file.

        Args:
            handle: Destination file, opened for writing.
            digest: Hash updated with each write.
        """
        self._handle = handle
        self._digest = digest

    def write(self, data: bytes) -> int:
        """Hash ``data``, then write it.

        Args:
            data: Bytes to write.

        Returns:
            The number of bytes written.
        """
        self._digest.update(data)
        return self._handle.write(data)

    def __getattr__(self, name: str) -> object:
        """Delegate every other attribute to the wrapped file.

        Args:
            name: Attribute name.

        Returns:
            The wrapped file's attribute.
        """
        return getattr(self._handle, name)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Depth dataset name, e.g. coco-depth-full.")
    parser.add_argument("--repo-id", required=True, help="Target dataset repo, e.g. user/omni-depth-coco.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("OMNI_DATA_HOME", "omni-depth-full")),
        help="Omni data root (default: $OMNI_DATA_HOME or ./omni-depth-full).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Pack directory (default: <root>/exports/<name>).",
    )
    parser.add_argument(
        "--shard-gb",
        type=float,
        default=DEFAULT_SHARD_GB,
        help=f"Approximate size of one tar shard (default: {DEFAULT_SHARD_GB}).",
    )
    parser.add_argument(
        "--reserve-gb",
        type=float,
        default=DEFAULT_RESERVE_GB,
        help=f"Free space kept unused on the destination filesystem (default: {DEFAULT_RESERVE_GB}).",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing pack directory.")
    parser.add_argument("--dry-run", action="store_true", help="Print the shard plan; write nothing.")
    return parser.parse_args(argv)


def _load_uploader() -> ModuleType:
    """Import ``upload_depth_labels.py`` so both scripts select the same files.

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


def _group(entries: list[tuple[Path, int]], shard_bytes: float) -> list[list[tuple[Path, int]]]:
    """Split sorted, already measured files into consecutive shard groups.

    Args:
        entries: ``(path, size)`` pairs in sorted order.
        shard_bytes: Approximate maximum bytes per group.

    Returns:
        Non-empty groups covering every file once.

    Raises:
        ValueError: If ``shard_bytes`` is not positive.
    """
    if shard_bytes <= 0:
        raise ValueError("--shard-gb must be positive.")
    groups: list[list[tuple[Path, int]]] = []
    current: list[tuple[Path, int]] = []
    size = 0
    for entry in entries:
        current.append(entry)
        size += entry[1]
        if size >= shard_bytes:
            groups.append(current)
            current, size = [], 0
    if current:
        groups.append(current)
    return groups


def _json_bytes(value: Any) -> bytes:
    """Serialize a record exactly as the dataset documents are.

    Args:
        value: JSON-serializable record.

    Returns:
        UTF-8 encoded, key-sorted, two-space indented JSON with a trailing newline.
    """
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _materialize(base: Path) -> dict[str, bytes]:
    """Return copy-mode replacements for a symlink-mode dataset's metadata.

    Packing resolves the dataset's links, so the archived documents must not
    claim to be symlinks. Only ``storage`` changes; every asset digest, count and
    command in the archive stays exactly as published.

    Args:
        base: Published ``datasets/depth/<name>`` directory.

    Returns:
        Dataset-relative names mapped to replacement bytes, empty for a copy
        dataset.

    Raises:
        SystemExit: If the card does not record symlink storage, or a replacement
            has no receipt entry.
    """
    dataset = json.loads((base / "dataset.json").read_text())
    if dataset.get("storage") != "symlink":
        return {}
    overrides: dict[str, bytes] = {"dataset.json": _copy_metadata(dataset)}
    card_path = base / "DATACARD.md"
    if card_path.is_file():
        overrides["DATACARD.md"] = _flip_card(card_path.read_text()).encode("utf-8")
    receipt = json.loads((base / "_omni_assets.json").read_text())
    receipt["storage"] = "copy"
    records = receipt["files"]
    for name, payload in overrides.items():
        record = records.get(name)
        if record is None:
            raise SystemExit(f"Receipt has no entry for {name}; repack a freshly published dataset.")
        record["sha256"] = hashlib.sha256(payload).hexdigest()
        record["bytes"] = len(payload)
    overrides["_omni_assets.json"] = _json_bytes(receipt)
    return overrides


def _copy_metadata(dataset: dict[str, Any]) -> bytes:
    """Mark a dataset document as a self-contained copy.

    Args:
        dataset: Parsed ``dataset.json``.

    Returns:
        Serialized document with ``storage`` set to ``copy``.
    """
    dataset["storage"] = "copy"
    return _json_bytes(dataset)


def _flip_card(card: str) -> str:
    """Rewrite the storage notes in a depth datacard.

    The renderer writes the storage mode in exactly two places, the overview row
    and the reproduction command; both are replaced verbatim and the packed
    result is asserted equal to a real copy-mode card in the tests.

    Args:
        card: Published ``DATACARD.md`` contents.

    Returns:
        Card contents describing copy storage.

    Raises:
        SystemExit: If either expected sentence is missing.
    """
    rows = ("| Storage | `symlink` |", "| Storage | `copy` |")
    commands = ("--storage symlink", "--storage copy")
    if rows[0] not in card or commands[0] not in card:
        raise SystemExit("DATACARD.md does not record symlink storage; refusing to rewrite it.")
    return card.replace(rows[0], rows[1]).replace(commands[0], commands[1])


def _write_shard(
    path: Path, files: list[tuple[Path, int]], base: Path, overrides: dict[str, bytes]
) -> tuple[int, str, int]:
    """Write one deterministic tar shard and return its size, SHA-256 and file count.

    Args:
        path: Destination ``.tar`` file.
        files: ``(path, size)`` pairs to add, in order.
        base: Directory the member names are relative to.
        overrides: Dataset-relative names whose archived bytes differ from disk.

    Returns:
        A tuple of bytes written, hex digest and member count.
    """
    digest = hashlib.sha256()
    with path.open("wb") as raw:
        writer = _HashingWriter(raw, digest)
        with tarfile.open(fileobj=writer, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for source, size in files:
                name = source.relative_to(base).as_posix()
                if name in overrides:
                    payload = overrides[name]
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                else:
                    payload = None
                    info = tarfile.TarInfo(name)
                    info.size = size
                info.mode = 0o644
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                if payload is not None:
                    archive.addfile(info, io.BytesIO(payload))
                    continue
                with source.open("rb") as handle:
                    archive.addfile(info, handle)
    return path.stat().st_size, digest.hexdigest(), len(files)


def _build_readme(repo_id: str, name: str, datacard: bytes, shard_count: int) -> bytes:
    """Compose the repository README with download and extraction instructions.

    Args:
        repo_id: Hugging Face dataset repository ID.
        name: Depth dataset name.
        datacard: Dataset card contents.
        shard_count: Number of tar shards.

    Returns:
        UTF-8 encoded README bytes.
    """
    head = datacard.decode("utf-8").rstrip() if datacard else f"# {name}"
    usage = f"""
## Download and extract

This repository ships the dataset as {shard_count} tar shard(s) to stay within
Hugging Face's file limits. `manifest.json` records each shard's SHA-256, and
`extract_dataset.py` verifies every shard before writing a file.

```bash
hf download {repo_id} --repo-type dataset --local-dir {name}-repo
python {name}-repo/extract_dataset.py --output {name}
omni train depth --collection {name} --dry-run
omni train depth --collection {name} --output runs/{name}
```

## Repository layout

- `shards/dataset-NNN.tar`: dataset-relative images, pseudo-depth arrays and metadata.
- `manifest.json`: shard paths, sizes, SHA-256 digests and file counts.
- `extract_dataset.py`: integrity-checking extractor (standard library only).
- `.gitattributes`: marks the shards as Git LFS objects.

The extracted dataset is self-contained (`"storage": "copy"`), so no `raw/` or
`labels/` tree is required. Targets are relative inverse-depth pseudo-labels
from DA3, not metric ground truth. Hugging Face's dataset viewer does not index
tar shards; use the extractor above.
"""
    return (head + "\n" + usage).encode("utf-8")


def _staging(output: Path) -> Path:
    """Return a temporary sibling directory for an atomic pack.

    Args:
        output: Final pack directory.

    Returns:
        A hidden staging directory beside ``output``.
    """
    return output.parent / f".{output.name}.tmp-{os.getpid()}"


def _require_space(output: Path, dataset_bytes: int, reserve_gb: float) -> None:
    """Fail early when the destination filesystem cannot hold the shards.

    Args:
        output: Final pack directory.
        dataset_bytes: Total bytes of the dataset files.
        reserve_gb: Free space to keep unused.

    Raises:
        SystemExit: If free space is below the estimate plus the reserve.
    """
    free = shutil.disk_usage(output.parent).free
    needed = dataset_bytes + int(reserve_gb * 1e9)
    if free < needed:
        raise SystemExit(
            f"Not enough free space under {output.parent}: {free / 1e9:.1f} GB free, "
            f"need about {needed / 1e9:.1f} GB (dataset plus {reserve_gb:g} GB reserve).\n"
            "The copy dataset is still needed as the packing source; use a larger volume."
        )


def main(argv: list[str] | None = None) -> int:
    """Plan, write and publish the tar-shard pack.

    Args:
        argv: Argument list, or ``None`` to read ``sys.argv``.

    Returns:
        Process exit status.
    """
    args = _parse_args(argv)
    root = args.root.expanduser().resolve()
    output = (args.output or root / "exports" / args.name).expanduser().resolve()
    if output.exists() and not output.is_dir():
        raise SystemExit(f"Pack path exists and is not a directory: {output}")
    if output.is_dir() and any(output.iterdir()) and not args.force:
        raise SystemExit(f"Pack directory is not empty: {output}\nPass --force to replace it.")
    if args.shard_gb <= 0:
        raise SystemExit("--shard-gb must be positive.")

    uploader = _load_uploader()
    files, base = uploader.upload_manifest(root, args.name, "dataset", allow_symlink=True)
    overrides = _materialize(base) if not args.dry_run else {}
    measured: list[tuple[Path, int]] = []
    for path in files:
        name = path.relative_to(base).as_posix()
        measured.append((path, len(overrides[name]) if name in overrides else path.stat().st_size))
    dataset_bytes = sum(size for _path, size in measured)
    groups = _group(measured, args.shard_gb * 1e9)
    extractor = Path(__file__).resolve().with_name("extract_dataset.py")
    if not extractor.is_file():
        raise SystemExit(f"Missing extractor: {extractor}")

    print(f"Dataset: {root / 'datasets' / 'depth' / args.name}")
    print(f"Pack:    {output}")
    print(f"Files:   {len(measured)} ({dataset_bytes / 1e9:.2f} GB)")
    print(f"Shards:  {len(groups)} at about {args.shard_gb:g} GB each")
    if args.dry_run:
        for index, group in enumerate(groups):
            size = sum(group_size for _path, group_size in group)
            print(f"  shards/dataset-{index:03d}.tar: {len(group)} files, {size / 1e9:.2f} GB")
        print("Dry run: nothing written.")
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    _require_space(output, dataset_bytes, args.reserve_gb)
    staging = _staging(output)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    shards_dir = staging / "shards"
    shards_dir.mkdir()

    try:
        entries = []
        for index, group in enumerate(groups):
            relative = f"shards/dataset-{index:03d}.tar"
            size, digest, count = _write_shard(staging / relative, group, base, overrides)
            entries.append({"path": relative, "bytes": size, "sha256": digest, "files": count})
            print(f"Wrote {relative}: {count} files, {size / 1e9:.2f} GB")

        shutil.copyfile(extractor, staging / "extract_dataset.py")
        (staging / ".gitattributes").write_text("*.tar filter=lfs diff=lfs merge=lfs -text\n")
        datacard = base / "DATACARD.md"
        card_bytes = datacard.read_bytes() if datacard.is_file() else b""
        (staging / "README.md").write_bytes(_build_readme(args.repo_id, args.name, card_bytes, len(entries)))
        manifest = {
            "schema": 1,
            "kind": "omni-depth-shards",
            "name": args.name,
            "repo_id": args.repo_id,
            "dataset_bytes": dataset_bytes,
            "dataset_files": len(measured),
            "shards": entries,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

        if output.exists():
            shutil.rmtree(output)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    tar_bytes = sum(entry["bytes"] for entry in entries)
    print(f"Packed {len(measured)} file(s) into {len(entries)} shard(s), {tar_bytes / 1e9:.2f} GB of tar.")
    print(
        f"Upload with: python3 scripts/upload_depth_labels.py --root {root} --name {args.name} "
        f"--repo-id {args.repo_id} --layout shards --pack-dir {output}"
    )
    print(
        f"Verify with: python3 scripts/verify_depth_upload.py --root {root} --name {args.name} "
        f"--repo-id {args.repo_id} --layout shards --pack-dir {output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
