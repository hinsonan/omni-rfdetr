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
    Dataset card plus the repository and dataset trees and the download steps.
``.gitattributes``
    Marks ``*.tar`` as Git LFS.

``make_depth_preview.py`` can add ``preview/dataset-preview.parquet`` afterwards
and regenerate the README with the viewer configuration; the packer itself stays
standard-library only and never writes a preview.

A dataset published with ``--storage symlink`` is packed by resolving its links,
so the archive is self-contained. Its ``dataset.json``, ``_omni_assets.json`` and
``DATACARD.md`` are rewritten to record ``storage: "copy"`` and re-hashed, because
the archived dataset really does carry the bytes.

Usage:
    python scripts/pack_depth_dataset.py --root "$OMNI_DATA_HOME" \
        --name coco-depth-full --repo-id you/omni-depth-coco \
        --output "$OMNI_DATA_HOME/exports/coco-depth-full"

A driver may also write one shard per process with ``--shard-index N`` and finish
the pack with ``--finalize``. The shard plan and every shard's bytes are
identical to the single-process run, but a stalled archive read only costs the
shard in flight, and the staging directory is reused on a rerun.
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
from typing import IO, Any, NamedTuple

#: Default target size of one tar shard.
DEFAULT_SHARD_GB = 2.0
#: Default free space kept unused on the destination filesystem.
DEFAULT_RESERVE_GB = 10.0
#: Read size while writing tar members.
CHUNK = 1024 * 1024
#: Files sharing a suffix that still fit one tree row each instead of ``*.suffix``.
FILE_GROUP_LIMIT = 8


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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--shard-index",
        type=int,
        default=None,
        metavar="INDEX",
        help=(
            "Write only shard INDEX into a resumable staging directory, for drivers that run "
            "each shard in its own process."
        ),
    )
    modes.add_argument(
        "--finalize",
        action="store_true",
        help="Finish a pack whose shards were written by --shard-index.",
    )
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


def build_readme(
    repo_id: str,
    name: str,
    datacard: bytes,
    shards: list[dict[str, Any]],
    dataset_files: list[tuple[str, int]] | None = None,
    preview: dict[str, Any] | None = None,
) -> bytes:
    """Compose the repository README: card, preview, trees and download steps.

    Args:
        repo_id: Hugging Face dataset repository ID.
        name: Depth dataset name.
        datacard: Dataset card contents, already recording copy storage.
        shards: Manifest records for the published tar shards.
        dataset_files: ``(relative path, bytes)`` for every extracted dataset
            file, or ``None`` to omit the extracted tree.
        preview: Preview record with ``path``, ``rows``, ``bytes``, ``samples``
            and ``split``, or ``None`` when the pack has no viewer preview.

    Returns:
        UTF-8 encoded README bytes.
    """
    head = datacard.decode("utf-8").rstrip() if datacard else f"# {name}"
    title, body = _split_card(head)
    sections = [_preview_front_matter(preview)] if preview else []
    sections.append(title)
    if preview:
        sections.append(_preview_section(preview))
    if body:
        sections.append(body)
    sections.append(_repository_section(name, shards, preview))
    if dataset_files:
        sections.append(_dataset_section(name, dataset_files))
    sections.append(_download_section(repo_id, name, len(shards), preview is not None))
    return ("\n\n".join(section.strip("\n") for section in sections) + "\n").encode("utf-8")


def _split_card(card: str) -> tuple[str, str]:
    """Split a dataset card into its title block and its remaining sections.

    Args:
        card: Dataset card contents.

    Returns:
        The title block and the body, either of which may be empty.
    """
    lines = card.splitlines()
    for index, line in enumerate(lines[1:], start=1):
        if line.startswith("## "):
            return "\n".join(lines[:index]).rstrip(), "\n".join(lines[index:]).strip("\n")
    return card, ""


def _preview_front_matter(preview: dict[str, Any]) -> str:
    """Return the YAML block that points the dataset viewer at the preview.

    Args:
        preview: Preview record describing the Parquet files.

    Returns:
        A YAML front matter document naming one ``preview`` configuration.
    """
    directory = Path(preview["path"]).parent.as_posix()
    return (
        "---\n"
        "configs:\n"
        "  - config_name: preview\n"
        "    data_files:\n"
        f"      - split: {preview['split']}\n"
        f"        path: {directory}/*.parquet\n"
        "---"
    )


def _preview_section(preview: dict[str, Any]) -> str:
    """Explain what the preview holds and what it is not.

    Args:
        preview: Preview record describing the Parquet files.

    Returns:
        Markdown describing the preview columns and limits.
    """
    share = 100.0 * preview["rows"] / preview["samples"] if preview["samples"] else 0.0
    return f"""## Preview

This repository is browsable. `{preview['path']}` holds the first
{preview['rows']:,} samples of the `{preview['split']}` split, {share:.2f}% of the
{preview['samples']:,} samples in the dataset, so the Hugging Face dataset viewer on
this page can render RGB/depth pairs without downloading the shards.

| Column | Contents |
|---|---|
| `key` | sample key, the same SHA-256 stem used inside the shards |
| `split` | `{preview['split']}` |
| `image` | the published RGB image, unchanged JPEG bytes |
| `depth` | 8-bit render of `inverse_depth` through `valid_mask`: inferno ramp, black where unsupervised |
| `depth_valid_fraction` | share of pixels carrying a valid label |

The `depth` column is a **rendering for display only**. The training target is the
float `.npz` inside the shards (`inverse_depth`, `valid_mask`, `sky_mask`,
`original_wh`, `teacher_hw`); do not train on the preview image. The preview covers
`{preview['split']}` only: the `valid` split, the COCO annotation sets and the
held-out benchmarks are not in it. `scripts/make_depth_preview.py` builds it and
regenerates this page; the shard packer itself writes the same page without it."""


def _repository_section(name: str, shards: list[dict[str, Any]], preview: dict[str, Any] | None) -> str:
    """Render the repository tree and explain each entry.

    Args:
        name: Depth dataset name.
        shards: Manifest records for the published tar shards.
        preview: Preview record, or ``None`` when the pack has no preview.

    Returns:
        Markdown describing the repository layout.
    """
    entries: list[tuple[str, int | None]] = [
        ("README.md", None),
        ("manifest.json", None),
        ("extract_dataset.py", None),
        (".gitattributes", None),
    ]
    if preview:
        entries.append((preview["path"], preview["bytes"]))
    entries.extend((record["path"], record["bytes"]) for record in shards)
    tree = "\n".join(_tree_lines(entries, f"{name}-repo"))
    rows = [
        "| Path | Contents |",
        "|---|---|",
        "| `manifest.json` | shard paths, byte sizes, SHA-256 digests and file counts |",
        "| `extract_dataset.py` | integrity-checking extractor, standard library only |",
        "| `.gitattributes` | marks `*.tar` and `*.parquet` as Git LFS objects |",
        "| `shards/dataset-NNN.tar` | dataset-relative assets, in sorted path order |",
    ]
    if preview:
        rows.append(
            "| `preview/dataset-preview.parquet` | "
            f"{preview['rows']:,} browsable samples for the dataset viewer, not the training target |"
        )
    return "## Repository layout\n\n```\n" + tree + "\n```\n\n" + "\n".join(rows)


def _dataset_section(name: str, dataset_files: list[tuple[str, int]]) -> str:
    """Render the extracted dataset tree and explain each entry.

    Args:
        name: Depth dataset name, used as the tree root.
        dataset_files: ``(relative path, bytes)`` for every dataset file.

    Returns:
        Markdown describing the extracted layout.
    """
    tree = "\n".join(_tree_lines(dataset_files, name))
    table = """| Path | Contents |
|---|---|
| `DATACARD.md` | this dataset card, written for copy storage |
| `dataset.json` | `kind`, `schema`, counts, split recipe, detection coverage, depth recipe |
| `_omni_assets.json` | per-file SHA-256 and byte receipt, read by `omni data verify` |
| `report.json` | dropped duplicates, low-supervision samples, revisions |
| `taxonomy.json` | detection class taxonomy |
| `evaluation.json` | pinned held-out benchmarks; references only, never copied into the dataset |
| `<split>/depth.jsonl` | per-sample index: `sample_id`, asset receipts, geometry, `valid_fraction` |
| `<split>/<sha256>.jpg` | RGB image, unchanged from the COCO source |
| `<split>/depth/<sha256>.npz` | depth label: `inverse_depth`, `valid_mask`, `sky_mask`, `original_wh`, `teacher_hw` |
| `<split>/_annotations.coco.json` | COCO detection annotations for the split's images |
| `<split>/_pose.coco.json` | COCO pose annotations carried over from the source; unused by depth training |

`inverse_depth` is relative inverse depth: larger means nearer, `0` marks pixels
without supervision, and values are neither metric nor min/max normalized. Read
`.npz` with `np.load(path, allow_pickle=False)` and apply the same full-image
geometry to RGB and target."""
    return (
        "## Extracted dataset layout\n\n"
        "`extract_dataset.py` restores exactly this tree; nothing outside it is required.\n\n"
        "```\n" + tree + "\n```\n\n" + table
    )


def _download_section(repo_id: str, name: str, shard_count: int, preview: bool) -> str:
    """Compose the download and extraction commands.

    Args:
        repo_id: Hugging Face dataset repository ID.
        name: Depth dataset name.
        shard_count: Number of tar shards.
        preview: Whether the repository also carries a viewer preview.

    Returns:
        Markdown with the download, extraction and training commands.
    """
    viewer = (
        "The dataset viewer on this page reads the Parquet preview above; the tar\n"
        "shards themselves are not indexed. Use the extractor for the full dataset."
        if preview
        else "Hugging Face's dataset viewer does not index tar shards; use the extractor above."
    )
    return f"""## Download and extract

This repository ships the dataset as {shard_count} tar shard(s) to stay within
Hugging Face's file limits. `manifest.json` records each shard's SHA-256, and
`extract_dataset.py` verifies every shard before writing a file.

```bash
hf download {repo_id} --repo-type dataset --local-dir {name}-repo
python {name}-repo/extract_dataset.py --output {name}
omni train depth --collection {name} --dry-run
omni train depth --collection {name} --output runs/{name}
```

{viewer}

The extracted dataset is self-contained (`"storage": "copy"`), so no `raw/` or
`labels/` tree is required. Targets are relative inverse-depth pseudo-labels
from DA3, not metric ground truth."""


def _tree_lines(entries: list[tuple[str, int | None]], root: str) -> list[str]:
    """Render one directory tree, collapsing sibling files with the same suffix.

    Args:
        entries: ``(relative path, bytes or None)`` pairs.
        root: Label for the tree's top-level directory.

    Returns:
        The tree as one line per entry, ready for a fenced code block.
    """
    tree: dict[str, Any] = {"dirs": {}, "files": []}
    for path, size in entries:
        parts = path.split("/")
        node = tree
        for part in parts[:-1]:
            node = node["dirs"].setdefault(part, {"dirs": {}, "files": []})
        node["files"].append((parts[-1], size))
    lines = [f"{root}/"]
    _render_tree_node(tree, "", lines)
    return lines


def _render_tree_node(node: dict[str, Any], prefix: str, lines: list[str]) -> None:
    """Append one tree level, then recurse into its directories.

    Sibling files sharing a suffix collapse into one ``*.suffix`` row once the
    group is larger than :data:`FILE_GROUP_LIMIT`; smaller groups keep their
    names, so the layout stays readable without hiding the metadata files.

    Args:
        node: Tree node holding ``dirs`` and ``files``.
        prefix: Indentation marking the node's ancestors.
        lines: Output lines appended in place.
    """
    groups: dict[str, list[tuple[str, int | None]]] = {}
    for name, size in node["files"]:
        suffix = name[name.index(".") :] if "." in name else name
        groups.setdefault(suffix, []).append((name, size))
    rows: list[tuple[str, str, dict[str, Any] | None]] = []
    for child in node["dirs"]:
        rows.append((f"{child}/", "", node["dirs"][child]))
    for suffix in groups:
        members = groups[suffix]
        if len(members) > FILE_GROUP_LIMIT:
            total = sum(size or 0 for _name, size in members)
            rows.append((f"*{suffix}", _format_detail(len(members), total), None))
            continue
        for name, size in members:
            rows.append((name, "" if size is None else _format_bytes(size), None))
    rows.sort(key=lambda row: row[0])
    width = max((len(label) for label, _detail, _child in rows), default=0)
    for index, (label, detail, child) in enumerate(rows):
        last = index == len(rows) - 1
        head = f"{prefix}{'└── ' if last else '├── '}{label.ljust(width)}"
        lines.append(f"{head}  {detail}".rstrip())
        if child is not None:
            _render_tree_node(child, prefix + ("    " if last else "│   "), lines)


def _format_detail(count: int, size: int) -> str:
    """Describe a file group as a count and a size.

    Args:
        count: Number of files in the group.
        size: Total bytes in the group.

    Returns:
        A human-readable description such as ``2,048 files, 3.1 GB``.
    """
    if count == 1:
        return _format_bytes(size)
    return f"{count:,} files, {_format_bytes(size)}"


def _format_bytes(size: int) -> str:
    """Format a byte count with decimal units.

    Args:
        size: Size in bytes.

    Returns:
        The size with one decimal place and a unit such as ``MB``.
    """
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if size >= scale:
            return f"{size / scale:.1f} {unit}"
    return f"{size} B"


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
    plan = _plan(args)
    dataset_bytes = sum(size for _path, size in plan.measured)
    print(f"Dataset: {plan.root / 'datasets' / 'depth' / args.name}")
    print(f"Pack:    {plan.output}")
    print(f"Files:   {len(plan.measured)} ({dataset_bytes / 1e9:.2f} GB)")
    print(f"Shards:  {len(plan.groups)} at about {args.shard_gb:g} GB each")
    if args.dry_run:
        for index, group in enumerate(plan.groups):
            size = sum(group_size for _path, group_size in group)
            print(f"  shards/dataset-{index:03d}.tar: {len(group)} files, {size / 1e9:.2f} GB")
        print("Dry run: nothing written.")
        return 0
    if args.shard_index is not None:
        return _write_shard_index(plan, args)
    if args.finalize:
        return _finalize_pack(plan, args)

    output = plan.output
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
        for index, group in enumerate(plan.groups):
            relative = f"shards/dataset-{index:03d}.tar"
            size, digest, count = _write_shard(staging / relative, group, plan.base, plan.overrides)
            entries.append({"path": relative, "bytes": size, "sha256": digest, "files": count})
            print(f"Wrote {relative}: {count} files, {size / 1e9:.2f} GB")

        _write_pack_metadata(staging, plan, args, entries)
        if output.exists():
            shutil.rmtree(output)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    tar_bytes = sum(entry["bytes"] for entry in entries)
    print(f"Packed {len(plan.measured)} file(s) into {len(entries)} shard(s), {tar_bytes / 1e9:.2f} GB of tar.")
    _print_next_steps(plan, args)
    return 0


class _Plan(NamedTuple):
    """The resolved pack inputs shared by every write mode."""

    root: Path
    output: Path
    base: Path
    groups: list[list[tuple[Path, int]]]
    measured: list[tuple[Path, int]]
    overrides: dict[str, bytes]
    extractor: Path


def _plan(args: argparse.Namespace) -> _Plan:
    """Resolve the dataset files, recorded sizes and shard groups.

    Sizes come from the published receipt so planning never stats the dataset;
    only files the receipt does not record fall back to ``stat``.

    Args:
        args: Parsed arguments.

    Returns:
        The resolved plan.

    Raises:
        SystemExit: If the destination is unusable or the pack inputs are invalid.
    """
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
    sizes = _receipt_sizes(base)
    measured: list[tuple[Path, int]] = []
    for path in files:
        name = path.relative_to(base).as_posix()
        if name in overrides:
            measured.append((path, len(overrides[name])))
        elif name in sizes:
            measured.append((path, sizes[name]))
        else:
            measured.append((path, path.stat().st_size))
    groups = _group(measured, args.shard_gb * 1e9)
    extractor = Path(__file__).resolve().with_name("extract_dataset.py")
    if not extractor.is_file():
        raise SystemExit(f"Missing extractor: {extractor}")
    return _Plan(
        root=root,
        output=output,
        base=base,
        groups=groups,
        measured=measured,
        overrides=overrides,
        extractor=extractor,
    )


def _write_shard_index(plan: _Plan, args: argparse.Namespace) -> int:
    """Write one shard into a resumable staging directory and record it.

    Each invocation is a fresh process, so a driver can isolate a stalled
    archive stream to the one shard it was writing.

    Args:
        plan: Resolved pack inputs.
        args: Parsed arguments carrying ``shard_index``.

    Returns:
        Process exit status.

    Raises:
        SystemExit: If the index is outside the plan or space is short.
    """
    index = args.shard_index
    if index is None:  # pragma: no cover - main only routes here when set
        raise SystemExit("--shard-index requires an index.")
    if not 0 <= index < len(plan.groups):
        raise SystemExit(f"--shard-index {index} is outside the plan of {len(plan.groups)} shard(s).")
    plan.output.parent.mkdir(parents=True, exist_ok=True)
    _require_space(plan.output, sum(size for _path, size in plan.measured), args.reserve_gb)
    staging, progress = _pack_state(plan.output)
    (staging / "shards").mkdir(parents=True, exist_ok=True)
    progress.mkdir(parents=True, exist_ok=True)
    relative = f"shards/dataset-{index:03d}.tar"
    size, digest, count = _write_shard(staging / relative, plan.groups[index], plan.base, plan.overrides)
    record = {"path": relative, "bytes": size, "sha256": digest, "files": count}
    (progress / f"{index:03d}.json").write_text(json.dumps(record, sort_keys=True) + "\n")
    print(f"Wrote {relative}: {count} files, {size / 1e9:.2f} GB")
    print(json.dumps(record, sort_keys=True))
    return 0


def _finalize_pack(plan: _Plan, args: argparse.Namespace) -> int:
    """Assemble a pack whose shards were written by ``--shard-index``.

    Args:
        plan: Resolved pack inputs.
        args: Parsed arguments naming the repository.

    Returns:
        Process exit status.

    Raises:
        SystemExit: If a shard record is missing or its archive is truncated.
    """
    output = plan.output
    staging, progress = _pack_state(output)
    if not (staging / "shards").is_dir():
        raise SystemExit(f"No staged shards under {staging}; run --shard-index first.")
    entries = []
    for index in range(len(plan.groups)):
        record_path = progress / f"{index:03d}.json"
        if not record_path.is_file():
            raise SystemExit(f"Shard {index} has no record in {progress}; write it again.")
        record = json.loads(record_path.read_text())
        archive = staging / record["path"]
        if not archive.is_file() or archive.stat().st_size != record["bytes"]:
            raise SystemExit(f"Shard {record['path']} is missing or truncated; write it again.")
        entries.append(record)
    _write_pack_metadata(staging, plan, args, entries)
    if output.exists():
        shutil.rmtree(output)
    staging.rename(output)
    shutil.rmtree(progress, ignore_errors=True)
    tar_bytes = sum(entry["bytes"] for entry in entries)
    print(f"Packed {len(plan.measured)} file(s) into {len(entries)} shard(s), {tar_bytes / 1e9:.2f} GB of tar.")
    _print_next_steps(plan, args)
    return 0


def _write_pack_metadata(staging: Path, plan: _Plan, args: argparse.Namespace, entries: list[dict[str, Any]]) -> None:
    """Write the extractor, attributes, README and manifest into a staging pack.

    Args:
        staging: Staging pack directory holding ``shards/``.
        plan: Resolved pack inputs.
        args: Parsed arguments naming the repository.
        entries: One manifest record per shard, in shard order.
    """
    shutil.copyfile(plan.extractor, staging / "extract_dataset.py")
    (staging / ".gitattributes").write_text("*.tar filter=lfs diff=lfs merge=lfs -text\n")
    datacard = plan.base / "DATACARD.md"
    card = plan.overrides.get("DATACARD.md")
    card_bytes = card if card is not None else (datacard.read_bytes() if datacard.is_file() else b"")
    measured = [(path.relative_to(plan.base).as_posix(), size) for path, size in plan.measured]
    readme = build_readme(args.repo_id, args.name, card_bytes, entries, measured)
    (staging / "README.md").write_bytes(readme)
    manifest = {
        "schema": 1,
        "kind": "omni-depth-shards",
        "name": args.name,
        "repo_id": args.repo_id,
        "dataset_bytes": sum(size for _path, size in plan.measured),
        "dataset_files": len(plan.measured),
        "shards": entries,
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _print_next_steps(plan: _Plan, args: argparse.Namespace) -> None:
    """Print the upload and verification commands for a finished pack.

    Args:
        plan: Resolved pack inputs.
        args: Parsed arguments naming the repository.
    """
    print(
        f"Upload with: python3 scripts/upload_depth_labels.py --root {plan.root} --name {args.name} "
        f"--repo-id {args.repo_id} --layout shards --pack-dir {plan.output}"
    )
    print(
        f"Verify with: python3 scripts/verify_depth_upload.py --root {plan.root} --name {args.name} "
        f"--repo-id {args.repo_id} --layout shards --pack-dir {plan.output}"
    )


def _pack_state(output: Path) -> tuple[Path, Path]:
    """Return the staging and progress directories shared by shard workers.

    Both names are fixed rather than process-tagged, so an interrupted pack can
    resume; the progress directory sits beside the pack, not inside it.

    Args:
        output: Final pack directory.

    Returns:
        The staging directory and the shard-record directory.
    """
    return output.parent / f".{output.name}.staging", output.parent / f".{output.name}.progress"


def _receipt_sizes(base: Path) -> dict[str, int]:
    """Return recorded sizes for every dataset-relative asset.

    Args:
        base: Published ``datasets/depth/<name>`` directory.

    Returns:
        Asset name to byte count, empty when the receipt is absent or unreadable.
    """
    path = base / "_omni_assets.json"
    if not path.is_file():
        return {}
    try:
        records = json.loads(path.read_text()).get("files") or {}
    except (OSError, ValueError):
        return {}
    sizes: dict[str, int] = {}
    for name, record in records.items():
        if isinstance(record, dict) and isinstance(record.get("bytes"), int):
            sizes[name] = record["bytes"]
    return sizes


if __name__ == "__main__":
    raise SystemExit(main())
