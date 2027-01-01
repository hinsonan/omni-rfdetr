"""``omni data`` CLI: list, fetch, label, prepare, status and verify.

Each subcommand builds a frozen config and delegates to the implementation module.
Importing this module does not import torch or model code.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tarfile
import zipfile
from collections.abc import Iterable
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from omni.core.paths import resolve_selection
from omni.core.storage import safe_path, sha256
from omni.data import sources
from omni.data.depth.prepare import device_list

#: Images fetched when ``--max-images``/``--full`` are omitted for one dataset.
DEFAULT_MAX_IMAGES = 100
#: Default Omni data root when ``OMNI_DATA_HOME`` is unset.
DEFAULT_DATA_HOME = "~/.cache/omni-rfdetr/data"


def add_parser(subparsers: Any) -> None:
    """Register data commands without importing model/deep-learning dependencies."""
    parser = subparsers.add_parser("data", help="Inspect, fetch, label and prepare datasets")
    commands = parser.add_subparsers(dest="data_command", required=True)
    commands.add_parser("list", help="List supported datasets")
    default_root = os.environ.get("OMNI_DATA_HOME", DEFAULT_DATA_HOME)
    for command in ("status", "verify"):
        sub = commands.add_parser(command, help=f"{command.title()} recorded subsets")
        sub.add_argument("--root", type=Path, default=Path(default_root))
    audit = commands.add_parser("audit", help="Recheck a detection dataset for image and box leakage")
    audit.add_argument("--root", type=Path, default=Path(default_root))
    audit.add_argument("--name", required=True, help="Published detection dataset name")
    audit.add_argument("--held-out", type=Path, help="Held-out registry JSON, as passed to prepare")
    _add_cache_parser(commands)
    _add_fetch_parser(commands, default_root)
    _add_label_parser(commands, default_root)
    _add_prepare_parser(commands, default_root)
    _add_view_parser(commands, default_root)


def run(args: argparse.Namespace) -> int:
    """Execute a parsed data command, returning a process exit status."""
    try:
        if args.data_command == "prepare":
            module = import_module(_PREPARE_MODULES[args.kind])
            result: int = module.run_prepare(args)
            return result
        if args.data_command == "label-depth":
            from omni.data.depth.pseudo_labels import generate_labels

            return generate_labels(_label_config(args))
        if args.data_command == "list":
            return _list_datasets()
        if args.data_command == "audit":
            from omni.data.detection.leakage import run_audit

            return run_audit(
                args.root.expanduser().resolve(),
                args.name,
                args.held_out.expanduser().resolve() if args.held_out else None,
            )
        if args.data_command in {"status", "verify"}:
            return _status(args.root.expanduser().resolve(), args.data_command == "verify")
        if args.data_command == "cache":
            return _cache_command(args)
        if args.data_command == "fetch":
            return _run_fetch(args, args.root.expanduser().resolve())
        if args.data_command == "view":
            from omni.data.viewer.app import serve

            root = args.root.expanduser() if args.root else find_view_root(args.name)
            return serve(root, args.name, args.kind, args.port)
        raise ValueError(f"Unknown data command: {args.data_command!r}")

    except (ValueError, OSError, KeyError, zipfile.BadZipFile, tarfile.TarError) as error:
        print(f"Data error: {error}", file=sys.stderr)
        return 1


def _manifests(root: Path) -> list[Path]:
    """List every selection and named depth-label manifest under ``root``.

    Args:
        root: Data root holding the ``selections`` and ``labels/depth`` layers.

    Returns:
        Manifest paths sorted so status output stays stable across runs.
    """
    return sorted(
        [*(root / "selections").rglob("manifest.json"), *(root / "labels/depth").glob("*/manifest.json")]
    )


def _status(root: Path, verify: bool) -> int:
    """Report the five layers and optionally rehash every recorded artifact.

    Args:
        root: Data root holding the layered selections, labels and datasets.
        verify: Rehash every recorded artifact instead of trusting the recorded status.

    Returns:
        Process exit code: zero when nothing failed, one when any manifest, dataset or
        artifact check failed.
    """
    failures = 0
    checked: dict[str, str] = {}
    _print_layers(root)
    manifests = _manifests(root)
    for path in manifests:
        failures += _report_manifest(root, path, verify, checked)
    detections = sorted((root / "datasets/detection").glob("*/dataset.json"))
    for path in detections:
        failures += _report_layout(root, path, verify, checked)
    layouts = [
        path for task in ("depth", "standard")
        for path in sorted((root / "datasets" / task).glob("*/dataset.json"))
    ]
    for path in layouts:
        failures += _report_layout(root, path, verify, checked)
    if not manifests and not detections and not layouts:
        print(f"No selection, label or dataset manifests in {root}")
    if verify:
        print(f"Verified {len(checked)} distinct files; {failures} failure(s).")
    return int(failures > 0)


def _print_layers(root: Path) -> None:
    """Print one summary line per data layer with its size and contents.

    Args:
        root: Data root holding the five layers.
    """
    print(f"Data root: {root}")
    summaries = {
        "raw": _raw_summary(root),
        "selections": _selections_summary(root),
        "labels": _labels_summary(root),
        "datasets": _datasets_summary(root),
        "runs": _runs_summary(root),
    }
    for layer, summary in summaries.items():
        size = _format_size(_layer_bytes(root / layer))
        print(f"{f'{layer}/':<12} {size:<10} {summary}")


def _layer_bytes(path: Path) -> int:
    """Return the total size of every regular file under one layer.

    Args:
        path: Layer directory, which may not exist.

    Returns:
        Total bytes, or zero for an absent layer.
    """
    if not path.is_dir():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if not item.is_symlink() and item.is_file())


def _format_size(size: int) -> str:
    """Format a byte count using decimal units for the status summary.

    Args:
        size: Byte count.

    Returns:
        A compact human-readable size, or an em dash for zero bytes.
    """
    if size == 0:
        return "—"
    for unit, factor in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if size >= factor:
            return f"{size / factor:.1f} {unit}"
    return f"{size} B"


def _raw_summary(root: Path) -> str:
    """Summarize raw datasets and versions.

    Args:
        root: Data root holding ``raw/``.

    Returns:
        A comma-separated ``dataset version`` list, or ``(none)``.
    """
    base = root / "raw"
    parts: list[str] = []
    if base.is_dir():
        for dataset in sorted(item for item in base.iterdir() if item.is_dir()):
            versions = sorted(item.name for item in dataset.iterdir() if item.is_dir())
            if versions:
                parts.append(f"{dataset.name} {', '.join(versions)}")
    return ", ".join(parts) or "(none)"


def _selections_summary(root: Path) -> str:
    """Summarize selection manifests by their top-level dataset directory.

    Args:
        root: Data root holding ``selections/``.

    Returns:
        A ``dataset:count`` list, or ``(none)``.
    """
    base = root / "selections"
    counts: dict[str, int] = {}
    if base.is_dir():
        for manifest in base.rglob("manifest.json"):
            relative = manifest.parent.relative_to(base)
            dataset = relative.parts[0] if len(relative.parts) > 1 else manifest.parent.name
            counts[dataset] = counts.get(dataset, 0) + 1
    return "  ".join(f"{name}:{count}" for name, count in sorted(counts.items())) or "(none)"


def _labels_summary(root: Path) -> str:
    """Summarize depth label sets and detection annotation sets.

    Args:
        root: Data root holding ``labels/``.

    Returns:
        Depth label-set names with sample counts and status, plus detection set
        counts, or ``(none)``.
    """
    parts: list[str] = []
    depth = root / "labels/depth"
    if depth.is_dir():
        names: list[str] = []
        for directory in sorted(item for item in depth.iterdir() if item.is_dir()):
            manifest = directory / "manifest.json"
            if manifest.is_file():
                document = json.loads(manifest.read_text())
                names.append(
                    f"{directory.name} ({len(document.get('samples', [])):,} samples, "
                    f"{document.get('status', 'unknown')})"
                )
            else:
                names.append(directory.name)
        if names:
            parts.append("depth: " + ", ".join(names))
    detection = root / "labels/detection"
    if detection.is_dir():
        count = sum(1 for item in detection.iterdir() if item.is_dir())
        if count:
            parts.append(f"detection: {count}")
    return "; ".join(parts) or "(none)"


def _datasets_summary(root: Path) -> str:
    """Summarize assembled depth collections and detection datasets.

    Args:
        root: Data root holding ``datasets/``.

    Returns:
        One entry per dataset with its recorded partition counts, or ``(none)``.
    """
    parts: list[str] = []
    for path in sorted((root / "datasets/detection").glob("*/dataset.json")):
        document = json.loads(path.read_text())
        counts = _layout_counts(document)
        detail = " ".join(f"{name}={count}" for name, count in counts.items())
        parts.append(f"detection: {path.parent.name} ({document.get('protocol', '?')}; {detail})")
    for task in ("depth", "standard"):
        for path in sorted((root / "datasets" / task).glob("*/dataset.json")):
            document = json.loads(path.read_text())
            counts = _layout_counts(document)
            detail = " ".join(f"{name}={count}" for name, count in counts.items())
            parts.append(f"{task}: {path.parent.name} ({detail})")
    return "; ".join(parts) or "(none)"


def _layout_counts(document: dict[str, Any]) -> dict[str, Any]:
    """Return published dataset split counts for the status display.

    Args:
        document: Dataset metadata, which may contain counts or split summaries.

    Returns:
        Split names and their recorded image counts.
    """
    counts = document.get("counts")
    if isinstance(counts, dict):
        return counts
    splits = document.get("splits", {})
    if not isinstance(splits, dict):
        return {}
    return {name: value.get("images", "?") for name, value in splits.items() if isinstance(value, dict)}


def _runs_summary(root: Path) -> str:
    """Summarize run directories by task.

    Args:
        root: Data root holding ``runs/``.

    Returns:
        A ``task:count`` list, or ``(none)``.
    """
    base = root / "runs"
    parts: list[str] = []
    if base.is_dir():
        for task in sorted(item for item in base.iterdir() if item.is_dir()):
            count = sum(1 for item in task.iterdir() if item.is_dir())
            if count:
                parts.append(f"{task.name}:{count}")
    return ", ".join(parts) or "(none)"


def _report_manifest(root: Path, path: Path, verify: bool, checked: dict[str, str]) -> int:
    """Print one subset manifest's status and return its failure count.

    Args:
        root: Data root used to resolve recorded relative paths.
        path: ``manifest.json`` of the subset being reported.
        verify: Rehash every recorded artifact instead of trusting the manifest.
        checked: Relative path to digest map shared across subsets; updated in place.

    Returns:
        One per incomplete subset, plus any integrity failures.
    """
    manifest = json.loads(path.read_text())
    complete = sum(row.get("status") == "complete" for row in manifest["samples"])
    print(f"{path.parent.name}: {manifest['status']}, {complete}/{len(manifest['samples'])} selected images")
    failures = 0
    if manifest["status"] != "complete":
        failures += 1
        if manifest.get("error"):
            print(f"  {manifest['error']}")
    if not verify:
        return failures
    records = manifest["sources"] + manifest["annotations"]
    records += [asset for row in manifest["samples"] for asset in row.get("assets", [])]
    return failures + _verify_records(root, records, checked)


def _report_layout(root: Path, path: Path, verify: bool, checked: dict[str, str]) -> int:
    """Report a split-folder dataset and verify its published asset receipt.

    Args:
        root: Data root containing the dataset and any linked source assets.
        path: Dataset metadata file.
        verify: Whether to verify all receipt entries.
        checked: Shared digest cache of root-relative paths.

    Returns:
        Number of invalid assets or receipt failures.
    """
    document = json.loads(path.read_text())
    print(f"{path.parent.name}: {document.get('task', document.get('kind', 'dataset'))}, {_layout_counts(document)}")
    if not verify:
        return 0
    receipt = path.parent / "_omni_assets.json"
    if not receipt.is_file():
        print(f"  FAILED missing asset receipt: {receipt}")
        return 1
    payload = json.loads(receipt.read_text())
    storage = payload.get("storage")
    files = payload.get("files")
    if payload.get("schema") != 1 or storage not in {"copy", "symlink"} or not isinstance(files, dict):
        print(f"  FAILED invalid asset receipt: {receipt}")
        return 1
    if "dataset.json" not in files:
        print(f"  FAILED dataset metadata missing from asset receipt: {receipt}")
        return 1
    failures = 0
    for relative, record in files.items():
        try:
            if not isinstance(relative, str) or not isinstance(record, dict):
                raise ValueError("Invalid asset record")
            dataset_relative = Path(relative)
            if dataset_relative.is_absolute() or ".." in dataset_relative.parts or "\\" in relative:
                raise ValueError("Unsafe dataset path")
            asset = path.parent / dataset_relative
            root_relative = asset.relative_to(root).as_posix()
            safe_path(root, root_relative)
            kind = record.get("kind")
            if kind not in {"asset", "generated"}:
                raise ValueError("Unknown asset kind")
            if asset.is_symlink() != (kind == "asset" and storage == "symlink"):
                raise ValueError("Unexpected link or copy")
            failures += _verify_records(root, [{**record, "path": root_relative}], checked)
        except (ValueError, KeyError, OSError, TypeError) as error:
            print(f"  FAILED dataset asset {relative}: {error}")
            failures += 1
    return failures + _verify_layout_coco(path.parent, files)


def _verify_layout_coco(dataset: Path, files: dict[str, Any]) -> int:
    """Check split COCO references and reject duplicate image bytes across splits.

    Args:
        dataset: Dataset directory containing the split folders.
        files: Published asset receipt indexed by dataset-relative path.

    Returns:
        Number of invalid COCO splits or cross-split overlaps.
    """
    seen: dict[str, str] = {}
    failures = 0
    for split in ("train", "valid", "test"):
        annotation_path = dataset / split / "_annotations.coco.json"
        if not annotation_path.exists():
            continue
        try:
            if f"{split}/_annotations.coco.json" not in files:
                raise ValueError("COCO annotations missing from asset receipt")
            coco = json.loads(annotation_path.read_text())
            images = coco["images"]
            annotations = coco["annotations"]
            categories = coco["categories"]
            image_ids = {image["id"] for image in images}
            category_ids = {category["id"] for category in categories}
            annotation_ids = {annotation["id"] for annotation in annotations}
            if (
                len(image_ids) != len(images)
                or len(category_ids) != len(categories)
                or len(annotation_ids) != len(annotations)
            ):
                raise ValueError("Duplicate COCO IDs")
            for image in images:
                name = image["file_name"]
                if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name:
                    raise ValueError("Unsafe COCO image path")
                if int(image["width"]) <= 0 or int(image["height"]) <= 0:
                    raise ValueError("Invalid COCO image dimensions")
                record = files[f"{split}/{name}"]
                digest = record["sha256"]
                if digest in seen and seen[digest] != split:
                    raise ValueError(f"Image bytes occur in both {seen[digest]} and {split}")
                seen[digest] = split
            if any(row["image_id"] not in image_ids or row["category_id"] not in category_ids for row in annotations):
                raise ValueError("Annotation references an unknown image or category")
            for row in annotations:
                box = row["bbox"]
                if len(box) != 4 or not all(math.isfinite(float(value)) for value in box):
                    raise ValueError("Invalid COCO box")
                if float(box[2]) <= 0 or float(box[3]) <= 0:
                    raise ValueError("Non-positive COCO box")
        except (ValueError, KeyError, OSError, TypeError) as error:
            print(f"  FAILED {split} COCO annotations: {error}")
            failures += 1
    return failures


def _verify_records(root: Path, records: Iterable[dict[str, Any]], checked: dict[str, str]) -> int:
    """Hash each distinct recorded path once; return the number of mismatches.

    Args:
        root: Data root used to resolve each recorded relative path.
        records: Recorded sources, annotations and per-image assets to check.
        checked: Relative path to recorded digest map shared across subsets; updated in
            place before hashing, so a path recorded twice is neither rehashed nor
            reported twice.

    Returns:
        Number of records whose file is missing, has another size, or hashes differently.
    """
    failures = 0
    for record in records:
        relative = record["path"]
        if relative in checked:
            if checked[relative] != record["sha256"]:
                print(f"  FAILED conflicting integrity records: {relative}")
                failures += 1
            continue
        checked[relative] = record["sha256"]
        asset = safe_path(root, relative)
        if not asset.is_file() or asset.stat().st_size != record["bytes"] or sha256(asset) != record["sha256"]:
            print(f"  FAILED integrity: {relative}")
            failures += 1
    return failures


def _list_datasets() -> int:
    """Print each supported dataset with its version, splits and source terms.

    Returns:
        Zero, the process exit status for a successful listing.
    """
    for name, dataset in sources.DATASETS.items():
        print(f"{name:12} SUPPORTED  {dataset.version}  splits={','.join(dataset.sources)}")
        print(f"  {dataset.license_note} {dataset.terms}")
    return 0


def _add_cache_parser(commands: Any) -> None:
    """Register the ``omni data cache`` operations on a teacher cache.

    Args:
        commands: Subparser group that owns ``omni data`` commands.
    """
    cache = commands.add_parser("cache", help="Inspect or prune a depth teacher cache")
    subs = cache.add_subparsers(dest="cache_command", required=True)
    for name, help_text in (
        ("status", "Report the recorded index and on-disk size"),
        ("verify", "Re-check every entry against the split manifest"),
        ("prune", "Delete orphaned or old entries"),
    ):
        sub = subs.add_parser(name, help=help_text)
        sub.add_argument("--cache", type=Path, required=True, help="Teacher cache directory")
        if name == "prune":
            sub.add_argument(
                "--older-than",
                type=float,
                default=None,
                help="Only delete entries older than this many days "
                "(at least one of --orphans/--older-than is required)",
            )
            sub.add_argument("--orphans", action="store_true", help="Delete entries no split references")
            sub.add_argument("--force", action="store_true", help="Required to delete anything")
    fill = subs.add_parser("fill", help="Warm the teacher cache for an image directory in batches")
    fill.add_argument("--images", type=Path, required=True, help="Image directory to label")
    fill.add_argument("--cache", type=Path, default=None, help="Teacher cache directory (default: <images>.cache)")
    fill.add_argument("--batch-size", type=int, default=4, help="Maximum images per teacher call")
    fill.add_argument("--workers", type=int, default=4, help="Threads preparing images")
    fill.add_argument("--write-workers", type=int, default=2, help="Threads writing entries")
    fill.add_argument("--teacher-resolution", type=int, default=504, help="Teacher long side in pixels")
    fill.add_argument(
        "--teacher-precision",
        choices=("auto", "fp32", "fp16", "bf16"),
        default="auto",
        help="Teacher autocast precision; must match the training run",
    )
    fill.add_argument("--sky-threshold", type=float, default=0.3, help="Sky mask threshold")
    fill.add_argument("--device", default="cuda", help="Teacher device")
    fill.add_argument("--max-images", type=int, default=None, help="Label at most this many images")
    fill.add_argument(
        "--verify-bytes", action="store_true", help="Also check each entry's source SHA-256 before skipping"
    )


def _cache_fill(args: argparse.Namespace) -> int:
    """Prefill the teacher cache for an image directory and report the outcome.

    Args:
        args: Parsed ``omni data cache fill`` flags.

    Returns:
        ``0`` when every image is present or was filled, ``1`` when any failed.
    """
    from omni.data.depth.cache_fill import fill_cache

    images = args.images.expanduser().resolve()
    cache = (args.cache.expanduser() if args.cache else Path(f"{images}.cache")).resolve()
    summary = fill_cache(
        images,
        cache,
        teacher_resolution=args.teacher_resolution,
        teacher_precision=args.teacher_precision,
        sky_threshold=args.sky_threshold,
        device=args.device,
        batch_size=args.batch_size,
        workers=args.workers,
        write_workers=args.write_workers,
        max_images=args.max_images,
        verify_bytes=args.verify_bytes,
    )
    print(f"cache={cache}")
    print(
        f"total={summary['total']} already_present={summary['already_present']} "
        f"filled={summary['filled']} failed={summary['failed']}"
    )
    for failure in summary["failures"][:20]:
        print(f"failed: {failure['path']}: {failure['error']}", file=sys.stderr)
    return 1 if summary["failed"] else 0


def _cache_command(args: argparse.Namespace) -> int:
    """Run one ``omni data cache`` subcommand.

    Args:
        args: Parsed flags carrying ``cache_command`` and ``--cache``.

    Returns:
        Process exit status.
    """
    from omni.data.depth import teacher_cache

    if args.cache_command == "fill":
        return _cache_fill(args)
    cache = args.cache.expanduser().resolve()
    index = teacher_cache.load_index(cache)
    if args.cache_command == "status":
        entries = list((cache / "entries").rglob("*.npz")) if (cache / "entries").is_dir() else []
        total = sum(path.stat().st_size for path in entries)
        print(f"cache={cache}")
        print(f"kind={index.get('kind')} schema={index.get('schema')} root={index.get('image_root')}")
        teacher = index.get("teacher") or {}
        print(
            f"teacher={teacher.get('model')} revision={teacher.get('revision')} "
            f"precision={teacher.get('precision')} preprocess={index.get('preprocess')}"
        )
        print(f"entries={len(entries)} bytes={total} ({total / 2**30:.2f} GiB)")
        return 0
    if args.cache_command == "verify":
        return _cache_verify(cache, index)
    return _cache_prune(args, cache, index)


def _cache_verify(cache: Path, index: dict[str, Any]) -> int:
    """Re-check cached entries against the split manifest.

    Args:
        cache: Cache directory.
        index: Parsed cache index.

    Returns:
        ``0`` when every referenced entry is present and fresh, else ``1``.
    """
    from omni.data.depth import teacher_cache

    spec = _cache_spec(cache, index)
    rows = _cache_rows(cache, spec)
    if not rows:
        raise ValueError(
            f"No split manifest under {cache / 'splits'}; run training once, or pass a cache that has one."
        )
    report = teacher_cache.verify_cache(cache, rows)
    print(json.dumps(report, indent=2))
    healthy = report["missing"] == 0 and report["stale"] == 0 and report["corrupt"] == 0
    return 0 if healthy else 1


def _cache_prune(args: argparse.Namespace, cache: Path, index: dict[str, Any]) -> int:
    """Delete orphaned or old cache entries.

    Args:
        args: Parsed flags carrying ``--orphans``, ``--older-than`` and ``--force``.
        cache: Cache directory.
        index: Parsed cache index.

    Returns:
        ``0`` after the requested deletions.
    """
    if not args.force:
        raise ValueError("Refusing to delete cache entries without --force.")
    if not args.orphans and args.older_than is None:
        raise ValueError(
            "Refusing to prune without a criterion: pass --orphans, --older-than <days>, or both. "
            "Without one, --force would delete every entry in the cache."
        )
    import time

    entries_root = cache / "entries"
    if not entries_root.is_dir():
        print("No entries directory; nothing to prune.")
        return 0
    referenced: set[str] = set()
    if args.orphans:
        spec = _cache_spec(cache, index)
        referenced = {str(row["key"]) for row in _cache_rows(cache, spec)}
    cutoff = time.time() - args.older_than * 86400 if args.older_than is not None else None
    deleted = 0
    for path in entries_root.rglob("*.npz"):
        if args.orphans and path.stem in referenced:
            continue
        if cutoff is not None and path.stat().st_mtime > cutoff:
            continue
        path.unlink()
        deleted += 1
    print(f"deleted={deleted} cache={cache}")
    return 0


def _cache_spec(cache: Path, index: dict[str, Any]) -> Any:
    """Rebuild a cache identity from an index file.

    Args:
        cache: Cache directory.
        index: Parsed cache index.

    Returns:
        A ``CacheSpec`` matching the recorded teacher.

    Raises:
        ValueError: If the directory is not an Omni teacher cache.
    """
    from omni.data.depth.teacher_cache import CacheSpec

    teacher = index.get("teacher") or {}
    if index.get("kind") != "omni-teacher-cache" or not teacher.get("revision"):
        raise ValueError(f"Not an Omni teacher cache: {cache}")
    return CacheSpec(
        root=Path(index["image_root"]).resolve(),
        cache=cache,
        teacher_revision=str(teacher["revision"]),
        code_revision=str(teacher["code_revision"]) if teacher.get("code_revision") is not None else "",
        teacher_precision=str(teacher["precision"]) if teacher.get("precision") is not None else "bf16",
        sky_threshold=float(teacher["sky_threshold"]) if teacher.get("sky_threshold") is not None else 0.3,
        preprocess=str(index.get("preprocess") or "da3-upper-bound-504"),
        storage_dtype=str(index["dtype"]) if index.get("dtype") is not None else "float16",
        root_is_resolved=True,
    )


def _cache_rows(cache: Path, spec: Any) -> list[dict[str, Any]]:
    """Rebuild verification rows from the split manifest and a stat per image.

    Args:
        cache: Cache directory.
        spec: Cache identity used to derive keys.

    Returns:
        Rows naming each expected entry, its source stat and its split. An image
        that no longer exists under the recorded root keeps its row with ``-1``
        stats, so verification counts its entry as stale rather than healthy.
    """
    rows: list[dict[str, Any]] = []
    for split, name in (("train", "train"), ("val", "valid")):
        listing = cache / "splits" / f"{split}.txt"
        if not listing.is_file():
            continue
        for line in listing.read_text(encoding="utf-8").splitlines():
            relpath = line.strip()
            if not relpath:
                continue
            source = spec.root / relpath
            key = spec.key_for(relpath)
            try:
                stat = source.stat()
            except OSError:
                # Keep the row with impossible stats so verification reports the
                # entry as stale instead of silently dropping the image (and
                # prune --orphans still treats its key as referenced).
                rows.append(
                    {
                        "path": str(spec.path_for(key)),
                        "size": -1,
                        "mtime_ns": -1,
                        "split": name,
                        "key": key,
                    }
                )
                continue
            rows.append(
                {
                    "path": str(spec.path_for(key)),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "split": name,
                    "key": key,
                }
            )
    return rows


def _add_fetch_parser(commands: Any, default_root: str) -> None:
    """Register the ``fetch`` subcommand with its selection and budget flags.

    Args:
        commands: Subparser group owning the ``data`` subcommands.
        default_root: Data root used when ``--root`` is omitted.
    """
    fetch = commands.add_parser("fetch", help="Fetch selected data; see dry-run for archive/range costs")
    fetch.add_argument("dataset", nargs="?", choices=sorted(sources.DATASETS))
    fetch.add_argument("--profile", choices=sorted(sources.PROFILES))
    fetch.add_argument("--plan", type=Path, help="YAML or JSON multi-dataset download plan")
    fetch.add_argument("--root", type=Path, default=Path(default_root))
    fetch.add_argument("--split", choices=["train", "val", "test", "eigen_benchmark"])
    selection = fetch.add_mutually_exclusive_group()
    selection.add_argument(
        "--max-images", type=int, help=f"Image count for a single dataset (default: {DEFAULT_MAX_IMAGES})"
    )
    selection.add_argument("--full", action="store_true", help="All images in this dataset split")
    fetch.add_argument("--seed", type=int, default=42)
    fetch.add_argument("--role", choices=["smoke", "train", "dev", "eval"], default="smoke")
    fetch.add_argument("--name", help="Explicit selection name instead of the generated tag")
    fetch.add_argument(
        "--max-per-group",
        type=int,
        default=None,
        help="Optional per-scene or per-sequence sample cap",
    )
    fetch.add_argument(
        "--option",
        action="append",
        default=[],
        help="Dataset-specific key=value option (for example index=/path/to/index.jsonl); repeatable",
    )
    fetch.add_argument(
        "--exclude-selection",
        action="append",
        default=[],
        help="Existing selection name or path whose image keys are excluded; repeatable",
    )
    fetch.add_argument("--exclude-manifest", type=Path, action="append", default=[], help="Exclude these image keys")
    fetch.add_argument(
        "--require-classes",
        type=Path,
        help="Open Images only: file of class names/MIDs; keep images with at least one",
    )
    fetch.add_argument("--accept-terms", action="store_true", help="Acknowledge source terms; not a rights guarantee")
    fetch.add_argument("--dry-run", action="store_true", help="Offline estimate only; no network or writes")
    fetch.add_argument("--dataset-workers", type=int, default=None, help="Concurrent datasets to download in parallel")
    fetch.add_argument("--download-workers", type=int, default=8, help="Concurrent image download threads per dataset")
    fetch.add_argument(
        "--max-host-connections",
        type=int,
        default=None,
        help="Maximum concurrent HTTP connections to any single host (default: 32)",
    )
    fetch.add_argument(
        "--checkpoint-every", type=int, default=500, help="Completed images between manifest checkpoints"
    )
    fetch.add_argument("--keep-going", action="store_true", help="Continue other datasets when one fails")
    fetch.add_argument("--detach", action="store_true", help="Run a multi-dataset fetch in the background")
    fetch.add_argument("--status", action="store_true", help="Print the saved status ledger for --plan and exit")
    fetch.add_argument("--no-lock", action="store_true", help="Skip the root lock (for external schedulers)")
    fetch.add_argument(
        "--use-ledger",
        action="store_true",
        help="Share budget accounting across concurrent processes via raw/.omni-budget.json",
    )
    fetch.add_argument("--max-transfer-gb", type=float, default=10)
    fetch.add_argument("--max-storage-gb", type=float, default=30)
    fetch.add_argument("--reserve-gb", type=float, default=1)


def _fetch_jobs(args: argparse.Namespace) -> list[tuple[str, str, int | None]]:
    """Validate fetch selection flags and expand them into per-dataset jobs.

    Args:
        args: Namespace produced by ``_add_fetch_parser``.

    Returns:
        ``(dataset, split, image count)`` tuples, where ``None`` means the full split.

    Raises:
        ValueError: If the selection is ambiguous, a budget is invalid, or the role forbids the split.
    """
    if bool(args.dataset) == bool(args.profile):
        raise ValueError("Choose exactly one dataset or --profile.")
    if args.profile and (args.split or args.max_images is not None or args.full):
        raise ValueError("--split/--max-images/--full apply to single datasets, not profiles.")
    if args.max_images is not None and args.max_images <= 0:
        raise ValueError("--max-images must be positive.")
    if not all(0 < n < float("inf") for n in (args.max_transfer_gb, args.max_storage_gb)):
        raise ValueError("Transfer/storage budgets must be positive finite GB values.")
    if not 0 <= args.reserve_gb < float("inf"):
        raise ValueError("--reserve-gb must be nonnegative and finite.")
    if args.download_workers <= 0 or args.checkpoint_every <= 0:
        raise ValueError("--download-workers and --checkpoint-every must be positive.")
    jobs = []
    for name, count in (
        sources.PROFILES[args.profile].items()
        if args.profile
        else [(args.dataset, None if args.full else args.max_images or DEFAULT_MAX_IMAGES)]
    ):
        split = args.split or next(iter(sources.DATASETS[name].sources))
        if split not in sources.DATASETS[name].sources:
            raise ValueError(f"{name} supports only splits {tuple(sources.DATASETS[name].sources)}.")
        if args.role in {"train", "dev"} and split != "train":
            raise ValueError("Use a train split for training/development; reserve benchmark splits for evaluation.")
        jobs.append((name, split, count))
    return jobs


def _print_fetch_plan(root: Path, jobs: list[tuple[str, str, int | None]]) -> int:
    """Print an offline estimate of a fetch plan without network or file writes.

    Args:
        root: Data root the real fetch would write to.
        jobs: Per-dataset selection produced by ``_fetch_jobs``.

    Returns:
        Zero, the process exit status for a successful plan.
    """
    known = 0
    print(f"Root: {root}\nOffline estimate; no network, metadata downloads or file writes.")
    seen = set()
    for name, split, count in jobs:
        source = sources.DATASETS[name].sources[split]
        ranged = sources.DATASETS[name].range_primary
        if source.filename not in seen and not ranged:
            known += source.size or 0
            seen.add(source.filename)
        print(
            f"{name}/{split}: {'FULL' if count is None else count} images; "
            f"{'ranged container' if ranged else 'primary source'}="
            f"{source.size / sources.GB if source.size else 'unknown'} GB; {sources.DATASETS[name].terms}"
        )
        if sources.DATASETS[name].download_note:
            print(f"  {sources.DATASETS[name].download_note}")
    print(f"Known non-ranged primary-source transfer: {known / sources.GB:.3f} GB (not a total bound).")
    print("Image payloads, retained bytes and peak extraction size depend on metadata; unknown at this stage.")
    print(
        "COCO/LVIS/DA-2K/DIODE need source packages; NYUv2/KITTI use byte ranges. "
        "Fetch enforces transfer/storage/free-space caps."
    )
    return 0


def _run_fetch(args: argparse.Namespace, root: Path) -> int:
    """Run a validated fetch request, or print the offline plan for a dry run.

    Args:
        args: Namespace produced by ``_add_fetch_parser``.
        root: Resolved data root; a dry run writes nothing under it.

    Returns:
        The exit status from ``fetch``, or the plan's status for a dry run.

    Raises:
        ValueError: If terms are not accepted, NYUv2 readers are missing, or the selection is invalid.
    """
    if args.plan is not None:
        return _run_fetch_plan(args, root)
    if args.status:
        raise ValueError("--status requires --plan.")
    if args.profile and args.name:
        raise ValueError("--name applies to a single dataset, not --profile.")
    jobs = _fetch_jobs(args)
    if args.dry_run:
        return _print_fetch_plan(root, jobs)
    if not args.accept_terms:
        raise ValueError(
            "Review `omni data list` source terms, then pass --accept-terms. This does not clear image rights."
        )
    if any(name == "nyuv2" for name, _, _ in jobs) and any(
        find_spec(module) is None for module in ("h5py", "scipy")
    ):
        raise ValueError('NYUv2 requires optional readers: python -m pip install -e ".[data]"')
    required_classes = _required_classes(args.require_classes) if args.require_classes else frozenset()
    if required_classes and any(name != "openimages" for name, _, _ in jobs):
        raise ValueError("--require-classes applies to Open Images selections only.")
    excluded = _excluded_keys(root, args)
    options = _parse_options(args.option)
    dataset_workers = args.dataset_workers if args.dataset_workers is not None else (len(jobs) if args.profile else 1)
    max_host = args.max_host_connections if args.max_host_connections is not None else 32
    plan_name = args.profile or args.name or (jobs[0][0] if len(jobs) == 1 else "fetch")
    if args.detach:
        from omni.data.downloads import detach_fetch

        detach_fetch(sys.argv[1:], root, plan_name)
        return 0
    from omni.data.fetch import FetchConfig, fetch
    from omni.data.subset import FetchJob

    fetch_jobs = tuple(
        FetchJob(
            name,
            split,
            count,
            args.seed,
            args.role,
            frozenset(excluded),
            download_workers=args.download_workers,
            checkpoint_every=args.checkpoint_every,
            name=args.name,
            required_classes=required_classes,
            max_per_group=args.max_per_group,
            options=options,
        )
        for name, split, count in jobs
    )
    return fetch(
        FetchConfig(
            root=root,
            jobs=fetch_jobs,
            transfer_limit=int(args.max_transfer_gb * sources.GB),
            storage_limit=int(args.max_storage_gb * sources.GB),
            reserve=int(args.reserve_gb * sources.GB),
            accept_terms=args.accept_terms,
            dataset_workers=max(1, dataset_workers),
            max_host_connections=max_host,
            keep_going=args.keep_going,
            take_lock=not args.no_lock,
            plan_name=plan_name if len(fetch_jobs) > 1 else None,
            use_ledger=args.use_ledger,
        )
    )


def _run_fetch_plan(args: argparse.Namespace, root: Path) -> int:
    """Execute, preview, detach or inspect a YAML/JSON multi-dataset download plan.

    Args:
        args: Parsed fetch CLI flags carrying ``--plan``.
        root: CLI data root (overridden by the plan's ``root`` when specified).

    Returns:
        Process exit status.

    Raises:
        ValueError: If conflicting flags are combined or terms are not accepted.
    """
    if args.dataset or args.profile:
        raise ValueError("Do not combine --plan with a positional dataset or --profile.")
    from omni.data.downloads import detach_fetch, format_plan_status, load_plan, read_plan_status

    excluded = frozenset(_excluded_keys(root, args))
    plan = load_plan(
        args.plan,
        default_seed=args.seed,
        default_workers=args.download_workers,
        default_checkpoint=args.checkpoint_every,
        excluded=excluded,
    )
    effective_root = plan.root or root
    if args.status:
        print(format_plan_status(read_plan_status(effective_root, plan.name)))
        return 0
    if args.dry_run:
        return _print_fetch_plan(effective_root, [(job.dataset, job.split, job.count) for job in plan.jobs])
    if not args.accept_terms:
        raise ValueError(
            "Review `omni data list` source terms, then pass --accept-terms. This does not clear image rights."
        )
    if args.detach:
        detach_fetch(sys.argv[1:], effective_root, plan.name)
        return 0
    from omni.data.fetch import FetchConfig, fetch

    transfer_gb = plan.max_transfer_gb if plan.max_transfer_gb is not None else args.max_transfer_gb
    storage_gb = plan.max_storage_gb if plan.max_storage_gb is not None else args.max_storage_gb
    reserve_gb = plan.reserve_gb if plan.reserve_gb is not None else args.reserve_gb
    dataset_workers = (
        args.dataset_workers
        if args.dataset_workers is not None
        else (plan.dataset_workers if plan.dataset_workers is not None else min(6, len(plan.jobs)))
    )
    max_host = (
        args.max_host_connections
        if args.max_host_connections is not None
        else (plan.max_host_connections if plan.max_host_connections is not None else 32)
    )
    return fetch(
        FetchConfig(
            root=effective_root,
            jobs=plan.jobs,
            transfer_limit=int(transfer_gb * sources.GB),
            storage_limit=int(storage_gb * sources.GB),
            reserve=int(reserve_gb * sources.GB),
            accept_terms=args.accept_terms,
            dataset_workers=max(1, dataset_workers),
            max_host_connections=max_host,
            keep_going=args.keep_going,
            take_lock=not args.no_lock,
            plan_name=plan.name,
            use_ledger=args.use_ledger,
        )
    )


def _parse_options(items: list[str]) -> tuple[tuple[str, str], ...]:
    """Parse repeatable ``key=value`` CLI options into a sorted tuple.

    Args:
        items: Raw ``--option`` strings.

    Returns:
        Sorted ``(key, value)`` pairs.

    Raises:
        ValueError: If an option does not contain ``=`` or has an empty key.
    """
    parsed: list[tuple[str, str]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"--option must be key=value, got: {item!r}")
        key, value = item.split("=", 1)
        if not key.strip():
            raise ValueError(f"--option key must be non-empty: {item!r}")
        parsed.append((key.strip(), value.strip()))
    return tuple(sorted(parsed))


def _required_classes(path: Path) -> frozenset[str]:
    """Read one Open Images class name or MID per line into a frozen set.

    Args:
        path: Text file naming the classes an image must contain at least one of.

    Returns:
        The stripped, non-empty class names.

    Raises:
        ValueError: If the file names no classes.
    """
    names = frozenset(line.strip() for line in path.expanduser().read_text().splitlines() if line.strip())
    if not names:
        raise ValueError(f"--require-classes file names no classes: {path}")
    return names


def _excluded_keys(root: Path, args: argparse.Namespace) -> set[str]:
    """Collect image keys to exclude from explicit manifests and named selections.

    Args:
        root: Data root that resolves ``--exclude-selection`` names.
        args: Parsed fetch flags carrying both exclusion spellings.

    Returns:
        Every excluded image key, deduplicated.
    """
    excluded: set[str] = set()
    for manifest_path in args.exclude_manifest:
        excluded.update(row["image_key"] for row in json.loads(manifest_path.read_text())["samples"])
    for value in args.exclude_selection:
        manifest = resolve_selection(root, value)
        excluded.update(row["image_key"] for row in json.loads(manifest.read_text())["samples"])
    return excluded


def _add_label_parser(commands: Any, default_root: str) -> None:
    """Register the ``label-depth`` subcommand with its teacher and label flags.

    Args:
        commands: Subparser group owning the ``data`` subcommands.
        default_root: Data root used when ``--root`` is omitted.
    """
    labels = commands.add_parser("label-depth", help="Generate relative inverse-depth labels with Apache DA3MONO-LARGE")
    labels.add_argument("--root", type=Path, default=Path(default_root))
    labels.add_argument("--name", help="Write labels/depth/<name>/ instead of the legacy hash directory")
    labels.add_argument(
        "--manifest", type=Path, nargs="+", required=True, help="Completed COCO/LVIS train/dev manifests"
    )
    labels.add_argument("--max-images", type=int, help="Limit this pilot run across all supplied manifests")
    labels.add_argument("--batch-size", type=int, default=2)
    labels.add_argument("--workers", type=int, default=4, help="CPU image loading/preprocessing threads")
    labels.add_argument("--write-workers", type=int, default=2, help="Background array encoding/writing threads")
    labels.add_argument("--prefetch", type=int, default=16, help="Bounded lookahead and shape-bucketing capacity")
    labels.add_argument("--process-res", type=int, default=504, help="Teacher longest-side resolution, multiple of 14")
    labels.add_argument("--label-size", type=int, default=312, help="Saved square grid; maps the entire original image")
    labels.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    labels.add_argument("--storage-dtype", choices=["float32", "float16"], default="float32")
    placement = labels.add_mutually_exclusive_group()
    placement.add_argument("--device", default="auto")
    placement.add_argument(
        "--devices",
        type=device_list,
        help="Comma-separated CUDA indices; fans out one child process per device",
    )
    labels.add_argument("--shards", type=int, default=1, help="Deterministic rank count; pair with --shard-rank")
    labels.add_argument("--shard-rank", type=int, default=0, help="This process's rank in [0, shards)")
    labels.add_argument(
        "--checkpoint-every", type=int, default=50, help="Completed images between manifest checkpoints"
    )
    labels.add_argument("--no-lock", action="store_true", help=argparse.SUPPRESS)
    labels.add_argument("--sky-threshold", type=float, default=0.3, help="Invalidate sky >= threshold (not confidence)")
    labels.add_argument("--max-storage-gb", type=float, default=30)
    labels.add_argument("--reserve-gb", type=float, default=1)
    labels.add_argument(
        "--dry-run", action="store_true", help="Validate inputs/estimate label storage; no model download"
    )


def _label_config(args: argparse.Namespace) -> Any:
    """Build the frozen labeling recipe from parsed ``label-depth`` arguments.

    Args:
        args: Namespace produced by ``_add_label_parser``.

    Returns:
        The immutable config handed to ``generate_labels``.
    """
    from omni.data.depth.label_config import LabelConfig

    return LabelConfig(
        root=args.root,
        manifests=tuple(args.manifest),
        max_images=args.max_images,
        batch_size=args.batch_size,
        workers=args.workers,
        write_workers=args.write_workers,
        prefetch=args.prefetch,
        process_res=args.process_res,
        label_size=args.label_size,
        precision=args.precision,
        storage_dtype=args.storage_dtype,
        device=args.device,
        sky_threshold=args.sky_threshold,
        max_storage_gb=args.max_storage_gb,
        reserve_gb=args.reserve_gb,
        dry_run=args.dry_run,
        checkpoint_every=args.checkpoint_every,
        shards=args.shards,
        shard_rank=args.shard_rank,
        devices=args.devices or (),
        take_lock=not args.no_lock,
        name=args.name,
    )


_PREPARE_MODULES = {
    "standard": "omni.data.detection.standard",
    "depth": "omni.data.depth.prepare",
    "detection": "omni.data.detection.zeroshot",
    "lvis": "omni.data.detection.lvis",
}


def _add_view_parser(commands: Any, default_root: str) -> None:
    """Register the read-only dataset viewer command.

    Args:
        commands: Subparser group owning the ``data`` subcommands.
        default_root: Data root used when ``--root`` is omitted.
    """
    view = commands.add_parser("view", help="Browse a published depth or detection dataset in a local web viewer")
    view.add_argument(
        "--root",
        type=Path,
        help=(
            "Data root; without --root, searches $OMNI_DATA_HOME (default "
            "~/.cache/omni-rfdetr/data), ./data, ./omni-depth-pilot and ./omni-depth-full"
        ),
    )
    view.add_argument("--name", required=True, help="Published dataset name under datasets/")
    view.add_argument("--kind", choices=("depth", "detection"), help="Inferred from the dataset folder if omitted")
    view.add_argument("--port", type=int, default=7860, help="Local port (default: 7860)")


def find_view_root(name: str) -> Path:
    """Return the first known data root that holds a dataset called ``name``.

    Args:
        name: Published dataset name.

    Returns:
        The resolved data root.

    Raises:
        ValueError: If no candidate root holds the dataset.
    """
    candidates = _view_root_candidates()
    for root in candidates:
        if any((root / "datasets" / kind / name).is_dir() for kind in ("depth", "detection")):
            return root
    searched = ", ".join(str(root) for root in candidates)
    nearby = _nearby_view_root(name)
    hint = f"; try `omni data view --name {name} --root {nearby}`" if nearby is not None else ""
    raise ValueError(f"Dataset {name!r} not found under {searched}{hint}; pass --root <path> or set OMNI_DATA_HOME.")


def _view_root_candidates() -> list[Path]:
    """Return candidate viewer data roots in search order, deduplicated.

    Returns:
        Resolved candidate roots starting with ``$OMNI_DATA_HOME`` or the cache default.
    """
    default_root = os.environ.get("OMNI_DATA_HOME", DEFAULT_DATA_HOME)
    raw = [
        Path(default_root),
        Path(DEFAULT_DATA_HOME),
        Path("data"),
        Path("omni-depth-pilot"),
        Path("omni-depth-full"),
    ]
    candidates: list[Path] = []
    seen: set[Path] = set()
    for path in raw:
        resolved = path.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            candidates.append(resolved)
    return candidates


def _nearby_view_root(name: str) -> Path | None:
    """Return the nearest ``data/`` root under cwd or an ancestor holding ``name``.

    Args:
        name: Published dataset name.

    Returns:
        The nearby data root, or ``None`` when no ancestor ``data/`` holds the dataset.
    """
    cwd = Path.cwd().resolve()
    for directory in (cwd, *cwd.parents):
        candidate = directory / "data"
        if any((candidate / "datasets" / kind / name).is_dir() for kind in ("depth", "detection")):
            return candidate
    return None


def _add_prepare_parser(commands: Any, default_root: str) -> None:
    """Register task-specific dataset preparation commands.

    Args:
        commands: Subparser group owning the ``data`` subcommands.
        default_root: Data root used when ``--root`` is omitted.
    """
    prepare = commands.add_parser("prepare", help="Build a split-folder dataset")
    kinds = prepare.add_subparsers(dest="kind", required=True)
    for kind, module_name in _PREPARE_MODULES.items():
        parser = kinds.add_parser(kind, help=f"Build a {kind} dataset")
        parser.add_argument("--root", type=Path, default=Path(default_root))
        parser.add_argument("--name", required=True, help="New immutable dataset name")
        parser.add_argument(
            "--storage", choices=("symlink", "copy"), default="symlink",
            help="Link to verified assets or copy them into the dataset",
        )
        parser.add_argument("--dry-run", action="store_true", help="Validate and report without writing")
        import_module(module_name).add_arguments(parser)


