"""``omni data`` CLI: list, fetch, label, prepare, migrate, status and verify.

Each subcommand builds a frozen config and delegates to the implementation module.
Importing this module does not import torch or model code.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import zipfile
from collections.abc import Iterable
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from omni.depth_training.core.paths import resolve_selection
from omni.depth_training.core.storage import file_record, safe_path, sha256
from omni.depth_training.data import sources

#: Images fetched when ``--max-images``/``--full`` are omitted for one dataset.
DEFAULT_MAX_IMAGES = 100


def add_parser(subparsers: Any) -> None:
    """Register data commands without importing model/deep-learning dependencies."""
    parser = subparsers.add_parser("data", help="Inspect, fetch, label, prepare and migrate datasets")
    commands = parser.add_subparsers(dest="data_command", required=True)
    commands.add_parser("list", help="List supported datasets")
    default_root = os.environ.get("OMNI_DATA_HOME", "~/.cache/omni-rfdetr/data")
    for command in ("status", "verify"):
        sub = commands.add_parser(command, help=f"{command.title()} recorded subsets")
        sub.add_argument("--root", type=Path, default=Path(default_root))
    _add_fetch_parser(commands, default_root)
    _add_label_parser(commands, default_root)
    _add_prepare_parser(commands, default_root)
    _add_migrate_parser(commands, default_root)


def run(args: argparse.Namespace) -> int:
    """Execute a parsed data command, returning a process exit status."""
    try:
        if args.data_command == "migrate":
            from omni.depth_training.data.migrate import migrate_layout

            return migrate_layout(
                args.root.expanduser().resolve(),
                dry_run=args.dry_run,
                backup_dir=args.backup_dir,
                label_names=_label_map(args.label_map),
            )
        if args.data_command == "prepare":
            if args.kind == "detection":
                return _run_detection_prepare(args)
            from omni.depth_training.data.prepare import prepare_depth

            return prepare_depth(
                _collection_config(args),
                auto_label=args.auto_label,
                label_options=_label_options(args),
            )
        if args.data_command == "label-depth":
            from omni.depth_training.data.pseudo_labels import generate_labels

            return generate_labels(_label_config(args))
        if args.data_command == "list":
            return _list_datasets()
        if args.data_command in {"status", "verify"}:
            return _status(args.root.expanduser().resolve(), args.data_command == "verify")
        if args.data_command == "fetch":
            return _run_fetch(args, args.root.expanduser().resolve())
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
    collections = sorted((root / "datasets/depth").glob("*/collection.json"))
    for path in collections:
        failures += _report_collection(root, path, verify, checked)
    detections = sorted((root / "datasets/detection").glob("*/dataset.json"))
    for path in detections:
        failures += _report_detection(root, path, verify, checked)
    if not manifests and not collections and not detections:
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
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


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
    for path in sorted((root / "datasets/depth").glob("*/collection.json")):
        document = json.loads(path.read_text())
        counts = document.get("counts", {})
        detail = " ".join(f"{name}={count}" for name, count in counts.items())
        parts.append(f"depth: {path.parent.name} ({detail})")
    for path in sorted((root / "datasets/detection").glob("*/dataset.json")):
        document = json.loads(path.read_text())
        counts = document.get("counts", {})
        detail = " ".join(f"{name}={count}" for name, count in counts.items())
        parts.append(f"detection: {path.parent.name} ({document.get('protocol', '?')}; {detail})")
    return "; ".join(parts) or "(none)"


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


def _report_collection(root: Path, path: Path, verify: bool, checked: dict[str, str]) -> int:
    """Print one collection's counts and return its integrity failure count.

    Args:
        root: Data root used to resolve recorded relative paths.
        path: ``collection.json`` of the collection being reported.
        verify: Rehash every recorded artifact instead of trusting the file.
        checked: Relative path to digest map shared across subsets; updated in place.

    Returns:
        Number of integrity failures, or zero when ``verify`` is false.
    """
    from omni.depth_training.data.collection import collection_records

    collection = json.loads(path.read_text())
    print(f"{path.parent.name}: collection, {collection['counts']}")
    if not verify:
        return 0
    return _verify_records(root, collection_records(root, collection), checked)


def _report_detection(root: Path, path: Path, verify: bool, checked: dict[str, str]) -> int:
    """Print one detection dataset's counts and return its failure count.

    Args:
        root: Data root used to resolve recorded relative paths.
        path: ``dataset.json`` of the detection dataset being reported.
        verify: Rehash every recorded artifact instead of trusting the file.
        checked: Relative path to digest map shared across datasets; updated in place.

    Returns:
        Number of integrity failures, or zero when ``verify`` is false.
    """
    document = json.loads(path.read_text())
    print(f"{path.parent.name}: detection, {document.get('counts', {})}")
    if not verify:
        return 0
    files = document.get("files", {})
    records = [file_record(root, path), *files.values()]
    failures = _verify_records(root, records, checked)
    for name in ("base", "novel", "support", "query"):
        record = files.get(name)
        if not isinstance(record, dict):
            continue
        rows_path = safe_path(root, record["path"])
        for line in rows_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            failures += _verify_records(root, [row["image"]], checked)
            annotation_set = row.get("targets", {}).get("detection", {}).get("annotation_set")
            failures += _verify_records(root, _annotation_records(root, annotation_set), checked)
    return failures


def _annotation_records(root: Path, value: Any) -> list[dict[str, Any]]:
    """Resolve a detection row's annotation-set reference to verifiable records.

    Args:
        root: Data root used to resolve the annotation-set directory.
        value: ``targets.detection.annotation_set`` from one detection row; it is
            a relative directory in this schema and may be a record in a
            compatible variant.

    Returns:
        The record itself when one was supplied, else the receipts for
        ``boxes.jsonl`` and ``classes.json`` beside the annotation set.
    """
    if isinstance(value, dict):
        return [value]
    if not isinstance(value, str):
        return []
    directory = safe_path(root, value)
    records: list[dict[str, Any]] = []
    for name in ("boxes.jsonl", "classes.json"):
        path = directory / name
        receipt = path.with_name(f"{name}.omni.json")
        if receipt.is_file():
            records.append(json.loads(receipt.read_text()))
        elif path.is_file():
            records.append(file_record(root, path))
    return records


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


def _add_fetch_parser(commands: Any, default_root: str) -> None:
    """Register the ``fetch`` subcommand with its selection and budget flags.

    Args:
        commands: Subparser group owning the ``data`` subcommands.
        default_root: Data root used when ``--root`` is omitted.
    """
    fetch = commands.add_parser("fetch", help="Fetch selected data; see dry-run for archive/range costs")
    fetch.add_argument("dataset", nargs="?", choices=sorted(sources.DATASETS))
    fetch.add_argument("--profile", choices=sorted(sources.PROFILES))
    fetch.add_argument("--root", type=Path, default=Path(default_root))
    fetch.add_argument("--split", choices=["train", "val", "test", "eigen", "eigen_benchmark"])
    selection = fetch.add_mutually_exclusive_group()
    selection.add_argument(
        "--max-images", type=int, help=f"Image count for a single dataset (default: {DEFAULT_MAX_IMAGES})"
    )
    selection.add_argument("--full", action="store_true", help="All images in this dataset split")
    fetch.add_argument("--seed", type=int, default=42)
    fetch.add_argument("--role", choices=["smoke", "train", "dev", "eval"], default="smoke")
    fetch.add_argument("--name", help="Explicit selection name instead of the generated tag")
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
    fetch.add_argument("--download-workers", type=int, default=8, help="Concurrent image download threads")
    fetch.add_argument(
        "--checkpoint-every", type=int, default=500, help="Completed images between manifest checkpoints"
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
    from omni.depth_training.data.fetch import FetchConfig, fetch
    from omni.depth_training.data.subset import FetchJob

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
        )
    )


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


def _device_list(value: str) -> tuple[int, ...]:
    """Parse a comma-separated CUDA device list such as ``0,1,2,3``.

    Args:
        value: Raw ``--devices`` argument.

    Returns:
        The device indices in the order given.

    Raises:
        argparse.ArgumentTypeError: If the list is empty or a field is not an integer.
    """
    try:
        devices = tuple(int(field) for field in value.split(",") if field.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"Expected comma-separated integers, got {value!r}.") from error
    if not devices:
        raise argparse.ArgumentTypeError("At least one device index is required.")
    return devices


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
        type=_device_list,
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
    from omni.depth_training.data.label_config import LabelConfig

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


def _add_prepare_parser(commands: Any, default_root: str) -> None:
    """Register ``prepare`` for depth collections and detection datasets.

    Args:
        commands: Subparser group owning the ``data`` subcommands.
        default_root: Data root used when ``--root`` is omitted.
    """
    prepare = commands.add_parser(
        "prepare", help="Build a depth dataset or a zero/few-shot detection dataset"
    )
    prepare.add_argument("--root", type=Path, default=Path(default_root))
    prepare.add_argument("--kind", choices=("depth", "detection"), default="depth")
    prepare.add_argument("--name", default="omni-pilot-v1", help="New immutable dataset name")
    prepare.add_argument("--dry-run", action="store_true", help="Validate all joins/checksums without writing")
    _add_depth_prepare_flags(prepare)
    _add_detection_prepare_flags(prepare)


def _add_depth_prepare_flags(prepare: Any) -> None:
    """Register the depth selections, label set and label pass-through flags.

    Args:
        prepare: The ``prepare`` subparser.
    """
    prepare.add_argument("--train-selection", help="COCO train-role selection name or path")
    prepare.add_argument("--train-manifest", type=Path, help="Legacy explicit COCO train manifest")
    prepare.add_argument("--val-selection", help="COCO dev-role selection name or path")
    prepare.add_argument("--val-manifest", type=Path, help="Legacy explicit COCO dev manifest")
    prepare.add_argument(
        "--extra-selection",
        nargs="+",
        help="Depth-only Open Images selection names or paths added as extra training rows",
    )
    prepare.add_argument(
        "--extra-manifest",
        type=Path,
        nargs="+",
        help="Legacy explicit depth-only Open Images manifests",
    )
    prepare.add_argument(
        "--eval-selection", nargs="+", help="Held-out benchmark selection names or paths to pin"
    )
    prepare.add_argument(
        "--eval-manifest", type=Path, nargs="+", help="Legacy explicit held-out benchmark manifests"
    )
    prepare.add_argument("--label-set", help="labels/depth/<name> to join (default: --name)")
    prepare.add_argument("--depth-manifest", type=Path, help="Legacy explicit pseudo-depth manifest")
    prepare.add_argument("--auto-label", action="store_true", help="Label train, val and extra if needed")
    prepare.add_argument("--process-res", type=int, default=504, help="Teacher longest side, multiple of 14")
    prepare.add_argument("--label-size", type=int, default=312, help="Saved square depth grid")
    prepare.add_argument("--storage-dtype", choices=("float32", "float16"), default="float32")
    prepare.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    prepare.add_argument("--batch-size", type=int, default=2)
    prepare.add_argument("--workers", type=int, default=4, help="CPU image loading/preprocessing threads")
    prepare.add_argument("--devices", type=_device_list, help="Comma-separated CUDA indices for label fan-out")
    prepare.add_argument("--max-storage-gb", type=float, default=30)
    prepare.add_argument("--reserve-gb", type=float, default=1)
    prepare.add_argument("--checkpoint-every", type=int, default=50)


def _add_detection_prepare_flags(prepare: Any) -> None:
    """Register the zero/few-shot detection selection and class-split flags.

    Args:
        prepare: The ``prepare`` subparser.
    """
    prepare.add_argument("--protocol", choices=("standard", "zsd", "fsod"), default="zsd")
    prepare.add_argument("--base-selection", help="Base-class selection name or path")
    prepare.add_argument("--base-manifest", type=Path, help="Legacy explicit base-class manifest")
    prepare.add_argument("--novel-selection", help="Novel-class selection name or path")
    prepare.add_argument("--novel-manifest", type=Path, help="Legacy explicit novel-class manifest")
    prepare.add_argument("--class-split", default="auto", help="Class-split JSON path, or auto")
    prepare.add_argument("--min-instances", type=int, default=20)
    prepare.add_argument("--shots", type=int, default=5, help="Support images per novel class (fsod only)")
    prepare.add_argument("--episodes", type=int, help="Optional N-way episode count")
    prepare.add_argument("--seed", type=int, default=42)


def _add_migrate_parser(commands: Any, default_root: str) -> None:
    """Register ``migrate`` for one-time legacy-root relocation.

    Args:
        commands: Subparser group owning the ``data`` subcommands.
        default_root: Data root used when ``--root`` is omitted.
    """
    migrate = commands.add_parser(
        "migrate", help="Move a legacy flat data root into the five-layer layout"
    )
    migrate.add_argument("--root", type=Path, default=Path(default_root))
    migrate.add_argument("--dry-run", action="store_true", help="Print the move/rewrite plan; change nothing")
    migrate.add_argument(
        "--backup-dir",
        type=Path,
        help="Copy rewritten files here before changing them (default: <root>/.migrate-backup-<utc>)",
    )
    migrate.add_argument(
        "--label-map",
        action="append",
        default=[],
        metavar="HASH=NAME",
        help="Map a legacy da3mono-<hash> label directory to a friendly name; repeatable",
    )


def _label_map(values: list[str]) -> dict[str, str]:
    """Parse repeated ``HASH=NAME`` label-map flags into a dictionary.

    Args:
        values: Raw ``--label-map`` arguments.

    Returns:
        Legacy recipe hash to friendly label-set name.

    Raises:
        ValueError: If an entry is not ``HASH=NAME`` or names an empty value.
    """
    mapping: dict[str, str] = {}
    for value in values:
        digest, separator, name = value.partition("=")
        if not separator or not digest or not name:
            raise ValueError(f"Expected --label-map HASH=NAME, got {value!r}.")
        mapping[digest] = name
    return mapping


def _depth_manifest(
    root: Path,
    selection: str | None,
    manifest: Path | None,
    noun: str,
) -> Path | None:
    """Resolve one depth input from its selection name or legacy manifest path.

    Args:
        root: Data root that resolves selection names.
        selection: ``--<noun>-selection`` value, or ``None``.
        manifest: ``--<noun>-manifest`` value, or ``None``.
        noun: Flag stem used in error messages.

    Returns:
        The resolved manifest path, or ``None`` when neither flag was given.

    Raises:
        ValueError: If both spellings are supplied.
    """
    if selection is not None and manifest is not None:
        raise ValueError(f"Use --{noun}-selection or --{noun}-manifest, not both.")
    if selection is not None:
        return resolve_selection(root, selection)
    return Path(manifest).expanduser().resolve() if manifest is not None else None


def _depth_manifests(
    root: Path,
    selections: list[str] | None,
    manifests: list[Path] | None,
    noun: str,
) -> tuple[Path, ...]:
    """Resolve a repeated depth input given as selection names or manifest paths.

    Args:
        root: Data root that resolves selection names.
        selections: ``--<noun>-selection`` values, or ``None``.
        manifests: ``--<noun>-manifest`` values, or ``None``.
        noun: Flag stem used in error messages.

    Returns:
        The resolved manifest paths, in the order given.

    Raises:
        ValueError: If both spellings are supplied.
    """
    if selections and manifests:
        raise ValueError(f"Use --{noun}-selection or --{noun}-manifest, not both.")
    if selections:
        return tuple(resolve_selection(root, value) for value in selections)
    return tuple(Path(value).expanduser().resolve() for value in manifests or ())


def _collection_config(args: argparse.Namespace) -> Any:
    """Build the frozen depth collection recipe from parsed ``prepare`` arguments.

    Args:
        args: Namespace produced by ``_add_prepare_parser``.

    Returns:
        The immutable config handed to ``prepare_depth``.

    Raises:
        ValueError: If train or val is missing, or a selection and its legacy
            manifest alias are both supplied.
    """
    from omni.depth_training.data.collection import CollectionConfig

    root = args.root.expanduser().resolve()
    train = _depth_manifest(root, args.train_selection, args.train_manifest, "train")
    val = _depth_manifest(root, args.val_selection, args.val_manifest, "val")
    if train is None or val is None:
        raise ValueError(
            "prepare --kind depth requires --train-selection/--train-manifest "
            "and --val-selection/--val-manifest."
        )
    return CollectionConfig(
        root=root,
        name=args.name,
        train_manifest=train,
        val_manifest=val,
        depth_manifest=Path(args.depth_manifest).expanduser().resolve() if args.depth_manifest else None,
        eval_manifests=_depth_manifests(root, args.eval_selection, args.eval_manifest, "eval"),
        extra_manifests=_depth_manifests(root, args.extra_selection, args.extra_manifest, "extra"),
        dry_run=args.dry_run,
        label_set=args.label_set,
    )


def _label_options(args: argparse.Namespace) -> Any:
    """Build the teacher and storage recipe forwarded to auto-labeling.

    Args:
        args: Namespace produced by ``_add_prepare_parser``.

    Returns:
        A ``LabelConfig`` whose root, manifests and name are replaced by
        ``prepare_depth`` before any labels are generated.
    """
    from omni.depth_training.data.label_config import LabelConfig

    return LabelConfig(
        root=args.root,
        manifests=(),
        process_res=args.process_res,
        label_size=args.label_size,
        storage_dtype=args.storage_dtype,
        precision=args.precision,
        batch_size=args.batch_size,
        workers=args.workers,
        devices=args.devices or (),
        max_storage_gb=args.max_storage_gb,
        reserve_gb=args.reserve_gb,
        checkpoint_every=args.checkpoint_every,
        dry_run=args.dry_run,
    )


def _detection_manifest(
    root: Path,
    selection: str | None,
    manifest: Path | None,
    noun: str,
) -> Path:
    """Resolve one required detection input from a selection name or manifest path.

    Args:
        root: Data root that resolves selection names.
        selection: ``--<noun>-selection`` value, or ``None``.
        manifest: ``--<noun>-manifest`` value, or ``None``.
        noun: Flag stem used in error messages.

    Returns:
        The resolved manifest path.

    Raises:
        ValueError: If neither or both spellings are supplied.
    """
    if selection is not None and manifest is not None:
        raise ValueError(f"Use --{noun}-selection or --{noun}-manifest, not both.")
    if selection is not None:
        return resolve_selection(root, selection)
    if manifest is None:
        raise ValueError(f"prepare --kind detection requires --{noun}-selection or --{noun}-manifest.")
    return Path(manifest).expanduser().resolve()


def _detection_config(args: argparse.Namespace) -> Any:
    """Build the frozen detection dataset recipe from parsed ``prepare`` arguments.

    Args:
        args: Namespace produced by ``_add_prepare_parser``.

    Returns:
        The immutable config handed to ``prepare_detection``.

    Raises:
        ValueError: If a required input is missing or a numeric flag is invalid.
    """
    from omni.depth_training.data.detection_config import DetectionConfig

    root = args.root.expanduser().resolve()
    if args.min_instances <= 0:
        raise ValueError("--min-instances must be positive.")
    if args.shots <= 0:
        raise ValueError("--shots must be positive.")
    if args.episodes is not None and args.episodes <= 0:
        raise ValueError("--episodes must be positive when given.")
    class_split = None if args.class_split == "auto" else Path(args.class_split).expanduser().resolve()
    return DetectionConfig(
        root=root,
        name=args.name,
        protocol=args.protocol,
        base_manifest=_detection_manifest(root, args.base_selection, args.base_manifest, "base"),
        novel_manifest=_detection_manifest(root, args.novel_selection, args.novel_manifest, "novel"),
        class_split=class_split,
        min_instances=args.min_instances,
        shots=args.shots,
        episodes=args.episodes,
        seed=args.seed,
        dry_run=args.dry_run,
    )


def _run_detection_prepare(args: argparse.Namespace) -> int:
    """Dispatch detection preparation to the fsod builder when it is available.

    Args:
        args: Namespace produced by ``_add_prepare_parser``.

    Returns:
        The exit status from ``prepare_detection``.

    Raises:
        ValueError: If detection preparation is not part of this build yet.
    """
    config = _detection_config(args)
    try:
        module = import_module("omni.depth_training.data.fsod")
    except ImportError as error:
        raise ValueError(
            "Detection dataset preparation is not available in this build yet; use --kind depth."
        ) from error
    result: int = module.prepare_detection(config)
    return result
