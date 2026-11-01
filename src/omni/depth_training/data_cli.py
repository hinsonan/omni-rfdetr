"""``omni data`` CLI: list, fetch, label, prepare, status and verify.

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
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from omni.depth_training.core.storage import safe_path, sha256
from omni.depth_training.data import sources

#: Images fetched when ``--max-images``/``--full`` are omitted for one dataset.
DEFAULT_MAX_IMAGES = 100


def add_parser(subparsers: Any) -> None:
    """Register data commands without importing model/deep-learning dependencies."""
    parser = subparsers.add_parser("data", help="Download deterministic dataset subsets")
    commands = parser.add_subparsers(dest="data_command", required=True)
    commands.add_parser("list", help="List supported datasets")
    default_root = os.environ.get("OMNI_DATA_HOME", "~/.cache/omni-rfdetr/data")
    for command in ("status", "verify"):
        sub = commands.add_parser(command, help=f"{command.title()} recorded subsets")
        sub.add_argument("--root", type=Path, default=Path(default_root))
    _add_fetch_parser(commands, default_root)
    _add_label_parser(commands, default_root)
    _add_prepare_parser(commands, default_root)


def run(args: argparse.Namespace) -> int:
    """Execute a parsed data command, returning a process exit status."""
    try:
        if args.data_command == "prepare":
            from omni.depth_training.data.collection import prepare_collection

            return prepare_collection(_collection_config(args))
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
    """List every subset and derived-depth manifest under ``root``.

    Args:
        root: Data root holding ``manifests`` and ``derived/depth``.

    Returns:
        Manifest paths sorted so status output stays stable across runs.
    """
    return sorted([*(root / "manifests").glob("*/manifest.json"), *(root / "derived/depth").glob("*/manifest.json")])


def _status(root: Path, verify: bool) -> int:
    """Report incomplete subsets and optionally rehash every recorded artifact.

    Args:
        root: Data root holding ``manifests``, ``collections`` and the artifacts they record.
        verify: Rehash every recorded artifact instead of trusting the recorded status.

    Returns:
        Process exit code: zero when nothing failed, one when any subset, collection or
        artifact check failed.
    """
    failures = 0
    checked: dict[str, str] = {}
    for path in _manifests(root):
        failures += _report_manifest(root, path, verify, checked)
    for path in sorted((root / "collections").glob("*/collection.json")):
        failures += _report_collection(root, path, verify, checked)
    if not _manifests(root):
        print(f"No subset manifests in {root}")
    if verify:
        print(f"Verified {len(checked)} distinct files; {failures} failure(s).")
    return int(failures > 0)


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
    fetch.add_argument("--exclude-manifest", type=Path, action="append", default=[], help="Exclude these image keys")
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
    excluded: set[str] = set()
    for manifest_path in args.exclude_manifest:
        excluded.update(row["image_key"] for row in json.loads(manifest_path.read_text())["samples"])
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
    )


def _add_prepare_parser(commands: Any, default_root: str) -> None:
    """Register the ``prepare`` subcommand that joins annotations with depth labels.

    Args:
        commands: Subparser group owning the ``data`` subcommands.
        default_root: Data root used when ``--root`` is omitted.
    """
    prepare = commands.add_parser("prepare", help="Join COCO annotations and DA3 labels into train/val indexes")
    prepare.add_argument("--root", type=Path, default=Path(default_root))
    prepare.add_argument("--name", default="omni-pilot-v1", help="New immutable collection name")
    prepare.add_argument("--train-manifest", type=Path, required=True)
    prepare.add_argument("--val-manifest", type=Path, required=True, help="Existing COCO dev-role selection")
    prepare.add_argument("--depth-manifest", type=Path, required=True)
    prepare.add_argument(
        "--extra-manifest",
        type=Path,
        nargs="+",
        help="Depth-only Open Images train selection added as the extra training partition",
    )
    prepare.add_argument(
        "--eval-manifest", type=Path, nargs="+", help="Pin separate held-out benchmarks; never add to train/val"
    )
    prepare.add_argument("--dry-run", action="store_true", help="Validate all joins/checksums without writing")


def _collection_config(args: argparse.Namespace) -> Any:
    """Build the frozen collection recipe from parsed ``prepare`` arguments.

    Args:
        args: Namespace produced by ``_add_prepare_parser``.

    Returns:
        The immutable config handed to ``prepare_collection``.
    """
    from omni.depth_training.data.collection import CollectionConfig

    return CollectionConfig(
        root=args.root,
        name=args.name,
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        depth_manifest=args.depth_manifest,
        eval_manifests=tuple(args.eval_manifest or ()),
        extra_manifests=tuple(args.extra_manifest or ()),
        dry_run=args.dry_run,
    )
