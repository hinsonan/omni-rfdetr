"""Command-line interface for ``omni data``: list, fetch, label, prepare, status and verify.

Each subcommand delegates to the implementation module in this package. Importing
this module does not import torch or model code.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import zipfile
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from omni.depth_training.generate_data import download


def _manifests(root: Path) -> list[Path]:
    return sorted([*(root / "manifests").glob("*/manifest.json"), *(root / "derived/depth").glob("*/manifest.json")])


def _status(root: Path, verify: bool) -> int:
    """Report incomplete subsets and optionally rehash every recorded artifact."""
    failures = 0
    checked: set[str] = set()
    for path in _manifests(root):
        manifest = json.loads(path.read_text())
        complete = sum(row.get("status") == "complete" for row in manifest["samples"])
        print(f"{path.parent.name}: {manifest['status']}, {complete}/{len(manifest['samples'])} selected images")
        if manifest["status"] != "complete":
            failures += 1
            if manifest.get("error"):
                print(f"  {manifest['error']}")
        if verify:
            records = manifest["sources"] + manifest["annotations"]
            records += [asset for row in manifest["samples"] for asset in row.get("assets", [])]
            for record in records:
                if record["path"] in checked:
                    continue
                checked.add(record["path"])
                asset = download._path(root, record["path"])
                if (
                    not asset.is_file()
                    or asset.stat().st_size != record["bytes"]
                    or download._hash(asset) != record["sha256"]
                ):
                    print(f"  FAILED integrity: {record['path']}")
                    failures += 1
    for path in sorted((root / "collections").glob("*/collection.json")):
        from omni.depth_training.generate_data.collection import collection_records

        collection = json.loads(path.read_text())
        print(f"{path.parent.name}: collection, {collection['counts']}")
        if verify:
            for record in collection_records(root, collection):
                if record["path"] in checked:
                    continue
                checked.add(record["path"])
                asset = download._path(root, record["path"])
                if (
                    not asset.is_file()
                    or asset.stat().st_size != record["bytes"]
                    or download._hash(asset) != record["sha256"]
                ):
                    print(f"  FAILED integrity: {record['path']}")
                    failures += 1
    if not _manifests(root):
        print(f"No subset manifests in {root}")
    if verify:
        print(f"Verified {len(checked)} distinct files; {failures} failure(s).")
    return int(failures > 0)


def add_parser(subparsers: Any) -> None:
    """Register data commands without importing model/deep-learning dependencies."""
    parser = subparsers.add_parser("data", help="Download deterministic dataset subsets")
    commands = parser.add_subparsers(dest="data_command", required=True)
    commands.add_parser("list", help="List supported datasets")
    default_root = os.environ.get("OMNI_DATA_HOME", "~/.cache/omni-rfdetr/data")
    for command in ("status", "verify"):
        sub = commands.add_parser(command, help=f"{command.title()} recorded subsets")
        sub.add_argument("--root", type=Path, default=Path(default_root))
    fetch = commands.add_parser("fetch", help="Fetch selected data; see dry-run for archive/range costs")
    fetch.add_argument("dataset", nargs="?", choices=sorted(download.DATASETS))
    fetch.add_argument("--profile", choices=sorted(download.PROFILES))
    fetch.add_argument("--root", type=Path, default=Path(default_root))
    fetch.add_argument("--split", choices=["train", "val", "test", "eigen", "eigen_benchmark"])
    selection = fetch.add_mutually_exclusive_group()
    selection.add_argument("--max-images", type=int, help="Image count for a single dataset (default: 100)")
    selection.add_argument("--full", action="store_true", help="All images in this dataset split")
    fetch.add_argument("--seed", type=int, default=42)
    fetch.add_argument("--role", choices=["smoke", "train", "dev", "eval"], default="smoke")
    fetch.add_argument("--exclude-manifest", type=Path, action="append", default=[], help="Exclude these image keys")
    fetch.add_argument("--accept-terms", action="store_true", help="Acknowledge source terms; not a rights guarantee")
    fetch.add_argument("--dry-run", action="store_true", help="Offline estimate only; no network or writes")
    fetch.add_argument("--max-transfer-gb", type=float, default=10)
    fetch.add_argument("--max-storage-gb", type=float, default=30)
    fetch.add_argument("--reserve-gb", type=float, default=1)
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
    labels.add_argument("--device", default="auto")
    labels.add_argument("--sky-threshold", type=float, default=0.3, help="Invalidate sky >= threshold (not confidence)")
    labels.add_argument("--max-storage-gb", type=float, default=30)
    labels.add_argument("--reserve-gb", type=float, default=1)
    labels.add_argument(
        "--dry-run", action="store_true", help="Validate inputs/estimate label storage; no model download"
    )
    prepare = commands.add_parser("prepare", help="Join COCO annotations and DA3 labels into train/val indexes")
    prepare.add_argument("--root", type=Path, default=Path(default_root))
    prepare.add_argument("--name", default="omni-pilot-v1", help="New immutable collection name")
    prepare.add_argument("--train-manifest", type=Path, required=True)
    prepare.add_argument("--val-manifest", type=Path, required=True, help="Existing COCO dev-role selection")
    prepare.add_argument("--depth-manifest", type=Path, required=True)
    prepare.add_argument(
        "--eval-manifest", type=Path, nargs="+", help="Pin separate held-out benchmarks; never add to train/val"
    )
    prepare.add_argument("--dry-run", action="store_true", help="Validate all joins/checksums without writing")


def run(args: argparse.Namespace) -> int:
    """Execute a parsed data command, returning a process exit status."""
    try:
        if args.data_command == "prepare":
            from omni.depth_training.generate_data.collection import prepare_collection

            return prepare_collection(args)
        if args.data_command == "label-depth":
            from omni.depth_training.generate_data.labels import run_labels

            return run_labels(args)
        if args.data_command == "list":
            for name, dataset in download.DATASETS.items():
                print(f"{name:12} READY    {dataset['version']}  splits={','.join(dataset['sources'])}")
                print(f"  {dataset['license']} {dataset['terms']}")
            return 0
        root = args.root.expanduser().resolve()
        if args.data_command in {"status", "verify"}:
            return _status(root, args.data_command == "verify")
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
        jobs = []
        for name, count in (
            download.PROFILES[args.profile].items()
            if args.profile
            else [(args.dataset, None if args.full else args.max_images or 100)]
        ):
            split = args.split or next(iter(download.DATASETS[name]["sources"]))
            if split not in download.DATASETS[name]["sources"]:
                raise ValueError(f"{name} supports only splits {tuple(download.DATASETS[name]['sources'])}.")
            if args.role in {"train", "dev"} and split != "train":
                raise ValueError("Use a train split for training/development; reserve benchmark splits for evaluation.")
            jobs.append((name, split, count))
        if args.dry_run:
            known = 0
            print(f"Root: {root}\nOffline estimate; no network, metadata downloads or file writes.")
            seen = set()
            for name, split, count in jobs:
                source = download.DATASETS[name]["sources"][split]
                ranged = download.DATASETS[name].get("range_primary", False)
                if source.filename not in seen and not ranged:
                    known += source.size or 0
                    seen.add(source.filename)
                print(
                    f"{name}/{split}: {'FULL' if count is None else count} images; "
                    f"{'ranged container' if ranged else 'primary source'}="
                    f"{source.size / download.GB if source.size else 'unknown'} GB; {download.DATASETS[name]['terms']}"
                )
                if "download_note" in download.DATASETS[name]:
                    print(f"  {download.DATASETS[name]['download_note']}")
            print(f"Known non-ranged primary-source transfer: {known / download.GB:.3f} GB (not a total bound).")
            print("Image payloads, retained bytes and peak extraction size depend on metadata; unknown at this stage.")
            print(
                "COCO/LVIS/DA-2K/DIODE need source packages; NYUv2/KITTI use byte ranges. "
                "Fetch enforces transfer/storage/free-space caps."
            )
            return 0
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
        root.mkdir(parents=True, exist_ok=True)
        with download._lock(root):
            budget = download.Budget(
                root,
                int(args.max_transfer_gb * download.GB),
                int(args.max_storage_gb * download.GB),
                int(args.reserve_gb * download.GB),
            )
            for name, split, count in jobs:
                download._fetch_one(name, split, count, args, excluded, budget)
            print(
                f"Transferred this command: {budget.transferred / download.GB:.3f} GB; "
                f"root storage: {budget.stored / download.GB:.3f} GB"
            )
        return 0
    except (ValueError, OSError, KeyError, zipfile.BadZipFile, tarfile.TarError) as error:
        print(f"Data error: {error}", file=sys.stderr)
        return 1
