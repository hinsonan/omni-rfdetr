"""``omni train`` CLI: depth adaptation.

Torch, RF-DETR and the dataset are imported only when a run actually starts, so
``omni --help`` and the depth ``--dry-run`` path stay model-free. The
zero-shot detection command lives in :mod:`omni.zero_shot.cli`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omni.core.cli import add_artifact_arguments, artifact_options
from omni.core.paths import resolve_dataset
from omni.core.resolution import NATIVE_RESOLUTION
from omni.core.run_paths import resolve_run_output
from omni.core.storage import safe_path
from omni.depth.training.recipe import DepthRecipe

if TYPE_CHECKING:
    import torch


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("train", help="Train sibling heads on a frozen RF-DETR base")
    commands = parser.add_subparsers(dest="train_command", required=True)
    depth = commands.add_parser("depth", help="Adapt the transferred DPT on DA3 inverse-depth labels")
    depth.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("OMNI_DATA_HOME", "~/.cache/omni-rfdetr/data")),
        help="Data root used to resolve a bare --collection name",
    )
    depth.add_argument(
        "--collection", "--dataset", dest="collection", type=Path, help="Depth dataset name, directory or dataset.json"
    )
    depth.add_argument("--output", type=Path, help="New run directory (or the resumed run directory)")
    depth.add_argument("--resume", type=Path, help="Continue a run from training_state.pt")
    depth.add_argument(
        "--config", type=Path, help="Recipe YAML; defaults match depth/training/configs/da-adapt.yaml"
    )
    depth.add_argument("--variant", choices=tuple(NATIVE_RESOLUTION), default="seg-nano")
    depth.add_argument("--base-weights", type=Path, help="Local official RF-DETR Seg weights")
    depth.add_argument("--random-head", action="store_true", help="Random DPT instead of transferred DA-V2 Small")
    depth.add_argument("--device", default="auto")
    depth.add_argument("--precision", choices=("fp32", "auto", "fp16", "bf16"), default="auto")
    depth.add_argument("--epochs", type=int)
    depth.add_argument("--batch-size", type=int)
    depth.add_argument("--accumulation", type=int)
    depth.add_argument("--workers", type=int)
    depth.add_argument("--lr", type=float)
    depth.add_argument("--seed", type=int)
    depth.add_argument("--space", choices=("inverse", "depth"))
    depth.add_argument("--limit-samples", type=int)
    depth.add_argument("--limit-batches", type=int)
    depth.add_argument("--dry-run", action="store_true", help="Validate the collection and recipe; no model download")
    add_artifact_arguments(depth)
    from omni.zero_shot.cli import add_train_parser

    add_train_parser(commands)


def run(args: argparse.Namespace) -> int:
    if args.train_command == "detect":
        from omni.zero_shot.cli import run_train

        return run_train(args)
    try:
        recipe = _recipe(args)
        if args.dry_run:
            return _dry_run(args, recipe)
        if args.collection is None:
            raise ValueError("Training requires --collection.")
        output = resolve_run_output(args.output, args.resume)
        from omni.core.trainer import seed_all
        from omni.depth.training.build import build_datasets
        from omni.depth.training.train import train_depth
        from omni.model import OmniRFDETR

        device, precision = _device_precision(args)
        # Seed before construction so `--random-head` initialization is reproducible.
        seed_all(recipe.seed)
        collection = _collection_path(args.collection, args.root)
        size = NATIVE_RESOLUTION[args.variant]
        train_data, val_data = build_datasets(
            collection,
            image_size=size,
            horizontal_flip=recipe.horizontal_flip,
            crop_prob=recipe.crop_prob,
            crop_scale=recipe.crop_scale,
            crop_ratio=recipe.crop_ratio,
            seed=recipe.seed,
        )
        model = OmniRFDETR(
            args.variant,
            weights=args.base_weights,
            device=device,
            depth=True,
            depth_pretrained=not args.random_head,
        )
        result = train_depth(
            model,
            train_data,
            val_data,
            recipe,
            output,
            device=device,
            precision=precision,
            resume=args.resume,
            provenance=_provenance(collection, args.variant),
            depth_pretrained=not args.random_head,
            **artifact_options(args),
        )
        print(f"Best collection-val loss {result['best_loss']:.5f} at epoch {result['best_epoch'] + 1}.")
        print(f"Checkpoint: {output / 'depth_head.pt'}")
        return 0
    except (ValueError, OSError, KeyError, RuntimeError, FileNotFoundError) as error:
        print(f"Train error: {error}", file=sys.stderr)
        return 1


def _recipe(args: argparse.Namespace) -> DepthRecipe:
    """Apply the command-line overrides to the base recipe.

    Args:
        args: Parsed ``omni train depth`` flags; only non-``None`` overrides win.

    Returns:
        A rebuilt recipe; the YAML default is used when ``--config`` is absent.
    """
    recipe = DepthRecipe.from_yaml(args.config) if args.config else DepthRecipe()
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "accumulation": args.accumulation,
        "workers": args.workers,
        "lr": args.lr,
        "seed": args.seed,
        "space": args.space,
        "limit_samples": args.limit_samples,
        "limit_batches": args.limit_batches,
    }
    payload = recipe.to_dict()
    payload.update({key: value for key, value in overrides.items() if value is not None})
    if getattr(args, "random_head", False):
        payload["adapt_only_epochs"] = 0
        payload["lr_preserve"] = payload["lr"]
    return DepthRecipe.from_dict(payload)


def _collection_path(collection: str | Path, root: Path) -> Path:
    """Resolve a dataset name, directory or document to ``collection.json``.

    Args:
        collection: Existing dataset directory, existing document, or a bare
            name resolved under ``<root>/datasets/depth/``.
        root: Data root used only for bare names.

    Returns:
        The absolute path to ``collection.json``.

    Raises:
        ValueError: If a bare name matches no prepared depth dataset.
    """
    path = Path(collection).expanduser()
    if path.exists():
        path = path.resolve()
        return path / "dataset.json" if path.is_dir() else path
    return resolve_dataset(root.expanduser().resolve(), collection)


def _device_precision(args: argparse.Namespace, purpose: str = "depth training") -> tuple[torch.device, str]:
    """Resolve the training device and precision, importing torch lazily.

    When ``--precision auto`` is selected, CUDA devices with BF16 support use
    ``bf16`` and all other devices fall back to ``fp32``.

    Args:
        args: Parsed flags carrying ``--device`` and ``--precision``.
        purpose: Command name used in the CPU-precision error message.

    Returns:
        A tuple of:

        - ``device``: the resolved torch device.
        - ``precision``: the concrete precision name, with ``auto`` resolved.
    """
    from omni.core.runtime import resolve_device_precision

    if args.precision == "auto":
        resolved, _ = resolve_device_precision(args.device, "fp32", purpose=purpose)
        if resolved.type == "cuda":
            import torch

            with torch.cuda.device(resolved):
                return resolved, "bf16" if torch.cuda.is_bf16_supported() else "fp32"
        return resolved, "fp32"
    return resolve_device_precision(args.device, args.precision, purpose=purpose)


def _provenance(collection: Path, variant: str) -> dict[str, Any]:
    """Collect the identity recorded with a run.

    Args:
        collection: Resolved ``collection.json`` to read the index names from.
        variant: Native-resolution variant being trained.

    Returns:
        Collection path, counts and index names, the corpora and terms the labels
        came from, plus variant and runtime versions.
    """
    import torch

    payload = json.loads(collection.read_text())
    files = payload.get("files", {})
    return {
        "collection": {
            "path": str(collection),
            "counts": payload.get("counts"),
            "train_index": files.get("train"),
            "val_index": files.get("val"),
            "extra_index": files.get("extra"),
            "taxonomy": files.get("taxonomy"),
            "held_out_bundle_pinned": "evaluation" in files,
        },
        "data": {
            "inputs": payload.get("inputs", []), "teacher": payload.get("teacher"),
            "recipe": payload.get("depth_recipe"),
        },
        "variant": variant,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
    }


def _data_provenance(root: Path, inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Record every corpus a run's labels came from, with its terms and licence mix.

    Args:
        root: Data root that resolves the recorded manifest paths.
        inputs: Collection ``inputs`` receipts, one per manifest.

    Returns:
        One record per manifest, sorted by dataset then version, carrying the terms,
        the image count, the per-licence counts when recorded, and the teacher when
        the manifest is a pseudo-label run.
    """
    records: list[dict[str, Any]] = []
    for record in inputs:
        manifest = json.loads(safe_path(root, record["path"]).read_text())
        entry = {
            "dataset": manifest.get("dataset"),
            "kind": manifest.get("kind"),
            "version": manifest.get("version"),
            "terms": manifest.get("terms"),
            "license_note": manifest.get("license_note"),
            "images": len(manifest.get("samples", [])),
        }
        if manifest.get("licenses"):
            entry["licenses"] = manifest["licenses"]
        if manifest.get("teacher"):
            entry["teacher"] = manifest["teacher"]
        records.append(entry)
    return sorted(records, key=lambda entry: (str(entry["dataset"]), str(entry["version"])))


def _dry_run(args: argparse.Namespace, recipe: DepthRecipe) -> int:
    """Validate the collection header and print the resolved recipe.

    No model is downloaded and no checkpoint or report is written.

    Args:
        args: Parsed flags carrying ``--collection`` and ``--variant``.
        recipe: The recipe that a real run would use.

    Returns:
        ``0`` once the collection metadata is valid.

    Raises:
        ValueError: If the collection is missing, not schema-1, or lacks train/val/taxonomy.
    """
    if args.collection is None:
        raise ValueError("Dry-run requires --collection.")
    path = _collection_path(args.collection, args.root)
    payload = json.loads(path.read_text())
    if payload.get("schema") != 1 or payload.get("kind") != "omni-depth-dataset":
        raise ValueError("Expected an Omni schema-1 depth dataset.")
    counts = payload.get("counts", {})
    files = payload.get("files", {})
    if not {"train", "valid", "taxonomy"} <= set(files) or not counts.get("train") or not counts.get("valid"):
        raise ValueError("Collection is missing train/val/taxonomy indexes.")
    evaluation = "evaluation" in files
    extra = counts.get("extra") or 0
    print(f"recipe={recipe.name} variant={args.variant} native={NATIVE_RESOLUTION[args.variant]}")
    print(
        f"collection={path} train={(counts.get('train') or 0) + extra} "
        f"val={counts.get('valid')} extra={extra}"
    )
    print(
        f"space={recipe.space} effective_batch={recipe.effective_batch_size} "
        f"epochs={recipe.epochs} selection=collection-val-loss"
    )
    print(f"held_out_bundle_pinned={evaluation}; benchmark images are never training rows.")
    print("No model was loaded and no checkpoint was written.")
    return 0
