"""``omni train depth`` registration.

Torch, RF-DETR and the dataset are imported only when a run actually starts, so
``omni --help`` and ``omni eval compare --help`` stay model-free.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omni.training.recipe import NATIVE_RESOLUTION, DepthRecipe

if TYPE_CHECKING:
    import torch


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("train", help="Train sibling heads on a frozen RF-DETR base")
    commands = parser.add_subparsers(dest="train_command", required=True)
    depth = commands.add_parser("depth", help="Adapt the transferred DPT on DA3 inverse-depth labels")
    depth.add_argument("--collection", type=Path, help="Prepared Omni collection directory or collection.json")
    depth.add_argument("--output", type=Path, help="New run directory (or the resumed run directory)")
    depth.add_argument("--resume", type=Path, help="Continue a run from training_state.pt")
    depth.add_argument("--config", type=Path, help="Recipe YAML; defaults match configs/depth/da-adapt.yaml")
    depth.add_argument("--variant", choices=tuple(NATIVE_RESOLUTION), default="seg-nano")
    depth.add_argument("--base-weights", type=Path, help="Local official RF-DETR Seg weights")
    depth.add_argument("--random-head", action="store_true", help="Random DPT instead of transferred DA-V2 Small")
    depth.add_argument("--device", default="auto")
    depth.add_argument("--precision", choices=("fp32", "auto", "fp16", "bf16"), default="fp32")
    depth.add_argument("--epochs", type=int)
    depth.add_argument("--batch-size", type=int)
    depth.add_argument("--accumulation", type=int)
    depth.add_argument("--workers", type=int)
    depth.add_argument("--lr", type=float)
    depth.add_argument("--seed", type=int)
    depth.add_argument("--space", choices=("inverse", "depth"))
    depth.add_argument("--limit-samples", type=int)
    depth.add_argument("--limit-batches", type=int)
    depth.add_argument("--self-check", action="store_true", help="Synthetic loss/loop probe; no RF-DETR or dataset")
    depth.add_argument("--dry-run", action="store_true", help="Validate the collection and recipe; no model download")


def run(args: argparse.Namespace) -> int:
    if args.train_command != "depth":
        print("Only depth training is implemented.", file=sys.stderr)
        return 1
    try:
        if args.self_check:
            from omni.training.checks import self_check

            return self_check()
        recipe = _recipe(args)
        if args.dry_run:
            return _dry_run(args, recipe)
        if args.collection is None:
            raise ValueError("Training requires --collection.")
        output = _output(args)
        from omni.dataset import OmniDataset
        from omni.model import OmniRFDETR
        from omni.training.loop import fit_depth

        device, precision = _device_precision(args)
        collection = _collection_path(args.collection)
        size = NATIVE_RESOLUTION[args.variant]
        train_data = OmniDataset(
            collection,
            "train",
            ("depth",),
            image_size=size,
            horizontal_flip=recipe.horizontal_flip,
            seed=recipe.seed,
        )
        val_data = OmniDataset(collection, "val", ("depth",), image_size=size, horizontal_flip=0.0, seed=recipe.seed)
        model = OmniRFDETR(
            args.variant,
            weights=args.base_weights,
            device=device,
            depth=True,
            depth_pretrained=not args.random_head,
        )
        result = fit_depth(
            model,
            train_data,
            val_data,
            recipe,
            output,
            device=device,
            precision=precision,
            resume=args.resume,
            provenance=_provenance(collection, args.variant),
        )
        print(f"Best collection-val loss {result['best_loss']:.5f} at epoch {result['best_epoch']}.")
        print(f"Checkpoint: {output / 'depth_head.pt'}")
        return 0
    except (ValueError, OSError, KeyError, RuntimeError, FileNotFoundError) as error:
        print(f"Train error: {error}", file=sys.stderr)
        return 1


def _recipe(args: argparse.Namespace) -> DepthRecipe:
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
    return DepthRecipe.from_dict(payload)


def _output(args: argparse.Namespace) -> Path:
    if args.resume is not None:
        run = Path(args.resume).expanduser().resolve()
        resume_dir = run if run.is_dir() or run.suffix != ".pt" else run.parent
        if args.output is not None and Path(args.output).expanduser().resolve() != resume_dir:
            raise ValueError("--output must equal the directory containing --resume.")
        return resume_dir
    if args.output is None:
        raise ValueError("Training requires --output (or --resume).")
    return Path(args.output).expanduser().resolve()


def _collection_path(collection: Path) -> Path:
    path = Path(collection).expanduser().resolve()
    return path / "collection.json" if path.is_dir() else path


def _device_precision(args: argparse.Namespace) -> tuple[torch.device, str]:
    import torch

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type not in {"cuda", "cpu"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Use an available CUDA device or CPU.")
    precision = args.precision
    if precision == "auto":
        if device.type == "cuda":
            with torch.cuda.device(device):
                precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            precision = "fp32"
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU depth training supports fp32 only.")
    if device.type == "cuda" and precision == "bf16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("This GPU does not support BF16; use --precision auto or fp16.")
    return device, precision


def _provenance(collection: Path, variant: str) -> dict[str, Any]:
    import torch

    payload = json.loads(collection.read_text())
    files = payload.get("files", {})
    return {
        "collection": {
            "path": str(collection),
            "counts": payload.get("counts"),
            "train_index": files.get("train"),
            "val_index": files.get("val"),
            "taxonomy": files.get("taxonomy"),
            "held_out_bundle_pinned": "evaluation" in files,
        },
        "variant": variant,
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


def _dry_run(args: argparse.Namespace, recipe: DepthRecipe) -> int:
    if args.collection is None:
        raise ValueError("Dry-run requires --collection.")
    path = _collection_path(args.collection)
    payload = json.loads(path.read_text())
    if payload.get("schema") != 1 or payload.get("kind") != "omni-training-collection":
        raise ValueError("Expected an Omni schema-1 training collection.")
    counts = payload.get("counts", {})
    files = payload.get("files", {})
    if not {"train", "val", "taxonomy"} <= set(files):
        raise ValueError("Collection is missing train/val/taxonomy indexes.")
    evaluation = "evaluation" in files
    print(f"recipe={recipe.name} variant={args.variant} native={NATIVE_RESOLUTION[args.variant]}")
    print(f"collection={path} train={counts.get('train')} val={counts.get('val')}")
    print(
        f"space={recipe.space} effective_batch={recipe.effective_batch_size} "
        f"epochs={recipe.epochs} selection=collection-val-loss"
    )
    print(f"held_out_bundle_pinned={evaluation}; benchmark images are never training rows.")
    print("No model was loaded and no checkpoint was written.")
    return 0
