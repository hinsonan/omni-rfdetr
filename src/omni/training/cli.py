"""``omni train`` registration. Torch and the dataset are imported only when a run starts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from omni.training.recipe import NATIVE_RESOLUTION, DepthRecipe


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("train", help="Train sibling heads on a frozen RF-DETR base")
    commands = parser.add_subparsers(dest="train_command", required=True)
    depth = commands.add_parser("depth", help="Adapt the transferred DPT on DA3 inverse-depth labels")
    depth.add_argument("--collection", type=Path, help="Prepared Omni collection directory or collection.json")
    depth.add_argument("--output", type=Path, help="New run directory")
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
            from omni.training.verify import self_check

            return self_check()
        recipe = _recipe(args)
        if args.dry_run:
            return _dry_run(args, recipe)
        if args.collection is None or args.output is None:
            raise ValueError("Training requires --collection and --output. Use --dry-run or --self-check otherwise.")
        from omni.dataset import OmniDataset
        from omni.depth_labels import _device_precision
        from omni.model import OmniRFDETR
        from omni.training.loop import fit_depth

        device, precision = _device_precision(args)
        collection = args.collection.expanduser().resolve()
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
        fit_depth(
            model,
            train_data,
            val_data,
            recipe,
            args.output.expanduser().resolve(),
            device=device,
            precision=precision,
        )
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
        "limit_samples": args.limit_samples,
        "limit_batches": args.limit_batches,
    }
    payload = recipe.to_dict()
    payload.update({key: value for key, value in overrides.items() if value is not None})
    return DepthRecipe.from_dict(payload)


def _dry_run(args: argparse.Namespace, recipe: DepthRecipe) -> int:
    if args.collection is None:
        raise ValueError("Dry-run requires --collection.")
    path = args.collection.expanduser().resolve()
    if path.is_dir():
        path = path / "collection.json"
    import json

    payload = json.loads(path.read_text())
    if payload.get("schema") != 1 or payload.get("kind") != "omni-training-collection":
        raise ValueError("Expected an Omni schema-1 training collection.")
    counts = payload.get("counts", {})
    print(f"recipe={recipe.name} variant={args.variant} native={NATIVE_RESOLUTION[args.variant]}")
    print(f"collection={path} train={counts.get('train')} val={counts.get('val')}")
    print("encoder=frozen depth_head=transferred-DPT selection=collection-val")
    print("No model was loaded and no checkpoint was written.")
    return 0
