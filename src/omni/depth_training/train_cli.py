"""``omni train`` CLI: depth adaptation and zero-shot detection adaptation.

Torch, RF-DETR and the dataset are imported only when a run actually starts, so
``omni --help`` and both ``--dry-run`` paths stay model-free.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omni.depth_training.core.paths import data_root, resolve_dataset
from omni.depth_training.core.storage import safe_path
from omni.depth_training.training.common.resolution import NATIVE_RESOLUTION
from omni.depth_training.training.depth.recipe import DepthRecipe
from omni.depth_training.training.zero_shot.index import deterministic_split, read_partition

if TYPE_CHECKING:
    import torch

    from omni.depth_training.training.zero_shot.recipe import ZeroShotRecipe
    from omni.depth_training.training.zero_shot.text import TextBank

#: Recipe fields that shape the torch-free ``train detect --dry-run`` banner.
#: They mirror ``ZeroShotRecipe``; a real run always reads the dataclass instead.
_DETECT_BANNER_DEFAULTS: dict[str, Any] = {
    "epochs": 10,
    "batch_size": 8,
    "accumulation": 1,
    "template": "a photo of a {class}",
    "val_fraction": 0.1,
}

#: ``omni train detect`` flags that override a recipe field when supplied.
_DETECT_RECIPE_FLAGS = (
    "epochs",
    "batch_size",
    "accumulation",
    "workers",
    "lr",
    "weight_decay",
    "warmup_fraction",
    "min_lr",
    "ema_decay",
    "seed",
    "template",
    "use_synonyms",
    "match_iou",
    "ignore_iou",
    "focal_alpha",
    "focal_gamma",
    "val_fraction",
    "patience",
    "proto_weight",
    "ways",
    "shots",
    "limit_samples",
    "limit_batches",
)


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
    depth.add_argument("--collection", type=Path, help="Dataset name, directory or collection.json")
    depth.add_argument("--output", type=Path, help="New run directory (or the resumed run directory)")
    depth.add_argument("--resume", type=Path, help="Continue a run from training_state.pt")
    depth.add_argument(
        "--config", type=Path, help="Recipe YAML; defaults match training/configs/da-adapt.yaml"
    )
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
    _add_detect_parser(commands)


def _add_detect_parser(commands: Any) -> None:
    """Register ``omni train detect`` and its flags.

    Args:
        commands: Subparser group that owns the ``train`` commands.
    """
    detect = commands.add_parser(
        "detect", help="Adapt the frozen RF-DETR prompt head on base detection classes"
    )
    detect.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("OMNI_DATA_HOME", "~/.cache/omni-rfdetr/data")),
        help="Data root used to resolve a bare --dataset name",
    )
    detect.add_argument("--dataset", required=True, help="Dataset name, directory or dataset.json")
    detect.add_argument("--output", type=Path, help="New run directory (or the resumed run directory)")
    detect.add_argument("--resume", type=Path, help="Continue a run from training_state.pt")
    detect.add_argument("--config", type=Path, help="Recipe YAML or JSON; defaults match the zsd-adapt recipe")
    detect.add_argument("--variant", choices=tuple(NATIVE_RESOLUTION), default="seg-nano")
    detect.add_argument("--base-weights", type=Path, help="Local official RF-DETR Seg weights")
    detect.add_argument("--device", default="auto")
    detect.add_argument("--precision", choices=("fp32", "auto", "fp16", "bf16"), default="fp32")
    detect.add_argument("--epochs", type=int)
    detect.add_argument("--batch-size", type=int)
    detect.add_argument("--accumulation", type=int)
    detect.add_argument("--workers", type=int)
    detect.add_argument("--lr", type=float)
    detect.add_argument("--weight-decay", type=float)
    detect.add_argument("--warmup-fraction", type=float)
    detect.add_argument("--min-lr", type=float)
    detect.add_argument("--ema-decay", type=float)
    detect.add_argument("--seed", type=int)
    detect.add_argument("--template", help="Text template containing {class}")
    detect.add_argument(
        "--use-synonyms",
        action="store_true",
        default=None,
        help="Render each class's synonyms as extra prompts",
    )
    detect.add_argument("--match-iou", type=float)
    detect.add_argument("--ignore-iou", type=float)
    detect.add_argument("--focal-alpha", type=float)
    detect.add_argument("--focal-gamma", type=float)
    detect.add_argument("--val-fraction", type=float)
    detect.add_argument("--patience", type=int)
    detect.add_argument("--proto-weight", type=float, help="Reserved episodic loss weight; keep zero")
    detect.add_argument("--ways", type=int)
    detect.add_argument("--shots", type=int)
    detect.add_argument("--limit-samples", type=int)
    detect.add_argument("--limit-batches", type=int)
    detect.add_argument("--self-check", action="store_true", help="Synthetic loss/loop probe; no RF-DETR or dataset")
    detect.add_argument("--dry-run", action="store_true", help="Validate dataset metadata; no model download")


def run(args: argparse.Namespace) -> int:
    if args.train_command == "detect":
        return _run_detect(args)
    try:
        if args.self_check:
            from omni.depth_training.training.depth.self_check import self_check

            return self_check()
        recipe = _recipe(args)
        if args.dry_run:
            return _dry_run(args, recipe)
        if args.collection is None:
            raise ValueError("Training requires --collection.")
        output = _output(args)
        from omni.depth_training.training.depth.build import build_datasets
        from omni.depth_training.training.depth.train import train_depth
        from omni.model import OmniRFDETR

        device, precision = _device_precision(args)
        collection = _collection_path(args.collection, args.root)
        size = NATIVE_RESOLUTION[args.variant]
        train_data, val_data = build_datasets(
            collection, image_size=size, horizontal_flip=recipe.horizontal_flip, seed=recipe.seed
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
    return DepthRecipe.from_dict(payload)


def _output(args: argparse.Namespace) -> Path:
    """Resolve the run directory, which a resume pins.

    Args:
        args: Parsed flags carrying ``--output`` and ``--resume``.

    Returns:
        The absolute run directory; a resume fixes it to its own directory.

    Raises:
        ValueError: If no directory can be derived, or ``--output`` disagrees with ``--resume``.
    """
    if args.resume is not None:
        run = Path(args.resume).expanduser().resolve()
        resume_dir = run if run.is_dir() or run.suffix != ".pt" else run.parent
        if args.output is not None and Path(args.output).expanduser().resolve() != resume_dir:
            raise ValueError("--output must equal the directory containing --resume.")
        return resume_dir
    if args.output is None:
        raise ValueError("Training requires --output (or --resume).")
    return Path(args.output).expanduser().resolve()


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
        return path / "collection.json" if path.is_dir() else path
    return resolve_dataset(root.expanduser().resolve(), collection)


def _device_precision(args: argparse.Namespace, purpose: str = "depth training") -> tuple[torch.device, str]:
    """Resolve the training device and precision, importing torch lazily.

    Args:
        args: Parsed flags carrying ``--device`` and ``--precision``.
        purpose: Command name used in the CPU-precision error message.

    Returns:
        A tuple of:

        - ``device``: the resolved torch device.
        - ``precision``: the concrete precision name, with ``auto`` resolved.
    """
    from omni.depth_training.core.runtime import resolve_device_precision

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
        "data": _data_provenance(data_root(collection), payload.get("inputs", [])),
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
    if payload.get("schema") != 1 or payload.get("kind") != "omni-training-collection":
        raise ValueError("Expected an Omni schema-1 training collection.")
    counts = payload.get("counts", {})
    files = payload.get("files", {})
    if not {"train", "val", "taxonomy"} <= set(files):
        raise ValueError("Collection is missing train/val/taxonomy indexes.")
    evaluation = "evaluation" in files
    extra = counts.get("extra") or 0
    print(f"recipe={recipe.name} variant={args.variant} native={NATIVE_RESOLUTION[args.variant]}")
    print(
        f"collection={path} train={(counts.get('train') or 0) + extra} "
        f"val={counts.get('val')} extra={extra}"
    )
    print(
        f"space={recipe.space} effective_batch={recipe.effective_batch_size} "
        f"epochs={recipe.epochs} selection=collection-val-loss"
    )
    print(f"held_out_bundle_pinned={evaluation}; benchmark images are never training rows.")
    print("No model was loaded and no checkpoint was written.")
    return 0


def _run_detect(args: argparse.Namespace) -> int:
    """Run, dry-run or self-check ``omni train detect``.

    Args:
        args: Parsed ``omni train detect`` flags.

    Returns:
        ``0`` on success, otherwise ``1``; ``--self-check`` returns its own code.
    """
    try:
        if args.self_check:
            from omni.depth_training.training.zero_shot.self_check import self_check

            return self_check()
        dataset = _detect_dataset(args)
        if args.dry_run:
            return _detect_dry_run(dataset, _detect_banner(args))
        recipe = _detect_recipe(args)
        output = _output(args)
        from omni.depth_training.training.zero_shot.dataset import DetectionDataset, deterministic_split
        from omni.depth_training.training.zero_shot.text import build_text_bank
        from omni.depth_training.training.zero_shot.train import train_zero_shot
        from omni.model import OmniRFDETR

        device, precision = _device_precision(args, purpose="zero-shot training")
        document, classes, rows = _detect_inputs(dataset)
        base_classes = _base_classes(classes)
        train_rows, val_rows = deterministic_split(rows, recipe.val_fraction)
        if not train_rows or not val_rows:
            raise ValueError("The base split produced an empty train or validation partition.")
        model = OmniRFDETR(args.variant, weights=args.base_weights, device=device, prompts=True)
        synonyms = classes.get("synonyms") if recipe.use_synonyms else None
        text = build_text_bank(base_classes, recipe.template, synonyms=synonyms, device=device)
        root = Path(args.root).expanduser().resolve()
        train_data = DetectionDataset(
            train_rows,
            base_classes,
            resolution=model.config.resolution,
            means=model.means,
            stds=model.stds,
            root=root,
        )
        val_data = DetectionDataset(
            val_rows,
            base_classes,
            resolution=model.config.resolution,
            means=model.means,
            stds=model.stds,
            root=root,
        )
        result = train_zero_shot(
            model,
            train_data,
            val_data,
            text,
            recipe,
            output,
            device=device,
            precision=precision,
            resume=args.resume,
            provenance=_detect_provenance(args, dataset, document, classes, text),
        )
        print(f"Best base-val mAP50 {result['best_val_map50']:.4f} at epoch {result['best_epoch'] + 1}.")
        print(f"Checkpoint: {output / 'detection_head.pt'}")
        return 0
    except (ValueError, OSError, KeyError, RuntimeError, FileNotFoundError, TypeError) as error:
        print(f"Train error: {error}", file=sys.stderr)
        return 1


def _detect_recipe(args: argparse.Namespace) -> ZeroShotRecipe:
    """Apply the command-line overrides to the zero-shot recipe.

    Args:
        args: Parsed ``omni train detect`` flags; only non-``None`` overrides win.

    Returns:
        The rebuilt recipe; the documented defaults apply when ``--config`` is absent.
    """
    from omni.depth_training.training.zero_shot.recipe import ZeroShotRecipe, load_recipe

    recipe = load_recipe(args.config) if args.config else ZeroShotRecipe()
    return replace(recipe, **_detect_overrides(args))


def _detect_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Return the recipe fields supplied explicitly on the command line.

    Args:
        args: Parsed flags; a value of ``None`` means the flag was omitted.

    Returns:
        Recipe field names mapped to the values the user supplied.
    """
    return {
        name: getattr(args, name)
        for name in _DETECT_RECIPE_FLAGS
        if getattr(args, name) is not None
    }


def _detect_dataset(args: argparse.Namespace) -> Path:
    """Resolve ``--dataset`` to the detection ``dataset.json``.

    Args:
        args: Parsed flags carrying ``--root`` and ``--dataset``.

    Returns:
        The absolute ``dataset.json`` path.

    Raises:
        ValueError: If a bare name matches no prepared detection dataset.
    """
    root = Path(args.root).expanduser().resolve()
    return resolve_dataset(root, args.dataset, task="detection")


def _detect_inputs(dataset: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Read the dataset document, class split and base partition.

    Args:
        dataset: Resolved ``dataset.json``.

    Returns:
        The parsed document, the parsed class split and the base rows in file order.
    """
    document = json.loads(dataset.read_text())
    classes = json.loads(_detect_classes_path(dataset, document).read_text())
    return document, classes, read_partition(dataset.parent / "base.jsonl")


def _detect_dry_run(dataset: Path, banner: dict[str, Any]) -> int:
    """Print the dataset shape and planned split without importing torch.

    No model is downloaded and no run directory or report is written.

    Args:
        dataset: Resolved ``dataset.json``.
        banner: Torch-free recipe values a real run would use.

    Returns:
        ``0`` once the base partition and class split are valid.

    Raises:
        ValueError: If the base partition, class list or declared counts disagree.
    """
    document, classes, rows = _detect_inputs(dataset)
    base_classes = _base_classes(classes)
    declared = (document.get("counts") or {}).get("base")
    if declared is not None and int(declared) != len(rows):
        raise ValueError(f"base.jsonl has {len(rows)} rows; dataset.json declares {declared}.")
    train_rows, val_rows = deterministic_split(rows, float(banner["val_fraction"]))
    batch = int(banner["batch_size"]) * int(banner["accumulation"])
    print(f"dataset={_detect_name(dataset, document)} protocol={document.get('protocol')}")
    print(f"base: images={len(rows)} classes={len(base_classes)}")
    print(
        f"split: train={len(train_rows)} val={len(val_rows)} "
        f"val_fraction={float(banner['val_fraction']):g}"
    )
    print(
        f"recipe: template={banner['template']!r} epochs={banner['epochs']} "
        f"batch={banner['batch_size']} accumulation={banner['accumulation']} "
        f"effective_batch={batch}"
    )
    print("Dry run complete: dataset metadata verified; no model import and no output writes.")
    return 0


def _detect_banner(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve the recipe values the dry run prints without importing torch.

    ``training.zero_shot.recipe`` imports torch, so the dry run merges the
    documented defaults, the ``--config`` document and the explicit flags here.

    Args:
        args: Parsed flags carrying ``--config`` and the recipe overrides.

    Returns:
        Template, epoch shape and validation fraction a real run would use.

    Raises:
        ValueError: If the merged values are unusable.
    """
    payload = dict(_DETECT_BANNER_DEFAULTS)
    if args.config is not None:
        payload.update(_detect_config_mapping(args.config))
    payload.update(
        {name: value for name, value in _detect_overrides(args).items() if name in payload}
    )
    for name in ("epochs", "batch_size", "accumulation"):
        if int(payload[name]) < 1:
            raise ValueError(f"{name} must be positive.")
    if not 0 <= float(payload["val_fraction"]) < 1:
        raise ValueError("val_fraction must lie in [0, 1).")
    if "{class}" not in str(payload["template"]):
        raise ValueError("template must contain a {class} placeholder.")
    return payload


def _detect_config_mapping(path: Path) -> dict[str, Any]:
    """Read a recipe document without importing the torch-backed recipe module.

    Args:
        path: JSON or YAML recipe file.

    Returns:
        The mapping to merge over the documented defaults.

    Raises:
        ValueError: If the document is not a mapping.
    """
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() in {".yaml", ".yml"}:
        import yaml  # type: ignore[import-untyped]

        payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Recipe file must contain a mapping.")
    return payload


def _detect_classes_path(dataset: Path, document: dict[str, Any]) -> Path:
    """Return the class-split document referenced by ``dataset.json``.

    Args:
        dataset: Resolved ``dataset.json``.
        document: Parsed dataset document.

    Returns:
        Absolute path to ``classes.json``.
    """
    return dataset.parent / str(document.get("class_split", "classes.json"))


def _detect_name(dataset: Path, document: dict[str, Any]) -> str:
    """Return the dataset name, falling back to the directory name.

    Args:
        dataset: Resolved ``dataset.json``.
        document: Parsed dataset document.

    Returns:
        The recorded name, or the containing directory name.
    """
    name = document.get("name")
    return str(name) if name else dataset.parent.name


def _base_classes(classes: dict[str, Any]) -> tuple[str, ...]:
    """Return the nonempty, unique base class list from ``classes.json``.

    Args:
        classes: Parsed class-split document.

    Returns:
        Base class names in dataset order.

    Raises:
        ValueError: If the list is missing, empty or carries duplicates.
    """
    values = classes.get("base")
    if not isinstance(values, list) or not values:
        raise ValueError("classes.json has no nonempty 'base' list.")
    names = tuple(str(name) for name in values)
    if len(set(names)) != len(names):
        raise ValueError("classes.json base list must be unique.")
    return names


def _detect_provenance(
    args: argparse.Namespace,
    dataset: Path,
    document: dict[str, Any],
    classes: dict[str, Any],
    text: TextBank,
) -> dict[str, Any]:
    """Collect the identity recorded with a zero-shot run.

    Args:
        args: Parsed flags carrying ``--variant`` and optional ``--base-weights``.
        dataset: Resolved ``dataset.json``.
        document: Parsed dataset document.
        classes: Parsed class split whose digest is recorded.
        text: Base text bank whose digest is recorded.

    Returns:
        Dataset name and digest, class split digest, text bank digest, variant
        and the local base weights path when supplied.
    """
    from omni.depth_training.core.storage import sha256

    classes_path = _detect_classes_path(dataset, document)
    return {
        "dataset": {
            "name": _detect_name(dataset, document),
            "path": str(dataset),
            "sha256": sha256(dataset),
            "protocol": document.get("protocol"),
            "base_images": (document.get("counts") or {}).get("base"),
        },
        "class_split": {
            "path": str(classes_path),
            "sha256": sha256(classes_path),
            "base_classes": len(classes.get("base") or []),
        },
        "text_bank": {
            "sha256": text.sha256,
            "model": text.model,
            "template": text.template,
            "classes": len(text.names),
        },
        "variant": args.variant,
        "base_weights": str(args.base_weights) if args.base_weights is not None else None,
    }

