"""``omni train detect`` and ``omni eval detect`` CLI.

Torch, RF-DETR and the dataset are imported only when a run actually starts, so
``omni --help`` and both ``--dry-run`` paths stay model-free.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omni.core.artifacts import best_head_path
from omni.core.cli import add_artifact_arguments, artifact_options
from omni.core.paths import resolve_dataset, resolve_run_output
from omni.core.runtime import NATIVE_RESOLUTION, resolve_device_precision
from omni.data.detection.readers import read_published_classes, validate_published_splits
from omni.zero_shot.eval.common import ZeroShotEvalConfig

if TYPE_CHECKING:
    from omni.zero_shot.core.text import TextBank
    from omni.zero_shot.training.recipe import ZeroShotRecipe

__all__ = ["add_eval_parser", "add_train_parser", "run_eval", "run_train"]

#: Recipe fields that shape the torch-free ``train detect --dry-run`` banner.
#: They mirror ``ZeroShotRecipe``; a real run always reads the dataclass instead.
_DETECT_BANNER_DEFAULTS: dict[str, Any] = {
    "epochs": 10,
    "batch_size": 8,
    "accumulation": 1,
    "template": "a photo of a {class}",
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
    "federated_negatives",
    "max_logit_scale",
    "mixup_weight",
    "mixup_alpha",
    "patience",
    "proto_weight",
    "ways",
    "shots",
    "limit_samples",
    "limit_batches",
)


def add_train_parser(commands: Any) -> None:
    """Register ``omni train detect`` and its flags.

    Args:
        commands: Subparser group that owns the ``train`` commands.
    """
    _add_train_detect_parser(commands)


def _add_train_detect_parser(commands: Any) -> None:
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
    detect.add_argument("--dataset", help="Dataset name, directory or dataset.json (required)")
    detect.add_argument("--output", type=Path, help="New run directory (or the resumed run directory)")
    detect.add_argument("--resume", type=Path, help="Continue a run from training_state.pt")
    detect.add_argument("--config", type=Path, help="Recipe YAML or JSON; defaults match the zsd-adapt recipe")
    detect.add_argument("--variant", choices=tuple(NATIVE_RESOLUTION), default="seg-nano")
    detect.add_argument(
        "--base-weights", type=Path, help="Local official RF-DETR Seg weights"
    )
    detect.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="Custom square input resolution (multiple of 12 for seg-nano, 24 for other variants)",
    )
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
    detect.add_argument("--federated-negatives", type=int)
    detect.add_argument("--max-logit-scale", type=float)
    detect.add_argument("--mixup-weight", type=float)
    detect.add_argument("--mixup-alpha", type=float)
    detect.add_argument("--no-multi-level", action="store_true", default=None, help="Pool only the deepest encoder map")
    detect.add_argument("--no-text-adapter", action="store_true", default=None, help="Disable the cached text adapter")
    detect.add_argument(
        "--no-template-weighting",
        action="store_true",
        default=None,
        help="Average templates instead of learning per-template weights",
    )
    detect.add_argument("--patience", type=int)
    detect.add_argument("--proto-weight", type=float, help="Reserved episodic loss weight; keep zero")
    detect.add_argument("--ways", type=int)
    detect.add_argument("--shots", type=int)
    detect.add_argument("--limit-samples", type=int)
    detect.add_argument("--limit-batches", type=int)
    detect.add_argument("--dry-run", action="store_true", help="Validate dataset metadata; no model download")
    add_artifact_arguments(detect)


def run_train(args: argparse.Namespace) -> int:
    """Run or dry-run ``omni train detect``.

    Args:
        args: Parsed ``omni train detect`` flags.

    Returns:
        ``0`` on success, otherwise ``1``.
    """
    try:
        if not args.dataset:
            raise ValueError("--dataset is required.")
        dataset = _detect_dataset(args)
        if args.dry_run:
            return _detect_dry_run(dataset, _detect_banner(args))
        recipe = _detect_recipe(args)
        output = resolve_run_output(args.output, args.resume)
        from omni.core.trainer import seed_all
        from omni.models.rfdetr import OmniRFDETR
        from omni.zero_shot.core.dataset import DetectionDataset
        from omni.zero_shot.core.text import build_text_bank
        from omni.zero_shot.training.train import train_zero_shot

        device, precision = resolve_device_precision(args.device, args.precision, purpose="zero-shot training")
        document, classes, train_rows, val_rows = _detect_inputs(dataset)
        base_classes = _base_classes(classes)
        seed_all(recipe.seed)
        model = OmniRFDETR(
            args.variant,
            weights=args.base_weights,
            device=device,
            resolution=args.resolution,
            prompts=True,
        )
        synonyms = classes.get("synonyms") if recipe.use_synonyms else None
        text = build_text_bank(
            base_classes,
            recipe.template,
            synonyms=synonyms,
            templates=recipe.templates,
            device=device,
        )
        root = dataset.parent
        source_category_ids = classes.get("source_category_ids")
        train_data = DetectionDataset(
            train_rows,
            base_classes,
            resolution=model.config.resolution,
            means=model.means,
            stds=model.stds,
            root=root,
            augment=True,
            source_category_ids=source_category_ids,
        )
        val_data = DetectionDataset(
            val_rows,
            base_classes,
            resolution=model.config.resolution,
            means=model.means,
            stds=model.stds,
            root=root,
            source_category_ids=source_category_ids,
        )
        val_ann_rel = document.get("annotation_coverage", {}).get("annotation_assets", {}).get("valid")
        lvis_val_annotations = (root / val_ann_rel) if isinstance(val_ann_rel, str) else None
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
            lvis_val_annotations=lvis_val_annotations,
            source_category_ids=source_category_ids,
            **artifact_options(args),
        )
        print(f"Best base-val mAP50 {result['best_val_map50']:.4f} at epoch {result['best_epoch'] + 1}.")
        print(f"Checkpoint: {best_head_path(output)}")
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
    from omni.zero_shot.training.recipe import ZeroShotRecipe, load_recipe

    recipe = load_recipe(args.config) if args.config else ZeroShotRecipe()
    return replace(recipe, **_detect_overrides(args))


def _detect_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Return the recipe fields supplied explicitly on the command line.

    Args:
        args: Parsed flags; a value of ``None`` means the flag was omitted.

    Returns:
        Recipe field names mapped to the values the user supplied.
    """
    overrides = {
        name: getattr(args, name)
        for name in _DETECT_RECIPE_FLAGS
        if getattr(args, name) is not None
    }
    for flag, field in (
        ("no_multi_level", "multi_level"),
        ("no_text_adapter", "text_adapter"),
        ("no_template_weighting", "template_weighting"),
    ):
        if getattr(args, flag, None):
            overrides[field] = False
    if "template" in overrides:
        overrides["templates"] = (overrides["template"],)
    return overrides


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


def _detect_inputs(dataset: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the dataset document, class split and base partition.

    Args:
        dataset: Resolved ``dataset.json``.

    Returns:
        The parsed document, the parsed class split and the base rows in file order.
    """
    document = json.loads(dataset.read_text())
    partitions = validate_published_splits(dataset, document)
    classes = read_published_classes(dataset, document)
    return document, classes, partitions["train"], partitions["valid"]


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
    document, classes, train_rows, val_rows = _detect_inputs(dataset)
    base_classes = _base_classes(classes)
    batch = int(banner["batch_size"]) * int(banner["accumulation"])
    print(f"dataset={_detect_name(dataset, document)} protocol={document.get('protocol')}")
    print(f"base: images={len(train_rows) + len(val_rows)} classes={len(base_classes)}")
    print(f"published split: train={len(train_rows)} valid={len(val_rows)}")
    print(
        f"recipe: template={banner['template']!r} epochs={banner['epochs']} "
        f"batch={banner['batch_size']} accumulation={banner['accumulation']} "
        f"effective_batch={batch}"
    )
    print("Dry run complete: dataset metadata verified; no model import and no output writes.")
    return 0


def _detect_banner(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve the recipe values the dry run prints without importing torch.

    ``omni.zero_shot.training.recipe`` imports torch, so the dry run merges the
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
    from omni.core.storage import sha256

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
        "resolution": getattr(args, "resolution", None),
        "base_weights": str(args.base_weights) if args.base_weights is not None else None,
    }




def add_eval_parser(commands: Any) -> None:
    """Register ``omni eval detect`` and its flags.

    Args:
        commands: Subparser group that owns the ``eval`` commands.
    """
    _add_eval_detect_parser(commands)


def _add_eval_detect_parser(commands: Any) -> None:
    """Register ``omni eval detect`` and its flags.

    Args:
        commands: Subparser group that owns the ``eval`` commands.
    """
    detect = commands.add_parser(
        "detect", help="Zero-shot, few-shot or standard open-vocabulary detection"
    )
    detect.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("OMNI_DATA_HOME", "~/.cache/omni-rfdetr/data")),
        help="Data root used to resolve a bare --dataset name",
    )
    detect.add_argument("--dataset", type=Path, required=True, help="Dataset name, directory or dataset.json")
    detect.add_argument(
        "--checkpoint", type=Path, required=True, help="Trained zero-shot detection-head checkpoint"
    )
    detect.add_argument(
        "--output", type=Path, required=True, help="New output directory; never overwrite existing runs"
    )
    detect.add_argument("--mode", choices=("zsd", "fsod", "standard"), default="zsd")
    detect.add_argument("--variant", choices=tuple(NATIVE_RESOLUTION), default="seg-nano")
    detect.add_argument(
        "--base-weights", type=Path, help="Local official RF-DETR Seg weights (otherwise upstream default)"
    )
    detect.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="Model square input resolution; defaults to the variant native resolution and must match the checkpoint",
    )
    detect.add_argument("--device", default="auto")
    detect.add_argument("--precision", choices=("fp32", "auto", "fp16", "bf16"), default="auto")
    detect.add_argument("--template", default=None, help="Override checkpoint text template containing {class}")
    detect.add_argument("--generalized", action="store_true", help="Add the base plus novel bank for --mode zsd")
    detect.add_argument("--base-bias", type=float, default=0.0, help="Calibration offset added to base classes in GZSD")
    detect.add_argument("--alpha", type=float, default=0.5, help="Text weight when blending text and visual scores")
    detect.add_argument("--shots", nargs="+", type=int, help="Few-shot counts to report as one curve")
    detect.add_argument("--support-aggregate", choices=("per_image", "per_box"), default="per_image")
    detect.add_argument(
        "--visual-space",
        choices=("siglip2", "raw"),
        default=None,
        help="Embedding space for FSOD visual prototypes (FSOD only)",
    )
    detect.add_argument(
        "--threshold",
        type=float,
        default=0.001,
        help="Minimum calibrated probability (or cosine score when uncalibrated)",
    )
    detect.add_argument("--nms-iou", type=float, default=0.5)
    detect.add_argument("--top-k", type=int, default=100, help="Detection cap (LVIS ZSD always uses 300)")
    detect.add_argument("--previews", type=int, default=24, help="Detection preview panels; zero disables")
    detect.add_argument("--limit-samples", type=int)
    detect.add_argument("--dry-run", action="store_true", help="Validate dataset paths; no model or output writes")


def run_eval(args: argparse.Namespace) -> int:
    """Dispatch ``omni eval detect`` to the zero-shot evaluator.

    Args:
        args: Parsed ``omni eval detect`` flags.

    Returns:
        ``0`` when every requested benchmark completed, otherwise ``1``.
    """
    try:
        config = _detect_config(args)
    except ValueError as error:
        print(f"Zero-shot evaluation error: {error}", file=sys.stderr)
        return 1
    return _run_eval_detect(config)


def _detect_config(args: argparse.Namespace) -> ZeroShotEvalConfig:
    """Freeze the parsed ``omni eval detect`` flags into a config.

    Args:
        args: Namespace produced by ``_add_eval_detect_parser``.

    Returns:
        The config handed to ``omni.zero_shot.eval.eval.evaluate_detection``; no path
        is resolved here.

    Raises:
        ValueError: If a flag is set outside the mode it applies to.
    """
    if args.visual_space is not None and args.mode != "fsod":
        raise ValueError("--visual-space only applies to --mode fsod.")
    if args.base_bias != 0.0 and not args.generalized:
        raise ValueError("--base-bias requires --generalized.")
    return ZeroShotEvalConfig(
        root=args.root,
        dataset=args.dataset,
        checkpoint=args.checkpoint,
        output=args.output,
        mode=args.mode,
        variant=args.variant,
        base_weights=args.base_weights,
        resolution=args.resolution,
        device=args.device,
        precision=args.precision,
        template=args.template,
        generalized=args.generalized,
        base_bias=args.base_bias,
        alpha=args.alpha,
        shots=tuple(args.shots) if args.shots is not None else None,
        support_aggregate=args.support_aggregate,
        visual_space=args.visual_space or "siglip2",
        threshold=args.threshold,
        nms_iou=args.nms_iou,
        top_k=args.top_k,
        previews=args.previews,
        limit_samples=args.limit_samples,
        dry_run=args.dry_run,
    )


def _run_eval_detect(config: ZeroShotEvalConfig) -> int:
    """Dispatch ``omni eval detect`` to the zero-shot evaluator.

    Args:
        config: Frozen ``omni eval detect`` flags.

    Returns:
        ``0`` when every requested benchmark completed, otherwise ``1``.
    """
    from omni.zero_shot.eval.eval import evaluate_detection

    return evaluate_detection(config)
