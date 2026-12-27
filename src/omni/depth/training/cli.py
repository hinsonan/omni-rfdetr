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
import shutil
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omni.core.artifacts import best_head_path
from omni.core.cli import add_artifact_arguments, artifact_options
from omni.core.paths import resolve_run_output
from omni.core.runtime import NATIVE_RESOLUTION
from omni.depth.training.collection import collection_path
from omni.depth.training.recipe import DepthRecipe

if TYPE_CHECKING:
    import torch

_DISK_RESERVE_BYTES = 5 * 1024**3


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
    depth.add_argument("--images", type=Path, help="Directory of images to train on; DA3 labels them into --cache")
    depth.add_argument(
        "--cache",
        type=Path,
        help="Teacher cache directory; defaults to the sibling <images>.cache",
    )
    depth.add_argument(
        "--split",
        type=Path,
        help="Read a written split directory (train.txt/val.txt/manifest.json); indexed only when it is <cache>/splits",
    )
    depth.add_argument("--holdout", type=Path, help="Newline-separated validation paths, relative to --images")
    depth.add_argument(
        "--holdout-fraction", type=float, default=None, help="Fraction held out when no --holdout is given"
    )
    depth.add_argument("--strict-split", action="store_true", help="Refuse identical byte sizes across train and val")
    depth.add_argument(
        "--rescan",
        action="store_true",
        help="Bypass saved splits and resume rows, walk the directory and rewrite <cache>/splits",
    )
    depth.add_argument(
        "--verify-bytes", action="store_true", help="Restat images on startup and verify teacher-cache source digests"
    )
    depth.add_argument(
        "--depth-adapters",
        action="store_true",
        help="Add depth-only per-stage adapters between the frozen encoder and the DPT decoder",
    )
    depth.add_argument(
        "--depth-attention",
        type=int,
        default=0,
        help="Depth-only scene-attention blocks over the deepest encoder stage",
    )
    depth.add_argument(
        "--depth-rgb-refiner",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add the depth-only RGB/Sobel residual refiner before the DPT output layer",
    )
    depth.add_argument(
        "--depth-rgb-pyramid",
        type=int,
        default=4,
        help="Finest RGB side-pyramid neck levels to augment (0 disables; at most 4)",
    )
    depth.add_argument(
        "--depth-attention-dim",
        type=int,
        default=None,
        help="Internal width of scene-attention tokens; defaults to the 384-channel stage width",
    )
    depth.add_argument(
        "--depth-attention-rope",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use zero-parameter 2D rotary positions in scene attention",
    )
    depth.add_argument(
        "--depth-cross-stage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mix all four encoder stages into the deepest stage with a zero-init residual",
    )
    depth.add_argument(
        "--depth-film",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply zero-initialized global-token FiLM modulation to fused DPT maps",
    )
    depth.add_argument(
        "--depth-encoder-adapters",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add depth-only LoRA/residual deltas over the frozen encoder on a separate side stream",
    )
    depth.add_argument(
        "--depth-encoder-lora-rank",
        type=int,
        default=16,
        help="Rank of depth-only encoder q/k/v/o and MLP low-rank deltas",
    )
    depth.add_argument(
        "--depth-encoder-adapter-rank",
        type=int,
        default=32,
        help="Rank of depth-only encoder residual input bottlenecks",
    )
    depth.add_argument(
        "--depth-encoder-residual-adapters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include residual bottleneck adapters before encoder attention and MLP",
    )
    depth.add_argument(
        "--depth-encoder-layers",
        default=None,
        help="Comma-separated encoder block indices to adapt; defaults to every block",
    )
    depth.add_argument(
        "--depth-encoder-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use activation checkpointing on adapted encoder side-stream blocks",
    )
    depth.add_argument(
        "--teacher-device", default=None, help="CUDA device for the DA3 teacher; defaults to the training device"
    )
    depth.add_argument(
        "--teacher-precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto",
        help="Precision for the in-loop teacher",
    )
    depth.add_argument(
        "--teacher-resolution", type=int, default=504,
        help="Maximum teacher input side, ceiled to a multiple of 14",
    )
    depth.add_argument(
        "--allow-benchmark-path", action="store_true",
        help="Permit an image directory that looks like a pinned benchmark bundle",
    )
    depth.add_argument(
        "--stratify-by-dir", action="store_true",
        help="Draw the validation split within each top-level image directory",
    )
    depth.add_argument(
        "--selection-metric", choices=("val_loss", "val_abs_rel", "val_delta1", "val_abs_rel_macro"), default=None,
        help="Metric that picks the best epoch; defaults to the recipe value",
    )
    depth.add_argument(
        "--allow-low-disk", action="store_true",
        help="Start a cold fill even when the teacher cache may not fit on its volume",
    )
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
        if args.images is not None:
            return _run_images(args, recipe)
        if args.collection is None:
            raise ValueError("Training requires --collection or --images.")
        output = resolve_run_output(args.output, args.resume)
        from omni.core.trainer import seed_all
        from omni.depth.training.build import build_datasets
        from omni.depth.training.train import train_depth
        from omni.models.rfdetr import OmniRFDETR

        device, precision = _device_precision(args)
        # Seed before construction so `--random-head` initialization is reproducible.
        seed_all(recipe.seed)
        collection = collection_path(args.collection, args.root)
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
        adapters, attention = _depth_layout(args)
        options = _head_options(args)
        options["depth_adapters"], options["depth_attention"] = adapters, attention
        model = OmniRFDETR(
            args.variant,
            weights=args.base_weights,
            device=device,
            depth=True,
            depth_pretrained=not args.random_head,
            **options,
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
            provenance=_provenance(collection, args.variant, options),
            depth_pretrained=not args.random_head,
            **artifact_options(args),
        )
        print(f"Best collection-val loss {result['best_loss']:.5f} at epoch {result['best_epoch'] + 1}.")
        print(f"Checkpoint: {best_head_path(output)}")
        return 0
    except (ValueError, OSError, KeyError, RuntimeError, FileNotFoundError, ImportError) as error:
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
        "selection_metric": args.selection_metric,
    }
    payload = recipe.to_dict()
    payload.update({key: value for key, value in overrides.items() if value is not None})
    if getattr(args, "random_head", False):
        payload["adapt_only_epochs"] = 0
        payload["lr_preserve"] = payload["lr"]
    return DepthRecipe.from_dict(payload)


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


def _head_options(args: argparse.Namespace) -> dict[str, Any]:
    """Collect the model constructor's depth-head layout options from parsed flags.

    Args:
        args: Parsed ``omni train depth`` flags; missing optional flags use defaults.

    Returns:
        Keyword arguments for :class:`omni.models.rfdetr.OmniRFDETR`'s depth head.
    """
    attention_dim = getattr(args, "depth_attention_dim", None)
    pyramid = int(getattr(args, "depth_rgb_pyramid", 4))
    attention = int(getattr(args, "depth_attention", 0))
    if not 0 <= pyramid <= 4:
        raise ValueError("--depth-rgb-pyramid must be between 0 and 4.")
    if attention < 0:
        raise ValueError("--depth-attention must be zero or positive.")
    if attention_dim is not None and int(attention_dim) <= 0:
        raise ValueError("--depth-attention-dim must be positive.")
    lora_rank = int(getattr(args, "depth_encoder_lora_rank", 16))
    adapter_rank = int(getattr(args, "depth_encoder_adapter_rank", 32))
    if lora_rank < 1 or adapter_rank < 1:
        raise ValueError("--depth-encoder-lora-rank and --depth-encoder-adapter-rank must be positive.")
    return {
        "depth_adapters": bool(getattr(args, "depth_adapters", False)),
        "depth_attention": attention,
        "depth_rgb_refiner": bool(getattr(args, "depth_rgb_refiner", True)),
        "depth_rgb_pyramid": pyramid,
        "depth_attention_dim": None if attention_dim is None else int(attention_dim),
        "depth_attention_rope": bool(getattr(args, "depth_attention_rope", True)),
        "depth_cross_stage": bool(getattr(args, "depth_cross_stage", True)),
        "depth_film": bool(getattr(args, "depth_film", True)),
        "depth_encoder_adapters": bool(getattr(args, "depth_encoder_adapters", False)),
        "depth_encoder_lora_rank": lora_rank,
        "depth_encoder_adapter_rank": adapter_rank,
        "depth_encoder_residual_adapters": bool(getattr(args, "depth_encoder_residual_adapters", True)),
        "depth_encoder_layers": _parse_encoder_layers(getattr(args, "depth_encoder_layers", None)),
        "depth_encoder_checkpointing": bool(getattr(args, "depth_encoder_checkpointing", False)),
    }


def _parse_encoder_layers(value: str | None) -> list[int] | None:
    """Parse the comma-separated encoder layer selection flag.

    Args:
        value: Raw flag string, or ``None`` to adapt every block.

    Returns:
        The selected block indices in input order, or ``None`` when omitted.

    Raises:
        ValueError: If the list is malformed, negative or contains duplicates.
    """
    if value is None:
        return None
    parts = [part.strip() for part in str(value).split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("--depth-encoder-layers must be a nonempty comma-separated list of block indices.")
    try:
        layers = [int(part) for part in parts]
    except ValueError as error:
        raise ValueError("--depth-encoder-layers must contain integers.") from error
    if any(layer < 0 for layer in layers):
        raise ValueError("--depth-encoder-layers indices must be nonnegative.")
    if len(set(layers)) != len(layers):
        raise ValueError("--depth-encoder-layers indices must be unique.")
    return sorted(layers)


def _depth_layout(args: argparse.Namespace) -> tuple[bool, int]:
    """Resolve the depth-only layers, requiring a resumed run's saved head to match.

    Args:
        args: Parsed flags carrying ``--resume`` and the depth-head layout options.

    Returns:
        ``(adapters, attention_blocks)`` for the model about to be built.

    Raises:
        ValueError: If the resumed head was built with another layout; architecture is
            part of a run's optimizer state, so it cannot change mid-run.
    """
    requested = _head_options(args)
    adapters = bool(requested["depth_adapters"])
    attention = int(requested["depth_attention"])
    if args.resume is None:
        return adapters, attention
    from omni.core.run_state import load_training_state, resume_state_path
    from omni.depth.core.checkpoint import head_architecture

    path = resume_state_path(args.resume)
    if not path.is_file():
        return adapters, attention
    payload = load_training_state(path)
    declared = payload.get("architecture")
    stored = dict(declared) if isinstance(declared, dict) else head_architecture(payload.get("head", {}))
    requested_dim = 384 if requested["depth_attention_dim"] is None else int(requested["depth_attention_dim"])
    mismatches = []
    if bool(stored.get("adapters", False)) != adapters:
        mismatches.append(f"adapters={stored.get('adapters', False)}")
    if int(stored.get("attention_blocks", 0)) != attention:
        mismatches.append(f"attention_blocks={stored.get('attention_blocks', 0)}")
    if attention and int(stored.get("attention_dim", 0)) != int(requested_dim):
        mismatches.append(f"attention_dim={stored.get('attention_dim', 0)}")
    if attention and "attention_use_rope" in stored:
        if bool(stored.get("attention_use_rope")) != requested["depth_attention_rope"]:
            mismatches.append(f"attention_use_rope={stored.get('attention_use_rope')}")
    if bool(stored.get("rgb_refiner", False)) != requested["depth_rgb_refiner"]:
        mismatches.append(f"rgb_refiner={stored.get('rgb_refiner', False)}")
    if int(stored.get("rgb_pyramid_levels", 0)) != requested["depth_rgb_pyramid"]:
        mismatches.append(f"rgb_pyramid_levels={stored.get('rgb_pyramid_levels', 0)}")
    if bool(stored.get("cross_stage", False)) != requested["depth_cross_stage"]:
        mismatches.append(f"cross_stage={stored.get('cross_stage', False)}")
    if bool(stored.get("film", False)) != requested["depth_film"]:
        mismatches.append(f"film={stored.get('film', False)}")
    mismatches.extend(_encoder_layout_mismatches(stored.get("encoder_adapters"), requested))
    if mismatches:
        raise ValueError(
            f"The resumed run's head has {', '.join(mismatches)}; pass matching depth-head flags, "
            "or start a fresh --output to change the depth head."
        )
    return adapters, attention


def _encoder_layout_mismatches(stored: Any, requested: dict[str, Any]) -> list[str]:
    """Compare saved encoder-adapter metadata with the requested CLI layout.

    Args:
        stored: Saved ``encoder_adapters`` architecture entry, or ``None``.
        requested: Resolved head options from ``_head_options``.

    Returns:
        Human-readable mismatch descriptions; empty when layouts agree.
    """
    if not requested["depth_encoder_adapters"]:
        return [] if stored is None else ["encoder_adapters=present"]
    if not isinstance(stored, dict):
        return ["encoder_adapters=absent"]
    mismatches: list[str] = []
    for key in ("lora_rank", "adapter_rank"):
        requested_value = int(requested[f"depth_encoder_{key}"])
        stored_value = int(stored.get(key, -1))
        if stored_value != requested_value:
            mismatches.append(f"encoder_adapters.{key}={stored.get(key)}")
    if bool(stored.get("residual_adapters", True)) != requested["depth_encoder_residual_adapters"]:
        mismatches.append(f"encoder_adapters.residual_adapters={stored.get('residual_adapters')}")
    stored_layers = sorted(int(index) for index in stored.get("layers", []))
    requested_layers = requested["depth_encoder_layers"]
    if requested_layers is None:
        stored_blocks = stored.get("blocks")
        blocks = int(stored_blocks) if isinstance(stored_blocks, int) and stored_blocks > 0 else 12
        expected_layers = list(range(blocks))
    else:
        expected_layers = sorted(int(index) for index in requested_layers)
    if stored_layers != expected_layers:
        mismatches.append(f"encoder_adapters.layers={stored_layers}")
    return mismatches


def _provenance(
    collection: Path, variant: str, head: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Collect the identity recorded with a run.

    Args:
        collection: Resolved ``collection.json`` to read the index names from.
        variant: Native-resolution variant being trained.
        head: Resolved depth-head layout options recorded for auditability.

    Returns:
        Collection path, counts and index names, the corpora and terms the labels
        came from, plus variant, head layout and runtime versions.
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
        "head": head or {},
        "python": platform.python_version(),
        "torch": str(torch.__version__),
    }


def _run_images(args: argparse.Namespace, recipe: DepthRecipe) -> int:
    """Train on a directory of images, filling the teacher cache on the first pass.

    Every flag is validated before the first write, so a bad device or an impossible
    resolution cannot leave a half-built cache behind.

    Args:
        args: Parsed flags carrying ``--images``, ``--cache`` and the teacher options.
        recipe: The resolved depth recipe.

    Returns:
        Process exit code.
    """
    if args.collection is not None:
        raise ValueError("Use either --collection or --images, not both.")
    _validate_image_args(args)
    output = resolve_run_output(args.output, args.resume)
    from omni.core.trainer import seed_all
    from omni.data.depth.label_config import CODE_REVISION, MODEL_REVISION
    from omni.data.depth.splits import SPLIT_SNAPSHOT, write_split_snapshot
    from omni.data.depth.teacher_cache import CacheSpec, record_index
    from omni.depth.training.fill import attach_teacher, make_teacher_factory
    from omni.depth.training.imgdir import build_imgdir_datasets
    from omni.depth.training.train import train_depth
    from omni.models.rfdetr import OmniRFDETR

    device, precision = _device_precision(args)
    teacher_device = _device_or_none(args.teacher_device)
    teacher_precision = _teacher_precision(args, teacher_device or device)
    adapters, attention = _depth_layout(args)
    options = _head_options(args)
    options["depth_adapters"], options["depth_attention"] = adapters, attention
    seed_all(recipe.seed)
    root = args.images.resolve()
    if not root.is_dir():
        raise ValueError(f"--images is not a directory: {root}")
    cache = _cache_path(args, root)
    spec = CacheSpec(
        root=root,
        cache=cache,
        teacher_revision=MODEL_REVISION,
        code_revision=CODE_REVISION,
        teacher_precision=teacher_precision,
        sky_threshold=0.3,
        preprocess=f"da3-upper-bound-{args.teacher_resolution}",
        verify_bytes=bool(args.verify_bytes),
        root_is_resolved=True,
    )
    rows, split_binding, rows_source = _image_rows_for_run(args, root, cache, recipe.seed, output)
    provenance = _images_provenance(args, root, cache, rows, spec, split_binding["digests"], options)
    _preflight_disk(cache, rows, args)
    size = NATIVE_RESOLUTION[args.variant]
    record_index(cache, spec)
    train_data, val_data = build_imgdir_datasets(
        rows,
        spec,
        image_size=size,
        recipe=recipe,
        check_source_stat=rows_source != "scan",
        refresh_source_stat=rows_source == "index",
    )
    factory = make_teacher_factory(device, teacher_device, teacher_precision)
    attach_teacher(train_data, factory)
    attach_teacher(val_data, factory)
    _preflight_vram(device, args, rows, spec, teacher_device)
    model = OmniRFDETR(
        args.variant,
        weights=args.base_weights,
        device=device,
        depth=True,
        depth_pretrained=not args.random_head,
        **options,
    )
    save_snapshot = None if rows_source != "scan" else partial(
        write_split_snapshot, output / SPLIT_SNAPSHOT, split_binding, rows, provenance["images"]["stat_sha256"]
    )
    try:
        result = train_depth(
            model,
            train_data,
            val_data,
            recipe,
            output,
            device=device,
            precision=precision,
            resume=args.resume,
            provenance=provenance,
            depth_pretrained=not args.random_head,
            on_run_ready=save_snapshot,
            **artifact_options(args),
        )
        _write_cache_stats(output, train_data, cache, result)
    finally:
        train_data.close()
        val_data.close()
    print(f"Best validation loss {result['best_loss']:.5f} at epoch {result['best_epoch'] + 1}.")
    print(f"Checkpoint: {best_head_path(output)}")
    if train_data.failures:
        print(f"{len(train_data.failures)} images could not be labelled; records in {cache / 'sessions'}.")
    return 0


def _validate_image_args(args: argparse.Namespace) -> None:
    """Reject flag combinations that would otherwise be silently ignored.

    Args:
        args: Parsed flags.

    Raises:
        ValueError: If a device, resolution or split flag is unusable.
    """
    if args.split is not None and not args.rescan and (args.holdout is not None or args.holdout_fraction is not None):
        raise ValueError("--split already carries both lists; drop --holdout/--holdout-fraction.")
    if args.teacher_resolution < 14:
        raise ValueError("--teacher-resolution must be at least 14 (the DA3 patch size).")
    if args.teacher_device:
        name = str(args.teacher_device).strip()
        if not (name == "cuda" or (name.startswith("cuda:") and name[5:].isdigit())):
            raise ValueError("--teacher-device must name a CUDA device; there is no CPU teacher path.")
    if str(args.device) == "cpu":
        raise ValueError("Depth training with --images needs a CUDA device for the in-loop teacher.")


def _write_cache_stats(output: Path, train_data: Any, cache: Path, result: Any) -> None:
    """Record what the fill did, and the per-image failures, beside the run.

    Args:
        output: Run directory.
        train_data: Training dataset holding the failure list and shared counters.
        cache: Cache directory that receives the session log.
        result: Value returned by ``train_depth``.
    """
    payload = {
        "cache": str(cache),
        "fill": dict(getattr(train_data, "fill_stats", {})),
        "failures": len(getattr(train_data, "failures", [])),
        "best_loss": result.get("best_loss"),
        "best_epoch": result.get("best_epoch"),
    }
    (output / "cache-stats.json").write_text(json.dumps(payload, indent=2) + "\n")
    failures = getattr(train_data, "failures", [])
    if not failures:
        return
    sessions = cache / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    with (sessions / f"{output.name}.jsonl").open("w", encoding="utf-8") as stream:
        for failure in failures:
            stream.write(json.dumps(failure) + "\n")


def _images_provenance(
    args: argparse.Namespace,
    root: Path,
    cache: Path,
    rows: list[dict[str, Any]],
    spec: Any,
    split_digests: dict[str, str],
    head: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe a directory run well enough to reproduce its split and cache.

    Args:
        args: Parsed flags.
        root: Resolved image directory.
        cache: Resolved cache directory.
        rows: Scanned rows for both splits.
        spec: Cache identity used for this run.
        split_digests: Digests verified against the active split files.
        head: Resolved depth-head layout options recorded for auditability.

    Returns:
        A provenance mapping that ``run_identity`` digests on resume.
    """
    import torch

    from omni.data.depth.splits import image_stat_digest

    return {
        "images": {
            "root": str(root),
            "cache": str(cache),
            "counts": {
                "train": sum(1 for row in rows if row["partition"] == "train"),
                "valid": sum(1 for row in rows if row["partition"] == "valid"),
            },
            "train_txt_sha256": split_digests["train_txt_sha256"],
            "val_txt_sha256": split_digests["val_txt_sha256"],
            "stat_sha256": image_stat_digest(rows),
            "teacher": {
                "revision": spec.teacher_revision,
                "code_revision": spec.code_revision,
                "precision": spec.teacher_precision,
                "preprocess": spec.preprocess,
                "sky_threshold": spec.sky_threshold,
            },
        },
        "variant": args.variant,
        "head": head or {},
        "python": platform.python_version(),
        "torch": str(torch.__version__),
    }


def _image_rows_for_run(
    args: argparse.Namespace, root: Path, cache: Path, seed: int, output: Path
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Load reusable rows or take the usual scan/explicit split path.

    Returns:
        ``(rows, binding, source)`` where ``source`` is ``"snapshot"`` for the run-local
        rows, ``"index"`` for a saved stat index, or ``"scan"`` for a fresh stat or scan.
    """
    from omni.data.depth.image_source import read_split_index
    from omni.data.depth.splits import SPLIT_SNAPSHOT, load_split_snapshot

    explicit = args.split is not None and not args.rescan
    split = (args.split if explicit else cache / "splits").expanduser().resolve()
    snapshot = output / SPLIT_SNAPSHOT
    binding = {"root": str(root), "split": str(split), "selection": _split_selection(args, seed, explicit)}
    if args.resume is not None and not args.rescan and not args.verify_bytes and snapshot.is_file():
        try:
            paths, digests = read_split_index(split, root, verbatim=not explicit)
        except (OSError, ValueError):
            pass  # A generated split can be rebuilt; an explicit split is validated again below.
        else:
            rows = load_split_snapshot(snapshot, paths, {**binding, "digests": digests})
            if rows is not None:
                print(f"Reusing saved split rows from {snapshot}.", flush=True)
                return rows, {**binding, "digests": digests}, "snapshot"
    rows, source, listed, listed_digests = _rows_for(args, root, cache, seed, publish=True)
    if listed is None or listed_digests is None:
        listed, listed_digests = read_split_index(split, root, verbatim=not explicit)
        if listed != [(row["sample_id"], row["partition"]) for row in rows]:
            raise ValueError(f"Split lists in {split} changed while reading image rows; retry the command.")
    return rows, {**binding, "digests": listed_digests}, source


def _split_selection(args: argparse.Namespace, seed: int, explicit: bool) -> dict[str, Any]:
    """Record the inputs to an implicit split so an option change forces a scan."""
    from omni.core.storage import sha256

    if explicit:
        return {"explicit": True}
    holdout = args.holdout.expanduser().resolve() if args.holdout is not None else None
    return {
        "seed": seed,
        "holdout": str(holdout) if holdout is not None else None,
        "holdout_sha256": sha256(holdout) if holdout is not None else None,
        "holdout_fraction": 0.05 if args.holdout_fraction is None else args.holdout_fraction,
        "stratify_by_dir": bool(args.stratify_by_dir),
        "strict_split": bool(args.strict_split),
        "allow_benchmark_path": bool(args.allow_benchmark_path),
    }


def _cached_split_matches(args: argparse.Namespace, root: Path, cache: Path, seed: int) -> bool:
    """Tell whether the cache's own split was drawn from the image root and options now given.

    Args:
        args: Parsed flags carrying ``--holdout``, ``--holdout-fraction`` and ``--stratify-by-dir``.
        root: Resolved image directory.
        cache: Resolved cache directory.
        seed: Recipe seed.

    Returns:
        ``True`` only when the manifest records the same root, seed, holdout, fraction and
        stratification, and the holdout file's digest is unchanged.
    """
    from omni.core.storage import sha256

    try:
        manifest = json.loads((cache / "splits" / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(manifest, dict):
        return False
    holdout = args.holdout.expanduser().resolve() if args.holdout is not None else None
    expected = {
        "kind": "omni-image-split",
        "image_root": str(root),
        "seed": seed,
        "holdout_fraction": 0.05 if args.holdout_fraction is None else args.holdout_fraction,
        "holdout_file": str(holdout) if holdout is not None else None,
        "stratify_by_dir": bool(args.stratify_by_dir),
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        return False
    if holdout is None:
        return True
    try:
        return manifest.get("holdout_sha256") == sha256(holdout)
    except OSError:
        return False


def _rows_for(
    args: argparse.Namespace, root: Path, cache: Path, seed: int, *, publish: bool
) -> tuple[list[dict[str, Any]], str, list[tuple[str, str]] | None, dict[str, str] | None]:
    """Load the split, reusing the written split unless a rescan was requested.

    The cache's own split is reused when its manifest matches the options now given;
    a new image is then not picked up until ``--rescan``. A stale or unreadable
    generated split is rebuilt by a scan.

    Args:
        args: Parsed flags carrying ``--split``, ``--holdout`` and ``--rescan``.
        root: Resolved image directory.
        cache: Resolved cache directory.
        seed: Recipe seed.
        publish: Whether the broader run may write split artifacts. A dry run
            passes ``False`` so it stays free of side effects.

    Returns:
        ``(rows, source, paths, digests)``: the index rows for both partitions; ``source``
        is ``"index"`` when a saved stat index supplied them and ``"scan"`` for a fresh
        scan or stat pass. ``paths`` and ``digests`` are the split's validated lists when
        they were read, otherwise ``None``.
    """
    from omni.data.depth.image_source import read_split_rows, scan_image_directory

    cache_split = (cache / "splits").resolve()
    use_index = not bool(args.verify_bytes)
    if args.split is not None and not args.rescan:
        split = Path(args.split).expanduser().resolve()
        rows, cached, paths, digests = read_split_rows(
            split,
            root,
            write_index=publish and split == cache_split,
            use_index=use_index,
        )
        return rows, "index" if cached else "scan", paths, digests
    if not args.rescan and _cached_split_matches(args, root, cache, seed):
        try:
            rows, cached, paths, digests = read_split_rows(
                cache_split, root, write_index=publish, use_index=use_index, verbatim=True
            )
        except (OSError, ValueError):
            pass  # A stale or incomplete generated split is rebuilt by the scan below.
        else:
            label = "Reusing split" if cached else "Reading split"
            print(f"{label} {cache_split} (pass --rescan to pick up new images).", flush=True)
            return rows, "index" if cached else "scan", paths, digests
    rows = scan_image_directory(
        root,
        holdout=args.holdout,
        holdout_fraction=0.05 if args.holdout_fraction is None else args.holdout_fraction,
        seed=seed,
        split_out=cache / "splits" if publish else None,
        allow_benchmark_path=bool(args.allow_benchmark_path),
        strict_split=bool(args.strict_split),
        stratify_by_dir=bool(args.stratify_by_dir),
    )
    return rows, "scan", None, None


def _cache_path(args: argparse.Namespace, root: Path) -> Path:
    """Resolve the cache directory, defaulting to the sibling ``<images>.cache``.

    Args:
        args: Parsed flags carrying ``--cache``.
        root: Resolved image directory.

    Returns:
        The cache directory, created if absent.
    """
    cache = (args.cache or Path(f"{root}.cache")).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if not os.access(cache, os.W_OK):
        raise ValueError(f"Cache directory is not writable: {cache}. Pass --cache.")
    return cache


def _teacher_precision(args: argparse.Namespace, device: torch.device) -> str:
    """Resolve the teacher autocast precision for this device.

    Args:
        args: Parsed flags carrying ``--teacher-precision``.
        device: Resolved training device.

    Returns:
        ``bf16``, ``fp16`` or ``fp32``.
    """
    choice = getattr(args, "teacher_precision", "auto")
    if choice != "auto":
        return str(choice)
    if device.type != "cuda":
        return "fp32"
    import torch

    with torch.cuda.device(device):
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"


def _device_or_none(name: str | None) -> torch.device | None:
    """Turn an optional device string into a torch device.

    Args:
        name: Device string, or ``None``.

    Returns:
        The device, or ``None`` when the caller did not override it.
    """
    if not name:
        return None
    import torch

    device = torch.device(name)
    if device.type != "cuda":
        raise ValueError("--teacher-device must name a CUDA device; there is no CPU teacher path.")
    return device


def _preflight_disk(cache: Path, rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    """Refuse a cold fill whose remaining teacher cache would not fit on its volume.

    Args:
        cache: Teacher cache directory the fill writes into.
        rows: Scanned rows for both splits.
        args: Parsed flags carrying ``--teacher-resolution`` and ``--allow-low-disk``.

    Raises:
        ValueError: If the estimate exceeds the free space minus a 5 GB reserve and
            ``--allow-low-disk`` is not set.
    """
    estimated, free = _cache_budget(cache, rows, args.teacher_resolution)
    if estimated <= free - _DISK_RESERVE_BYTES or args.allow_low_disk:
        return
    raise ValueError(
        f"The teacher cache under {cache} needs about {estimated / 1024**3:.1f} GB more, but only "
        f"{free / 1024**3:.1f} GB is free on its volume (5 GB is kept in reserve). Free space, lower "
        "--teacher-resolution, point --cache at a larger volume, or pass --allow-low-disk to proceed anyway."
    )


def _cache_budget(cache: Path, rows: list[dict[str, Any]], teacher_resolution: int) -> tuple[int, int]:
    """Estimate the bytes still to write into the cache and the free space it would use.

    Args:
        cache: Teacher cache directory; it may not exist yet.
        rows: Scanned rows, one cache entry each.
        teacher_resolution: Teacher input side the entries are stored at.

    Returns:
        ``(estimated_bytes, free_bytes)``; free space is read from the nearest existing parent.
    """
    entries_root = cache / "entries"
    existing = sum(1 for _ in entries_root.rglob("*.npz")) if entries_root.is_dir() else 0
    estimated = _estimated_cache_bytes(max(0, len(rows) - existing), teacher_resolution)
    probe = cache
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return estimated, shutil.disk_usage(probe).free


def _estimated_cache_bytes(missing_count: int, teacher_resolution: int, storage_dtype: str = "float16") -> int:
    """Estimate the uncompressed ``.npz`` bytes for the entries that are still missing.

    Args:
        missing_count: Entries not yet written.
        teacher_resolution: Teacher input side in pixels.
        storage_dtype: ``float16`` or ``float32``, the stored map precision.

    Returns:
        Estimated bytes; ``0`` when nothing is missing.
    """
    from omni.data.depth.teacher_cache import estimate_entry_bytes

    return missing_count * estimate_entry_bytes(teacher_resolution, storage_dtype)


def _preflight_vram(
    device: torch.device,
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    spec: Any,
    teacher_device: torch.device | None,
) -> None:
    """Refuse a cold fill that cannot fit alongside the student on this card.

    Warmth is decided by comparing the number of entry files with the number of
    images, not by a sample, so a partly warm cache cannot slip through.

    Args:
        device: Resolved training device.
        args: Parsed flags carrying ``--variant``, ``--batch-size`` and the teacher options.
        rows: Scanned rows for both splits.
        spec: Cache identity.
        teacher_device: Resolved teacher device, or ``None`` when co-located.

    Raises:
        ValueError: If the free VRAM is below the estimate for this configuration.
    """
    if device.type != "cuda":
        return
    entries_root = spec.cache / "entries"
    existing = sum(1 for _ in entries_root.rglob("*.npz")) if entries_root.is_dir() else 0
    if existing >= len(rows):
        return
    import torch

    co_located = teacher_device is None or teacher_device == device
    free_mb = torch.cuda.mem_get_info(device)[0] // (1024 * 1024)
    needed = _vram_hint_mb(
        args.variant,
        batch_size=max(1, args.batch_size or 4),
        teacher_resolution=args.teacher_resolution,
        co_located=co_located,
    )
    if free_mb >= needed:
        return
    where = "co-located with the student" if co_located else "on its own device"
    raise ValueError(
        f"A cold fill for {args.variant} needs about {needed} MB free ({where}); "
        f"this device reports {free_mb} MB. Use --teacher-device cuda:1, a smaller "
        "--batch-size, a smaller --variant, or a larger GPU."
    )


def _vram_hint_mb(
    variant: str, *, batch_size: int, teacher_resolution: int, co_located: bool
) -> int:
    """Estimate VRAM for one configuration, in megabytes.

    The student term scales with batch size, the teacher term with the square of its
    resolution; both are planning numbers, replaced by measurement once a run reports
    ``peak_vram_*`` in ``cache-stats.json``.

    Args:
        variant: Seg variant name.
        batch_size: Micro-batch size.
        teacher_resolution: Requested teacher resolution.
        co_located: Whether the teacher shares the student's device.

    Returns:
        Estimated megabytes.
    """
    student = {
        "seg-nano": 7000,
        "seg-small": 10000,
        "seg-medium": 12000,
        "seg-large": 16000,
        "seg-xlarge": 24000,
        "seg-2xlarge": 36000,
    }.get(variant, 16000)
    student = int(student * max(1.0, batch_size / 4))
    teacher = 0 if not co_located else int(5000 * (teacher_resolution / 504) ** 1.5)
    return student + teacher


def _dry_run_image_path(args: argparse.Namespace, recipe: DepthRecipe) -> int:
    """Report the split and cache coverage for an image directory without torch.

    Nothing is written: the scan runs with ``publish=False`` so the split lists are
    computed and reported but not stored.

    Args:
        args: Parsed flags carrying ``--images`` and the split options.
        recipe: The recipe a real run would use.

    Returns:
        ``0`` once the split is valid.
    """
    from omni.data.depth import teacher_cache
    from omni.data.depth.label_config import CODE_REVISION, MODEL_REVISION

    _validate_image_args(args)
    root = args.images.resolve()
    cache = (args.cache or Path(f"{root}.cache")).resolve()
    rows, source, _paths, _digests = _rows_for(args, root, cache, recipe.seed, publish=False)
    train = sum(1 for row in rows if row["partition"] == "train")
    valid = sum(1 for row in rows if row["partition"] == "valid")
    spec = teacher_cache.CacheSpec(
        root=root,
        cache=cache,
        teacher_revision=MODEL_REVISION,
        code_revision=CODE_REVISION,
        teacher_precision=args.teacher_precision if args.teacher_precision != "auto" else "bf16",
        sky_threshold=0.3,
        preprocess=f"da3-upper-bound-{args.teacher_resolution}",
        verify_bytes=bool(args.verify_bytes),
    )
    print(f"recipe={recipe.name} variant={args.variant} native={NATIVE_RESOLUTION[args.variant]}")
    print(f"images={root} train={train} val={valid} cache={cache}")
    _print_rows_source(args, cache, source)
    print(
        f"space={recipe.space} effective_batch={recipe.effective_batch_size} "
        f"epochs={recipe.epochs} selection={recipe.selection_metric}"
    )
    covered = teacher_cache.coverage(rows, spec)
    share = 0.0 if not covered["total"] else 100.0 * covered["present"] / covered["total"]
    print(f"cache_coverage={covered['present']}/{covered['total']} ({share:.1f}%)")
    estimated, free = _cache_budget(cache, rows, args.teacher_resolution)
    print(f"estimated_cache_gb={estimated / 1024**3:.1f} free_disk_gb={free / 1024**3:.1f}")
    print(f"split_would_be_written_to={cache / 'splits'}")
    print("No model was loaded and no checkpoint was written.")
    return 0


def _print_rows_source(args: argparse.Namespace, cache: Path, source: str) -> None:
    """Report whether a dry run reused saved split stats and how old they are.

    Args:
        args: Parsed flags carrying ``--split`` and ``--rescan``.
        cache: Resolved cache directory.
        source: ``"index"`` when the rows came from the split's saved stat index, otherwise ``"scan"``.
    """
    from datetime import datetime, timezone

    from omni.data.depth.splits import SPLIT_INDEX

    if source != "index":
        print("split_rows=fresh stat")
        return
    split = args.split if args.split is not None and not args.rescan else cache / "splits"
    index = Path(split).expanduser().resolve() / SPLIT_INDEX
    try:
        stamp = datetime.fromtimestamp(index.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except OSError:
        print(f"split_rows=index {index} (stats cached; pass --verify-bytes to re-stat images)")
        return
    print(
        f"split_rows=index {index} written {stamp} "
        "(stats cached; pass --verify-bytes to re-stat images)"
    )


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
    if args.collection is not None and args.images is not None:
        raise ValueError("Use either --collection or --images, not both.")
    if args.collection is None and args.images is None:
        raise ValueError("Dry-run requires --collection or --images.")
    if args.images is not None:
        return _dry_run_image_path(args, recipe)
    path = collection_path(args.collection, args.root)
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
