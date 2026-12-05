"""Prepare a depth dataset, auto-labeling its selections when asked.

``prepare_collection`` stays free of teacher imports; this module is the one
place that can chain label generation into dataset preparation. Every heavy
import (the teacher, torch) stays inside ``prepare_depth`` so the CLI help path
never loads model code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omni.core.paths import label_set_dir, resolve_label_set, resolve_selection
from omni.data.collection import CollectionConfig

if TYPE_CHECKING:
    from omni.data.label_config import LabelConfig


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register depth-only dataset and teacher options without importing models."""
    parser.add_argument("--train-selection", required=True)
    validation = parser.add_mutually_exclusive_group(required=True)
    validation.add_argument("--val-selection")
    validation.add_argument("--val-fraction", type=float)
    parser.add_argument("--test-selection")
    parser.add_argument("--extra-selection", action="append", default=[])
    parser.add_argument("--eval-selection", nargs="+", default=[], help="Held-out benchmark selections to pin")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dedupe-exact",
        action="store_true",
        help="Drop byte-identical source images (keeping the lowest image key) and record them "
        "in report.json, instead of stopping when the source repeats an image.",
    )
    labels = parser.add_mutually_exclusive_group(required=True)
    labels.add_argument("--auto-label", action="store_true")
    labels.add_argument("--label-set")
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--label-size", type=int, default=312)
    parser.add_argument("--storage-dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--write-workers", type=int, default=2)
    parser.add_argument("--prefetch", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--devices", type=device_list, default=())
    parser.add_argument("--sky-threshold", type=float, default=0.3)
    parser.add_argument("--max-storage-gb", type=float, default=30)
    parser.add_argument("--reserve-gb", type=float, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=50)


def device_list(value: str) -> tuple[int, ...]:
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


def run_prepare(args: argparse.Namespace) -> int:
    """Resolve depth selections, then generate or reuse labels and publish a dataset."""
    root = args.root.expanduser().resolve()
    train = resolve_selection(root, args.train_selection)
    val = resolve_selection(root, args.val_selection) if args.val_selection else train
    test = resolve_selection(root, args.test_selection) if args.test_selection else None
    extra = tuple(resolve_selection(root, item) for item in args.extra_selection)
    evaluation = tuple(resolve_selection(root, item) for item in args.eval_selection)
    config = CollectionConfig(
        root=root, name=args.name, train_manifest=train, val_manifest=val,
        test_manifest=test, extra_manifests=extra, eval_manifests=evaluation, label_set=args.label_set,
        storage=args.storage, dry_run=args.dry_run, val_fraction=args.val_fraction, seed=args.seed,
        dedupe_exact=args.dedupe_exact,
    )
    from omni.data.label_config import LabelConfig

    options = LabelConfig(
        root=root, manifests=(), name=args.label_set or args.name, dry_run=args.dry_run,
        process_res=args.process_res, label_size=args.label_size, storage_dtype=args.storage_dtype,
        precision=args.precision, batch_size=args.batch_size, workers=args.workers,
        write_workers=args.write_workers, prefetch=args.prefetch, device=args.device,
        devices=args.devices, sky_threshold=args.sky_threshold, max_storage_gb=args.max_storage_gb,
        reserve_gb=args.reserve_gb, checkpoint_every=args.checkpoint_every,
    )
    if args.auto_label:
        _check_label_options(options)
        _dry_run(config, report=args.dry_run)
        if args.dry_run:
            return 0
    if args.label_set:
        _validate_label_set(config, resolve_label_set(root, args.label_set))
    return prepare_depth(config, auto_label=args.auto_label, label_options=options)


def _validate_label_set(config: CollectionConfig, path: Path) -> None:
    """Reject a label cache whose pinned recipe, identity or coverage differs."""
    manifest = json.loads(path.read_text())
    recipe = manifest.get("recipe", {})
    sidecar_path = path.parent / "recipe.json"
    if not sidecar_path.is_file():
        raise ValueError("Label set is missing its recipe.json; regenerate it under a new name.")
    sidecar = json.loads(sidecar_path.read_text())
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    if (
        manifest.get("status") != "complete"
        or sidecar.get("hash") != digest
        or recipe.get("teacher") != "depth-anything/DA3MONO-LARGE"
        or recipe.get("model_revision") != "f465978e618db8cc79c83b8bbf24964857db1875"
        or recipe.get("code_revision") != "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
    ):
        raise ValueError("Label set is incomplete, stale or not the pinned DA3 recipe.")
    manifests = [config.train_manifest]
    if config.val_fraction is None:
        manifests.append(config.val_manifest)
    if config.test_manifest:
        manifests.append(config.test_manifest)
    manifests.extend(config.extra_manifests)
    expected = []
    for selection in manifests:
        source = json.loads(selection.read_text())
        for sample in source["samples"]:
            rgb = next(asset for asset in sample["assets"] if asset.get("role", "image") in {"rgb", "image"})
            expected.append({"image_key": sample["image_key"], "sha256": rgb["sha256"], "role": source["role"]})
    if recipe.get("inputs") != sorted(expected, key=lambda row: row["image_key"]):
        raise ValueError("Label set input identity or coverage does not match the selected images.")


def _check_label_options(options: LabelConfig) -> None:
    """Reject invalid inference settings without importing the teacher."""
    if (
        min(options.batch_size, options.workers, options.write_workers, options.prefetch, options.label_size,
            options.checkpoint_every) <= 0
        or options.process_res < 28 or options.process_res % 14
        or not math.isfinite(options.sky_threshold) or options.sky_threshold <= 0
        or not math.isfinite(options.max_storage_gb) or options.max_storage_gb <= 0
        or not math.isfinite(options.reserve_gb) or options.reserve_gb < 0
        or any(device < 0 for device in options.devices) or len(set(options.devices)) != len(options.devices)
    ):
        raise ValueError("Invalid DA3 label settings; check resolution, counts, devices and budgets.")


def _dry_run(config: CollectionConfig, *, report: bool = True) -> int:
    """Check eligible selection identities and assets without writing or loading DA3."""
    from omni.core.storage import verify_record
    from omni.data.collection_rows import read_manifest

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", config.name):
        raise ValueError("--name must be 1-80 letters/digits/hyphens/underscores.")
    paths = [config.train_manifest]
    if config.val_fraction is None:
        paths.append(config.val_manifest)
    if config.test_manifest is not None:
        paths.append(config.test_manifest)
    paths.extend(config.extra_manifests)
    seen_keys: set[str] = set()
    seen_hashes: dict[str, str] = {}
    dropped: list[dict[str, str]] = []
    for path in paths:
        source, _ = read_manifest(config.root, path)
        eligible_dataset = {"openimages"} if path in config.extra_manifests else {"coco", "openimages"}
        if (
            source.get("dataset") not in eligible_dataset or source.get("split") != "train"
            or source.get("role") not in {"train", "dev"}
        ):
            raise ValueError(f"Not an eligible non-benchmark train-source selection: {path}")
        for sample in sorted(source["samples"], key=lambda row: row["image_key"]):
            dropped_row = _check_sample(
                config.root, sample, seen_keys, seen_hashes, dedupe_exact=config.dedupe_exact
            )
            if dropped_row is not None:
                dropped.append(dropped_row)
        for record in source.get("annotations", []):
            verify_record(config.root, record, {})
    if config.val_fraction is not None:
        if not math.isfinite(config.val_fraction) or not 0 < config.val_fraction < 1:
            raise ValueError("--val-fraction must be finite and strictly between 0 and 1.")
        total = len(json.loads(config.train_manifest.read_text())["samples"])
        count = round(total * config.val_fraction)
        if count < 1 or count >= total:
            raise ValueError("--val-fraction must leave nonempty train and valid splits.")
    if config.eval_manifests:
        from omni.data.collection import pin_evaluation

        sources = [read_manifest(config.root, path)[0] for path in config.eval_manifests]
        pin_evaluation(
            config, config.root, sources, used_keys=seen_keys,
            split_hashes={"train": set(seen_hashes), "val": set()}, inputs=[], report={},
        )
    destination = config.root / "datasets/depth" / config.name
    if destination.exists():
        raise ValueError(f"Dataset already exists: {destination}")
    if report:
        detail = f", dropping {len(dropped)} byte-identical duplicates" if dropped else ""
        print(
            f"Dry run: {len(seen_keys)} eligible images{detail}; "
            f"cache reuse or generation, then publish {destination}."
        )
        print("Label coverage, geometry and recipe matching require completed labels; "
              "no teacher loaded or files written.")
        print("Physical dataset size cannot be estimated until the labels exist.")
    return 0


def _check_sample(
    root: Path,
    sample: dict[str, Any],
    seen_keys: set[str],
    seen_hashes: dict[str, str],
    *,
    dedupe_exact: bool,
) -> dict[str, str] | None:
    """Check one selection sample, registering it or reporting a dropped duplicate.

    Args:
        root: Data root holding the selection assets.
        sample: One manifest sample.
        seen_keys: Image keys already kept; updated in place.
        seen_hashes: Kept RGB digest to image key; updated in place.
        dedupe_exact: Drop a repeated digest instead of failing.

    Returns:
        The ``kept``/``dropped``/``sha256`` pair when the sample's bytes repeat,
        otherwise ``None``.

    Raises:
        ValueError: If the sample lacks exactly one RGB asset, repeats an image
            key, or repeats RGB bytes while ``dedupe_exact`` is off.
    """
    from omni.core.storage import verify_record

    key = sample["image_key"]
    images = [asset for asset in sample["assets"] if asset.get("role", "image") in {"rgb", "image"}]
    if len(images) != 1:
        raise ValueError(f"Expected exactly one RGB asset in selections: {key}.")
    if key in seen_keys:
        raise ValueError(f"Duplicate image key in selections: {key}.")
    digest = images[0]["sha256"]
    if digest in seen_hashes:
        if not dedupe_exact:
            raise ValueError(
                f"Duplicate RGB bytes in selections: {key} matches {seen_hashes[digest]}; "
                "pass --dedupe-exact to drop the later image."
            )
        return {"kept": seen_hashes[digest], "dropped": key, "sha256": digest}
    verify_record(root, images[0], {})
    seen_keys.add(key)
    seen_hashes[digest] = key
    return None


def prepare_depth(config: CollectionConfig, *, auto_label: bool, label_options: LabelConfig) -> int:
    """Label a depth collection's inputs when needed, then prepare the dataset.

    Args:
        config: Resolved ``omni data prepare --kind depth`` recipe. When
            ``depth_manifest`` is set it overrides every label-set flag.
        auto_label: Generate ``labels/depth/<label-set>`` from the train, val
            and extra selections before preparing the collection.
        label_options: Teacher and storage flags forwarded to label generation;
            only ``root``, ``manifests`` and ``name`` are replaced here.

    Returns:
        The process exit status from a label-generation dry run, or from
        ``prepare_collection``.

    Raises:
        ValueError: If no depth manifest or label-set name is available, or the
            named label set is missing after auto-labeling.
    """
    root = config.root.expanduser().resolve()
    if config.depth_manifest is not None:
        return _prepare(config, root, config.depth_manifest)
    label_set = config.label_set or config.name
    if not label_set:
        raise ValueError(
            "No depth labels: provide --depth-manifest, or a --label-set/--name that names labels/depth/<name>."
        )
    if auto_label:
        label_config = _label_config(config, root, label_set, label_options)
        if label_options.dry_run:
            return _generate(label_config)
        if not _recipe_matches(root, label_set, label_config):
            _generate(label_config)
        _validate_label_set(config, resolve_label_set(root, label_set))
    return _prepare(config, root, resolve_label_set(root, label_set), label_set=label_set)


def _label_config(
    config: CollectionConfig,
    root: Path,
    label_set: str,
    label_options: LabelConfig,
) -> LabelConfig:
    """Replace a label recipe's root, input selections and set name.

    Args:
        config: Depth recipe supplying the selections to label.
        root: Resolved data root that receives ``labels/depth/<label_set>``.
        label_set: Name of the label set to create or resume.
        label_options: Teacher and storage flags to carry over unchanged.

    Returns:
        The label recipe for the union of train, val and extra selections.
    """
    return replace(
        label_options,
        root=root,
        manifests=(config.train_manifest, *((config.val_manifest,) if config.val_fraction is None else ()),
                   *((config.test_manifest,) if config.test_manifest else ()), *config.extra_manifests),
        name=label_set,
    )


def _generate(label_config: LabelConfig) -> int:
    """Generate or resume the labels for one recipe.

    Args:
        label_config: Fully resolved label recipe.

    Returns:
        The exit status from ``generate_labels``.
    """
    from omni.data.pseudo_labels import generate_labels

    return generate_labels(label_config)


def _recipe_matches(root: Path, label_set: str, label_config: LabelConfig) -> bool:
    """Whether a complete label set already records this exact recipe.

    Comparing the recorded inputs and numeric settings keeps auto-label
    idempotent: a matching set is reused without rewriting its manifest, so the
    prepared collection stays byte-identical. A missing, incomplete or stale set
    returns ``False`` and is regenerated by ``generate_labels``, which performs
    the authoritative recipe-hash check.

    Args:
        root: Resolved data root holding ``labels/depth/``.
        label_set: Label-set name to inspect.
        label_config: Recipe the current command would generate.

    Returns:
        ``True`` when the existing manifest is complete and its recipe records
        the same inputs, teacher and label settings.
    """
    from omni.core.artifacts import code_fingerprint
    from omni.core.runtime import library_versions, resolve_device_precision
    from omni.data.collection_rows import SKIPPED_SUPERVISION
    from omni.data.teacher import CODE_REVISION, MODEL_REVISION, TEACHER

    directory = label_set_dir(root, "depth", label_set)
    manifest_path, recipe_path = directory / "manifest.json", directory / "recipe.json"
    if not manifest_path.is_file() or not recipe_path.is_file():
        return False
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest: dict[str, Any] = json.load(handle)
    samples = manifest.get("samples") or []
    allowed = {"complete", SKIPPED_SUPERVISION}
    if (
        manifest.get("status") != "complete"
        or not samples
        or any(sample.get("status") not in allowed for sample in samples)
        or not any(sample.get("status") == "complete" for sample in samples)
    ):
        return False
    manifests = [path.expanduser().resolve() for path in label_config.manifests]
    if any(not path.is_relative_to(root) for path in manifests):
        return False
    _, precision = resolve_device_precision(
        label_config.device, label_config.precision, purpose="label generation"
    )
    recipe: dict[str, Any] = json.loads(recipe_path.read_text())
    label_recipe = manifest.get("recipe", {})
    expected_inputs = []
    for path in manifests:
        source = json.loads(path.read_text())
        for sample in source["samples"]:
            image = next(a for a in sample["assets"] if a.get("role", "image") in {"rgb", "image"})
            expected_inputs.append({
                "image_key": sample["image_key"], "sha256": image["sha256"], "role": source["role"]
            })
    return (
        recipe.get("name") == label_set
        and recipe.get("inputs") == sorted({path.relative_to(root).as_posix() for path in manifests})
        and recipe.get("teacher") == TEACHER
        and recipe.get("model_revision") == MODEL_REVISION
        and recipe.get("code_revision") == CODE_REVISION
        and recipe.get("process_res") == label_config.process_res
        and recipe.get("label_size") == label_config.label_size
        and recipe.get("storage_dtype") == label_config.storage_dtype
        and recipe.get("precision") == precision
        and label_recipe.get("sky_threshold") == label_config.sky_threshold
        and label_recipe.get("inputs") == sorted(expected_inputs, key=lambda row: row["image_key"])
        and label_recipe.get("generator_sha256") == code_fingerprint([
            Path(__file__).with_name("pseudo_labels.py"),
            Path(__file__).with_name("teacher.py"),
            Path(__file__).with_name("label_session.py"),
        ])
        and label_recipe.get("libraries") == library_versions()
        and recipe.get("hash") == hashlib.sha256(json.dumps(label_recipe, sort_keys=True).encode()).hexdigest()
    )


def _prepare(
    config: CollectionConfig,
    root: Path,
    depth_manifest: Path,
    *,
    label_set: str | None = None,
) -> int:
    """Build the collection from a resolved depth manifest.

    Args:
        config: Depth recipe supplying the selections and output name.
        root: Resolved data root the collection is published under.
        depth_manifest: Completed pseudo-depth manifest to join.
        label_set: Label-set name to record in the recipe, when one was used.

    Returns:
        The process exit status from ``prepare_collection``.
    """
    from omni.data.collection import prepare_collection

    resolved = replace(config, root=root, depth_manifest=depth_manifest, label_set=label_set)
    return prepare_collection(resolved)
