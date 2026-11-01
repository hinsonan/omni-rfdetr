from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import Counter
from pathlib import Path
from typing import Any

from omni import __version__
from omni.depth_training.core.provenance import code_fingerprint
from omni.depth_training.core.runtime import library_versions, resolve_device_precision
from omni.depth_training.core.storage import (
    Budget,
    safe_path,
    write_lock,
)
from omni.depth_training.data.label_config import LabelConfig
from omni.depth_training.data.label_session import LabelSession, bytes_per_pixel
from omni.depth_training.data.sources import GB
from omni.depth_training.data.teacher import CODE_REVISION, MODEL_REVISION, TEACHER

#: Hex characters of the recipe hash used in the output directory name.
RECIPE_HASH_PREFIX = 16


def generate_labels(config: LabelConfig) -> int:
    """Generate bounded, resumable labels without modifying original dataset manifests."""
    _validate_label_config(config)
    root = config.root.expanduser().resolve()
    rows = _select_source_rows(config, root)
    print(f"Selected {len(rows)} images: {dict(Counter(row['role'] for row in rows))}")
    if config.dry_run:
        _report_dry_run(rows, config)
        return 0
    device, precision = resolve_device_precision(config.device, config.precision, purpose="label generation")
    recipe = _label_recipe(config, rows, precision)
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    # A 16-hex prefix keeps paths short; collisions are implausible at this scale.
    base = f"derived/depth/da3mono-{key[:RECIPE_HASH_PREFIX]}"
    path = safe_path(root, f"{base}/manifest.json")
    manifest = _label_manifest(recipe)
    source = f"omni-depth-labels:{key}"
    with write_lock(root):
        # Labelling is local-only: no transfer budget, only the storage cap applies.
        budget = Budget(
            root,
            transfer_limit=0,
            storage_limit=int(config.max_storage_gb * GB),
            reserve=int(config.reserve_gb * GB),
        )
        LabelSession(
            root,
            config,
            rows,
            device,
            precision,
            recipe,
            manifest,
            path,
            base,
            source,
            budget,
            threading.Lock(),
        ).run()
    return 0


def _select_source_rows(config: LabelConfig, root: Path) -> list[dict[str, Any]]:
    """Load the train/dev source manifests into one deduplicated, sorted row list."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in config.manifests:
        path = path.expanduser().resolve()
        if not path.is_relative_to(root):
            raise ValueError("Input manifests must be inside --root so their relative asset paths stay meaningful.")
        source = json.loads(path.read_text())
        if (
            source.get("schema") != 1
            or source.get("status") != "complete"
            or source.get("dataset") not in {"coco", "lvis", "openimages"}
            or source.get("split") != "train"
            or source.get("role") not in {"train", "dev"}
        ):
            raise ValueError(
                f"Use completed COCO/LVIS/Open Images train/dev manifests, "
                f"not evaluation/benchmark data: {path}"
            )
        for sample in source["samples"]:
            if sample.get("status") != "complete":
                raise ValueError(f"Incomplete source sample: {sample['image_key']}")
            images = [a for a in sample["assets"] if a.get("role", "image") in {"rgb", "image"}]
            if len(images) != 1:
                raise ValueError("Each source sample must identify exactly one RGB asset.")
            asset = images[0]
            if not safe_path(root, asset["path"]).is_file() or not asset.get("sha256"):
                raise ValueError(f"Missing source image/checksum: {asset['path']}")
            key = sample["image_key"]
            if key in seen:
                raise ValueError(f"Duplicate/overlapping source image across manifests: {key}")
            seen.add(key)
            rows.append(
                {
                    "id": sample["id"],
                    "image_key": key,
                    "role": source["role"],
                    "input_manifest": path.relative_to(root).as_posix(),
                    "image": asset,
                }
            )
    rows.sort(key=lambda row: row["image_key"])
    if config.max_images is not None:
        if not 0 < config.max_images <= len(rows):
            raise ValueError(f"--max-images must be in [1,{len(rows)}].")
        rows = rows[: config.max_images]
    if not rows:
        raise ValueError("No source images were selected.")
    return rows


def _validate_label_config(config: LabelConfig) -> None:
    """Reject label settings that would produce unusable grids or overrun storage.

    Args:
        config: Fully resolved ``omni data label-depth`` flags.

    Raises:
        ValueError: If a count is not positive, ``process_res`` breaks the 14-pixel
            patch grid, or the storage budget is not finite and positive.
    """
    sizes = (config.batch_size, config.workers, config.write_workers, config.prefetch, config.label_size)
    if any(n <= 0 for n in sizes):
        raise ValueError("Batch size, worker counts, prefetch and label size must be positive.")
    if config.process_res < 28 or config.process_res % 14:
        raise ValueError("--process-res must be a multiple of 14, at least 28.")
    if not math.isfinite(config.sky_threshold) or config.sky_threshold <= 0:
        raise ValueError("--sky-threshold must be positive and finite.")
    if (
        not math.isfinite(config.max_storage_gb)
        or config.max_storage_gb <= 0
        or not math.isfinite(config.reserve_gb)
        or config.reserve_gb < 0
    ):
        raise ValueError("Storage budget must be positive and reserve nonnegative, both finite.")


def _report_dry_run(rows: list[dict[str, Any]], config: LabelConfig) -> None:
    """Print the teacher identity and the approximate on-disk label size.

    Nothing is downloaded, loaded or written; the estimate covers only the
    uncompressed arrays, not ZIP headers, receipts or manifests.

    Args:
        rows: Selected source rows, one per image to label.
        config: Label settings supplying the grid size and storage dtype.
    """
    per_pixel = bytes_per_pixel(config.storage_dtype)
    print(f"Teacher: {TEACHER}@{MODEL_REVISION}, Apache-2.0; code {CODE_REVISION}")
    print(
        "Uncompressed label arrays approximately "
        f"{len(rows) * config.label_size**2 * per_pixel / GB:.3f} GB "
        "plus ZIP headers/receipts/manifests. Teacher weights use the separate Hugging Face cache (~1.4 GB)."
    )
    print("No teacher download, model load, or output writes. Evaluation datasets are never pseudo-labeled.")


def _label_recipe(config: LabelConfig, rows: list[dict[str, Any]], precision: str) -> dict[str, Any]:
    """Describe every input that determines the generated labels.

    The document is hashed into the output directory name, so changing any field
    starts a new run instead of resuming a stale one.

    Args:
        config: Label settings such as resolution, grid size and storage dtype.
        rows: Selected source rows with their image checksums.
        precision: Resolved inference precision recorded in the recipe.

    Returns:
        The JSON-serializable recipe, including teacher and code revisions.
    """
    return {
        "teacher": TEACHER,
        "model_revision": MODEL_REVISION,
        "code_revision": CODE_REVISION,
        "generator_sha256": code_fingerprint([Path(__file__), Path(__file__).with_name("teacher.py")]),
        "libraries": library_versions(),
        "process_res": config.process_res,
        "geometry": "upper-bound longest-side resize, nearest 14 (ties up), no crop; full FoV to square label grid",
        "label_size": config.label_size,
        "storage_dtype": config.storage_dtype,
        "precision": precision,
        "target": "relative inverse depth, larger=nearer, not meters; no min/max normalization",
        "validity": "finite positive depth >1e-6; sky below threshold; bilinear support >0.999",
        "sky_threshold": config.sky_threshold,
        "inputs": [
            {"image_key": row["image_key"], "sha256": row["image"]["sha256"], "role": row["role"]} for row in rows
        ],
    }


def _label_manifest(recipe: dict[str, Any]) -> dict[str, Any]:
    """Build the empty output manifest that the label session fills in.

    Args:
        recipe: Recipe document that identifies this label run.

    Returns:
        A schema-1 manifest marked ``incomplete`` with no samples yet.
    """
    return {
        "schema": 1,
        "kind": "depth-pseudo-labels",
        "dataset": "source-RGB",
        "version": __version__,
        "split": "train",
        "role": "train/dev",
        "status": "incomplete",
        "recipe": recipe,
        "samples": [],
        "sources": [],
        "annotations": [],
        "teacher": {
            "model": TEACHER,
            "model_revision": MODEL_REVISION,
            "code_revision": CODE_REVISION,
            "license": "Apache-2.0",
        },
    }
