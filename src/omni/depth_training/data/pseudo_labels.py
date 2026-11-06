from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import threading
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from omni import __version__
from omni.depth_training.core.provenance import code_fingerprint
from omni.depth_training.core.runtime import library_versions, resolve_device_precision
from omni.depth_training.core.storage import (
    Budget,
    atomic_json,
    safe_path,
    used_bytes,
    write_lock,
)
from omni.depth_training.data.label_config import LabelConfig
from omni.depth_training.data.label_session import LabelSession, bytes_per_pixel, shard_of
from omni.depth_training.data.sources import GB
from omni.depth_training.data.teacher import (
    CODE_REVISION,
    MODEL_REVISION,
    TEACHER,
    download_teacher_files,
)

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
    _publish_recipe(config, root, rows, precision)
    if config.devices:
        _run_devices(config, root, rows, device, precision)
        return 0
    _run_local(config, root, rows, device, precision)
    return 0


def _run_local(
    config: LabelConfig,
    root: Path,
    rows: list[dict[str, Any]],
    device: Any,
    precision: str,
) -> None:
    """Generate every row this rank owns in the current process."""
    session = _session(config, root, rows, device, precision, _budget(config, root))
    with write_lock(root) if config.take_lock else nullcontext():
        session.run()


def _run_devices(
    config: LabelConfig,
    root: Path,
    rows: list[dict[str, Any]],
    device: Any,
    precision: str,
) -> None:
    """Fan out one label process per CUDA device, then publish the merged manifest."""
    if device.type != "cuda":
        raise ValueError("--devices fans out over CUDA devices; use --device for a single-device run.")
    per_rank_gb = _per_rank_storage(config, root, len(config.devices))
    commands = [
        _child_command(config, rank, device_index, precision, per_rank_gb)
        for rank, device_index in enumerate(config.devices)
    ]
    for rank, device_index in enumerate(config.devices):
        print(f"Rank {rank}/{len(config.devices)} → CUDA device {device_index}; {per_rank_gb:.3f} GB storage")
    with write_lock(root):
        download_teacher_files()
        _launch(commands, config.devices)
        merged = replace(config, shards=1, shard_rank=0, devices=(), take_lock=False)
        _session(merged, root, rows, device, precision, _budget(merged, root)).merge(
            record={
                "shards": len(config.devices),
                "devices": list(config.devices),
                "per_rank_storage_gb": per_rank_gb,
            }
        )


def _budget(config: LabelConfig, root: Path) -> Budget:
    """Build the local-only storage budget for one label run."""
    return Budget(
        root,
        transfer_limit=0,
        storage_limit=int(config.max_storage_gb * GB),
        reserve=int(config.reserve_gb * GB),
    )


def _session(
    config: LabelConfig,
    root: Path,
    rows: list[dict[str, Any]],
    device: Any,
    precision: str,
    budget: Budget,
) -> LabelSession:
    """Build a label session sharing the recipe-derived directory and manifest path."""
    recipe = _label_recipe(config, rows, precision)
    key = _recipe_key(recipe)
    if config.name is not None:
        base = f"labels/depth/{config.name}"
    else:
        # A 16-hex prefix keeps legacy paths short; collisions are implausible at this scale.
        base = f"derived/depth/da3mono-{key[:RECIPE_HASH_PREFIX]}"
    name = "manifest.json" if config.shards == 1 else f"manifest.part{config.shard_rank}.json"
    path = safe_path(root, f"{base}/{name}")
    return LabelSession(
        root,
        config,
        rows,
        device,
        precision,
        recipe,
        _label_manifest(recipe),
        path,
        base,
        f"omni-depth-labels:{key}",
        budget,
        threading.Lock(),
    )


def _publish_recipe(
    config: LabelConfig,
    root: Path,
    rows: list[dict[str, Any]],
    precision: str,
) -> None:
    """Write a named label set's recipe sidecar once and refuse a stale one.

    The recipe hash is the same full SHA-256 the legacy directory name encoded,
    so adding ``recipe.json`` never changes which inputs map to which labels.

    Args:
        config: Label settings; only a named set with shard rank 0 writes.
        root: Data root holding the ``labels/`` layer.
        rows: Selected source rows that the recipe hash covers.
        precision: Resolved inference precision recorded in the recipe.

    Raises:
        ValueError: If the existing recipe hash differs from this run's hash.
    """
    if config.name is None or config.shard_rank != 0:
        return
    key = _recipe_key(_label_recipe(config, rows, precision))
    path = safe_path(root, f"labels/depth/{config.name}/recipe.json")
    if path.is_file():
        previous = json.loads(path.read_text())
        if previous.get("hash") != key:
            raise ValueError(f"label set {config.name} is stale for this recipe; choose a new --name")
        return
    atomic_json(path, _recipe_record(config, rows, precision, key))


def _recipe_key(recipe: dict[str, Any]) -> str:
    """Return the full SHA-256 hex digest of a label recipe document."""
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def _recipe_record(
    config: LabelConfig,
    rows: list[dict[str, Any]],
    precision: str,
    key: str,
) -> dict[str, Any]:
    """Describe a named label set's provenance without adding fields to the hash.

    Args:
        config: Label settings supplying the name and numeric recipe fields.
        rows: Selected source rows supplying the input manifest references.
        precision: Resolved inference precision recorded in the recipe.
        key: Full recipe hash that the directory's manifest also implies.

    Returns:
        The schema-1 ``recipe.json`` document.
    """
    return {
        "schema": 1,
        "hash": key,
        "name": config.name,
        "teacher": TEACHER,
        "model_revision": MODEL_REVISION,
        "code_revision": CODE_REVISION,
        "inputs": sorted({row["input_manifest"] for row in rows}),
        "process_res": config.process_res,
        "label_size": config.label_size,
        "storage_dtype": config.storage_dtype,
        "precision": precision,
        "created_utc": _utc_now(),
    }


def _utc_now() -> str:
    """Return the current UTC time in ISO 8601 form."""
    return datetime.now(timezone.utc).isoformat()


def _per_rank_storage(config: LabelConfig, root: Path, shards: int) -> float:
    """Split only the remaining storage headroom evenly across label ranks.

    Args:
        config: Label settings supplying the total storage cap.
        root: Data root whose existing files form the baseline.
        shards: Number of child ranks writing concurrently.

    Returns:
        Each rank's effective ``--max-storage-gb`` cap.

    Raises:
        ValueError: If existing files already consume the whole storage cap.
    """
    baseline = used_bytes(root)
    headroom = max(0, int(config.max_storage_gb * GB) - baseline)
    if headroom <= 0:
        raise ValueError(
            f"--max-storage-gb is already consumed by existing files under {root}; "
            "increase it or choose a smaller root."
        )
    return (baseline + headroom // shards) / GB


def _child_command(
    config: LabelConfig,
    rank: int,
    device: int,
    precision: str,
    storage_gb: float,
) -> list[str]:
    """Build the label command for one fan-out rank on one CUDA device.

    Args:
        config: Parent label settings forwarded to the child.
        rank: This child's shard rank.
        device: Local CUDA device index exposed through ``CUDA_VISIBLE_DEVICES``.
        precision: Resolved precision shared by every child so the recipe matches.
        storage_gb: Per-rank storage cap after dividing the remaining headroom.

    Returns:
        The argument list for ``python -m omni data label-depth``.
    """
    command = [
        sys.executable,
        "-m",
        "omni",
        "data",
        "label-depth",
        "--root",
        str(config.root),
        "--manifest",
        *(str(path) for path in config.manifests),
        "--shards",
        str(len(config.devices)),
        "--shard-rank",
        str(rank),
        "--no-lock",
        "--device",
        "cuda",
        "--precision",
        precision,
        "--batch-size",
        str(config.batch_size),
        "--workers",
        str(config.workers),
        "--write-workers",
        str(config.write_workers),
        "--prefetch",
        str(config.prefetch),
        "--process-res",
        str(config.process_res),
        "--label-size",
        str(config.label_size),
        "--storage-dtype",
        config.storage_dtype,
        "--sky-threshold",
        str(config.sky_threshold),
        "--max-storage-gb",
        str(storage_gb),
        "--reserve-gb",
        str(config.reserve_gb),
        "--checkpoint-every",
        str(config.checkpoint_every),
    ]
    if config.name is not None:
        command.extend(["--name", config.name])
    if config.max_images is not None:
        command.extend(["--max-images", str(config.max_images)])
    return command


def _launch(commands: list[list[str]], devices: tuple[int, ...]) -> None:
    """Run one label child per device and fail naming any rank that exits non-zero.

    Children are subprocesses rather than ``multiprocessing`` workers because
    CUDA cannot be initialised before ``fork()`` and Linux defaults to the fork
    start method, so a child would inherit an already-initialised CUDA context.

    Args:
        commands: One argument list per rank, in rank order.
        devices: Local CUDA device index per rank, exposed through the child environment.

    Raises:
        ValueError: If any child exits non-zero.
    """
    processes = [
        (rank, subprocess.Popen(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(device)}))
        for rank, (command, device) in enumerate(zip(commands, devices, strict=True))
    ]
    failures: list[tuple[int, int]] = []
    for rank, process in processes:
        code = process.wait()
        if code != 0:
            failures.append((rank, code))
    if failures:
        detail = ", ".join(f"rank {rank} exited {code}" for rank, code in failures)
        raise ValueError(f"Label fan-out failed: {detail}.")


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
            patch grid, the storage budget is not finite and positive, or the
            shard/fan-out settings conflict.
    """
    sizes = (config.batch_size, config.workers, config.write_workers, config.prefetch, config.label_size)
    if any(n <= 0 for n in sizes) or config.checkpoint_every <= 0:
        raise ValueError("Batch size, worker counts, prefetch, label size and checkpoint interval must be positive.")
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
    if config.shards < 1 or not 0 <= config.shard_rank < config.shards:
        raise ValueError("--shards must be at least 1 and --shard-rank must be in [0, shards).")
    if config.devices:
        if config.shards != 1 or config.shard_rank != 0:
            raise ValueError("--devices fans out from one parent; do not combine it with --shards/--shard-rank.")
        if any(device < 0 for device in config.devices):
            raise ValueError("--devices must contain non-negative CUDA device indices.")
        if len(set(config.devices)) != len(config.devices):
            raise ValueError("--devices must not repeat a device index; one rank per GPU.")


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
    if config.devices or config.shards > 1:
        shards = len(config.devices) if config.devices else config.shards
        counts = Counter(shard_of(row["image_key"], shards) for row in rows)
        print("Per-rank images: " + ", ".join(f"{rank}:{counts.get(rank, 0)}" for rank in range(shards)))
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
