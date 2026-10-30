"""Python entry points for the existing depth label and collection builders."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path


def generate_depth_labels(
    root: str | Path,
    manifests: Sequence[str | Path],
    *,
    max_images: int | None = None,
    batch_size: int = 2,
    workers: int = 4,
    write_workers: int = 2,
    prefetch: int = 16,
    process_res: int = 504,
    label_size: int = 312,
    precision: str = "auto",
    storage_dtype: str = "float32",
    device: str = "auto",
    sky_threshold: float = 0.3,
    max_storage_gb: float = 30,
    reserve_gb: float = 1,
    dry_run: bool = False,
) -> int:
    """Run the pinned DA3 label generator with the same defaults as the CLI.

    Only completed COCO/LVIS train-source train/dev manifests are accepted. A
    dry run validates inputs and estimates storage without loading the teacher.
    The generator stores labels and its manifest under ``root/derived/depth``.
    """
    if not manifests:
        raise ValueError("At least one source manifest is required.")
    if precision not in {"auto", "fp32", "fp16", "bf16"} or storage_dtype not in {"float32", "float16"}:
        raise ValueError("Unsupported precision or storage dtype.")
    from omni.depth_training.generate_data.labels import run_labels

    return run_labels(
        argparse.Namespace(
            root=Path(root),
            manifest=[Path(path) for path in manifests],
            max_images=max_images,
            batch_size=batch_size,
            workers=workers,
            write_workers=write_workers,
            prefetch=prefetch,
            process_res=process_res,
            label_size=label_size,
            precision=precision,
            storage_dtype=storage_dtype,
            device=device,
            sky_threshold=sky_threshold,
            max_storage_gb=max_storage_gb,
            reserve_gb=reserve_gb,
            dry_run=dry_run,
        )
    )


def prepare_depth_collection(
    root: str | Path,
    name: str,
    train_manifest: str | Path,
    val_manifest: str | Path,
    depth_manifest: str | Path,
    *,
    eval_manifests: Sequence[str | Path] = (),
    dry_run: bool = False,
) -> int:
    """Validate/join COCO and DA3 labels using the shared collection builder.

    A real run publishes under ``root/collections/name`` without replacing a
    different collection. A dry run performs the same join and checksum checks
    without publishing. Optional held-out manifests are pinned separately and
    checked for overlap; they are never added to train or val.
    """
    from omni.depth_training.generate_data.collection import prepare_collection

    return prepare_collection(
        argparse.Namespace(
            root=Path(root),
            name=name,
            train_manifest=Path(train_manifest),
            val_manifest=Path(val_manifest),
            depth_manifest=Path(depth_manifest),
            eval_manifest=[Path(path) for path in eval_manifests],
            dry_run=dry_run,
        )
    )
