"""Frozen configuration and pinned teacher identity for DA3 pseudo-label generation.

Kept torch-free so dry runs and cache-key computation never import torch or DA3.
Changing any teacher pin invalidates cached teacher maps, which is intended: a
label produced by another revision is not interchangeable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TEACHER = "depth-anything/DA3MONO-LARGE"
MODEL_REVISION = "f465978e618db8cc79c83b8bbf24964857db1875"
CODE_REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
INSTALL_SOURCE = f"git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@{CODE_REVISION}"


@dataclass(frozen=True)
class LabelConfig:
    """Fully resolved ``omni data label-depth`` flags.

    ``process_res`` is the teacher's longest side (a multiple of the 14-pixel
    patch size); ``label_size`` is the square grid written to disk and need not
    be a multiple of 14. ``prefetch`` bounds both read-ahead and shape buckets.
    ``shards``/``shard_rank`` select one deterministic slice of the rows and are
    excluded from the recipe hash; ``devices`` makes the parent fan out one
    child process per CUDA device; ``take_lock`` is false in those children
    because the parent owns the root write lock for the whole fan-out.
    ``name`` selects ``labels/depth/<name>`` and records a ``recipe.json``
    sidecar; ``None`` keeps the legacy ``derived/depth/da3mono-<hash>`` path.
    """

    root: Path
    manifests: tuple[Path, ...]
    max_images: int | None = None
    batch_size: int = 2
    workers: int = 4
    write_workers: int = 2
    prefetch: int = 16
    process_res: int = 504
    label_size: int = 312
    precision: str = "auto"
    storage_dtype: str = "float32"
    device: str = "auto"
    sky_threshold: float = 0.3
    max_storage_gb: float = 30
    reserve_gb: float = 1
    dry_run: bool = False
    checkpoint_every: int = 50
    shards: int = 1
    shard_rank: int = 0
    devices: tuple[int, ...] = ()
    take_lock: bool = True
    name: str | None = None
