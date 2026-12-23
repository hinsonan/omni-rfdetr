"""Depth training directly on a directory of images with a cached DA3 teacher.

The dataset is CPU-only and never touches the teacher: a DataLoader worker must not
own a CUDA context and must not mutate the cache. Filling is the batch sampler's job
(see :mod:`omni.depth.training.fill`), which runs in the main process.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from stat import S_ISREG
from typing import Any

import torch
from torch.utils.data import Dataset

from omni.core.storage import RootResolver, stat_worker_limit
from omni.data.depth import teacher_cache
from omni.data.depth.teacher import PreparedImage, Teacher, prepare_image
from omni.data.depth.teacher_cache import CacheSpec
from omni.depth.training.geometry import (
    Crop,
    apply_geometry,
    crop_decision,
    flip_decision,
    masked_resize,
    pixel_crop,
    read_rgb,
)


class EntryMissingError(RuntimeError):
    """A cached teacher map is absent, stale or corrupt when a worker asks for it.

    The sampler fills and repairs the cache before a batch is yielded, so this means
    either a skipped fill or a file that changed between filling and reading. It is
    deliberately loud: calling the teacher from a worker would be worse.
    """


def build_imgdir_datasets(
    rows: Sequence[dict[str, Any]],
    spec: CacheSpec,
    *,
    image_size: int,
    recipe: Any,
    check_source_stat: bool = False,
    refresh_source_stat: bool = False,
) -> tuple[ImageDirDataset, ImageDirDataset]:
    """Construct paired train/validation views over one scanned image directory.

    Args:
        rows: Index rows from :func:`omni.data.depth.image_source.scan_image_directory`.
        spec: Cache identity and location.
        image_size: Square student input side for the chosen variant.
        recipe: Depth recipe supplying augmentation and seed settings.
        check_source_stat: Validate saved source stats lazily before using each image's cache entry.
        refresh_source_stat: Adopt a changed stat and recompute its label instead of failing.

    Returns:
        ``(train, valid)`` datasets; validation is never augmented.
    """
    train = ImageDirDataset(
        [row for row in rows if row["partition"] == "train"],
        spec,
        "train",
        image_size=image_size,
        horizontal_flip=recipe.horizontal_flip,
        crop_prob=recipe.crop_prob,
        crop_scale=tuple(recipe.crop_scale),
        crop_ratio=tuple(recipe.crop_ratio),
        seed=recipe.seed,
        check_source_stat=check_source_stat,
        refresh_source_stat=refresh_source_stat,
    )
    valid = ImageDirDataset(
        [row for row in rows if row["partition"] == "valid"],
        spec,
        "valid",
        image_size=image_size,
        seed=recipe.seed,
        check_source_stat=check_source_stat,
        refresh_source_stat=refresh_source_stat,
    )
    return train, valid


class ImageDirDataset(Dataset[dict[str, Any]]):
    """Read RGB and cached teacher inverse depth from a directory of images.

    The loader returns unnormalized float RGB ``[3,S,S]`` in ``[0,1]`` and a depth
    target at the same geometry, with the cache read on the way in. It never calls the
    teacher: :meth:`fill` is invoked by the batch sampler in the main process.
    """

    needs_fill = True

    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        spec: CacheSpec,
        split: str,
        *,
        image_size: int,
        horizontal_flip: float = 0.0,
        crop_prob: float = 0.0,
        crop_scale: tuple[float, float] = (0.5, 1.0),
        crop_ratio: tuple[float, float] = (0.75, 1.33),
        seed: int = 42,
        check_source_stat: bool = False,
        refresh_source_stat: bool = False,
    ) -> None:
        if split in {"valid", "test"} and (horizontal_flip or crop_prob):
            raise ValueError("Validation augmentation is disabled; use zero flip and crop.")
        self.rows = list(rows)
        self.spec = spec
        self.split = split
        self.image_size = int(image_size)
        self.horizontal_flip = float(horizontal_flip)
        self.crop_prob = float(crop_prob)
        self.crop_scale = (float(crop_scale[0]), float(crop_scale[1]))
        self.crop_ratio = (float(crop_ratio[0]), float(crop_ratio[1]))
        self.seed, self.epoch = int(seed), 0
        self.failures: list[dict[str, str]] = []
        self.fill_stats: dict[str, int] = {"filled": 0, "skipped": 0, "missed": 0}
        self.refreshed = 0
        self._verified = bytearray(len(self.rows))
        self._check_source_stat = check_source_stat
        self._refresh_source_stat = refresh_source_stat
        self._keys = [spec.key_for(row["sample_id"]) for row in self.rows]
        self._sizes = [int(row["image"]["size"]) for row in self.rows]
        self._mtimes = [int(row["image"]["mtime_ns"]) for row in self.rows]
        self._resolver: RootResolver | None = None
        self._verify_pool: ThreadPoolExecutor | None = None
        self._pid = os.getpid()

    def __getstate__(self) -> dict[str, Any]:
        """Drop runtime-only helpers so a spawned DataLoader worker can pickle the dataset."""
        state = self.__dict__.copy()
        state["_resolver"] = None
        state["_verify_pool"] = None
        state["_verified"] = bytearray(len(self.rows))
        return state

    def __len__(self) -> int:
        """Number of samples in this split."""
        return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        """Advance the augmentation stream so a resume replays the same transforms.

        Args:
            epoch: Zero-based epoch index.
        """
        self.epoch = int(epoch)
        if self.spec.verify_bytes:
            self._verified = bytearray(len(self.rows))

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep samples as a list; the epoch loop stacks them itself."""
        return batch

    def missing(self, indices: Sequence[int]) -> list[int]:
        """Return the indices whose cached entry is absent, stale, corrupt or unverified.

        Opens every entry, not just its stats, because a zero-length or truncated file
        is invisible to ``stat`` and a DataLoader worker must never repair the cache.
        With ``check_source_stat``, saved source stats are checked before an entry is used.

        Args:
            indices: Flat dataset indices to check.

        Returns:
            The subset that needs a teacher call, in input order.
        """
        out: list[int] = []
        if self._check_source_stat:
            pending = [index for index in indices if not self._verified[index]]
            if pending:
                self._verify_source_stats(pending)
        for index in indices:
            if self._verified[index]:
                continue
            entry = teacher_cache.read_entry(
                self.spec.path_for(self._keys[index]),
                size=self._sizes[index],
                mtime_ns=self._mtimes[index],
            )
            if entry is None:
                out.append(index)
                continue
            if self.spec.verify_bytes:
                digest = entry.get("source_sha256")
                if digest is None or digest != teacher_cache.hash_file(self.spec.root / self._relpath(index)):
                    out.append(index)
                    continue
            self._verified[index] = 1
        return out

    def close(self) -> None:
        """Stop the verification pool once the dataset is no longer sampled."""
        if self._verify_pool is not None:
            self._verify_pool.shutdown(wait=False)
            self._verify_pool = None

    def _check_process(self) -> None:
        """Drop helpers inherited across a fork so this process builds its own."""
        pid = os.getpid()
        if pid != self._pid:
            self._resolver = None
            self._verify_pool = None
            self._pid = pid

    def _source_resolver(self) -> RootResolver:
        """Return the source resolver, building it lazily in the verifying process."""
        self._check_process()
        if self._resolver is None:
            self._resolver = RootResolver(self.spec.root)
        return self._resolver

    def _verification_pool(self) -> ThreadPoolExecutor:
        """Return the verification pool, starting it on first use."""
        self._check_process()
        if self._verify_pool is None:
            self._verify_pool = ThreadPoolExecutor(max_workers=min(8, stat_worker_limit()))
        return self._verify_pool

    def _verify_source_stats(self, indices: Sequence[int]) -> None:
        """Verify the saved stats of one batch in parallel on the resolver pool.

        The resolver and pool are built here, in the calling thread, so workers never race
        to build a second resolver.

        Args:
            indices: Unverified dataset indices from the current batch.

        Raises:
            ValueError: If any source is missing, changed or resolves outside the root.
        """
        if len(indices) < 2:
            refreshed = [index for index in indices if self._verify_source_stat(index)]
        else:
            self._source_resolver()
            pool = self._verification_pool()
            stale = pool.map(self._verify_source_stat, indices)
            refreshed = [index for index, changed in zip(indices, stale, strict=True) if changed]
        for index in refreshed:
            self.refreshed += 1
            if self.refreshed <= 3:
                print(
                    f"Warning: source '{self._relpath(index)}' changed since the split index; "
                    "its cached label will be recomputed.",
                    file=sys.stderr,
                )

    def _verify_source_stat(self, index: int) -> bool:
        """Check one saved source stat, refreshing it in split-index mode.

        Args:
            index: Flat dataset index.

        Returns:
            ``True`` when the stat changed and was adopted for refresh, otherwise ``False``.

        Raises:
            ValueError: If the source is missing, unreadable, changed outside refresh mode,
                or resolves outside the root.
        """
        relative = self._relpath(index)
        message = f"Snapshot source {relative!r} changed or is missing; retry with --rescan to recheck the split."
        try:
            current = self._source_resolver().stat(relative)
        except FileNotFoundError as error:
            raise ValueError(message) from error
        except OSError as error:
            raise ValueError(f"Snapshot source {relative!r} cannot be read: {error}") from error
        except ValueError as error:
            raise ValueError(f"Snapshot source {relative!r} is not usable: {error}") from error
        if not S_ISREG(current.st_mode):
            raise ValueError(message)
        if (current.st_size, current.st_mtime_ns) == (self._sizes[index], self._mtimes[index]):
            return False
        if not self._refresh_source_stat:
            raise ValueError(message)
        self._sizes[index] = current.st_size
        self._mtimes[index] = current.st_mtime_ns
        return True

    def fill(self, indices: Sequence[int], teacher: Teacher | None) -> dict[str, int]:
        """Compute and cache the teacher map for every missing index.

        Args:
            indices: Flat dataset indices whose entries are missing.
            teacher: CUDA teacher, or ``None`` when the caller found nothing to fill.

        Returns:
            Counts of ``filled`` and ``failed`` images, plus the failures themselves.

        Raises:
            ValueError: If a miss is reported but no teacher was supplied.
        """
        if not indices:
            return {"filled": 0, "failed": 0}
        if teacher is None:
            raise ValueError("Cache misses require a teacher; the warm path must not reach here.")
        prepared: list[tuple[int, PreparedImage]] = []
        failed = 0
        for index in indices:
            relpath = self._relpath(index)
            try:
                prepared.append(
                    (
                        index,
                        prepare_image(
                            {"path": relpath},
                            self.spec.root,
                            self.spec.resolution(),
                            verify_hash=False,
                        ),
                    )
                )
            except (OSError, ValueError) as error:
                failed += 1
                self._record_failure(relpath, error)
        filled = 0
        groups: dict[tuple[int, int], list[tuple[int, PreparedImage]]] = defaultdict(list)
        for item in prepared:
            shape = (int(item[1].tensor.shape[-2]), int(item[1].tensor.shape[-1]))
            groups[shape].append(item)
        for group in groups.values():
            filled += self._fill_group(group, teacher)
        return {"filled": filled, "failed": failed}

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one sample: RGB plus cached teacher depth, in shared geometry.

        Args:
            index: Flat dataset index.

        Returns:
            Sample with ``image`` ``[3,S,S]`` and a depth target at the same size.

        Raises:
            EntryMissingError: If the cache entry is unusable.
        """
        row, relpath = self.rows[index], self._relpath(index)
        entry = teacher_cache.read_entry(
            self.spec.path_for(self._keys[index]),
            size=self._sizes[index],
            mtime_ns=self._mtimes[index],
        )
        if entry is None:
            raise EntryMissingError(
                f"Missing teacher cache entry for {relpath}; the sampler must fill it before yielding."
            )
        rgb, (width, height) = read_rgb(self.spec.root / relpath)
        flip = flip_decision(self.seed, self.epoch, row["sample_id"], self.horizontal_flip)
        crop = crop_decision(
            self.seed,
            self.epoch,
            row["sample_id"],
            self.crop_prob,
            self.crop_scale,
            self.crop_ratio,
            width,
            height,
        )
        image = apply_geometry(
            rgb, crop=crop, hw=(self.image_size, self.image_size), flip=flip, source_wh=(width, height)
        )
        depth, valid = self._depth_target(entry, crop, flip)
        return {
            "index": index,
            "sample_id": row["sample_id"],
            "partition": row["partition"],
            "image": image,
            "targets": {
                "depth": {
                    "inverse_depth": depth,
                    "valid_mask": valid,
                    "kind": "teacher",
                    "supervision": "pseudo",
                    "source_valid_fraction": float(valid.float().mean()),
                }
            },
            "geometry": {
                "original_wh": (width, height),
                "output_hw": (self.image_size, self.image_size),
                "horizontal_flip": flip,
                "crop": crop,
            },
        }

    def _relpath(self, index: int) -> str:
        """Return the stored relative path for one index.

        Args:
            index: Flat dataset index.

        Returns:
            Posix relative path.
        """
        return str(self.rows[index]["sample_id"])

    def _record_failure(self, relpath: str, error: BaseException) -> None:
        """Remember one image that could not be labelled.

        Args:
            relpath: Image path that failed.
            error: The exception that stopped it.
        """
        self.failures.append({"path": relpath, "error": f"{type(error).__name__}: {error}"})

    def _fill_group(self, group: list[tuple[int, PreparedImage]], teacher: Teacher) -> int:
        """Label one snapped-shape group, halving on CUDA OOM, and write the entries.

        Args:
            group: Indices paired with prepared images that share one snapped grid.
            teacher: CUDA teacher.

        Returns:
            Number of entries written.
        """
        if not group:
            return 0
        images = [item[1] for item in group]
        try:
            inverse, valid, _sky = teacher.predict(images, None, self.spec.sky_threshold)
        except torch.cuda.OutOfMemoryError:
            if len(images) == 1:
                raise ValueError(
                    "One teacher image does not fit GPU memory; free memory or lower --teacher-resolution."
                ) from None
            torch.cuda.empty_cache()
            middle = len(group) // 2
            return self._fill_group(group[:middle], teacher) + self._fill_group(group[middle:], teacher)
        written = 0
        for (index, prepared), depth, mask in zip(group, inverse, valid, strict=True):
            relpath = self._relpath(index)
            try:
                stored = torch.where(mask, depth, torch.zeros_like(depth)).to(torch.float16).numpy()
                height, width = prepared.original_wh[1], prepared.original_wh[0]
                # Re-stat: the file may have changed between the scan and this fill,
                # and a stale stat would make the entry look fresh forever.
                current = (self.spec.root / relpath).stat()
                meta = {
                    "key": self._keys[index],
                    "source_size": current.st_size,
                    "source_mtime_ns": current.st_mtime_ns,
                    "original_wh": (width, height),
                }
                self._sizes[index] = current.st_size
                self._mtimes[index] = current.st_mtime_ns
                if self.spec.verify_bytes:
                    meta["source_sha256"] = teacher_cache.hash_file(self.spec.root / relpath)
                teacher_cache.write_entry(
                    self.spec.path_for(self._keys[index]),
                    stored,
                    meta,
                    self.spec.tmp_dir,
                    dtype=self.spec.storage_dtype,
                )
                self._verified[index] = 1
                written += 1
            except (OSError, ValueError) as error:
                self._record_failure(relpath, error)
        return written

    def _depth_target(
        self, entry: dict[str, Any], crop: Crop | None, flip: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map a cached teacher map onto the student grid with the shared geometry.

        Args:
            entry: Parsed cache entry holding ``depth`` and ``valid``.
            crop: Fractional crop box expressed against the source image.
            flip: Whether to mirror horizontally.

        Returns:
            Inverse depth and validity at ``image_size``.
        """
        depth = torch.from_numpy(entry["depth"])
        valid = torch.from_numpy(entry["valid"])
        if crop is not None:
            top, left, crop_h, crop_w = pixel_crop(crop, depth.shape[0], depth.shape[1])
            depth = depth[top : top + crop_h, left : left + crop_w]
            valid = valid[top : top + crop_h, left : left + crop_w]
        depth, valid = masked_resize(depth, valid, (self.image_size, self.image_size))
        if flip:
            depth, valid = depth.flip(-1), valid.flip(-1)
        return depth.contiguous(), valid.contiguous()
