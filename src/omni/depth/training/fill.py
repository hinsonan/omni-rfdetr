"""Batch sampler that fills the teacher cache before a batch reaches a worker.

``FillBatchSampler`` is iterated by ``DataLoader`` in the **main process**, and torch
pulls the next index list from it before enqueueing that batch to the workers. Filling
here therefore cannot race a worker read, and the teacher never enters a worker
process, where a CUDA context would compete with the student for VRAM.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

from torch.utils.data import Sampler

from omni.data.depth.teacher import Teacher


class TeacherFactory:
    """Build exactly one teacher on first use, and stay picklable for workers.

    ``DataLoader`` forks the dataset on Linux, so an attached closure is fine there,
    but spawn and forkserver would fail on one. Storing the device and precision
    instead of a closure keeps the dataset serialisable, and ``__getstate__`` drops
    the live teacher for the same reason.
    """

    def __init__(self, device: Any, teacher_device: Any, precision: str) -> None:
        """Record where the teacher should run.

        Args:
            device: Training device, used when no teacher device is given.
            teacher_device: Explicit teacher device, or ``None`` to co-locate.
            precision: Teacher autocast precision.
        """
        self.device = device
        self.teacher_device = teacher_device
        self.precision = precision
        self._teacher: Teacher | None = None

    def __call__(self) -> Teacher:
        """Return the shared teacher, building it on the first call."""
        if self._teacher is None:
            self._teacher = Teacher(self.teacher_device or self.device, self.precision)
        return self._teacher

    def __getstate__(self) -> dict[str, Any]:
        """Drop the live teacher so the dataset can cross a process boundary."""
        state = dict(self.__dict__)
        state["_teacher"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the recorded settings without a teacher."""
        self.__dict__.update(state)


def make_teacher_factory(
    device: Any, teacher_device: Any, precision: str
) -> TeacherFactory:
    """Return a factory that builds exactly one teacher on first use.

    Args:
        device: The training device, used when no teacher device is given.
        teacher_device: Explicit teacher device, or ``None`` to co-locate.
        precision: Teacher autocast precision.

    Returns:
        A picklable factory returning the shared teacher.
    """
    return TeacherFactory(device, teacher_device, precision)


def attach_teacher(dataset: Any, factory: Callable[[], Teacher]) -> Any:
    """Attach a lazy teacher factory to a dataset so the epoch loop can find it.

    Args:
        dataset: Dataset that advertises ``needs_fill``.
        factory: Lazy teacher factory.

    Returns:
        The same dataset, for chaining.
    """
    dataset.teacher_factory = factory
    return dataset


def estimate_coverage(dataset: Any, sample: int = 2000) -> dict[str, int]:
    """Estimate how much of the cache is already warm without opening every entry.

    Args:
        dataset: Dataset exposing ``missing`` and ``__len__``.
        sample: Evenly strided indices to check.

    Returns:
        ``{"present": n, "total": m}`` over the sampled indices.
    """
    total = len(dataset)
    if total == 0:
        return {"present": 0, "total": 0}
    step = max(1, total // max(1, sample))
    indices = list(range(0, total, step))[:sample]
    missing = dataset.missing(indices)
    return {"present": len(indices) - len(missing), "total": len(indices)}


class FillBatchSampler(Sampler[list[int]]):
    """Yield index batches, filling and repairing the cache before each is yielded.

    A batch whose entries cannot be produced (an unreadable or too-thin image) is
    yielded without them, so one bad file cannot abort a multi-hour cold epoch. The
    skip set is per instance and therefore resets each epoch, which retries transient
    failures on the next pass.
    """

    def __init__(
        self,
        dataset: Any,
        base: Any,
        batch_size: int,
        *,
        teacher_factory: Callable[[], Teacher] | None = None,
        stats: dict[str, int] | None = None,
    ) -> None:
        self.dataset = dataset
        self.base = base
        self.batch_size = int(batch_size)
        self.teacher_factory = teacher_factory
        self.stats = stats if stats is not None else {"filled": 0, "skipped": 0, "missed": 0}
        if stats is None:
            shared = getattr(dataset, "fill_stats", None)
            if isinstance(shared, dict):
                self.stats = shared
        self._teacher: Teacher | None = None
        self._skip: set[int] = set()

    def __len__(self) -> int:
        """Number of batches this sampler will yield, ignoring empty leftovers."""
        return (len(self.base) + self.batch_size - 1) // self.batch_size

    @property
    def skipped_indices(self) -> list[int]:
        """Dataset indices this sampler dropped because they could not be labelled."""
        return sorted(self._skip)

    def __iter__(self) -> Iterator[list[int]]:
        """Yield fitted batches, filling the cache for each before yielding it."""
        chunk: list[int] = []
        for index in self.base:
            chunk.append(int(index))
            if len(chunk) < self.batch_size:
                continue
            batch = self._fit(chunk)
            chunk = []
            if batch:
                yield batch
        if chunk:
            batch = self._fit(chunk)
            if batch:
                yield batch

    def _fit(self, indices: Sequence[int]) -> list[int]:
        """Fill one batch's cache misses and drop samples that cannot be labelled.

        Args:
            indices: Dataset indices for one batch.

        Returns:
            The indices that are ready to load, which may be shorter than ``indices``.
        """
        keep = [index for index in indices if index not in self._skip]
        if not keep:
            return []
        missing = self.dataset.missing(keep)
        if missing:
            self.stats["missed"] += len(missing)
            teacher = self._ensure_teacher()
            counts = self.dataset.fill(missing, teacher)
            self.stats["filled"] += int(counts.get("filled", 0))
            # Re-check only what was attempted; the rest was verified a moment ago.
            still = set(self.dataset.missing(missing))
            if still and not self.stats.get("warned"):
                self.stats["warned"] = 1
                print(
                    f"Warning: {len(still)} image(s) could not be labelled; batches shrink and the "
                    "learning-rate schedule was sized for more steps.",
                    flush=True,
                )
            for index in still:
                self._skip.add(index)
                self.stats["skipped"] += 1
            keep = [index for index in keep if index not in still]
        return keep

    def _ensure_teacher(self) -> Teacher:
        """Build the teacher on the first miss and reuse it thereafter.

        Returns:
            The shared teacher.

        Raises:
            ValueError: If the dataset has misses but no teacher factory was attached.
        """
        if self._teacher is None:
            factory = self.teacher_factory or getattr(self.dataset, "teacher_factory", None)
            if factory is None:
                raise ValueError("Cache misses require a teacher factory; attach one before iterating.")
            self._teacher = factory()
        return self._teacher


def batch_sampler_for(
    dataset: Any,
    base: Any,
    *,
    batch_size: int,
    needs_fill: bool,
    stats: dict[str, int] | None = None,
) -> Any:
    """Wrap a base sampler in a fill sampler when the dataset needs one.

    Args:
        dataset: Dataset the indices refer to.
        base: Base ``Sampler`` of indices.
        batch_size: Batch size to group indices into.
        needs_fill: Whether the dataset reads a teacher cache.
        stats: Optional shared counters.

    Returns:
        A ``FillBatchSampler`` when ``needs_fill`` is set, otherwise a plain
        ``torch.utils.data.BatchSampler``.
    """
    if needs_fill:
        return FillBatchSampler(
            dataset,
            base,
            batch_size,
            teacher_factory=getattr(dataset, "teacher_factory", None),
            stats=stats,
        )
    from torch.utils.data import BatchSampler

    return BatchSampler(base, batch_size, drop_last=False)
