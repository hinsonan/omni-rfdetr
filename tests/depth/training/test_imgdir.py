"""End-to-end checks for image-directory depth training with a fake teacher."""

from __future__ import annotations

import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import RandomSampler

from omni.core.storage import RootResolver
from omni.data import teacher_cache
from omni.data.image_source import scan_image_directory
from omni.data.teacher_cache import CacheSpec
from omni.depth.training import imgdir
from omni.depth.training.fill import (
    FillBatchSampler,
    attach_teacher,
    estimate_coverage,
    make_teacher_factory,
)
from omni.depth.training.imgdir import build_imgdir_datasets

TEACHER_REVISION = "f465978e618db8cc79c83b8bbf24964857db1875"
CODE_REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"


class FakeTeacher:
    """Return a smooth ramp on the prepared grid and count calls."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, batch, label_size, sky_threshold):  # noqa: ANN001, ANN201
        """Return a deterministic inverse-depth ramp per image."""
        self.calls += 1
        outputs = []
        for item in batch:
            height, width = item.tensor.shape[-2:]
            ramp = torch.linspace(0.2, 1.0, height * width).reshape(height, width)
            outputs.append(ramp)
        depth = torch.stack(outputs)
        valid = torch.ones_like(depth, dtype=torch.bool)
        sky = torch.zeros_like(depth, dtype=torch.bool)
        return depth, valid, sky


class Recipe:
    """Minimal recipe surface the dataset builder reads."""

    seed = 7
    horizontal_flip = 0.0
    crop_prob = 0.0
    crop_scale = (0.5, 1.0)
    crop_ratio = (0.75, 1.33)


@pytest.fixture()
def image_tree(tmp_path):  # noqa: ANN001, ANN201
    """Create 12 small images plus a cache root and a split."""
    images = tmp_path / "images"
    images.mkdir()
    for index in range(12):
        array = np.full((48, 64, 3), index * 10, dtype=np.uint8)
        Image.fromarray(array).save(images / f"{index:04d}.png")
    cache = tmp_path / "cache"
    cache.mkdir()
    rows = scan_image_directory(images, holdout_fraction=0.34, split_out=cache / "splits")
    return images, cache, rows


def _spec(images, cache):  # noqa: ANN001, ANN202
    return CacheSpec(
        root=images,
        cache=cache,
        teacher_revision=TEACHER_REVISION,
        code_revision=CODE_REVISION,
        teacher_precision="fp32",
        sky_threshold=0.3,
        preprocess="da3-upper-bound-308",
    )


def test_first_epoch_fills_and_second_epoch_calls_no_teacher(image_tree) -> None:
    """A cold pass fills the cache; a warm pass must not construct a teacher."""
    images, cache, rows = image_tree
    spec = _spec(images, cache)
    train, _valid = build_imgdir_datasets(rows, spec, image_size=64, recipe=Recipe)
    assert estimate_coverage(train, sample=100)["present"] == 0

    fake = FakeTeacher()
    attach_teacher(train, lambda: fake)
    first = list(FillBatchSampler(train, RandomSampler(train), 4))
    assert fake.calls >= 1
    assert estimate_coverage(train, sample=100)["present"] == estimate_coverage(train, sample=100)["total"]

    calls_after_first = fake.calls
    second = list(FillBatchSampler(train, RandomSampler(train), 4))
    assert fake.calls == calls_after_first, "epoch 2 must not call the teacher"
    assert sorted(i for batch in first for i in batch) == sorted(i for batch in second for i in batch)


def test_samples_share_geometry_and_depth_matches_image(image_tree) -> None:
    """The returned target lives on the student grid and equals its own mask."""
    images, cache, rows = image_tree
    spec = _spec(images, cache)
    train, _valid = build_imgdir_datasets(rows, spec, image_size=64, recipe=Recipe)
    fake = FakeTeacher()
    attach_teacher(train, lambda: fake)
    list(FillBatchSampler(train, RandomSampler(train), 4))

    sample = train[0]
    image = sample["image"]
    depth = sample["targets"]["depth"]["inverse_depth"]
    valid = sample["targets"]["depth"]["valid_mask"]
    assert tuple(image.shape) == (3, 64, 64)
    assert tuple(depth.shape) == (64, 64)
    assert tuple(valid.shape) == (64, 64)
    assert torch.equal(valid, depth > 0)
    assert float(depth[valid].min()) > 0


def test_missing_entry_raises_instead_of_calling_a_teacher(image_tree) -> None:
    """A cold entry read is loud; workers must never label on demand."""
    images, cache, rows = image_tree
    spec = _spec(images, cache)
    train, _valid = build_imgdir_datasets(rows, spec, image_size=64, recipe=Recipe)
    with pytest.raises(RuntimeError):
        _ = train[0]


def test_unreadable_image_is_skipped_not_fatal(image_tree) -> None:
    """One bad file shrinks a batch and is recorded instead of aborting the epoch."""
    images, cache, rows = image_tree
    (images / "0003.png").write_bytes(b"not an image")
    spec = _spec(images, cache)
    cached = scan_image_directory(images, holdout_fraction=0.34, split_out=cache / "splits2")
    train, _valid = build_imgdir_datasets(cached, spec, image_size=64, recipe=Recipe)
    fake = FakeTeacher()
    attach_teacher(train, lambda: fake)
    sampler = FillBatchSampler(train, RandomSampler(train), 12)
    batches = list(sampler)
    yielded = sum(len(batch) for batch in batches)
    assert yielded < len(train)
    assert sampler.stats["skipped"] >= 1
    assert train.failures


def test_make_teacher_factory_returns_a_callable() -> None:
    """The factory is lazy: building it must not construct a teacher."""
    factory = make_teacher_factory(torch.device("cpu"), None, "fp32")
    assert callable(factory)


@pytest.mark.parametrize("verify_bytes", [False, True])
def test_set_epoch_reopens_entries_only_when_bytes_are_reverified(image_tree, verify_bytes) -> None:
    """Epoch 2+ must not re-open verified entries unless byte verification is enabled."""
    images, cache, rows = image_tree
    spec = CacheSpec(
        root=images,
        cache=cache,
        teacher_revision=TEACHER_REVISION,
        code_revision=CODE_REVISION,
        teacher_precision="fp32",
        sky_threshold=0.3,
        preprocess="da3-upper-bound-308",
        verify_bytes=verify_bytes,
    )
    train, _ = build_imgdir_datasets(rows, spec, image_size=32, recipe=Recipe())
    indices = list(range(len(train)))
    train.fill(train.missing(indices), FakeTeacher())
    train.set_epoch(1)
    with mock.patch.object(teacher_cache, "read_entry", wraps=teacher_cache.read_entry) as read:
        assert train.missing(indices) == []
    assert read.call_count == (len(indices) if verify_bytes else 0)


def test_dataset_pickles_and_rebuilds_its_runtime_helpers(image_tree) -> None:
    """A spawned DataLoader worker can receive the dataset without live threads."""
    images, cache, rows = image_tree
    spec = _spec(images, cache)
    train, _valid = build_imgdir_datasets(
        rows, spec, image_size=64, recipe=Recipe, check_source_stat=True
    )
    clone = pickle.loads(pickle.dumps(train))
    assert clone.missing(list(range(len(clone)))) == list(range(len(clone)))
    train.close()
    assert train.missing(list(range(len(train)))) == list(range(len(train)))
    train.close()


@pytest.mark.parametrize("refresh", [True, False])
def test_changed_source_refreshes_for_index_rows_and_fails_for_snapshots(image_tree, refresh) -> None:
    """A split index refreshes a changed stat; a run-local snapshot still fails on it."""
    images, cache, rows = image_tree
    spec = _spec(images, cache)
    train, _valid = build_imgdir_datasets(rows, spec, image_size=64, recipe=Recipe)
    train.fill(train.missing(list(range(len(train)))), FakeTeacher())
    train.close()
    (images / train.rows[0]["sample_id"]).write_bytes(b"different-size")
    checked, _valid = build_imgdir_datasets(
        rows, spec, image_size=64, recipe=Recipe, check_source_stat=True, refresh_source_stat=refresh
    )
    if refresh:
        assert checked.missing([0]) == [0]
        assert checked.refreshed == 1
    else:
        with pytest.raises(ValueError, match="changed or is missing"):
            checked.missing([0])
    checked.close()


def test_source_resolver_is_built_once_for_a_parallel_batch(image_tree, monkeypatch) -> None:
    """Parallel verification must share one resolver instead of building one per worker."""
    images, cache, rows = image_tree
    spec = _spec(images, cache)
    built: list[RootResolver] = []

    class CountingResolver(RootResolver):
        """Record each construction before delegating to the real resolver."""

        def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            built.append(self)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(imgdir, "RootResolver", CountingResolver)
    train, _valid = build_imgdir_datasets(rows, spec, image_size=64, recipe=Recipe, check_source_stat=True)
    try:
        assert train.missing(list(range(4))) == list(range(4))
        assert len(built) == 1
    finally:
        train.close()


def test_helpers_are_rebuilt_in_a_forked_process(image_tree) -> None:
    """A dataset inherited across fork must not reuse the parent's verification pool."""
    images, cache, rows = image_tree
    spec = _spec(images, cache)
    train, _valid = build_imgdir_datasets(rows, spec, image_size=64, recipe=Recipe, check_source_stat=True)
    try:
        assert train.missing(list(range(4))) == list(range(4))
        with mock.patch.object(imgdir.os, "getpid", return_value=os.getpid() + 1):
            with mock.patch.object(imgdir, "ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool:
                assert train.missing(list(range(4))) == list(range(4))
        assert pool.call_count == 1
    finally:
        train.close()
