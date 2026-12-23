"""Prefill of the image-directory teacher cache, with a fake teacher and real PNG inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from omni.data.depth import teacher_cache
from omni.data.depth.cache_fill import fill_cache
from omni.data.depth.label_config import CODE_REVISION, MODEL_REVISION
from omni.data.depth.teacher_cache import CacheSpec, estimate_entry_bytes

RESOLUTION = 308
LANDSCAPE_COUNT = 120
TOTAL = LANDSCAPE_COUNT + 1


class FakeTeacher:
    """Return a deterministic inverse-depth ramp per image and record each batch's shape."""

    def __init__(self) -> None:
        self.batches: list[list[tuple[int, int]]] = []

    def predict(self, batch: list[Any], label_size: Any, sky_threshold: float) -> tuple[torch.Tensor, ...]:
        """Return ramps shaped like the prepared grid, one per image."""
        self.batches.append([tuple(item.tensor.shape[-2:]) for item in batch])
        outputs = []
        for item in batch:
            height, width = item.tensor.shape[-2:]
            outputs.append(torch.linspace(0.2, 1.0, height * width).reshape(height, width))
        depth = torch.stack(outputs)
        valid = torch.ones_like(depth, dtype=torch.bool)
        sky = torch.zeros_like(depth, dtype=torch.bool)
        return depth, valid, sky


def _write_png(path: Path, height: int, width: int, value: int) -> None:
    """Write one solid-colour PNG, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((height, width, 3), value, dtype=np.uint8)).save(path)


def _make_corpus(images: Path) -> Path:
    """Write landscape images in one grid plus one portrait image in another.

    The count clears the scanner's validation-split floor for the seeded draw.
    """
    for index in range(LANDSCAPE_COUNT):
        _write_png(images / f"landscape_{index:03d}.png", 48, 64, index % 250)
    _write_png(images / "portrait.png", 64, 48, 200)
    return images


@pytest.fixture()
def image_tree(tmp_path: Path) -> Path:
    """Mixed-shape corpus under ``images``."""
    return _make_corpus(tmp_path / "images")


def _factory(teacher: FakeTeacher) -> Any:
    """Return a factory that counts how often the teacher is built."""
    calls = []

    def build() -> FakeTeacher:
        calls.append(1)
        return teacher

    build.calls = calls  # type: ignore[attr-defined]
    return build


def _fill(images: Path, cache: Path, teacher: FakeTeacher, **overrides: Any) -> dict[str, Any]:
    """Run ``fill_cache`` on CPU with the fake teacher."""
    options: dict[str, Any] = {
        "teacher_resolution": RESOLUTION,
        "teacher_precision": "fp32",
        "device": "cpu",
        "teacher_factory": _factory(teacher),
    }
    options.update(overrides)
    return fill_cache(images, cache, **options)


def _spec(images: Path, cache: Path) -> CacheSpec:
    """Return the spec the trainer builds for the same flags."""
    return CacheSpec(
        root=images.resolve(),
        cache=cache.resolve(),
        teacher_revision=MODEL_REVISION,
        code_revision=CODE_REVISION,
        teacher_precision="fp32",
        sky_threshold=0.3,
        preprocess=f"da3-upper-bound-{RESOLUTION}",
    )


def _present(images: Path, cache: Path, name: str) -> Any:
    """Read one image's cache entry, or ``None`` if it was not written."""
    spec = _spec(images, cache)
    stat = (images / name).stat()
    return teacher_cache.read_entry(
        spec.path_for(spec.key_for(name)), size=stat.st_size, mtime_ns=stat.st_mtime_ns
    )


def test_estimate_honours_aspect_ratio_and_rejects_unknown_dtype() -> None:
    assert estimate_entry_bytes(100, aspect_ratio=1.0) == 100 * 100 * 2 + 4096
    with pytest.raises(ValueError, match="Unsupported storage dtype"):
        estimate_entry_bytes(504, "int8")


def test_cold_fill_writes_every_entry_the_trainer_reads(image_tree: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    summary = _fill(image_tree, cache, FakeTeacher())
    assert summary["total"] == TOTAL
    assert summary["already_present"] == 0
    assert summary["filled"] == TOTAL
    assert summary["failed"] == 0
    assert summary["failures"] == []
    spec = _spec(image_tree, cache)
    for path in sorted(image_tree.rglob("*.png")):
        relpath = path.relative_to(image_tree).as_posix()
        stat = path.stat()
        entry = teacher_cache.read_entry(
            spec.path_for(spec.key_for(relpath)), size=stat.st_size, mtime_ns=stat.st_mtime_ns
        )
        assert entry is not None, relpath
        assert entry["depth"].shape == entry["teacher_hw"]


def test_index_records_the_trainer_identity(image_tree: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _fill(image_tree, cache, FakeTeacher())
    index = teacher_cache.load_index(cache)
    assert index["kind"] == "omni-teacher-cache"
    assert index["image_root"] == str(image_tree.resolve())
    assert index["preprocess"] == f"da3-upper-bound-{RESOLUTION}"
    assert index["teacher"]["revision"] == MODEL_REVISION


def test_warm_rerun_skips_everything_and_builds_no_teacher(image_tree: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _fill(image_tree, cache, FakeTeacher())
    teacher = FakeTeacher()
    factory = _factory(teacher)
    summary = fill_cache(
        image_tree,
        cache,
        teacher_resolution=RESOLUTION,
        teacher_precision="fp32",
        device="cpu",
        teacher_factory=factory,
    )
    assert summary["already_present"] == TOTAL
    assert summary["filled"] == 0
    assert teacher.batches == []
    assert factory.calls == []


def test_max_images_truncates_in_sorted_order(image_tree: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    summary = _fill(image_tree, cache, FakeTeacher(), max_images=2)
    assert summary["total"] == 2
    assert summary["filled"] == 2
    assert all(_present(image_tree, cache, name) is None for name in ("landscape_002.png", "landscape_003.png"))


def test_shapes_are_bucketed_and_batches_are_capped(image_tree: Path, tmp_path: Path) -> None:
    teacher = FakeTeacher()
    _fill(image_tree, tmp_path / "cache", teacher, batch_size=4)
    assert teacher.batches
    for batch in teacher.batches:
        assert len(batch) <= 4
        assert len(set(batch)) == 1
    assert sum(len(batch) for batch in teacher.batches) == TOTAL


def test_unreadable_image_is_recorded_and_others_still_fill(image_tree: Path, tmp_path: Path) -> None:
    (image_tree / "broken.png").write_bytes(b"not a png")
    summary = _fill(image_tree, tmp_path / "cache", FakeTeacher())
    assert summary["total"] == TOTAL + 1
    assert summary["filled"] == TOTAL
    assert summary["failed"] == 1
    assert summary["failures"][0]["path"] == "broken.png"
    assert summary["failures"][0]["error"].startswith(("UnidentifiedImageError", "OSError"))


def test_cache_bound_to_another_root_is_refused(image_tree: Path, tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    _fill(image_tree, cache, FakeTeacher())
    other = _make_corpus(tmp_path / "other")
    with pytest.raises(ValueError, match="belongs to image root"):
        _fill(other, cache, FakeTeacher())


def test_non_positive_counts_are_rejected(image_tree: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        _fill(image_tree, tmp_path / "cache", FakeTeacher(), batch_size=0)
    with pytest.raises(ValueError, match="max_images"):
        _fill(image_tree, tmp_path / "cache", FakeTeacher(), max_images=0)


def test_small_directory_fills_without_split_floor(tmp_path: Path) -> None:
    tiny = tmp_path / "tiny"
    tiny.mkdir()
    for index in range(3):
        Image.new("RGB", (42, 28), color=(index * 40, 10, 20)).save(tiny / f"img_{index}.png")
    summary = _fill(tiny, tmp_path / "cache", FakeTeacher())
    assert summary["total"] == 3
    assert summary["filled"] == 3
    assert summary["failed"] == 0
