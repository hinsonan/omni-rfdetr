"""Teacher-side contracts: no global side effects and an optional digest check."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from omni.data.depth.teacher import Teacher, prepare_image


def _bare_teacher() -> Teacher:
    """Build a teacher with stubbed inference so no weights are needed."""
    teacher = object.__new__(Teacher)
    teacher.device = torch.device("cpu")
    teacher.precision = "fp32"

    def fake_forward(batch, label_size, sky_threshold):  # noqa: ANN001, ANN202
        empty = torch.zeros((0, 2, 2))
        return empty, empty.bool(), empty.bool()

    teacher._forward = fake_forward  # type: ignore[method-assign]
    return teacher


def test_predict_restores_global_backend_flags() -> None:
    """A prediction must not leave TF32 settings changed for the training model."""
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        _bare_teacher().predict([], label_size=None, sky_threshold=0.3)
        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False


def test_predict_rejects_mixed_snapped_grids() -> None:
    """The teacher stacks a batch, so a mixed grid must fail loudly."""
    teacher = _bare_teacher()

    class Item:
        def __init__(self, shape: tuple[int, int]) -> None:
            self.tensor = torch.zeros((3, *shape))

    with pytest.raises(ValueError):
        teacher.predict([Item((16, 16)), Item((28, 28))], label_size=None, sky_threshold=0.3)


def test_prepare_image_skips_the_digest_for_stat_keyed_rows(tmp_path) -> None:  # noqa: ANN001
    """An image-directory row carries no sha256, so the lookup must be skipped."""
    path = tmp_path / "frame.png"
    Image.fromarray(np.zeros((48, 64, 3), dtype=np.uint8)).save(path)
    prepared = prepare_image({"path": "frame.png"}, tmp_path, 308, verify_hash=False)
    assert prepared.original_wh == (64, 48)
    assert prepared.tensor.shape[0] == 3


def test_prepare_image_still_verifies_when_asked(tmp_path) -> None:  # noqa: ANN001
    """The collection path keeps its integrity guarantee."""
    path = tmp_path / "frame.png"
    Image.fromarray(np.zeros((48, 64, 3), dtype=np.uint8)).save(path)
    with pytest.raises(ValueError):
        prepare_image({"path": "frame.png", "sha256": "0" * 64}, tmp_path, 308)
