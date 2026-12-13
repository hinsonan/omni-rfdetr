"""Depth-head layers: variant coverage, identity-at-init, and checkpoint compatibility."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from omni.depth.core.checkpoint import (
    depth_head_architecture,
    head_architecture,
    load_depth_head,
    save_depth_head,
)
from omni.depth.head import DA_V2_CHANNELS, DEPTH_LEVELS, DepthHead, FeatureAdapter, SceneAttention

#: ``(variant, resolution, patch)`` for every RF-DETR size, from the upstream configs.
VARIANTS = (
    ("seg-nano", 312, 12),
    ("seg-small", 384, 12),
    ("seg-medium", 432, 12),
    ("seg-large", 504, 12),
    ("seg-xlarge", 624, 12),
    ("seg-2xlarge", 768, 12),
    ("nano", 384, 16),
    ("large", 704, 16),
)


def _head(**kwargs: object) -> DepthHead:
    """Build a small random-initialized head; no pretrained download in tests."""
    options = {"pretrained": False, "attention_blocks": 0}
    options.update(kwargs)
    return DepthHead(**options)  # type: ignore[arg-type]


def _features(grid: int, channels: int = DA_V2_CHANNELS, batch: int = 1) -> list[torch.Tensor]:
    """Four encoder-style maps sharing one grid."""
    return [torch.randn(batch, channels, grid, grid, requires_grad=True) for _ in range(DEPTH_LEVELS)]


@pytest.mark.parametrize(("variant", "resolution", "patch"), VARIANTS)
def test_every_variant_grid_produces_native_depth(variant: str, resolution: int, patch: int) -> None:
    """One head serves every RF-DETR size, whose encoder grid follows resolution/patch."""
    grid = resolution // patch
    head = _head(adapters=True, attention_blocks=1)
    out = head(_features(grid), (resolution, resolution))
    assert out.shape == (1, resolution, resolution), variant
    assert torch.isfinite(out).all() and (out >= 0).all(), variant


def test_wider_encoder_is_adapted_and_rejected_when_unadapted() -> None:
    """A non-384 stage width works with adapters and is refused without them."""
    grids = _features(6, channels=768)
    with pytest.raises(ValueError, match="depth_adapters=True"):
        _head()(grids, (96, 96))
    out = _head(adapters=True, channels=768)(grids, (96, 96))
    assert out.shape == (1, 96, 96)


def test_adapters_and_attention_start_as_the_identity() -> None:
    """Enabling the optional layers cannot disturb a trained decoder until they train."""
    plain = _head()
    augmented = _head(adapters=True, attention_blocks=2)
    augmented.load_state_dict(plain.state_dict(), strict=False)
    grids = [torch.randn(2, DA_V2_CHANNELS, 8, 8) for _ in range(DEPTH_LEVELS)]
    with torch.no_grad():
        assert torch.equal(plain(grids, (64, 64)), augmented(grids, (64, 64)))


def test_adapters_and_attention_receive_gradients() -> None:
    """Only the optional layers are trainable additions to the frozen feature path."""
    head = _head(adapters=True, attention_blocks=1)
    out = head(_features(8), (64, 64))
    out.mean().backward()
    adapter_grads = [parameter.grad for parameter in head.adapters.parameters() if parameter.grad is not None]
    assert adapter_grads and all(torch.isfinite(grad).all() for grad in adapter_grads)
    attention_grads = [parameter.grad for parameter in head.attention.parameters() if parameter.grad is not None]
    assert attention_grads and all(torch.isfinite(grad).all() for grad in attention_grads)


def test_attention_accepts_a_non_square_grid() -> None:
    """Token attention carries no positional table, so any grid shape works."""
    attention = SceneAttention(DA_V2_CHANNELS, blocks=1, heads=8)
    feature = torch.randn(2, DA_V2_CHANNELS, 13, 17)
    with torch.no_grad():
        assert torch.equal(attention(feature), feature)


def test_adapter_is_the_identity_when_widths_match() -> None:
    """A matched-width adapter returns its input exactly before training."""
    adapter = FeatureAdapter(DA_V2_CHANNELS, hidden=16)
    feature = torch.randn(1, DA_V2_CHANNELS, 5, 7)
    with torch.no_grad():
        assert torch.equal(adapter(feature), feature)


def test_head_rejects_the_wrong_map_layout() -> None:
    """The decoder still refuses maps it cannot reassemble."""
    head = _head()
    with pytest.raises(ValueError, match="4-D encoder maps"):
        head(_features(8)[:3], (64, 64))
    with pytest.raises(ValueError, match="built for"):
        _head(channels=256)(_features(8), (64, 64))


def test_layer_counts_and_parameters_are_reported() -> None:
    """The architecture record describes the head without loading tensors."""
    plain = _head()
    assert plain.architecture["adapters"] is False
    assert plain.architecture["attention_blocks"] == 0
    augmented = _head(adapters=True, attention_blocks=3)
    assert augmented.architecture["adapters"] is True
    assert augmented.architecture["attention_blocks"] == 3
    adapters_only = _head(adapters=True)
    adapter_extra = sum(p.numel() for p in adapters_only.parameters()) - sum(p.numel() for p in plain.parameters())
    assert 250_000 < adapter_extra < 400_000
    attention_extra = sum(p.numel() for p in augmented.parameters()) - sum(
        p.numel() for p in adapters_only.parameters()
    )
    assert 3_000_000 < attention_extra < 4_000_000


def _fake_model(head: DepthHead, base: nn.Module | None = None) -> nn.Module:
    """Minimal duck-typed model for the checkpoint helpers."""
    model = nn.Module()
    model.base = nn.Linear(2, 2) if base is None else base
    model.depth_head = head
    model.variant = "seg-nano"
    return model


def test_plain_checkpoint_loads_into_an_augmented_head(tmp_path: Path) -> None:
    """Older checkpoints restore into the new layers, which stay the identity."""
    base = nn.Linear(2, 2)
    plain = _fake_model(_head(), base)
    payload = save_depth_head(plain, trained=True)
    path = tmp_path / "depth_head.pt"
    torch.save(payload, path)
    assert depth_head_architecture(path) == {"adapters": False, "attention_blocks": 0}

    augmented = _fake_model(_head(adapters=True, attention_blocks=2), base)
    info = load_depth_head(augmented, path)
    assert info["initialized_layers"]
    grids = [torch.randn(1, DA_V2_CHANNELS, 6, 6) for _ in range(DEPTH_LEVELS)]
    with torch.no_grad():
        assert torch.equal(plain.depth_head(grids, (48, 48)), augmented.depth_head(grids, (48, 48)))


def test_augmented_checkpoint_does_not_load_into_a_plain_head(tmp_path: Path) -> None:
    """Unexpected adapter tensors are an error, not a silent downgrade."""
    base = nn.Linear(2, 2)
    augmented = _fake_model(_head(adapters=True, attention_blocks=1), base)
    payload = save_depth_head(augmented, trained=True)
    path = tmp_path / "depth_head.pt"
    torch.save(payload, path)
    assert depth_head_architecture(path) == {"adapters": True, "attention_blocks": 1}
    assert head_architecture(augmented.depth_head.state_dict())["attention_blocks"] == 1
    with pytest.raises(ValueError, match="does not fit"):
        load_depth_head(_fake_model(_head(), base), path)
