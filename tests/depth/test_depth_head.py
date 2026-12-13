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
from omni.depth.training.optim import adamw, parameter_groups, set_adaptation_stage
from omni.depth.training.recipe import DepthRecipe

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
    assert any(grad.count_nonzero() for grad in adapter_grads)
    attention_grads = [parameter.grad for parameter in head.attention.parameters() if parameter.grad is not None]
    assert attention_grads and all(torch.isfinite(grad).all() for grad in attention_grads)
    assert any(grad.count_nonzero() for grad in attention_grads)


def test_optional_layers_train_at_adapter_rate_in_first_stage() -> None:
    head = _head(adapters=True, attention_blocks=2)
    recipe = DepthRecipe(adapt_only_epochs=1, lr=2e-4, lr_preserve=4e-5)
    groups = {
        id(parameter): group
        for group in parameter_groups(head, recipe)
        for parameter in group["params"]
    }
    assert set_adaptation_stage(head, 0, recipe) == "adapter"
    for name, parameter in head.named_parameters():
        is_adapter = name.startswith(("adapters.", "attention.", "neck.reassemble_stage.", "neck.convs."))
        assert parameter.requires_grad == is_adapter, name
        assert groups[id(parameter)]["lr"] == (recipe.lr if is_adapter else recipe.lr_preserve), name
    assert head.attention is not None
    assert groups[id(head.attention.layers[0].norm_attention.weight)]["weight_decay"] == 0
    assert groups[id(head.attention.layers[0].attention.in_proj_weight)]["weight_decay"] == recipe.weight_decay
    assert set_adaptation_stage(head, 1, recipe) == "decoder"
    assert all(parameter.requires_grad for parameter in head.parameters())


def test_resume_legacy_augmented_optimizer_keeps_moments_with_their_parameters() -> None:
    head = nn.Module()
    head.neck = nn.Module()
    head.neck.convs = nn.Linear(2, 2)
    head.head = nn.Linear(2, 2)
    head.adapters = nn.Linear(2, 2)
    head.attention = nn.Linear(2, 2)
    restored = adamw(head, DepthRecipe())
    legacy = torch.optim.AdamW([
        {"name": "adapter_decay", "params": [head.neck.convs.weight]},
        {"name": "adapter_no_decay", "params": [head.neck.convs.bias]},
        {"name": "preserve_decay", "params": [head.head.weight, head.adapters.weight, head.attention.weight]},
        {"name": "preserve_no_decay", "params": [head.head.bias, head.adapters.bias, head.attention.bias]},
    ])
    for index, parameter in enumerate(head.parameters(), start=1):
        parameter.grad = torch.full_like(parameter, index)
    legacy.step()
    restored.load_state_dict(legacy.state_dict())
    for parameter in head.parameters():
        assert torch.equal(restored.state[parameter]["exp_avg"], legacy.state[parameter]["exp_avg"])
    assert head.attention.weight is restored.param_groups[0]["params"][-1]
    assert head.adapters.bias is restored.param_groups[1]["params"][-2]


def test_attention_accepts_a_non_square_grid() -> None:
    """Token attention carries no positional table, so any grid shape works."""
    attention = SceneAttention(DA_V2_CHANNELS, blocks=1, heads=8)
    feature = torch.randn(2, DA_V2_CHANNELS, 13, 17)
    with torch.no_grad():
        assert torch.equal(attention(feature), feature)


def test_projected_attention_starts_as_identity_and_can_learn() -> None:
    attention = SceneAttention(12, dim=8, blocks=1)
    feature = torch.randn(2, 12, 3, 4)
    result = attention(feature)
    assert torch.equal(result, feature)
    result.square().mean().backward()
    grad = attention.layers[0].attention.out_proj.weight.grad
    assert grad is not None and grad.count_nonzero()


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


def test_incomplete_augmented_checkpoint_is_rejected(tmp_path: Path) -> None:
    """Reject missing trained tensors even when they belong to optional layers."""
    model = _fake_model(_head(attention_blocks=1))
    payload = save_depth_head(model, trained=True)
    state = payload["depth_head_state_dict"]
    keys = [name for name in state if name.startswith("attention.")]
    path = tmp_path / "incomplete.pt"

    del state[keys[0]]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="does not fit.*missing"):
        load_depth_head(model, path)

    for name in keys[1:]:
        del state[name]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="architecture metadata"):
        depth_head_architecture(path)


def test_checkpoint_can_initialize_wholly_new_attention_blocks(tmp_path: Path) -> None:
    """Allow adding blocks while still requiring full coverage of the saved blocks."""
    base = nn.Linear(2, 2)
    path = tmp_path / "small-head.pt"
    torch.save(save_depth_head(_fake_model(_head(attention_blocks=1), base), trained=True), path)
    loaded = load_depth_head(_fake_model(_head(attention_blocks=2), base), path)
    assert loaded["initialized_layers"]
    assert all(name.startswith("attention.layers.1.") for name in loaded["initialized_layers"])
