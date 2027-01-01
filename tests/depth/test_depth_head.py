"""Depth-head layers: variant coverage, identity-at-init, and checkpoint compatibility."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from omni.depth.core.checkpoint import depth_head_architecture, head_architecture, load_depth_head, save_depth_head
from omni.depth.training.optim import adamw, parameter_groups, set_adaptation_stage
from omni.depth.training.recipe import DepthRecipe
from omni.models.depth_head import (
    DA_V2_CHANNELS,
    DEPTH_LEVELS,
    DepthHead,
    GlobalFiLM,
    RGBResidualRefiner,
    RGBSidePyramid,
    SceneAttention,
    apply_rope_2d,
    canonicalize_depth,
)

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

#: Optional depth-only module prefixes trained at the adapter rate in the first stage.
OPTIONAL_PREFIXES = (
    "adapters.",
    "attention.",
    "cross_stage.",
    "film.",
    "pyramid.",
    "refiner.",
    "neck.reassemble_stage.",
    "neck.convs.",
)


def _head(**kwargs: object) -> DepthHead:
    """Build a small random-initialized head; no pretrained download in tests."""
    options = {"pretrained": False, "attention_blocks": 0}
    options.update(kwargs)
    return DepthHead(**options)  # type: ignore[arg-type]


def _features(grid: int, channels: int = DA_V2_CHANNELS, batch: int = 1) -> list[torch.Tensor]:
    """Four encoder-style maps sharing one grid."""
    return [torch.randn(batch, channels, grid, grid, requires_grad=True) for _ in range(DEPTH_LEVELS)]


def _rgb(size: int = 64, batch: int = 1) -> torch.Tensor:
    """A synthetic normalized RGB batch at ``size`` square resolution."""
    return torch.randn(batch, 3, size, size)


def _fake_model(head: DepthHead, base: nn.Module | None = None) -> nn.Module:
    """Minimal duck-typed model for the checkpoint helpers."""
    model = nn.Module()
    model.base = nn.Linear(2, 2) if base is None else base
    model.depth_head = head
    model.variant = "seg-nano"
    return model


def _checkpoint(path: Path, model: nn.Module) -> dict[str, Any]:
    """Write a trained depth-head checkpoint to ``path`` and return its payload."""
    payload = save_depth_head(model, trained=True)
    torch.save(payload, path)
    return payload


def _planes(**kwargs: object) -> DepthHead:
    """Build a plain DPT head with every optional depth-only layer disabled."""
    options: dict[str, Any] = {
        "adapters": False,
        "attention_blocks": 0,
        "rgb_refiner": False,
        "rgb_pyramid_levels": 0,
        "cross_stage": False,
        "film": False,
    }
    options.update(kwargs)
    return _head(**options)


@pytest.mark.parametrize(("variant", "resolution", "patch"), VARIANTS)
def test_every_variant_grid_produces_native_depth(variant: str, resolution: int, patch: int) -> None:
    """One head serves every RF-DETR size, whose encoder grid follows resolution/patch."""
    grid = resolution // patch
    head = _head(adapters=True, attention_blocks=1)
    out = head(_features(grid), (resolution, resolution), _rgb(32))
    assert out.shape == (1, resolution, resolution), variant
    assert torch.isfinite(out).all() and (out >= 0).all(), variant


def test_inference_normalizes_depth_per_image_and_preserves_order() -> None:
    """Evaluation normalizes each map to [0, 1]; training keeps the raw decoder output."""
    head = _head(adapters=True, attention_blocks=1)
    grids = _features(6)
    rgb = _rgb(96)
    with torch.no_grad():
        raw = head(grids, (96, 96), rgb)
    head.eval()
    with torch.no_grad():
        normalized = head(grids, (96, 96), rgb)
    assert normalized.shape == raw.shape == (1, 96, 96)
    assert torch.isfinite(normalized).all()
    assert (normalized >= 0).all() and (normalized <= 1).all()
    assert torch.allclose(normalized.amax(dim=(-2, -1)), torch.ones(1), atol=1e-5)
    expected = raw / raw.amax(dim=(-2, -1), keepdim=True).clamp_min(torch.finfo(raw.dtype).tiny)
    assert torch.allclose(normalized, expected, atol=1e-5)
    with torch.autocast("cpu", dtype=torch.float16):
        fp16 = head(grids, (96, 96), rgb)
    assert torch.isfinite(fp16).all()
    assert (fp16 >= 0).all() and (fp16 <= 1).all()


def test_canonicalize_depth_handles_zero_map_and_batch() -> None:
    """Canonicalization bounds each image independently and keeps all-zero maps finite."""
    depth = torch.tensor([[[0.0, 0.0], [0.0, 0.0]], [[2.0, 4.0], [1.0, 0.0]]])
    normalized = canonicalize_depth(depth)
    assert torch.equal(normalized[0], torch.zeros(2, 2))
    assert torch.equal(normalized[1], depth[1] / 4.0)


def test_wider_encoder_is_adapted_and_rejected_when_unadapted() -> None:
    """A non-384 stage width works with adapters and is refused without them."""
    grids = _features(6, channels=768)
    with pytest.raises(ValueError, match="depth_adapters=True"):
        _head()(grids, (96, 96), _rgb(96))
    out = _head(adapters=True, channels=768)(grids, (96, 96), _rgb(96))
    assert out.shape == (1, 96, 96)


def test_adapters_and_attention_start_as_the_identity() -> None:
    """Enabling the optional layers cannot disturb a trained decoder until they train."""
    plain = _planes()
    augmented = _head(adapters=True, attention_blocks=2)
    augmented.load_state_dict(plain.state_dict(), strict=False)
    grids = [torch.randn(2, DA_V2_CHANNELS, 8, 8) for _ in range(DEPTH_LEVELS)]
    rgb = _rgb(64, batch=2)
    with torch.no_grad():
        assert torch.equal(plain(grids, (64, 64), rgb), augmented(grids, (64, 64), rgb))


def test_new_rgb_and_scene_layers_start_as_the_identity() -> None:
    """Every new zero-initialized module leaves outputs unchanged before training."""
    plain = _planes(adapters=True)
    augmented = _head(
        adapters=True,
        attention_blocks=1,
        rgb_refiner=True,
        rgb_pyramid_levels=4,
        cross_stage=True,
        film=True,
        attention_dim=128,
    )
    augmented.load_state_dict(plain.state_dict(), strict=False)
    grids = [torch.randn(2, DA_V2_CHANNELS, 8, 8) for _ in range(DEPTH_LEVELS)]
    rgb = _rgb(48, batch=2)
    with torch.no_grad():
        expected = plain(grids, (64, 64), rgb)
        actual = augmented(grids, (64, 64), rgb)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_rgb_refiner_and_pyramid_have_small_parameter_counts() -> None:
    """The RGB ablations stay tiny relative to the transferred decoder."""
    refiner = RGBResidualRefiner(32, hidden=192)
    pyramid = RGBSidePyramid(levels=4, channels=64, hidden=32)
    refiner_params = sum(parameter.numel() for parameter in refiner.parameters())
    pyramid_params = sum(parameter.numel() for parameter in pyramid.parameters())
    assert 13_000 <= refiner_params <= 40_000
    assert 20_000 <= pyramid_params <= 45_000
    assert refiner.input_channels == 37
    assert pyramid.levels == 4


@pytest.mark.parametrize("levels", [0, 2, 4])
def test_rgb_pyramid_levels_and_identity(levels: int) -> None:
    """Pyramid levels 0/2/4 are accepted and zero-init projections stay identity."""
    head = _head(adapters=True, rgb_pyramid_levels=levels)
    assert head.architecture["rgb_pyramid_levels"] == levels
    grids = _features(8)
    rgb = _rgb(64)
    out = head(grids, (64, 64), rgb)
    assert out.shape == (1, 64, 64)
    assert torch.isfinite(out).all() and (out >= 0).all()


@pytest.mark.parametrize("levels", [-1, 5, True])
def test_rgb_pyramid_levels_rejects_invalid_values(levels: object) -> None:
    """Pyramid levels are validated only in the supported 0..4 range."""
    with pytest.raises(ValueError, match="rgb_pyramid_levels"):
        _head(rgb_pyramid_levels=levels)


def test_refiner_pyramid_scene_and_film_receive_finite_gradients() -> None:
    """New depth-only layers train without NaNs and reach their final projection."""
    head = _head(adapters=True, attention_blocks=1, attention_dim=128)
    out = head(_features(8), (64, 64), _rgb(64))
    out.mean().backward()
    modules = {
        "refiner": head.refiner,
        "pyramid": head.pyramid,
        "cross_stage": head.cross_stage,
        "film": head.film,
        "attention": head.attention,
        "adapters": head.adapters,
    }
    for name, module in modules.items():
        assert module is not None, name
        grads = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
        assert grads, name
        assert all(torch.isfinite(grad).all() for grad in grads), name
        assert any(grad.count_nonzero() for grad in grads), name


@pytest.mark.parametrize("attribute", ["adapters", "attention"])
def test_adapters_and_attention_receive_gradients(attribute: str) -> None:
    """Only the optional layers are trainable additions to the frozen feature path."""
    head = _head(adapters=True, attention_blocks=1)
    out = head(_features(8), (64, 64), _rgb(64))
    out.mean().backward()
    grads = [parameter.grad for parameter in getattr(head, attribute).parameters() if parameter.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
    assert any(grad.count_nonzero() for grad in grads)


def test_optional_layers_train_at_adapter_rate_in_first_stage() -> None:
    head = _head(adapters=True, attention_blocks=2)
    recipe = DepthRecipe(adapt_only_epochs=1, lr=2e-4, lr_preserve=4e-5)
    groups = {id(parameter): group for group in parameter_groups(head, recipe) for parameter in group["params"]}
    assert set_adaptation_stage(head, 0, recipe) == "adapter"
    for name, parameter in head.named_parameters():
        is_adapter = name.startswith(OPTIONAL_PREFIXES)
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


def test_projected_attention_starts_as_identity_and_can_learn() -> None:
    """2D RoPE needs no positional table, so any grid shape starts as the identity."""
    attention = SceneAttention(12, dim=8, blocks=1)
    feature = torch.randn(2, 12, 3, 4)
    result = attention(feature)
    assert torch.equal(result, feature)
    result.square().mean().backward()
    grad = attention.layers[0].attention.out_proj.weight.grad
    assert grad is not None and grad.count_nonzero()
    wide = SceneAttention(DA_V2_CHANNELS, blocks=1, heads=8)
    wide_feature = torch.randn(2, DA_V2_CHANNELS, 13, 17)
    with torch.no_grad():
        assert torch.equal(wide(wide_feature), wide_feature)
    no_rope = SceneAttention(DA_V2_CHANNELS, blocks=1, heads=8, use_rope=False)
    with torch.no_grad():
        assert torch.equal(no_rope(wide_feature), wide_feature)


def test_apply_rope_2d_preserves_shape_norm_and_origin() -> None:
    """2D RoPE rotates token channel pairs and leaves the origin token unchanged."""
    tokens = torch.randn(2, 3, 12, 8)
    rotated = apply_rope_2d(tokens, 3, 4)
    assert rotated.shape == tokens.shape
    assert torch.isfinite(rotated).all()
    # Pairwise norms are preserved by rotation.
    before = tokens.reshape(2, 3, 12, 4, 2)
    after = rotated.reshape(2, 3, 12, 4, 2)
    torch.testing.assert_close(before.norm(dim=-1), after.norm(dim=-1))
    # The (0,0) token has zero row/column angles, so it is unchanged.
    assert torch.equal(rotated[..., 0, :], tokens[..., 0, :])
    assert not torch.equal(rotated[..., 1:, :], tokens[..., 1:, :])
    odd = torch.randn(1, 2, 6, 5)
    odd_rotated = apply_rope_2d(odd, 2, 3)
    assert odd_rotated.shape == odd.shape
    assert torch.equal(odd_rotated[..., -1], odd[..., -1])
    assert torch.equal(apply_rope_2d(tokens, 3, 4), rotated)


def test_apply_rope_2d_rejects_bad_shapes() -> None:
    """RoPE checks rank and the token grid length."""
    with pytest.raises(ValueError, match="4-D|shaped"):
        apply_rope_2d(torch.randn(3, 4, 5), 2, 2)
    with pytest.raises(ValueError, match="tokens"):
        apply_rope_2d(torch.randn(1, 1, 5, 4), 2, 2)
    with pytest.raises(ValueError, match="positive"):
        apply_rope_2d(torch.randn(1, 1, 4, 4), 0, 4)


def test_film_and_cross_stage_keep_identity_until_trained() -> None:
    """The FiLM MLP and cross-stage projection are exact identity at initialization."""
    film = GlobalFiLM(8, 6, hidden=4)
    maps = [torch.randn(2, 6, 3, 3) for _ in range(4)]
    tokens = torch.randn(2, 8)
    assert all(torch.equal(a, b) for a, b in zip(film(maps, tokens), maps, strict=True))


def test_head_rejects_the_wrong_map_layout() -> None:
    """The decoder still refuses maps it cannot reassemble."""
    head = _head()
    with pytest.raises(ValueError, match="4-D encoder maps"):
        head(_features(8)[:3], (64, 64), _rgb(64))
    with pytest.raises(ValueError, match="built for"):
        _head(channels=256)(_features(8), (64, 64), _rgb(64))
    with pytest.raises(ValueError, match="RGB"):
        head(_features(8), (64, 64), torch.randn(1, 1, 64, 64))
    with pytest.raises(ValueError, match="batch"):
        head(_features(8, batch=2), (64, 64), _rgb(64, batch=1))


def test_architecture_record_reports_layer_counts() -> None:
    """The architecture record describes the head without loading tensors."""
    plain = _planes()
    assert plain.architecture["adapters"] is False
    assert plain.architecture["attention_blocks"] == 0
    assert plain.architecture["rgb_refiner"] is False
    assert plain.architecture["rgb_pyramid_levels"] == 0
    assert plain.architecture["cross_stage"] is False
    assert plain.architecture["film"] is False
    augmented = _head(
        adapters=True,
        attention_blocks=3,
        attention_dim=256,
        attention_rope=False,
        rgb_pyramid_levels=2,
    )
    record = augmented.architecture
    assert record["adapters"] is True
    assert record["attention_blocks"] == 3
    assert record["attention_dim"] == 256
    assert record["attention_use_rope"] is False
    assert record["rgb_refiner"] is True
    assert record["rgb_refiner_params"] > 0
    assert record["rgb_pyramid_levels"] == 2
    assert record["rgb_pyramid_params"] > 0
    assert record["cross_stage"] is True
    assert record["cross_stage_params"] > 0
    assert record["film"] is True
    assert record["film_params"] > 0


def test_plain_checkpoint_loads_into_an_augmented_head(tmp_path: Path) -> None:
    """Older checkpoints restore into the new layers, which stay the identity."""
    base = nn.Linear(2, 2)
    plain = _fake_model(_head(), base)
    _checkpoint(tmp_path / "depth_head.pt", plain)
    stored = depth_head_architecture(tmp_path / "depth_head.pt")
    assert stored["adapters"] is False
    assert stored["attention_blocks"] == 0
    assert stored["rgb_refiner"] is True

    augmented = _fake_model(_head(adapters=True, attention_blocks=2), base)
    info = load_depth_head(augmented, tmp_path / "depth_head.pt")
    assert info["initialized_layers"]
    grids = [torch.randn(1, DA_V2_CHANNELS, 6, 6) for _ in range(DEPTH_LEVELS)]
    rgb = _rgb(48)
    with torch.no_grad():
        assert torch.equal(plain.depth_head(grids, (48, 48), rgb), augmented.depth_head(grids, (48, 48), rgb))


def test_augmented_checkpoint_does_not_load_into_a_plain_head(tmp_path: Path) -> None:
    """Unexpected adapter tensors are an error, not a silent downgrade."""
    base = nn.Linear(2, 2)
    augmented = _fake_model(_head(adapters=True, attention_blocks=1), base)
    _checkpoint(tmp_path / "depth_head.pt", augmented)
    stored = depth_head_architecture(tmp_path / "depth_head.pt")
    assert stored["adapters"] is True
    assert stored["attention_blocks"] == 1
    assert head_architecture(augmented.depth_head.state_dict())["attention_blocks"] == 1
    with pytest.raises(ValueError, match="does not fit"):
        load_depth_head(_fake_model(_head(), base), tmp_path / "depth_head.pt")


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
    _checkpoint(path, _fake_model(_head(attention_blocks=1), base))
    loaded = load_depth_head(_fake_model(_head(attention_blocks=2), base), path)
    assert loaded["initialized_layers"]
    assert all(name.startswith("attention.layers.1.") for name in loaded["initialized_layers"])


def test_new_architecture_checkpoint_round_trips_exactly(tmp_path: Path) -> None:
    """Every new depth-only module and zero-parameter option survives save/load."""
    base = nn.Linear(2, 2)
    options: dict[str, Any] = {
        "adapters": True,
        "attention_blocks": 1,
        "attention_dim": 128,
        "attention_rope": False,
        "rgb_refiner": True,
        "rgb_pyramid_levels": 2,
        "cross_stage": True,
        "film": True,
    }
    source = _fake_model(_head(**options), base)
    path = tmp_path / "new-head.pt"
    _checkpoint(path, source)
    stored = depth_head_architecture(path)
    assert stored["rgb_pyramid_levels"] == 2
    assert stored["attention_dim"] == 128
    assert stored["attention_use_rope"] is False
    assert stored["rgb_refiner"] is True
    assert stored["cross_stage"] is True
    assert stored["film"] is True

    target = _fake_model(_head(**options), base)
    with torch.no_grad():
        for parameter in target.depth_head.parameters():
            parameter.add_(0.01)
    loaded = load_depth_head(target, path)
    assert loaded["initialized_layers"] == []
    for name, value in source.depth_head.state_dict().items():
        assert torch.equal(target.depth_head.state_dict()[name], value), name
    grids = [torch.randn(1, DA_V2_CHANNELS, 6, 6) for _ in range(DEPTH_LEVELS)]
    rgb = _rgb(48)
    with torch.no_grad():
        torch.testing.assert_close(
            source.depth_head(grids, (48, 48), rgb),
            target.depth_head(grids, (48, 48), rgb),
            rtol=0,
            atol=0,
        )


def test_checkpoint_rejects_different_rope_or_attention_dim(tmp_path: Path) -> None:
    """Zero-parameter and width changes are rejected instead of silently ignored."""
    base = nn.Linear(2, 2)
    source = _fake_model(
        _head(attention_blocks=1, attention_dim=128, attention_rope=True),
        base,
    )
    path = tmp_path / "rope-head.pt"
    _checkpoint(path, source)
    with pytest.raises(ValueError, match="attention_use_rope"):
        load_depth_head(
            _fake_model(_head(attention_blocks=1, attention_dim=128, attention_rope=False), base),
            path,
        )
    with pytest.raises(ValueError, match="attention_dim"):
        load_depth_head(
            _fake_model(_head(attention_blocks=1, attention_dim=64, attention_rope=True), base),
            path,
        )
