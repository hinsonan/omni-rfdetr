"""Depth-only encoder side-stream adapters: identity, gradients, merge and compression."""

from __future__ import annotations

import pytest
import torch
from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    WindowedDinov2WithRegistersBackbone,
    WindowedDinov2WithRegistersConfig,
)
from torch import nn

from omni.models.depth_encoder import (
    EncoderAdapters,
    compress_adapters,
    depth_encoder_features,
    merge_lora_weight,
    prune_layers,
)


class _EncoderWrapper(nn.Module):
    """Match the DinoV2 wrapper's forward shape used by OmniRFDETR."""

    def __init__(self, inner: nn.Module) -> None:
        """Wrap a windowed DINOv2 backbone."""
        super().__init__()
        self.encoder = inner

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Return the selected feature maps as the frozen encoder does."""
        output = self.encoder(images)
        return list(output[0])


def _tiny_encoder(windowed: bool = True) -> _EncoderWrapper:
    """Build a tiny deterministic windowed DINOv2 encoder on CPU."""
    config = WindowedDinov2WithRegistersConfig(
        image_size=32,
        patch_size=8,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_register_tokens=1,
        num_windows=1,
        out_features=["stage2", "stage4"],
        out_indices=[2, 4],
        window_block_indexes=[0, 1, 2, 3] if windowed else [],
        reshape_hidden_states=True,
        apply_layernorm=True,
        use_swiglu_ffn=False,
        return_dict=False,
    )
    return _EncoderWrapper(WindowedDinov2WithRegistersBackbone(config)).eval()


def test_zero_initialized_adapters_match_frozen_encoder_exactly() -> None:
    """Side-stream adapters start as the identity for both window settings."""
    torch.manual_seed(0)
    for windowed in (True, False):
        encoder = _tiny_encoder(windowed=windowed)
        images = torch.randn(2, 3, 32, 32)
        adapters = EncoderAdapters.from_encoder(encoder, lora_rank=4, adapter_rank=4).eval()
        with torch.no_grad():
            base = encoder(images)
            side = depth_encoder_features(encoder, images, adapters)
        assert len(base) == len(side)
        for expected, actual in zip(base, side, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_adapters_change_side_stream_and_receive_gradients_without_touching_base() -> None:
    """Only adapter parameters receive gradients and the base stays unchanged."""
    torch.manual_seed(1)
    encoder = _tiny_encoder()
    before = {name: value.clone() for name, value in encoder.state_dict().items()}
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    images = torch.randn(1, 3, 32, 32)
    adapters = EncoderAdapters.from_encoder(encoder, lora_rank=4, adapter_rank=4, residual_adapters=False)
    with torch.no_grad():
        adapters.get_layer(0).q.up.weight.normal_(0.0, 0.05)
        base = encoder(images)
    side = depth_encoder_features(encoder, images, adapters)
    assert any(not torch.equal(expected, actual) for expected, actual in zip(base, side, strict=True))
    sum(feature.sum() for feature in side).backward()
    assert adapters.get_layer(0).q.down.weight.grad is not None
    assert adapters.get_layer(0).q.down.weight.grad.abs().sum() > 0
    for name, value in encoder.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_merge_lora_weight_folds_delta_without_mutating_base() -> None:
    """Merging adds the delta to the base weight and leaves the base untouched."""
    base = torch.ones((2, 2))
    delta = torch.full((2, 2), 0.5)
    merged = merge_lora_weight(base, delta)
    assert torch.equal(merged, torch.full((2, 2), 1.5))
    assert torch.equal(base, torch.ones((2, 2)))


def test_prune_and_compress_keep_selected_layers_and_low_rank() -> None:
    """Pruning drops blocks; SVD compression respects the requested rank."""
    torch.manual_seed(2)
    encoder = _tiny_encoder()
    adapters = EncoderAdapters.from_encoder(encoder, lora_rank=4, adapter_rank=4, residual_adapters=False)
    with torch.no_grad():
        for layer in adapters.layers.values():
            layer.q.up.weight.normal_(0.0, 0.1)
    pruned = prune_layers(adapters, [0, 2])
    assert pruned.layer_indices == (0, 2)
    assert pruned.get_layer(1) is None
    compressed = compress_adapters(adapters, [0, 2], max_rank=2)
    assert compressed.get_layer(0).q.down.weight.shape[0] == 2
    assert compressed.get_layer(0).q.up.weight.shape[1] == 2
    residual = torch.linalg.matrix_rank(adapters.get_layer(0).q.merged_weight().detach())
    assert residual > 2
    assert torch.linalg.matrix_rank(compressed.get_layer(0).q.merged_weight().detach()) <= 2


def test_adapters_reject_invalid_layer_indices() -> None:
    """Out-of-range or duplicate block requests fail loudly."""
    with pytest.raises(ValueError):
        EncoderAdapters(32, 128, 4, layers=[4])
    with pytest.raises(ValueError):
        EncoderAdapters(32, 128, 4, layers=[0, 0])


def test_unsorted_layers_are_normalized_in_architecture_and_state() -> None:
    """Layer order is canonical so checkpoint metadata matches inferred tensor keys."""
    adapters = EncoderAdapters(32, 128, 4, layers=[3, 0])
    assert adapters.layer_indices == (0, 3)
    assert adapters.architecture()["layers"] == [0, 3]
    assert list(adapters.layers.keys()) == ["0", "3"]


def test_residual_adapter_compression_is_exact_at_full_rank() -> None:
    """Linear residual bottlenecks compress without changing side-stream features."""
    torch.manual_seed(3)
    encoder = _tiny_encoder()
    adapters = EncoderAdapters.from_encoder(
        encoder, lora_rank=4, adapter_rank=4, residual_adapters=True
    ).eval()
    with torch.no_grad():
        for layer in adapters.layers.values():
            layer.q.up.weight.normal_(0.0, 0.05)
            layer.attn_in.down.weight.normal_(0.0, 0.05)
            layer.attn_in.up.weight.normal_(0.0, 0.05)
            layer.mlp_in.down.weight.normal_(0.0, 0.05)
            layer.mlp_in.up.weight.normal_(0.0, 0.05)
    compressed = compress_adapters(adapters, [0, 1, 2, 3], max_rank=None).eval()
    images = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        original = depth_encoder_features(encoder, images, adapters)
        rebuilt = depth_encoder_features(encoder, images, compressed)
    for expected, actual in zip(original, rebuilt, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_swiglu_encoder_side_stream_runs_and_matches_at_zero_init() -> None:
    """SwiGLU blocks use the reduced hidden width for the second delta projection."""
    config = WindowedDinov2WithRegistersConfig(
        image_size=32,
        patch_size=8,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_register_tokens=1,
        num_windows=1,
        out_features=["stage1", "stage2"],
        out_indices=[1, 2],
        window_block_indexes=[0, 1],
        reshape_hidden_states=True,
        apply_layernorm=True,
        use_swiglu_ffn=True,
        return_dict=False,
    )
    encoder = _EncoderWrapper(WindowedDinov2WithRegistersBackbone(config)).eval()
    adapters = EncoderAdapters.from_encoder(encoder, lora_rank=4, adapter_rank=4).eval()
    assert adapters.feed_forward != adapters.feed_forward_in
    assert adapters.get_layer(0).fc1.up.weight.shape[0] == adapters.feed_forward
    assert adapters.get_layer(0).fc2.down.weight.shape[1] == adapters.feed_forward_in
    images = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        base = encoder(images)
        side = depth_encoder_features(encoder, images, adapters)
    for expected, actual in zip(base, side, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with torch.no_grad():
        adapters.get_layer(1).fc2.up.weight.normal_(0.0, 0.05)
    changed = depth_encoder_features(encoder, images, adapters)
    assert any(not torch.equal(expected, actual) for expected, actual in zip(base, changed, strict=True))
