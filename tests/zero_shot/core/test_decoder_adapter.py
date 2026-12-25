"""ZSD-only decoder residual adapters and checkpoint activation contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from omni.prompts import PromptHead
from omni.zero_shot.core.checkpoint import load_zero_shot_head, save_zero_shot_head
from omni.zero_shot.core.decoder_adapter import DecoderAdapterSideStream


class _AddLayer(nn.Module):
    """Simple tensor layer used to stand in for one frozen decoder layer."""

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, hidden: Tensor) -> Tensor:
        """Add a fixed scalar to verify hook placement on every layer."""
        return hidden + self.value


class _FakeTransformer(nn.Module):
    """Minimal transformer surface accepted by ``DecoderAdapterSideStream``."""

    def __init__(self, num_layers: int) -> None:
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([_AddLayer(0.25) for _ in range(num_layers)])

    def forward(
        self,
        srcs: object,
        masks: object,
        positions: object,
        refpoint_embed: object,
        query_feat: Tensor,
    ) -> tuple[Tensor]:
        """Apply the fake decoder layers to query features."""
        del srcs, masks, positions, refpoint_embed
        hidden = query_feat
        for layer in self.decoder.layers:
            hidden = layer(hidden)
        return (hidden,)


class _DummyModel(nn.Module):
    """Model surface needed to save and load a checkpoint with decoder adapters."""

    def __init__(self) -> None:
        super().__init__()
        self.variant = "seg-nano"
        self.base = nn.Linear(2, 2)
        self.base.requires_grad_(False)
        self.prompt_head = PromptHead(feature_dim=8, query_dim=4)

    def enable_decoder_adapter(self, *, rank: int = 64, dropout: float = 0.0) -> nn.Module:
        """Attach two tiny decoder adapters for checkpoint round-trip tests."""
        return self.prompt_head.enable_decoder_adapter(
            num_layers=2,
            hidden_dim=4,
            rank=rank,
            dropout=dropout,
        )

    def set_decoder_adapter_active(self, active: bool) -> None:
        """Toggle the attached decoder side stream."""
        self.prompt_head.set_decoder_adapter_active(active)


def test_decoder_adapter_is_identity_at_init_then_trains() -> None:
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(2, 3, 4, generator=generator)
    transformer = _FakeTransformer(num_layers=2)
    side_stream = DecoderAdapterSideStream(num_layers=2, hidden_dim=4, rank=2)
    with torch.no_grad():
        frozen = transformer(None, None, None, None, query)[0]
        adapted = side_stream(transformer, [query], None, [query], query, query)[0]
    assert torch.equal(frozen, adapted)

    with torch.no_grad():
        side_stream.adapters[0].scale.fill_(0.5)
    query.requires_grad_(True)
    output = side_stream(transformer, [query], None, [query], query, query)[0]
    assert not torch.equal(frozen, output)
    output.square().mean().backward()
    assert query.grad is not None
    for adapter in side_stream.adapters:
        assert adapter.scale.grad is not None
        assert adapter.down.weight.grad is not None
        assert adapter.up.weight.grad is not None
    assert all(not parameter.requires_grad for parameter in transformer.parameters())


def test_decoder_adapter_rejects_mismatched_layer_count() -> None:
    side_stream = DecoderAdapterSideStream(num_layers=2, hidden_dim=4, rank=2)
    with pytest.raises(ValueError):
        side_stream(_FakeTransformer(1), [], None, [], torch.zeros(1, 1, 4), torch.zeros(1, 1, 4))


def test_prompt_head_activation_requires_attachment() -> None:
    head = PromptHead(feature_dim=8, query_dim=4)
    with pytest.raises(ValueError):
        head.set_decoder_adapter_active(True)
    assert not head.decoder_adapter_active


def test_checkpoint_roundtrip_attaches_adapter_and_respects_activation(tmp_path: Path) -> None:
    source = _DummyModel()
    source.enable_decoder_adapter(rank=2)
    source.set_decoder_adapter_active(True)
    path = tmp_path / "head.pt"
    payload = save_zero_shot_head(
        source,
        logit_scale=torch.tensor(0.5),
        logit_bias=torch.tensor(-2.0),
        text={"model": "test", "template": "a photo of a {class}", "dim": 768},
        trained=True,
        metadata={"recipe": {"decoder_adapter": True, "decoder_adapter_rank": 2}},
    )
    torch.save(payload, path)

    inactive = _DummyModel()
    inactive.base.load_state_dict(source.base.state_dict())
    load_zero_shot_head(inactive, path, activate_decoder_adapter=False)
    assert inactive.prompt_head.decoder_adapter is not None
    assert not inactive.prompt_head.decoder_adapter_active
    for name, value in source.prompt_head.state_dict().items():
        torch.testing.assert_close(inactive.prompt_head.state_dict()[name], value)

    active = _DummyModel()
    active.base.load_state_dict(source.base.state_dict())
    load_zero_shot_head(active, path, activate_decoder_adapter=True)
    assert active.prompt_head.decoder_adapter is not None
    assert active.prompt_head.decoder_adapter_active
