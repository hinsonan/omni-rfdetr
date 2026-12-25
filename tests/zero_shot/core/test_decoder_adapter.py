"""ZSD-only decoder residual adapters and checkpoint activation contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from omni.prompts import PromptHead
from omni.zero_shot.core.checkpoint import load_zero_shot_head, save_zero_shot_head
from omni.zero_shot.core.decoder_adapter import (
    DecoderAdapterSideStream,
    DecoderLoRASideStream,
    parse_decoder_adapter_layers,
    parse_decoder_adapter_sites,
)


class _SelfAttention(nn.Module):
    """Minimal self-attention surface exposing ``out_proj``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, hidden: Tensor) -> tuple[Tensor, None]:
        """Return an attention output and weights tuple like ``MultiheadAttention``."""
        return self.out_proj(hidden), None


class _CrossAttention(nn.Module):
    """Minimal cross-attention surface exposing ``output_proj``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.output_proj = nn.Linear(dim, dim)

    def forward(self, hidden: Tensor) -> Tensor:
        """Project hidden features as a stand-in for cross-attention."""
        return self.output_proj(hidden)


class _FakeDecoderLayer(nn.Module):
    """Decoder layer with the hookable sites used by the adapter side stream."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.self_attn = _SelfAttention(dim)
        self.cross_attn = _CrossAttention(dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, hidden: Tensor) -> Tensor:
        """Apply fake attention and FFN residual branches."""
        hidden = hidden + self.self_attn(hidden)[0]
        hidden = hidden + self.cross_attn(hidden)
        return hidden + self.linear2(hidden)


class _FakeTransformer(nn.Module):
    """Minimal transformer surface accepted by ``DecoderAdapterSideStream``."""

    def __init__(self, num_layers: int, dim: int = 4) -> None:
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([_FakeDecoderLayer(dim) for _ in range(num_layers)])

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


class _FakeLoRALayer(nn.Module):
    """Decoder layer exposing the linear projections targeted by LoRA."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.self_attn = _SelfAttention(dim)
        self.cross_attn = _CrossAttention(dim)
        self.cross_attn.sampling_offsets = nn.Linear(dim, 8)
        self.cross_attn.attention_weights = nn.Linear(dim, 4)
        self.cross_attn.value_proj = nn.Linear(dim, dim)
        self.linear1 = nn.Linear(dim, dim * 2)
        self.linear2 = nn.Linear(dim * 2, dim)

    def forward(self, hidden: Tensor) -> Tensor:
        """Apply attention and FFN branches like a decoder layer."""
        hidden = hidden + self.self_attn(hidden)[0]
        hidden = hidden + self.cross_attn(hidden)
        offsets = self.cross_attn.sampling_offsets(hidden)
        weights = self.cross_attn.attention_weights(hidden)
        values = self.cross_attn.value_proj(hidden)
        hidden = hidden + 0.01 * (offsets.sum(-1, keepdim=True) + weights.sum(-1, keepdim=True)) + 0.01 * values
        return hidden + self.linear2(torch.relu(self.linear1(hidden)))


class _FakeLoRATransformer(nn.Module):
    """Minimal transformer surface for LoRA projection tests."""

    def __init__(self, num_layers: int, dim: int = 4) -> None:
        super().__init__()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([_FakeLoRALayer(dim) for _ in range(num_layers)])

    def forward(
        self,
        srcs: object,
        masks: object,
        positions: object,
        refpoint_embed: object,
        query_feat: Tensor,
    ) -> tuple[Tensor]:
        """Apply fake decoder layers to query features."""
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

    def enable_decoder_adapter(
        self,
        *,
        rank: int = 64,
        dropout: float = 0.0,
        sites: str | tuple[str, ...] = "layer",
        layers: str | tuple[int, ...] | None = "all",
        kind: str = "residual",
    ) -> nn.Module:
        """Attach two tiny decoder layers for checkpoint round-trip tests."""
        if kind == "lora":
            raise AssertionError("LoRA checkpoint round-trip is tested through the real model.")
        return self.prompt_head.enable_decoder_adapter(
            num_layers=2,
            hidden_dim=4,
            rank=rank,
            dropout=dropout,
            sites=sites,
            layers=layers,
            kind=kind,
        )

    def set_decoder_adapter_active(self, active: bool) -> None:
        """Toggle the attached decoder side stream."""
        self.prompt_head.set_decoder_adapter_active(active)


@pytest.mark.parametrize("sites", ["layer", "self_attn", "cross_attn", "ffn", "sublayers", "all"])
def test_decoder_adapter_is_identity_at_init_for_every_site(sites: str) -> None:
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(2, 3, 4, generator=generator)
    transformer = _FakeTransformer(num_layers=2)
    side_stream = DecoderAdapterSideStream(num_layers=2, hidden_dim=4, rank=2, sites=sites)
    with torch.no_grad():
        frozen = transformer(None, None, None, None, query)[0]
        adapted = side_stream(transformer, [query], None, [query], query, query)[0]
    assert torch.equal(frozen, adapted)


def test_decoder_adapter_trains_all_sites_and_leaves_frozen_weights_untouched() -> None:
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(2, 3, 4, generator=generator)
    transformer = _FakeTransformer(num_layers=2)
    transformer.requires_grad_(False)
    side_stream = DecoderAdapterSideStream(num_layers=2, hidden_dim=4, rank=2, sites="all")
    with torch.no_grad():
        frozen = transformer(None, None, None, None, query)[0]
        for site_adapters in side_stream.adapters:
            for adapter in site_adapters.values():
                assert isinstance(adapter.scale, Tensor)
                adapter.scale.fill_(0.5)
    query.requires_grad_(True)
    output = side_stream(transformer, [query], None, [query], query, query)[0]
    assert not torch.equal(frozen, output)
    output.square().mean().backward()
    assert query.grad is not None
    for site_adapters in side_stream.adapters:
        assert len(site_adapters) == 4
        for adapter in site_adapters.values():
            assert adapter.scale.grad is not None
            assert adapter.down.weight.grad is not None
            assert adapter.up.weight.grad is not None
    assert all(not parameter.requires_grad for parameter in transformer.parameters())
    assert all(len(layer._forward_hooks) == 0 for layer in transformer.decoder.layers)  # noqa: SLF001


def test_decoder_adapter_layer_subset_and_site_parsing() -> None:
    assert parse_decoder_adapter_sites("all") == ("layer", "self_attn", "cross_attn", "ffn")
    assert parse_decoder_adapter_sites("sublayers") == ("self_attn", "cross_attn", "ffn")
    assert parse_decoder_adapter_layers("first2", 5) == (0, 1)
    assert parse_decoder_adapter_layers("last2", 5) == (3, 4)
    assert parse_decoder_adapter_layers("0,3", 5) == (0, 3)
    side_stream = DecoderAdapterSideStream(num_layers=4, hidden_dim=4, rank=2, sites="ffn", layers="last2")
    assert side_stream.layer_ids == (2, 3)
    assert all(len(side_stream.adapters[index]) == 0 for index in (0, 1))
    assert all(len(side_stream.adapters[index]) == 1 for index in (2, 3))
    with pytest.raises(ValueError):
        parse_decoder_adapter_layers("4", 4)
    with pytest.raises(ValueError):
        parse_decoder_adapter_sites("bogus")


def test_lora_decoder_adapter_is_identity_then_trains_selected_projections() -> None:
    generator = torch.Generator().manual_seed(0)
    query = torch.randn(2, 3, 4, generator=generator)
    transformer = _FakeLoRATransformer(num_layers=2)
    transformer.requires_grad_(False)
    assert parse_decoder_adapter_sites("all", kind="lora") == ("cross_attn", "ffn")
    side_stream = DecoderLoRASideStream(
        num_layers=2,
        hidden_dim=4,
        rank=2,
        sites="all",
        layers="last2",
        transformer=transformer,
    )
    with torch.no_grad():
        frozen = transformer(None, None, None, None, query)[0]
        adapted = side_stream(transformer, [query], None, [query], query, query)[0]
    assert torch.equal(frozen, adapted)

    with torch.no_grad():
        for site_adapters in side_stream.adapters:
            for targets in site_adapters.values():
                for adapter in targets.values():
                    adapter.up.weight.fill_(0.1)
    query.requires_grad_(True)
    output = side_stream(transformer, [query], None, [query], query, query)[0]
    assert not torch.equal(frozen, output)
    output.square().mean().backward()
    assert query.grad is not None
    for site_adapters in side_stream.adapters:
        for targets in site_adapters.values():
            for adapter in targets.values():
                assert adapter.down.weight.grad is not None
                assert adapter.up.weight.grad is not None
    assert all(not parameter.requires_grad for parameter in transformer.parameters())
    assert all(
        len(module._forward_hooks) == 0  # noqa: SLF001
        for layer in transformer.decoder.layers
        for module in (layer.linear1, layer.linear2, layer.cross_attn.sampling_offsets)
    )
    with pytest.raises(ValueError):
        parse_decoder_adapter_sites("layer", kind="lora")


def test_decoder_adapter_rejects_mismatched_layer_count() -> None:
    side_stream = DecoderAdapterSideStream(num_layers=2, hidden_dim=4, rank=2)
    with pytest.raises(ValueError):
        side_stream(_FakeTransformer(1), [], None, [], torch.zeros(1, 1, 4), torch.zeros(1, 1, 4))


def test_decoder_adapter_rejects_missing_site_and_removes_no_hooks() -> None:
    transformer = _FakeTransformer(num_layers=2)
    del transformer.decoder.layers[0].cross_attn
    side_stream = DecoderAdapterSideStream(num_layers=2, hidden_dim=4, rank=2, sites="cross_attn")
    with pytest.raises(ValueError):
        side_stream(transformer, [], None, [], torch.zeros(1, 1, 4), torch.zeros(1, 1, 4))
    assert all(len(layer._forward_hooks) == 0 for layer in transformer.decoder.layers)  # noqa: SLF001


def test_prompt_head_activation_requires_attachment() -> None:
    head = PromptHead(feature_dim=8, query_dim=4)
    with pytest.raises(ValueError):
        head.set_decoder_adapter_active(True)
    assert not head.decoder_adapter_active


def test_checkpoint_roundtrip_attaches_sites_and_respects_activation(tmp_path: Path) -> None:
    source = _DummyModel()
    source.enable_decoder_adapter(rank=2, sites="self_attn,ffn", layers="all")
    source.set_decoder_adapter_active(True)
    path = tmp_path / "head.pt"
    payload = save_zero_shot_head(
        source,
        logit_scale=torch.tensor(0.5),
        logit_bias=torch.tensor(-2.0),
        text={"model": "test", "template": "a photo of a {class}", "dim": 768},
        trained=True,
        metadata={
            "recipe": {
                "decoder_adapter": True,
                "decoder_adapter_rank": 2,
                "decoder_adapter_sites": "self_attn,ffn",
                "decoder_adapter_layers": "all",
            }
        },
    )
    torch.save(payload, path)

    inactive = _DummyModel()
    inactive.base.load_state_dict(source.base.state_dict())
    load_zero_shot_head(inactive, path, activate_decoder_adapter=False)
    assert inactive.prompt_head.decoder_adapter is not None
    assert not inactive.prompt_head.decoder_adapter_active
    assert inactive.prompt_head.decoder_adapter.sites == ("self_attn", "ffn")
    assert inactive.prompt_head.decoder_adapter.layer_ids == (0, 1)
    for name, value in source.prompt_head.state_dict().items():
        torch.testing.assert_close(inactive.prompt_head.state_dict()[name], value)

    active = _DummyModel()
    active.base.load_state_dict(source.base.state_dict())
    load_zero_shot_head(active, path, activate_decoder_adapter=True)
    assert active.prompt_head.decoder_adapter is not None
    assert active.prompt_head.decoder_adapter_active
