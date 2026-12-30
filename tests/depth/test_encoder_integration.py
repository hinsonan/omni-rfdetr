"""Depth-only encoder side-stream adapters: model, gradients, checkpoint, optimizer and eval."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image
from rfdetr.models.backbone.dinov2_with_windowed_attn import (
    WindowedDinov2WithRegistersBackbone,
    WindowedDinov2WithRegistersConfig,
)
from torch import Tensor, nn

from omni.core.trainer import assert_base_unchanged, freeze_base
from omni.depth.core.checkpoint import depth_head_architecture, load_depth_head, save_depth_head
from omni.depth.eval.config import EvalConfig
from omni.depth.eval.predictors import load_predictor
from omni.depth.training.optim import adapter_parameter, parameter_groups, set_adaptation_stage
from omni.depth.training.recipe import DepthRecipe
from omni.models.depth_encoder import EncoderAdapters
from omni.models.depth_head import DepthHead
from omni.models.rfdetr import OmniRFDETR


class _EncoderWrapper(nn.Module):
    """Match the DinoV2 wrapper forward shape used by OmniRFDETR."""

    def __init__(self, inner: nn.Module) -> None:
        """Wrap a windowed DINOv2 backbone."""
        super().__init__()
        self.encoder = inner
        self.embed_dim = int(getattr(inner.config, "hidden_size", 32))

    def forward(self, images: Tensor) -> list[Tensor]:
        """Return the selected feature maps as the frozen encoder does."""
        output = self.encoder(images)
        return list(output[0])


def _tiny_encoder() -> _EncoderWrapper:
    """Build a tiny deterministic windowed DINOv2 encoder on CPU."""
    config = WindowedDinov2WithRegistersConfig(
        image_size=32,
        patch_size=8,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_register_tokens=1,
        num_windows=1,
        out_features=["stage1", "stage2", "stage3", "stage4"],
        out_indices=[1, 2, 3, 4],
        window_block_indexes=[0, 1, 2, 3],
        reshape_hidden_states=True,
        apply_layernorm=True,
        use_swiglu_ffn=False,
        return_dict=False,
    )
    return _EncoderWrapper(WindowedDinov2WithRegistersBackbone(config)).eval()


class _IdentityProjector(nn.Module):
    """Return encoder maps unchanged as a list."""

    def forward(self, maps: list[Tensor]) -> list[Tensor]:
        """Return the maps unchanged."""
        return maps


class _FakeBackbone(nn.Module):
    """Minimal backbone surface used by ``OmniRFDETR._frozen_forward``."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.projector = _IdentityProjector()

    def _level_mask(self, samples: SimpleNamespace, feature: Tensor) -> Tensor:
        """Return an all-valid level mask matching ``feature`` spatial shape."""
        return torch.zeros((feature.shape[0], feature.shape[2], feature.shape[3]), dtype=torch.bool)


class _FakeJoiner(nn.Module):
    """Join projected maps into position features without changing values."""

    def forward(self, feature: SimpleNamespace, align_dim_orders: bool = False) -> Tensor:
        """Return the wrapped tensor, ignoring the alignment flag."""
        del align_dim_orders
        return feature.tensors


class _FakeTransformer(nn.Module):
    """Deterministic query/reference transformer stub."""

    def __init__(self, dim: int = 4, queries: int = 2) -> None:
        super().__init__()
        self.d_model = dim
        self.num_queries = queries

    def forward(
        self,
        srcs: list[Tensor],
        masks: list[Tensor],
        positions: list[Tensor],
        queries: Tensor,
        query_feat: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return deterministic per-layer queries and box references."""
        del masks, positions
        batch = srcs[0].shape[0]
        count = queries.shape[0]
        dim = queries.shape[1]
        base = queries + query_feat
        query_value = base.unsqueeze(0).unsqueeze(0).expand(1, batch, count, dim).contiguous()
        references = torch.full((batch, count, 4), 0.5)
        return query_value, references


class _FakeSegmentationHead(nn.Module):
    """Produce final mask logits with the shape downstream code expects."""

    def forward(self, feature: Tensor, queries: Tensor, size: tuple[int, int]) -> list[Tensor]:
        """Return one mask-logit map per query based on feature and query means."""
        batch = feature.shape[0]
        count = queries.shape[2]
        value = feature.mean() + queries.mean()
        mask = value * torch.ones(batch, count, size[0], size[1])
        return [mask]


class _FakeBase(nn.Module):
    """Small fully deterministic stand-in for RF-DETR Seg with a real tiny encoder."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.ModuleList([_FakeBackbone(_tiny_encoder()), _FakeJoiner()])
        self.transformer = _FakeTransformer()
        self.refpoint_embed = nn.Embedding(2, 4)
        self.query_feat = nn.Embedding(2, 4)
        self.bbox_embed = nn.Linear(4, 4)
        self.bbox_reparam = True
        self.class_embed = nn.Linear(4, 3)
        self.num_queries = 2
        self.segmentation_head = _FakeSegmentationHead()
        with torch.no_grad():
            self.refpoint_embed.weight.fill_(0.5)
            self.query_feat.weight.fill_(0.25)
            self.bbox_embed.weight.zero_()
            self.bbox_embed.bias.zero_()
            self.class_embed.weight.zero_()
            self.class_embed.bias.zero_()


def _fake_variant(base: nn.Module):  # noqa: ANN202
    """Build a variant factory returning a loaded wrapper around ``base``."""

    def factory(**options: object) -> SimpleNamespace:
        """Ignore upstream options and return the synthetic loaded model."""
        del options
        inner = SimpleNamespace(model=base, postprocess=lambda *args, **kwargs: [], device=torch.device("cpu"))
        return SimpleNamespace(
            model=inner,
            model_config=SimpleNamespace(resolution=32),
            means=(0.5, 0.5, 0.5),
            stds=(0.5, 0.5, 0.5),
        )

    return factory


def _patch_variant(monkeypatch: pytest.MonkeyPatch, base: nn.Module) -> None:
    """Point every RF-DETR Seg variant at the synthetic base."""
    for name in (
        "RFDETRSegNano",
        "RFDETRSegSmall",
        "RFDETRSegMedium",
        "RFDETRSegLarge",
        "RFDETRSegXLarge",
        "RFDETRSeg2XLarge",
    ):
        monkeypatch.setattr(f"omni.models.rfdetr.{name}", _fake_variant(base))


def _models(monkeypatch: pytest.MonkeyPatch) -> tuple[OmniRFDETR, OmniRFDETR]:
    """Build adapter-free and encoder-adapted depth models sharing one base."""
    base = _FakeBase()
    _patch_variant(monkeypatch, base)
    plain = OmniRFDETR("seg-nano", depth=True, depth_pretrained=False, depth_adapters=True)
    with torch.no_grad():
        plain.depth_head.head.conv3.weight.normal_(0.0, 0.2)
        plain.depth_head.head.conv3.bias.normal_(0.0, 0.2)
    adapted = OmniRFDETR(
        "seg-nano",
        depth=True,
        depth_pretrained=False,
        depth_adapters=True,
        depth_encoder_adapters=True,
        depth_encoder_lora_rank=4,
        depth_encoder_adapter_rank=4,
        depth_encoder_layers=[0, 2],
    )
    adapted.depth_head.load_state_dict(plain.depth_head.state_dict(), strict=False)
    return plain, adapted


def test_zero_initialized_encoder_adapters_match_adapter_free_depth(monkeypatch) -> None:  # noqa: ANN001
    """Untrained zero-initialized side-stream adapters reproduce the frozen depth output."""
    plain, adapted = _models(monkeypatch)
    assert plain.depth_head is not None and adapted.depth_head is not None
    assert plain.depth_head.architecture["encoder_adapters"] is None
    config = adapted.depth_head.architecture["encoder_adapters"]
    assert config is not None
    assert config["layers"] == [0, 2]
    assert config["lora_rank"] == 4 and config["adapter_rank"] == 4
    assert config["blocks"] == 4
    images = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        expected = plain(images, tasks=("depth",))["pred_depth"]
        actual = adapted(images, tasks=("depth",))["pred_depth"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_encoder_adapters_change_depth_only_and_keep_det_seg_bit_identical(monkeypatch) -> None:  # noqa: ANN001
    """Trained deltas alter depth, grads reach adapters only and det/seg stay frozen."""
    plain, adapted = _models(monkeypatch)
    assert adapted.depth_head is not None
    adapters = adapted.depth_head.encoder_adapters
    assert adapters is not None
    layer = adapters.get_layer(0)
    assert layer is not None
    with torch.no_grad():
        layer.q.up.weight.normal_(0.0, 0.05)
        layer.attn_in.up.weight.normal_(0.0, 0.05)  # type: ignore[union-attr]
    before_base = {name: value.clone() for name, value in adapted.base.state_dict().items()}
    images = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        plain_depth = plain(images, tasks=("depth",))["pred_depth"]
        adapted_depth = adapted(images, tasks=("depth",))["pred_depth"]
        plain_det = plain(images, tasks=("det", "seg"))
        adapted_det = adapted(images, tasks=("det", "seg"))
        combined = adapted(images, tasks=("det", "seg", "depth"))
    assert not torch.equal(adapted_depth, plain_depth)
    assert float((adapted_depth - plain_depth).abs().max()) > 0.0
    for key in plain_det:
        assert torch.equal(adapted_det[key], plain_det[key]), key
        assert torch.equal(combined[key], plain_det[key]), key
    assert not torch.equal(combined["pred_depth"], plain_depth)

    adapted.zero_grad(set_to_none=True)
    output = adapted(images, tasks=("depth",))["pred_depth"]
    output.mean().backward()
    adapter_grads = [p.grad for p in adapters.parameters() if p.grad is not None]
    assert adapter_grads and any(grad.count_nonzero() for grad in adapter_grads)
    for parameter in adapted.base.parameters():
        assert not parameter.requires_grad
        assert parameter.grad is None
    for name, value in adapted.base.state_dict().items():
        assert torch.equal(value, before_base[name]), name


def test_encoder_adapters_receive_gradients_when_depth_is_combined(monkeypatch) -> None:  # noqa: ANN001
    """Side-stream gradients still flow when detector tasks run alongside depth."""
    _plain, adapted = _models(monkeypatch)
    assert adapted.depth_head is not None and adapted.depth_head.encoder_adapters is not None
    adapters = adapted.depth_head.encoder_adapters
    layer = adapters.get_layer(0)
    assert layer is not None
    with torch.no_grad():
        layer.q.up.weight.normal_(0.0, 0.05)
    adapted.zero_grad(set_to_none=True)
    images = torch.randn(1, 3, 32, 32)
    adapted(images, tasks=("det", "depth"))["pred_depth"].mean().backward()
    grads = [p.grad for p in adapters.parameters() if p.grad is not None]
    assert grads and any(grad.count_nonzero() for grad in grads)


def test_encoder_adapter_checkpointing_matches_plain_side_stream(monkeypatch) -> None:  # noqa: ANN001
    """Activation checkpointing on adapted blocks preserves outputs and adapter gradients."""
    plain, adapted = _models(monkeypatch)
    adapted.depth_encoder_checkpointing = True
    assert adapted.depth_head is not None and adapted.depth_head.encoder_adapters is not None
    adapters = adapted.depth_head.encoder_adapters
    layer = adapters.get_layer(0)
    assert layer is not None
    with torch.no_grad():
        layer.q.up.weight.normal_(0.0, 0.05)
    images = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        assert not torch.equal(
            adapted(images, tasks=("depth",))["pred_depth"],
            plain(images, tasks=("depth",))["pred_depth"],
        )
    adapted.zero_grad(set_to_none=True)
    adapted(images, tasks=("depth",))["pred_depth"].mean().backward()
    grads = [p.grad for p in adapters.parameters() if p.grad is not None]
    assert grads and any(grad.count_nonzero() for grad in grads)


def test_encoder_adapter_options_require_depth(monkeypatch) -> None:  # noqa: ANN001
    """Requesting encoder adapters without depth is rejected clearly."""
    base = _FakeBase()
    _patch_variant(monkeypatch, base)
    with pytest.raises(ValueError, match="depth=True"):
        OmniRFDETR("seg-nano", depth=False, depth_encoder_adapters=True)


def test_freeze_base_keeps_encoder_adapters_trainable(monkeypatch) -> None:  # noqa: ANN001
    """freeze_base and train() leave the depth side-stream adapters trainable."""
    _plain, adapted = _models(monkeypatch)
    assert adapted.depth_head is not None and adapted.depth_head.encoder_adapters is not None
    adapters = adapted.depth_head.encoder_adapters
    adapted.train()
    assert not adapted.base.training
    assert all(not parameter.requires_grad for parameter in adapted.base.parameters())
    assert all(parameter.requires_grad for parameter in adapters.parameters())
    fingerprint = freeze_base(adapted)
    assert fingerprint is not None
    assert all(parameter.requires_grad for parameter in adapters.parameters())
    assert_base_unchanged(adapted, fingerprint)
    assert all(parameter.grad is None for parameter in adapted.base.parameters())


def _fake_model(head: DepthHead, base: nn.Module | None = None) -> nn.Module:
    """Minimal duck-typed model for checkpoint helpers."""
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


def _adapter_head(*, lora_rank: int = 4, adapter_rank: int = 4, layers: list[int] | None = None) -> DepthHead:
    """Build a small random DPT head with encoder adapters."""
    adapters = EncoderAdapters(
        32,
        128,
        4,
        lora_rank=lora_rank,
        adapter_rank=adapter_rank,
        layers=[0, 2] if layers is None else layers,
    )
    return DepthHead(pretrained=False, encoder_adapters=adapters)


def test_checkpoint_round_trip_preserves_encoder_adapters(tmp_path: Path) -> None:
    """Encoder adapters survive save/load and appear in inferred architecture metadata."""
    base = nn.Linear(2, 2)
    source = _fake_model(_adapter_head(), base)
    assert source.depth_head.architecture["encoder_adapters"]["layers"] == [0, 2]
    with torch.no_grad():
        for parameter in source.depth_head.encoder_adapters.parameters():
            parameter.normal_()
    path = tmp_path / "encoder-head.pt"
    _checkpoint(path, source)
    stored = depth_head_architecture(path)
    encoder = stored["encoder_adapters"]
    assert encoder["kind"] == "depth-encoder-adapters"
    assert encoder["blocks"] == 4
    assert encoder["layers"] == [0, 2]
    assert encoder["lora_rank"] == 4
    assert encoder["adapter_rank"] == 4
    assert encoder["residual_adapters"] is True

    target = _fake_model(_adapter_head(), base)
    with torch.no_grad():
        for parameter in target.depth_head.parameters():
            parameter.add_(0.01)
    info = load_depth_head(target, path)
    assert info["initialized_layers"] == []
    for name, value in source.depth_head.state_dict().items():
        assert torch.equal(target.depth_head.state_dict()[name], value), name


def test_checkpoint_rejects_encoder_adapter_layout_mismatch(tmp_path: Path) -> None:
    """Different adapter ranks, layers or presence are rejected with a clear error."""
    base = nn.Linear(2, 2)
    source = _fake_model(_adapter_head(), base)
    path = tmp_path / "encoder-head.pt"
    _checkpoint(path, source)
    cases = [
        (_adapter_head(lora_rank=8), "encoder adapters lora_rank"),
        (_adapter_head(adapter_rank=8), "encoder adapters adapter_rank"),
        (_adapter_head(layers=[0, 1]), "encoder adapters layers"),
        (_fake_model(DepthHead(pretrained=False), base).depth_head, "encoder adapters present"),
    ]
    for head, message in cases:
        target = _fake_model(head, base)
        with pytest.raises(ValueError, match=message):
            load_depth_head(target, path)


def test_plain_checkpoint_initializes_new_encoder_adapters_as_identity(tmp_path: Path) -> None:
    """An adapter-free checkpoint loads into an encoder-adapted head as zero deltas."""
    base = nn.Linear(2, 2)
    plain = _fake_model(DepthHead(pretrained=False), base)
    path = tmp_path / "plain-head.pt"
    _checkpoint(path, plain)
    target = _fake_model(_adapter_head(), base)
    info = load_depth_head(target, path)
    assert info["initialized_layers"]
    assert all(name.startswith("encoder_adapters.") for name in info["initialized_layers"])
    for name, parameter in target.depth_head.encoder_adapters.named_parameters():
        if name.endswith("up.weight") or name.endswith("up.bias"):
            assert torch.equal(parameter, torch.zeros_like(parameter)), name


def test_optimizer_groups_and_stage_include_encoder_adapters() -> None:
    """Encoder adapter deltas train at the adapter rate during adapt-only epochs."""
    head = DepthHead(
        pretrained=False,
        attention_blocks=0,
        encoder_adapters=EncoderAdapters(32, 128, 4, lora_rank=4, adapter_rank=4, layers=[0, 2]),
    )
    recipe = DepthRecipe(adapt_only_epochs=1, lr=2e-4, lr_preserve=4e-5)
    assert adapter_parameter("encoder_adapters.layers.0.q.down.weight")
    groups = {id(parameter): group for group in parameter_groups(head, recipe) for parameter in group["params"]}
    assert set_adaptation_stage(head, 0, recipe) == "adapter"
    encoder_names = [name for name, _ in head.named_parameters() if name.startswith("encoder_adapters.")]
    assert encoder_names
    for name, parameter in head.named_parameters():
        is_adapter = name.startswith(
            ("adapters.", "attention.", "cross_stage.", "encoder_adapters.", "film.", "pyramid.", "refiner.")
        ) or "reassemble" in name or ".convs." in name or name.startswith("neck.convs")
        assert parameter.requires_grad == is_adapter, name
        assert groups[id(parameter)]["lr"] == (recipe.lr if is_adapter else recipe.lr_preserve), name
    assert set_adaptation_stage(head, 1, recipe) == "decoder"
    assert all(parameter.requires_grad for parameter in head.parameters())


def test_eval_predictor_rebuilds_encoder_adapters_from_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Depth evaluation reconstructs the saved encoder adapter layout from metadata."""
    base = _FakeBase()
    _patch_variant(monkeypatch, base)
    source = OmniRFDETR(
        "seg-nano",
        depth=True,
        depth_pretrained=False,
        depth_adapters=True,
        depth_encoder_adapters=True,
        depth_encoder_lora_rank=4,
        depth_encoder_adapter_rank=4,
        depth_encoder_layers=[0, 2],
    )
    assert source.depth_head is not None and source.depth_head.encoder_adapters is not None
    with torch.no_grad():
        source.depth_head.encoder_adapters.get_layer(0).q.up.weight.normal_(0.0, 0.05)  # type: ignore[union-attr]
    checkpoint = tmp_path / "best_model.pt"
    torch.save(save_depth_head(source, trained=True), checkpoint)
    config = EvalConfig(
        root=tmp_path,
        output=tmp_path / "eval-output",
        benchmarks=("da2k",),
        checkpoint=checkpoint,
        variant="seg-nano",
        device="cpu",
        precision="fp32",
    )
    predictor, metadata = load_predictor(config)
    saved_arch = metadata["depth_head_architecture"]["encoder_adapters"]
    assert saved_arch == source.depth_head.architecture["encoder_adapters"]
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (24, 16), color=(20, 40, 60)).save(image_path)
    depth = predictor(image_path, {})
    assert depth.shape == (16, 24)
    assert torch.isfinite(torch.from_numpy(depth)).all()
