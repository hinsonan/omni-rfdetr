"""Model integration: depth-only layers must not perturb frozen det/seg outputs."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from PIL import Image
from torch import Tensor, nn

from omni.models.rfdetr import OmniRFDETR


class _FakeEncoder(nn.Module):
    """Deterministic four-stage encoder map source with a parameter."""

    def __init__(self, channels: int = 384, grid: int = 4) -> None:
        super().__init__()
        self.embed_dim = channels
        self.grid = grid
        self.offset = nn.Parameter(torch.zeros(1), requires_grad=True)

    def forward(self, images: Tensor) -> list[Tensor]:
        """Return four deterministic same-grid maps derived from the image mean."""
        batch = images.shape[0]
        mean = images.mean(dim=(1, 2, 3), keepdim=True)
        return [
            torch.ones(batch, self.embed_dim, self.grid, self.grid) * (mean + self.offset.detach() + index)
            for index in range(4)
        ]


class _IdentityProjector(nn.Module):
    """Return encoder maps unchanged as a list."""

    def forward(self, maps: list[Tensor]) -> list[Tensor]:
        """Return the maps unchanged."""
        return maps


class _FakeBackbone(nn.Module):
    """Minimal backbone surface used by ``OmniRFDETR._frozen_forward``."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _FakeEncoder()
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
    """Small fully deterministic stand-in for RF-DETR Seg."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.ModuleList([_FakeBackbone(), _FakeJoiner()])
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


def test_depth_enabled_does_not_change_detector_or_segmentation(monkeypatch) -> None:  # noqa: ANN001
    """Det/seg forward outputs are identical with and without attached depth layers."""
    base = _FakeBase()
    for name in (
        "RFDETRSegNano",
        "RFDETRSegSmall",
        "RFDETRSegMedium",
        "RFDETRSegLarge",
        "RFDETRSegXLarge",
        "RFDETRSeg2XLarge",
    ):
        monkeypatch.setattr(f"omni.models.rfdetr.{name}", _fake_variant(base))
    with_depth = OmniRFDETR(
        "seg-nano",
        depth=True,
        depth_pretrained=False,
        depth_adapters=True,
        depth_attention=1,
        depth_attention_dim=128,
    )
    without_depth = OmniRFDETR("seg-nano", depth=False)
    images = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        expected = without_depth(images, tasks=("det", "seg"))
        actual = with_depth(images, tasks=("det", "seg"))
    assert set(actual) == set(expected)
    for key in expected:
        assert torch.equal(actual[key], expected[key]), key

    original_forward = with_depth.depth_head.forward
    called = False

    def fail_if_depth_runs(*args: object, **kwargs: object) -> Tensor:
        """Fail if a det/seg-only call executes the depth head."""
        nonlocal called
        called = True
        return original_forward(*args, **kwargs)

    with_depth.depth_head.forward = fail_if_depth_runs  # type: ignore[method-assign]
    with torch.no_grad():
        with_depth(images, tasks=("det", "seg"))
    assert not called


def test_depth_forward_and_predict_use_normalized_rgb(monkeypatch) -> None:  # noqa: ANN001
    """Depth output is finite, nonnegative and RGB-conditioned; predict still works."""
    base = _FakeBase()
    for name in (
        "RFDETRSegNano",
        "RFDETRSegSmall",
        "RFDETRSegMedium",
        "RFDETRSegLarge",
        "RFDETRSegXLarge",
        "RFDETRSeg2XLarge",
    ):
        monkeypatch.setattr(f"omni.models.rfdetr.{name}", _fake_variant(base))
    model = OmniRFDETR(
        "seg-nano",
        depth=True,
        depth_pretrained=False,
        depth_adapters=True,
        depth_attention=1,
        depth_rgb_refiner=True,
        depth_rgb_pyramid=4,
    )
    assert all(not parameter.requires_grad for parameter in model.base.parameters())
    model.train()
    assert not model.base.training
    assert model.depth_head is not None and model.depth_head.training

    # Make the zero-initialized RGB refiner non-zero so RGB actually influences depth.
    with torch.no_grad():
        model.depth_head.refiner.output.weight.normal_()
        model.depth_head.refiner.output.bias.normal_()
    first = torch.randn(1, 3, 32, 32)
    second = torch.randn(1, 3, 32, 32)
    out_first = model(first, tasks=("depth",))["pred_depth"]
    out_second = model(second, tasks=("depth",))["pred_depth"]
    assert out_first.shape == (1, 32, 32)
    assert torch.isfinite(out_first).all() and (out_first >= 0).all()
    assert not torch.equal(out_first, out_second)

    image = Image.new("RGB", (40, 24), color=(20, 40, 60))
    result = model.predict(image, tasks=("depth",))
    assert result["depth"].shape == (24, 40)
    assert torch.isfinite(result["depth"]).all()
    assert (result["depth"] >= 0).all() and (result["depth"] <= 1).all()
    model.eval()
    with torch.no_grad():
        evaluated = model(first, tasks=("depth",))["pred_depth"]
    assert torch.isfinite(evaluated).all()
    assert (evaluated >= 0).all() and (evaluated <= 1).all()
