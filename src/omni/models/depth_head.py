"""Depth head for a frozen RF-DETR: DA-V2 Small DPT plus optional depth-only capacity.

The frozen RF-DETR encoder was optimized for detection, so its feature maps describe
objects first and geometry second. Optional modules let the depth branch learn its
own representation without unfreezing the shared backbone:

``FeatureAdapter`` re-targets each encoder stage to the DPT decoder's 384 channels.
``RGBResidualRefiner`` injects normalized RGB and finite-difference Sobel edges before
the depth output convolution.
``RGBSidePyramid`` adds a small stride-2 RGB feature pyramid to the DPT neck levels.
``CrossStageMixer`` mixes the four encoder stages into the deepest one.
``SceneAttention`` reasons across the whole image with zero-parameter 2D rotary
positions on queries and keys.
``GlobalFiLM`` modulates the fused decoder maps from pooled global tokens.

All additions are structured to be the identity at initialization, so enabling them
cannot disturb the underlying decoder until they are trained. Every module accepts
any spatial grid and any stage width, so one head serves all RF-DETR sizes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from omni.models.depth_encoder import EncoderAdapters

__all__ = [
    "ADAPTER_PREFIX",
    "ATTENTION_PREFIX",
    "CROSS_STAGE_PREFIX",
    "DA_V2_CHANNELS",
    "DEPTH_LEVELS",
    "ENCODER_ADAPTER_PREFIX",
    "FILM_PREFIX",
    "PYRAMID_PREFIX",
    "REFINER_PREFIX",
    "CrossStageMixer",
    "DepthHead",
    "FeatureAdapter",
    "GlobalFiLM",
    "RGBResidualRefiner",
    "RGBSidePyramid",
    "SceneAttention",
    "apply_rope_2d",
    "canonicalize_depth",
]

#: Stage width the transferred Depth Anything V2 Small decoder requires.
DA_V2_CHANNELS = 384
#: Encoder stages the DPT decoder reassembles.
DEPTH_LEVELS = 4
#: State-dict prefix of the optional per-stage adapters.
ADAPTER_PREFIX = "adapters."
#: State-dict prefix of the optional scene-attention stack.
ATTENTION_PREFIX = "attention."
#: State-dict prefix of the optional RGB-guided residual refiner.
REFINER_PREFIX = "refiner."
#: State-dict prefix of the optional RGB side pyramid.
PYRAMID_PREFIX = "pyramid."
#: State-dict prefix of the optional cross-stage mixer.
CROSS_STAGE_PREFIX = "cross_stage."
#: State-dict prefix of the optional global FiLM head.
FILM_PREFIX = "film."
#: State-dict prefix of the optional depth-only encoder side-stream adapters.
ENCODER_ADAPTER_PREFIX = "encoder_adapters."


class FeatureAdapter(nn.Module):
    """Adapt one frozen encoder stage to the DPT input distribution.

    A zero-initialized residual projection keeps a fresh adapter the identity when
    the stage width already matches, so enabling adapters cannot disturb a trained
    decoder. A width mismatch adds a 1x1 skip projection, which is the only case
    with no identity reference.
    """

    def __init__(
        self,
        in_channels: int,
        *,
        out_channels: int = DA_V2_CHANNELS,
        hidden: int = 96,
    ) -> None:
        """Build a residual conv adapter over ``in_channels`` feature maps.

        Args:
            in_channels: Channel count of the frozen encoder stage.
            out_channels: Channel count the decoder expects.
            hidden: Width of the depthwise bottleneck.
        """
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.hidden = int(hidden)
        self.norm = nn.GroupNorm(1, self.in_channels)
        projection = nn.Conv2d(self.hidden, self.out_channels, kernel_size=1)
        self.body = nn.Sequential(
            nn.Conv2d(self.in_channels, self.hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(self.hidden, self.hidden, kernel_size=3, padding=1, groups=self.hidden),
            nn.GELU(),
            projection,
        )
        nn.init.zeros_(projection.weight)
        assert projection.bias is not None
        nn.init.zeros_(projection.bias)
        self.skip: nn.Module = (
            nn.Identity()
            if self.in_channels == self.out_channels
            else nn.Conv2d(self.in_channels, self.out_channels, 1)
        )

    def forward(self, feature: Tensor) -> Tensor:
        """Return the adapted stage, identical to the input until the body trains."""
        return cast(Tensor, self.skip(feature)) + cast(Tensor, self.body(self.norm(feature)))


class SceneAttention(nn.Module):
    """Pre-norm transformer blocks over one encoder stage's spatial tokens.

    Tokens are the stage's own spatial positions, and zero-parameter 2D rotary
    positions encode their row and column, so no positional table restricts the
    grid: the same block serves every RF-DETR resolution. Each block's output
    projection starts at zero, which makes a freshly built stack the identity.
    """

    def __init__(
        self,
        channels: int,
        *,
        blocks: int = 2,
        heads: int = 8,
        dim: int | None = None,
        use_rope: bool = True,
    ) -> None:
        """Build ``blocks`` zero-initialized transformer blocks over ``channels`` maps.

        Args:
            channels: Stage width.
            blocks: Transformer blocks to stack; ``0`` makes the module the identity.
            heads: Attention heads, reduced to the largest divisor of ``dim``.
            dim: Internal token width; defaults to ``channels``.
            use_rope: Apply zero-parameter 2D rotary positions to queries and keys.

        Raises:
            ValueError: If ``blocks`` is negative or ``dim`` is not positive.
        """
        super().__init__()
        if blocks < 0:
            raise ValueError("blocks must be zero or positive.")
        if dim is not None and dim <= 0:
            raise ValueError("attention dim must be positive.")
        self.channels = int(channels)
        self.blocks = int(blocks)
        self.dim = int(dim if dim is not None else channels)
        self.use_rope = bool(use_rope)
        self.attention_heads = _head_count(self.dim, heads)
        self.project_in: nn.Module = (
            nn.Identity() if self.dim == self.channels else nn.Conv2d(self.channels, self.dim, 1)
        )
        self.project_out: nn.Module = (
            nn.Identity() if self.dim == self.channels else nn.Conv2d(self.dim, self.channels, 1)
        )
        if isinstance(self.project_out, nn.Conv2d):
            # The blocks already return zero delta. Keep the projection weights
            # nonzero so the loss can reach the blocks from the first step.
            assert self.project_out.bias is not None
            nn.init.zeros_(self.project_out.bias)
        self.layers = nn.ModuleList(
            _ZeroInitBlock(self.dim, self.attention_heads, use_rope=self.use_rope) for _ in range(self.blocks)
        )

    def forward(self, feature: Tensor) -> Tensor:
        """Return the stage after cross-image reasoning, unchanged when untrained."""
        if not self.blocks:
            return feature
        inputs = cast(Tensor, self.project_in(feature))
        height, width = int(inputs.shape[-2]), int(inputs.shape[-1])
        tokens = inputs.flatten(2).transpose(1, 2)
        for block in self.layers:
            tokens = cast(Tensor, block(tokens, height, width))
        # The blocks are residual, so their accumulated change is the difference from
        # their input; adding it to ``feature`` keeps an untrained stack the identity.
        delta = tokens.transpose(1, 2).reshape_as(inputs) - inputs
        return cast(Tensor, self.project_out(delta)) + feature


class RGBResidualRefiner(nn.Module):
    """Refine the pre-output depth feature with normalized RGB and Sobel edges.

    The input is the concatenation of the 32-channel full-resolution depth feature,
    the 3-channel model-normalized RGB tensor resized to that grid, and two Sobel
    gradient channels computed from the resized normalized RGB with fixed 0.25-scaled
    standard Sobel kernels and averaged across channels. A depthwise-separable
    residual block produces a zero-initialized delta, so the module starts as the
    identity and remains finite on every grid.
    """

    def __init__(self, feature_channels: int = 32, *, hidden: int = 192) -> None:
        """Build the 37-channel depthwise-separable refiner block.

        Args:
            feature_channels: Channel count of the pre-output depth feature.
            hidden: Pointwise bottleneck width.
        """
        super().__init__()
        self.feature_channels = int(feature_channels)
        self.hidden = int(hidden)
        self.input_channels = self.feature_channels + 5
        self.depthwise = nn.Conv2d(
            self.input_channels,
            self.input_channels,
            kernel_size=3,
            padding=1,
            groups=self.input_channels,
        )
        self.pointwise = nn.Conv2d(self.input_channels, self.hidden, kernel_size=1)
        self.activation = nn.GELU()
        self.output = nn.Conv2d(self.hidden, self.feature_channels, kernel_size=1)
        nn.init.zeros_(self.output.weight)
        assert self.output.bias is not None
        nn.init.zeros_(self.output.bias)

    def forward(self, feature: Tensor, rgb: Tensor) -> Tensor:
        """Return the refined feature, identical to ``feature`` until the block trains.

        Args:
            feature: Pre-conv3 depth feature ``[B,C,H,W]``.
            rgb: Model-normalized RGB tensor ``[B,3,*,*]``; resized bilinearly here.

        Returns:
            The feature plus a zero-initialized residual delta.

        Raises:
            ValueError: If ``rgb`` is not a three-channel 4-D tensor.
        """
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("RGB refiner expects a normalized [B,3,H,W] RGB tensor.")
        prepared = _match_spatial(rgb.to(device=feature.device, dtype=feature.dtype), feature.shape[-2:])
        sobel = _sobel_xy(prepared)
        combined = torch.cat((feature, prepared, sobel), dim=1)
        delta = cast(
            Tensor,
            self.output(self.activation(self.pointwise(self.depthwise(combined)))),
        )
        return feature + delta


class RGBSidePyramid(nn.Module):
    """Tiny stride-2 RGB conv pyramid adding side features to DPT neck levels.

    RGB is resized to the finest ``neck.convs`` output grid, then a 3x3 stem and
    stride-2 3x3 convolutions produce levels for the first ``levels`` neck outputs
    (finest first). Each level is projected by a zero-initialized 1x1 convolution,
    so the pyramid starts as the identity and any residual mismatch in a spatial
    grid is resized bilinearly before projection.
    """

    def __init__(
        self,
        *,
        levels: int = DEPTH_LEVELS,
        channels: int = 64,
        hidden: int = 32,
    ) -> None:
        """Build a small RGB pyramid for up to ``DEPTH_LEVELS`` neck levels.

        Args:
            levels: Number of finest neck levels to augment, in ``1..DEPTH_LEVELS``.
            channels: Channel count of each neck conv output.
            hidden: Width of the RGB pyramid features.

        Raises:
            ValueError: If ``levels`` is not an integer in ``1..DEPTH_LEVELS``.
        """
        super().__init__()
        if isinstance(levels, bool) or not isinstance(levels, int) or not 1 <= levels <= DEPTH_LEVELS:
            raise ValueError(f"RGB pyramid levels must be an integer in 1..{DEPTH_LEVELS}.")
        self.levels = int(levels)
        self.channels = int(channels)
        self.hidden = int(hidden)
        self.stem = nn.Conv2d(3, self.hidden, kernel_size=3, padding=1)
        self.downs = nn.ModuleList(
            nn.Conv2d(self.hidden, self.hidden, kernel_size=3, stride=2, padding=1)
            for _ in range(self.levels - 1)
        )
        self.projections = nn.ModuleList(
            nn.Conv2d(self.hidden, self.channels, kernel_size=1) for _ in range(self.levels)
        )
        for projection in self.projections:
            conv = cast(nn.Conv2d, projection)
            nn.init.zeros_(conv.weight)
            assert conv.bias is not None
            nn.init.zeros_(conv.bias)

    def forward(self, rgb: Tensor, targets: Sequence[Tensor]) -> list[Tensor]:
        """Add zero-initialized RGB side features to the first ``levels`` neck maps.

        Args:
            rgb: Model-normalized RGB tensor ``[B,3,H,W]``.
            targets: Four ``neck.convs`` output maps, finest first.

        Returns:
            The four maps with projected RGB side features added to the selected levels.

        Raises:
            ValueError: If ``rgb`` is malformed or ``targets`` is not four 4-D maps.
        """
        maps = list(targets)
        if len(maps) != DEPTH_LEVELS or any(feature.ndim != 4 for feature in maps):
            raise ValueError(f"RGB side pyramid expects {DEPTH_LEVELS} 4-D neck maps.")
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("RGB side pyramid expects a normalized [B,3,H,W] RGB tensor.")
        prepared = _match_spatial(
            rgb.to(device=maps[0].device, dtype=maps[0].dtype),
            maps[0].shape[-2:],
        )
        level = cast(Tensor, self.stem(prepared))
        outputs = list(maps)
        for index in range(self.levels):
            if index:
                level = cast(Tensor, self.downs[index - 1](level))
            matched = _match_spatial(level, maps[index].shape[-2:])
            outputs[index] = maps[index] + cast(Tensor, self.projections[index](matched))
        return outputs


class CrossStageMixer(nn.Module):
    """Mix the four encoder stages in channel space into the deepest stage.

    The four same-grid adapted stages share a 1x1 bottleneck, concatenate their
    bottlenecks, and pass through a small 1x1 mixer. A zero-initialized residual
    projection adds the mixed context to the deepest stage, while the bottleneck
    context is also returned for global FiLM conditioning. The module starts as the
    identity on the deepest stage.
    """

    def __init__(self, channels: int = DA_V2_CHANNELS, *, hidden: int = 32) -> None:
        """Build the shared-bottleneck cross-stage mixer.

        Args:
            channels: Width of each adapted stage map.
            hidden: Bottleneck width per stage and for the returned context.
        """
        super().__init__()
        self.channels = int(channels)
        self.hidden = int(hidden)
        self.down = nn.Conv2d(self.channels, self.hidden, kernel_size=1)
        self.mix = nn.Sequential(
            nn.Conv2d(self.hidden * DEPTH_LEVELS, self.hidden, kernel_size=1),
            nn.GELU(),
        )
        self.project = nn.Conv2d(self.hidden, self.channels, kernel_size=1)
        nn.init.zeros_(self.project.weight)
        assert self.project.bias is not None
        nn.init.zeros_(self.project.bias)

    def forward(self, maps: Sequence[Tensor]) -> tuple[Tensor, Tensor]:
        """Return the updated deepest stage and a ``[B,hidden,H,W]`` context map.

        Args:
            maps: Four same-grid adapted stages, shallowest first.

        Returns:
            ``(updated_deepest, context)`` where ``updated_deepest`` is the identity
            plus a zero-initialized mixed residual until trained.

        Raises:
            ValueError: If ``maps`` is not four 4-D tensors.
        """
        stages = list(maps)
        if len(stages) != DEPTH_LEVELS or any(feature.ndim != 4 for feature in stages):
            raise ValueError(f"Cross-stage mixer expects {DEPTH_LEVELS} 4-D stage maps.")
        context = cast(
            Tensor,
            self.mix(torch.cat([self.down(stage) for stage in stages], dim=1)),
        )
        return stages[-1] + cast(Tensor, self.project(context)), context


class GlobalFiLM(nn.Module):
    """Modulate fused decoder maps with a zero-initialized FiLM prediction.

    The last linear projection is zero-initialized, so ``scale_delta`` and ``shift``
    start at zero and the output is exactly the input until trained. Multiplying the
    fused maps by ``1 + scale_delta`` and adding ``shift`` starts as the identity.
    """

    def __init__(self, in_channels: int, out_channels: int, *, hidden: int = 32) -> None:
        """Build the global-token FiLM MLP.

        Args:
            in_channels: Width of the pooled global token vector.
            out_channels: Channel count of the fused decoder maps.
            hidden: Width of the FiLM MLP hidden layer.
        """
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.hidden = int(hidden)
        projection = nn.Linear(self.hidden, self.out_channels * 2)
        self.mlp = nn.Sequential(
            nn.Linear(self.in_channels, self.hidden),
            nn.GELU(),
            projection,
        )
        nn.init.zeros_(projection.weight)
        assert projection.bias is not None
        nn.init.zeros_(projection.bias)

    def forward(self, maps: Sequence[Tensor], tokens: Tensor) -> list[Tensor]:
        """Apply predicted per-channel scale and shift to every fused map.

        Args:
            maps: Fused decoder maps, each ``[B,out_channels,H,W]``.
            tokens: Pooled global tokens ``[B,in_channels]``.

        Returns:
            FiLM-modulated maps, identical to ``maps`` until the MLP trains.

        Raises:
            ValueError: If ``tokens`` has the wrong shape.
        """
        if tokens.ndim != 2 or tokens.shape[1] != self.in_channels:
            raise ValueError(f"Global FiLM expects tokens shaped [B,{self.in_channels}].")
        parameters = cast(Tensor, self.mlp(tokens))
        scale_delta, shift = parameters.chunk(2, dim=-1)
        scale = (1.0 + scale_delta).unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)
        return [feature * scale + shift for feature in maps]


class DepthHead(nn.Module):
    """DA-V2 Small's DPT decoder on four frozen RF-DETR maps, with optional depth layers.

    The decoder is transferred from Depth Anything V2 Small while its ViT is discarded,
    so the weights match the architecture but not the feature distribution: adaptation
    is required rather than optional. The RGB refiner, RGB side pyramid, cross-stage
    mixer, 2D-RoPE scene attention and global FiLM all start as the identity, so they
    can be enabled without disturbing the decoder at initialization.
    """

    def __init__(
        self,
        *,
        pretrained: bool,
        adapters: bool = False,
        attention_blocks: int = 0,
        adapter_hidden: int = 96,
        attention_heads: int = 8,
        channels: int = DA_V2_CHANNELS,
        rgb_refiner: bool = True,
        rgb_pyramid_levels: int = DEPTH_LEVELS,
        attention_rope: bool = True,
        attention_dim: int | None = None,
        cross_stage: bool = True,
        cross_stage_hidden: int = 32,
        film: bool = True,
        film_hidden: int = 32,
        rgb_refiner_hidden: int = 192,
        rgb_pyramid_hidden: int = 32,
        encoder_adapters: EncoderAdapters | None = None,
    ) -> None:
        """Build the decoder and optional depth-only layers over ``channels`` maps.

        Args:
            pretrained: Load the DA-V2 Small decoder weights instead of random ones.
            adapters: Add one residual :class:`FeatureAdapter` per encoder stage.
            attention_blocks: Transformer blocks applied to the deepest adapted stage.
            adapter_hidden: Bottleneck width of each adapter.
            attention_heads: Attention heads per block, reduced to a valid divisor.
            channels: Stage width produced by the frozen encoder.
            rgb_refiner: Add the RGB/Sobel residual refiner before ``head.conv3``.
            rgb_pyramid_levels: Finest neck levels augmented by the RGB side pyramid;
                ``0`` disables it and values must lie in ``0..DEPTH_LEVELS``.
            attention_rope: Apply 2D rotary positions in scene attention.
            attention_dim: Internal scene-attention width; defaults to 384.
            cross_stage: Add the cross-stage channel mixer into the deepest stage.
            cross_stage_hidden: Bottleneck width of the cross-stage mixer.
            film: Add global-token FiLM modulation to the fused decoder maps.
            film_hidden: Hidden width of the FiLM MLP.
            rgb_refiner_hidden: Hidden width of the RGB refiner block.
            rgb_pyramid_hidden: Hidden width of the RGB side pyramid.
            encoder_adapters: Optional depth-only encoder side-stream adapters.

        Raises:
            ValueError: If ``rgb_pyramid_levels`` is outside ``0..DEPTH_LEVELS`` or
                ``attention_dim`` is not positive.
        """
        super().__init__()
        # Optional depth boundary: ordinary box/mask use needs no depth model download.
        from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation

        if (
            isinstance(rgb_pyramid_levels, bool)
            or not isinstance(rgb_pyramid_levels, int)
            or not 0 <= rgb_pyramid_levels <= DEPTH_LEVELS
        ):
            raise ValueError(f"rgb_pyramid_levels must be an integer in 0..{DEPTH_LEVELS}.")
        if attention_dim is not None and (isinstance(attention_dim, bool) or attention_dim <= 0):
            raise ValueError("attention_dim must be positive or None.")
        if isinstance(attention_blocks, bool) or attention_blocks < 0:
            raise ValueError("attention_blocks must be zero or positive.")
        if pretrained:
            source = DepthAnythingForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
        else:
            source = DepthAnythingForDepthEstimation(DepthAnythingConfig())  # type: ignore[no-untyped-call]
        # Register only the decoder. The teacher's ViT is discarded, not run or saved.
        self.neck = source.neck
        self.head = source.head
        # Replace the final hard ReLU with Softplus to prevent dead-zero regions and DA-2K ties.
        if hasattr(self.head, "activation2"):
            self.head.activation2 = nn.Softplus(beta=1.0)  # type: ignore[assignment]
        # This controls interpolation only (no learned weights). Supply the requested
        # output dimensions to head.forward rather than DA's original stride-14 size.
        self.head.patch_size = 1
        config = getattr(self.neck, "config", source.config)
        fusion_channels = int(getattr(config, "fusion_hidden_size", 64))
        head_channels = int(getattr(config, "head_hidden_size", 32))
        self.channels = int(channels)
        self.fusion_channels = fusion_channels
        self.attention_rope = bool(attention_rope)
        self.attention_dim = int(attention_dim if attention_dim is not None else DA_V2_CHANNELS)
        self.adapters = (
            nn.ModuleList(
                FeatureAdapter(self.channels, out_channels=DA_V2_CHANNELS, hidden=adapter_hidden)
                for _ in range(DEPTH_LEVELS)
            )
            if adapters
            else None
        )
        self.cross_stage = (
            CrossStageMixer(DA_V2_CHANNELS, hidden=cross_stage_hidden) if cross_stage else None
        )
        self.attention = (
            SceneAttention(
                DA_V2_CHANNELS,
                blocks=attention_blocks,
                heads=attention_heads,
                dim=self.attention_dim,
                use_rope=self.attention_rope,
            )
            if attention_blocks
            else None
        )
        self.refiner = (
            RGBResidualRefiner(head_channels, hidden=rgb_refiner_hidden) if rgb_refiner else None
        )
        self.pyramid = (
            RGBSidePyramid(levels=rgb_pyramid_levels, channels=fusion_channels, hidden=rgb_pyramid_hidden)
            if rgb_pyramid_levels
            else None
        )
        film_in = DA_V2_CHANNELS + (int(self.cross_stage.hidden) if self.cross_stage is not None else 0)
        self.film = GlobalFiLM(film_in, fusion_channels, hidden=film_hidden) if film else None
        self.encoder_adapters = encoder_adapters

    @property
    def architecture(self) -> dict[str, Any]:
        """Return the JSON-safe head layout, for run provenance and checkpoints."""
        return {
            "decoder": "depth-anything-v2-small-dpt",
            "levels": DEPTH_LEVELS,
            "input_channels": self.channels,
            "adapters": self.adapters is not None,
            "adapter_hidden": self.adapters[0].hidden if self.adapters is not None else 0,
            "attention_blocks": int(self.attention.blocks) if self.attention is not None else 0,
            "attention_heads": int(self.attention.attention_heads) if self.attention is not None else 0,
            "attention_dim": self.attention_dim,
            "attention_use_rope": self.attention_rope,
            "rgb_refiner": self.refiner is not None,
            "rgb_refiner_hidden": int(self.refiner.hidden) if self.refiner is not None else 0,
            "rgb_refiner_params": _parameter_count(self.refiner),
            "rgb_pyramid_levels": int(self.pyramid.levels) if self.pyramid is not None else 0,
            "rgb_pyramid_hidden": int(self.pyramid.hidden) if self.pyramid is not None else 0,
            "rgb_pyramid_params": _parameter_count(self.pyramid),
            "cross_stage": self.cross_stage is not None,
            "cross_stage_hidden": int(self.cross_stage.hidden) if self.cross_stage is not None else 0,
            "cross_stage_params": _parameter_count(self.cross_stage),
            "film": self.film is not None,
            "film_hidden": int(self.film.hidden) if self.film is not None else 0,
            "film_params": _parameter_count(self.film),
            "encoder_adapters": self.encoder_adapters.architecture() if self.encoder_adapters is not None else None,
        }

    def project(self, features: Sequence[Tensor]) -> tuple[list[Tensor], Tensor | None]:
        """Validate four encoder maps and apply the optional depth-only scene layers.

        Args:
            features: Encoder maps, shallowest first, all sharing one spatial grid.

        Returns:
            A tuple ``(maps, context)``: four ``[B,384,Hf,Wf]`` maps ready for the
            DPT decoder, plus the optional cross-stage context ``[B,hidden,Hf,Wf]``.

        Raises:
            ValueError: If the maps are not four same-width 4-D tensors, or the width
                needs adapters that this head does not have.
        """
        maps = list(features)
        if len(maps) != DEPTH_LEVELS or any(feature.ndim != 4 for feature in maps):
            raise ValueError(f"Depth head expects {DEPTH_LEVELS} 4-D encoder maps.")
        widths = {int(feature.shape[1]) for feature in maps}
        if len(widths) != 1:
            raise ValueError(f"Depth head expects one stage width, received {sorted(widths)}.")
        width = widths.pop()
        if self.adapters is None and width != DA_V2_CHANNELS:
            raise ValueError(
                f"Depth Anything V2 Small requires {DA_V2_CHANNELS}-channel maps, received {width}; "
                "rebuild the model with depth_adapters=True to adapt them."
            )
        if width != self.channels:
            raise ValueError(
                f"Depth head was built for {self.channels}-channel maps, received {width}; "
                "rebuild it with the encoder's stage width."
            )
        if self.adapters is not None:
            maps = [adapter(feature) for adapter, feature in zip(self.adapters, maps, strict=True)]
        context: Tensor | None = None
        if self.cross_stage is not None:
            maps[-1], context = self.cross_stage(maps)
        if self.attention is not None:
            maps[-1] = self.attention(maps[-1])
        return maps, context

    def forward(self, features: Sequence[Tensor], output_size: tuple[int, int], rgb: Tensor) -> Tensor:
        """Return per-image normalized relative inverse depth [B,H,W], larger = nearer.

        Args:
            features: Four encoder maps, shallowest first.
            output_size: Requested output height and width.
            rgb: Model-normalized RGB tensor ``[B,3,S,S]``.

        Returns:
            During evaluation, the inverse-depth map at ``output_size`` normalized per
            image to ``[0, 1]``; during training, the raw nonnegative decoder output.

        Raises:
            ValueError: If ``rgb`` is not a matching three-channel batch tensor.
        """
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("Depth head expects a normalized [B,3,H,W] RGB tensor.")
        if features and rgb.shape[0] != features[0].shape[0]:
            raise ValueError("Depth head RGB batch size must match the encoder feature batch.")
        if not self.training:
            return self._inference_forward(features, output_size, rgb)
        return self._forward_raw(features, output_size, rgb)

    def _inference_forward(
        self, features: Sequence[Tensor], output_size: tuple[int, int], rgb: Tensor
    ) -> Tensor:
        """Return per-image normalized relative inverse depth for inference.

        The training loss is scale-invariant, so checkpoints can accumulate a
        large unconstrained output scale. Divide each map by its maximum at
        inference so outputs are finite, nonnegative and in [0, 1] while
        preserving ordering. Under fp16 autocast the depth branch runs in fp32
        because intermediate activations exceed the fp16 range.

        Args:
            features: Four encoder maps, shallowest first.
            output_size: Requested output height and width.
            rgb: Model-normalized RGB tensor ``[B,3,S,S]``.

        Returns:
            Per-image normalized relative inverse depth ``[B,H,W]`` in ``[0, 1]``.
        """
        params = tuple(self.parameters())
        param_dtype = params[0].dtype if params else rgb.dtype
        device_type = rgb.device.type
        fp16_autocast = (
            torch.is_autocast_enabled(device_type)
            and torch.get_autocast_dtype(device_type) == torch.float16
        )
        if fp16_autocast and param_dtype == torch.float32:
            with torch.autocast(device_type=device_type, enabled=False):
                raw = self._forward_raw(
                    [feature.float() for feature in features],
                    output_size,
                    rgb.float(),
                )
        else:
            raw = self._forward_raw(features, output_size, rgb)
        return canonicalize_depth(raw)

    def _forward_raw(
        self, features: Sequence[Tensor], output_size: tuple[int, int], rgb: Tensor
    ) -> Tensor:
        """Run the decoder and return its raw nonnegative inverse-depth map."""
        maps, context = self.project(features)
        # RF-DETR already returns normalized BCHW maps without CLS tokens. Skip only
        # HF's token-to-map reshape; keep all pretrained projection/reassembly layers.
        reassembled = [
            layer(feature) for layer, feature in zip(self.neck.reassemble_stage.layers, maps, strict=True)
        ]
        projected = [conv(feature) for conv, feature in zip(self.neck.convs, reassembled, strict=True)]
        if self.pyramid is not None:
            projected = self.pyramid(rgb, projected)
        fused = list(self.neck.fusion_stage(projected))
        if self.film is not None:
            fused = self.film(fused, _global_tokens(maps[-1], context))
        return self._decode(fused, output_size, rgb)

    def _decode(self, fused: Sequence[Tensor], output_size: tuple[int, int], rgb: Tensor) -> Tensor:
        """Run the DPT head layers with the optional RGB refiner before ``conv3``.

        Args:
            fused: Fused DPT feature maps, coarsest-to-finest in ``fusion_stage`` order.
            output_size: Requested output height and width.
            rgb: Model-normalized RGB tensor for the refiner.

        Returns:
            The decoder's nonnegative inverse-depth map with singleton channel removed.
        """
        head = self.head
        feature = fused[int(head.head_in_index)]
        hidden = cast(Tensor, head.conv1(feature))
        target = (
            int(output_size[0] * int(head.patch_size)),
            int(output_size[1] * int(head.patch_size)),
        )
        hidden = F.interpolate(hidden, target, mode="bilinear", align_corners=True)
        hidden = cast(Tensor, head.conv2(hidden))
        hidden = cast(Tensor, head.activation1(hidden))
        if self.refiner is not None:
            hidden = self.refiner(hidden, rgb)
        hidden = cast(Tensor, head.conv3(hidden))
        depth = cast(Tensor, cast(Tensor, head.activation2(hidden)) * head.max_depth)
        return depth.squeeze(dim=1)


def canonicalize_depth(depth: Tensor) -> Tensor:
    """Scale each depth map by its maximum so outputs lie in ``[0, 1]``.

    Args:
        depth: Nonnegative inverse-depth map shaped ``[B, H, W]``.

    Returns:
        Depth divided by its per-image maximum, preserving ordering and zeros.
    """
    scale = depth.amax(dim=(-2, -1), keepdim=True)
    return depth / scale.clamp_min(torch.finfo(depth.dtype).tiny)


def apply_rope_2d(tokens: Tensor, height: int, width: int) -> Tensor:
    """Rotate token channel pairs with zero-parameter 2D row/column positions.

    Tokens are arranged as ``[batch, heads, height*width, head_dim]`` in row-major
    order. Consecutive channel pairs alternate between row and column axes and each
    pair is rotated by its axis coordinate with geometric frequencies. An odd
    trailing channel is left unchanged. The transform is deterministic, finite and
    preserves each pair's norm.

    Args:
        tokens: Four-dimensional token tensor ``[B,H,T,D]``.
        height: Token grid height.
        width: Token grid width.

    Returns:
        Rotated tokens with the same shape and dtype as ``tokens``.

    Raises:
        ValueError: If ``tokens`` is not 4-D, the grid is nonpositive, or
            ``height * width`` does not match the token length.
    """
    if tokens.ndim != 4:
        raise ValueError("RoPE tokens must be shaped [batch, heads, tokens, head_dim].")
    if height < 1 or width < 1:
        raise ValueError("RoPE height and width must be positive.")
    if tokens.shape[-2] != height * width:
        raise ValueError(f"RoPE expects {height * width} tokens for a {height}x{width} grid.")
    head_dim = int(tokens.shape[-1])
    pairs = head_dim // 2
    if pairs == 0:
        return tokens
    cos, sin = _rope_2d_tables(height, width, pairs, tokens.device, tokens.dtype)
    return _apply_rope_2d_cached(tokens, cos, sin)


_ROPE_CACHE: dict[tuple[int, int, int, torch.device, torch.dtype], tuple[Tensor, Tensor]] = {}
_SOBEL_CACHE: dict[torch.device, tuple[Tensor, Tensor]] = {}


def _rope_2d_tables(
    height: int,
    width: int,
    pairs: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Build or reuse cached 2D rotary cosine/sine tables for one grid and dtype."""
    key = (height, width, pairs, device, dtype)
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached
    positions = torch.arange(height * width, device=device, dtype=torch.float32)
    row = torch.div(positions, width, rounding_mode="floor")
    column = positions - row * width
    pair_index = torch.arange(pairs, device=device)
    axis = pair_index % 2
    frequencies = torch.div(pair_index, 2, rounding_mode="floor").to(torch.float32)
    per_axis = max(1, (pairs + 1) // 2)
    inverse = 1.0 / (10000.0 ** (frequencies / per_axis))
    coordinates = torch.where(axis[None, :] == 0, row[:, None], column[:, None])
    angles = coordinates * inverse[None, :]
    cos = angles.cos().to(dtype=dtype)[None, None, :, :]
    sin = angles.sin().to(dtype=dtype)[None, None, :, :]
    if len(_ROPE_CACHE) >= 32:
        _ROPE_CACHE.clear()
    _ROPE_CACHE[key] = (cos, sin)
    return cos, sin


def _apply_rope_2d_cached(tokens: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply precomputed 2D rotary cosine/sine tables to ``[B,H,T,D]`` tokens."""
    head_dim = int(tokens.shape[-1])
    pairs = head_dim // 2
    if pairs == 0:
        return tokens
    doubled = pairs * 2
    paired = tokens[..., :doubled].reshape(*tokens.shape[:-1], pairs, 2)
    first = paired[..., 0]
    second = paired[..., 1]
    rotated = torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2)
    if doubled == head_dim:
        return rotated
    return torch.cat((rotated, tokens[..., doubled:]), dim=-1)


def _head_count(dim: int, heads: int) -> int:
    """Find the largest head count at most ``heads`` that divides ``dim`` evenly.

    Args:
        dim: Token width to split across heads.
        heads: Requested head count.

    Returns:
        A positive divisor of ``dim``.

    Raises:
        ValueError: If no head count of at most ``heads`` divides ``dim``.
    """
    for count in range(max(1, int(heads)), 0, -1):
        if dim % count == 0:
            return count
    raise ValueError(f"No attention head count up to {heads} divides {dim}.")


def _parameter_count(module: nn.Module | None) -> int:
    """Return the parameter count of an optional module, or zero when absent."""
    return sum(parameter.numel() for parameter in module.parameters()) if module is not None else 0


def _match_spatial(tensor: Tensor, size: tuple[int, ...] | torch.Size) -> Tensor:
    """Bilinearly resize ``tensor`` to ``size`` when its spatial grid differs."""
    target = (int(size[-2]), int(size[-1]))
    if tuple(tensor.shape[-2:]) == target:
        return tensor
    return F.interpolate(tensor, size=target, mode="bilinear", align_corners=False)


def _sobel_xy(rgb: Tensor) -> Tensor:
    """Compute channel-averaged Sobel x/y maps from normalized RGB.

    Standard 3x3 Sobel kernels are scaled by fixed 0.25 constants and applied
    depthwise per RGB channel with replicated borders, then averaged across the
    three channels to produce two finite gradient maps.
    """
    if rgb.shape[1] != 3:
        raise ValueError("Sobel features require three RGB channels.")
    work = rgb.to(torch.float32)
    kernels = _SOBEL_CACHE.get(work.device)
    if kernels is None:
        kx = work.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) * 0.25
        ky = work.new_tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) * 0.25
        kernels = (kx.repeat(3, 1, 1, 1), ky.repeat(3, 1, 1, 1))
        _SOBEL_CACHE[work.device] = kernels
    kernel_x, kernel_y = kernels
    padded = F.pad(work, (1, 1, 1, 1), mode="replicate")
    grad_x = F.conv2d(padded, kernel_x, groups=3).mean(dim=1, keepdim=True)
    grad_y = F.conv2d(padded, kernel_y, groups=3).mean(dim=1, keepdim=True)
    return torch.cat((grad_x, grad_y), dim=1).to(dtype=rgb.dtype)


def _global_tokens(feature: Tensor, context: Tensor | None) -> Tensor:
    """Pool the deepest stage and optional cross-stage context into global tokens."""
    pooled = [feature.mean(dim=(2, 3))]
    if context is not None:
        pooled.append(context.mean(dim=(2, 3)))
    return torch.cat(pooled, dim=1) if len(pooled) > 1 else pooled[0]


class _ZeroInitBlock(nn.Module):
    """Pre-norm attention and feed-forward block with zero-initialized outputs."""

    def __init__(self, dim: int, heads: int, *, use_rope: bool = True) -> None:
        """Build the block for ``dim``-wide tokens.

        Args:
            dim: Token width.
            heads: Attention heads; must divide ``dim``.
            use_rope: Apply 2D rotary positions in the attention layer.
        """
        super().__init__()
        self.norm_attention = nn.LayerNorm(dim)
        self.attention = _RotaryAttention(dim, heads, use_rope=use_rope)
        self.norm_feed_forward = nn.LayerNorm(dim)
        projection = nn.Linear(dim * 2, dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            projection,
        )
        nn.init.zeros_(self.attention.out_proj.weight)
        nn.init.zeros_(self.attention.out_proj.bias)
        nn.init.zeros_(projection.weight)
        assert projection.bias is not None
        nn.init.zeros_(projection.bias)

    def forward(self, tokens: Tensor, height: int, width: int) -> Tensor:
        """Return tokens after zero-initialized attention and feed-forward residuals."""
        normed = self.norm_attention(tokens)
        attended = cast(Tensor, self.attention(normed, height, width))
        tokens = tokens + attended
        return tokens + cast(Tensor, self.feed_forward(self.norm_feed_forward(tokens)))


class _RotaryAttention(nn.Module):
    """Multi-head self-attention with explicit projections and optional 2D RoPE."""

    def __init__(self, dim: int, heads: int, *, use_rope: bool = True) -> None:
        """Build attention for ``dim``-wide tokens and ``heads`` heads.

        Args:
            dim: Token width; must be divisible by ``heads``.
            heads: Number of attention heads.
            use_rope: Apply 2D rotary positions to queries and keys.
        """
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"Attention dim {dim} is not divisible by {heads} heads.")
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.use_rope = bool(use_rope)
        self.in_proj_weight = nn.Parameter(torch.empty(3 * self.dim, self.dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * self.dim))
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.in_proj_bias)
        self.out_proj = nn.Linear(self.dim, self.dim)

    def forward(self, tokens: Tensor, height: int, width: int) -> Tensor:
        """Return attended tokens with the same shape as the input tokens."""
        batch, length, _ = tokens.shape
        projected = F.linear(tokens, self.in_proj_weight, self.in_proj_bias)
        query, key, value = projected.chunk(3, dim=-1)
        shape = (batch, length, self.heads, self.head_dim)
        query = query.reshape(shape).transpose(1, 2)
        key = key.reshape(shape).transpose(1, 2)
        value = value.reshape(shape).transpose(1, 2)
        if self.use_rope:
            pairs = self.head_dim // 2
            if pairs > 0:
                cos, sin = _rope_2d_tables(height, width, pairs, query.device, query.dtype)
                query = _apply_rope_2d_cached(query, cos, sin)
                key = _apply_rope_2d_cached(key, cos, sin)
        attended = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        attended = attended.transpose(1, 2).reshape(batch, length, self.dim)
        return cast(Tensor, self.out_proj(attended))
