"""Depth head for a frozen RF-DETR: DA-V2 Small DPT plus optional depth-only capacity.

The frozen RF-DETR encoder was optimized for detection, so its feature maps describe
objects first and geometry second. Two opt-in modules let the depth branch learn its
own representation without unfreezing the shared backbone:

``FeatureAdapter`` re-targets each encoder stage to the DPT decoder's 384 channels.
``SceneAttention`` lets the deepest stage reason across the whole image.

Both are structured to be the identity at initialization, so attaching them to a
trained head reproduces its outputs exactly until they are trained. Every module
accepts any spatial grid and any stage width, so one head serves all RF-DETR sizes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from torch import Tensor, nn

__all__ = [
    "ADAPTER_PREFIX",
    "ATTENTION_PREFIX",
    "DA_V2_CHANNELS",
    "DEPTH_LEVELS",
    "DepthHead",
    "FeatureAdapter",
    "SceneAttention",
]

#: Stage width the transferred Depth Anything V2 Small decoder requires.
DA_V2_CHANNELS = 384
#: Encoder stages the DPT decoder reassembles.
DEPTH_LEVELS = 4
#: State-dict prefix of the optional per-stage adapters.
ADAPTER_PREFIX = "adapters."
#: State-dict prefix of the optional scene-attention stack.
ATTENTION_PREFIX = "attention."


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

    Tokens are the stage's own spatial positions, so no positional table restricts the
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
    ) -> None:
        """Build ``blocks`` zero-initialized transformer blocks over ``channels`` maps.

        Args:
            channels: Stage width.
            blocks: Transformer blocks to stack; ``0`` makes the module the identity.
            heads: Attention heads, reduced to the largest divisor of ``dim``.
            dim: Internal token width; defaults to ``channels``.

        Raises:
            ValueError: If ``blocks`` is negative.
        """
        super().__init__()
        if blocks < 0:
            raise ValueError("blocks must be zero or positive.")
        self.channels = int(channels)
        self.blocks = int(blocks)
        self.dim = int(dim if dim is not None else channels)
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
        self.layers = nn.ModuleList(_ZeroInitBlock(self.dim, self.attention_heads) for _ in range(self.blocks))

    def forward(self, feature: Tensor) -> Tensor:
        """Return the stage after cross-image reasoning, unchanged when untrained."""
        if not self.blocks:
            return feature
        inputs = cast(Tensor, self.project_in(feature))
        tokens = inputs.flatten(2).transpose(1, 2)
        for block in self.layers:
            tokens = cast(Tensor, block(tokens))
        # The blocks are residual, so their accumulated change is the difference from
        # their input; adding it to ``feature`` keeps an untrained stack the identity.
        delta = tokens.transpose(1, 2).reshape_as(inputs) - inputs
        return cast(Tensor, self.project_out(delta)) + feature


class DepthHead(nn.Module):
    """DA-V2 Small's DPT decoder on four frozen RF-DETR maps, with optional depth layers.

    The decoder is transferred from Depth Anything V2 Small while its ViT is discarded,
    so the weights match the architecture but not the feature distribution: adaptation
    is required rather than optional.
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
    ) -> None:
        """Build the decoder and the optional adapters/attention over ``channels`` maps.

        Args:
            pretrained: Load the DA-V2 Small decoder weights instead of random ones.
            adapters: Add one residual :class:`FeatureAdapter` per encoder stage.
            attention_blocks: Transformer blocks applied to the deepest adapted stage.
            adapter_hidden: Bottleneck width of each adapter.
            attention_heads: Attention heads per block, reduced to a valid divisor.
            channels: Stage width produced by the frozen encoder.
        """
        super().__init__()
        # Optional depth boundary: ordinary box/mask use needs no depth model download.
        from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation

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
        self.channels = int(channels)
        self.adapters = (
            nn.ModuleList(
                FeatureAdapter(self.channels, out_channels=DA_V2_CHANNELS, hidden=adapter_hidden)
                for _ in range(DEPTH_LEVELS)
            )
            if adapters
            else None
        )
        self.attention = (
            SceneAttention(DA_V2_CHANNELS, blocks=attention_blocks, heads=attention_heads) if attention_blocks else None
        )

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
        }

    def project(self, features: Sequence[Tensor]) -> list[Tensor]:
        """Validate four encoder maps and apply the optional depth-only layers.

        Args:
            features: Encoder maps, shallowest first, all sharing one spatial grid.

        Returns:
            Four ``[B,384,Hf,Wf]`` maps ready for the DPT decoder.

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
        if self.attention is not None:
            maps[-1] = self.attention(maps[-1])
        return maps

    def forward(self, features: Sequence[Tensor], output_size: tuple[int, int]) -> Tensor:
        """Return nonnegative relative inverse depth [B,H,W], larger = nearer.

        Args:
            features: Four encoder maps, shallowest first.
            output_size: Requested output height and width.

        Returns:
            The decoder's nonnegative inverse-depth map at ``output_size``.
        """
        maps = self.project(features)
        # RF-DETR already returns normalized BCHW maps without CLS tokens. Skip only
        # HF's token-to-map reshape; keep all pretrained projection/reassembly layers.
        reassembled = [
            layer(feature) for layer, feature in zip(self.neck.reassemble_stage.layers, maps, strict=True)
        ]
        projected = [conv(feature) for conv, feature in zip(self.neck.convs, reassembled, strict=True)]
        fused = self.neck.fusion_stage(projected)
        return self.head(fused, *output_size)  # type: ignore[no-any-return]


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


class _ZeroInitBlock(nn.Module):
    """Pre-norm attention and feed-forward block with zero-initialized outputs."""

    def __init__(self, dim: int, heads: int) -> None:
        """Build the block for ``dim``-wide tokens.

        Args:
            dim: Token width.
            heads: Attention heads; must divide ``dim``.
        """
        super().__init__()
        self.norm_attention = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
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

    def forward(self, tokens: Tensor) -> Tensor:
        """Return tokens after zero-initialized attention and feed-forward residuals."""
        normed = self.norm_attention(tokens)
        attended, _ = self.attention(normed, normed, normed, need_weights=False)
        tokens = tokens + cast(Tensor, attended)
        return tokens + cast(Tensor, self.feed_forward(self.norm_feed_forward(tokens)))
