"""Depth-only residual adapters over the frozen RF-DETR DINOv2 encoder.

The detector/segmentation path always runs the original encoder weights. The depth
branch can instead run a side stream through the same frozen blocks while applying
zero-initialized low-rank deltas that belong to the depth head. That keeps the base
parameters unchanged and makes detector/segmentation outputs bit-identical, while
letting depth adapt the encoder representation without unfreezing shared weights.

The deltas are mergeable: every LoRA update can be folded into a depth-specific
override of the corresponding frozen linear weight via ``merge_lora_weight``. The
residual input adapters can be pruned or compressed with ``compress_adapters``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

__all__ = [
    "EncoderAdapters",
    "LayerAdapter",
    "compress_adapters",
    "depth_encoder_features",
    "merge_lora_weight",
    "prune_layers",
]


class LayerAdapter(nn.Module):
    """Depth-only LoRA and residual bottleneck deltas for one frozen ViT block.

    All deltas start at zero (zero-initialized ``up`` weights), so an untrained
    adapter makes the depth side stream reproduce the frozen encoder exactly.
    """

    def __init__(
        self,
        channels: int,
        feed_forward: int,
        *,
        feed_forward_in: int | None = None,
        lora_rank: int = 16,
        adapter_rank: int = 32,
        residual_adapters: bool = True,
    ) -> None:
        """Build delta modules for one block's attention and MLP projections.

        Args:
            channels: Hidden token width of the ViT block.
            feed_forward: Width of the MLP's first projection output (fc1 delta output).
            feed_forward_in: Width of the MLP's second projection input (fc2 delta input);
                defaults to ``feed_forward`` for plain MLPs and is the reduced hidden width
                for SwiGLU blocks.
            lora_rank: Rank of the q/k/v/o and fc1/fc2 low-rank deltas.
            adapter_rank: Rank of the residual bottlenecks before attention/MLP.
            residual_adapters: Whether to include the residual bottleneck adapters.
        """
        super().__init__()
        self.channels = int(channels)
        self.feed_forward = int(feed_forward)
        self.feed_forward_in = int(feed_forward if feed_forward_in is None else feed_forward_in)
        self.lora_rank = int(lora_rank)
        self.adapter_rank = int(adapter_rank)
        self.residual_adapters = bool(residual_adapters)

        def low_rank(out_features: int, in_features: int, rank: int) -> nn.Module:
            return _LowRankDelta(out_features, in_features, rank)

        self.q = low_rank(self.channels, self.channels, self.lora_rank)
        self.k = low_rank(self.channels, self.channels, self.lora_rank)
        self.v = low_rank(self.channels, self.channels, self.lora_rank)
        self.o = low_rank(self.channels, self.channels, self.lora_rank)
        self.fc1 = low_rank(self.feed_forward, self.channels, self.lora_rank)
        self.fc2 = low_rank(self.channels, self.feed_forward_in, self.lora_rank)
        self.attn_in: nn.Module = (
            _ResidualBottleneck(self.channels, self.adapter_rank) if self.residual_adapters else nn.Identity()
        )
        self.mlp_in: nn.Module = (
            _ResidualBottleneck(self.channels, self.adapter_rank) if self.residual_adapters else nn.Identity()
        )

    def merge_weights(self) -> dict[str, Tensor]:
        """Return every mergeable linear delta as a ``[out, in]`` weight matrix.

        Returns:
            Deltas keyed ``q``, ``k``, ``v``, ``o``, ``fc1``, ``fc2``, plus
            ``attn_in``/``mlp_in`` residual weights when those adapters exist.
        """
        return {
            "q": cast(_LowRankDelta, self.q).merged_weight(),
            "k": cast(_LowRankDelta, self.k).merged_weight(),
            "v": cast(_LowRankDelta, self.v).merged_weight(),
            "o": cast(_LowRankDelta, self.o).merged_weight(),
            "fc1": cast(_LowRankDelta, self.fc1).merged_weight(),
            "fc2": cast(_LowRankDelta, self.fc2).merged_weight(),
            "attn_in": self.attn_in.merged_weight()
            if isinstance(self.attn_in, _ResidualBottleneck)
            else cast(_LowRankDelta, self.q).down.weight.new_zeros((self.channels, self.channels)),
            "mlp_in": self.mlp_in.merged_weight()
            if isinstance(self.mlp_in, _ResidualBottleneck)
            else cast(_LowRankDelta, self.q).down.weight.new_zeros((self.channels, self.channels)),
        }


class EncoderAdapters(nn.Module):
    """Per-block depth-only deltas for the frozen windowed DINOv2 encoder."""

    def __init__(
        self,
        channels: int,
        feed_forward: int,
        blocks: int,
        *,
        feed_forward_in: int | None = None,
        lora_rank: int = 16,
        adapter_rank: int = 32,
        residual_adapters: bool = True,
        layers: Sequence[int] | None = None,
    ) -> None:
        """Build adapters for the selected encoder blocks.

        Args:
            channels: Hidden token width of the encoder.
            feed_forward: Width of each block's first MLP projection output.
            blocks: Total number of encoder transformer blocks.
            feed_forward_in: Width of each block's second MLP projection input;
                defaults to ``feed_forward`` and differs for SwiGLU blocks.
            lora_rank: Rank of the q/k/v/o and fc1/fc2 low-rank deltas.
            adapter_rank: Rank of the residual bottlenecks before attention/MLP.
            residual_adapters: Whether to include the residual bottleneck adapters.
            layers: Block indices to adapt; defaults to every block.

        Raises:
            ValueError: If a layer index is outside ``[0, blocks)``.
        """
        super().__init__()
        raw = list(range(int(blocks))) if layers is None else [int(index) for index in layers]
        if len(set(raw)) != len(raw):
            raise ValueError("Adapter layer indices must be unique.")
        if any(index < 0 or index >= int(blocks) for index in raw):
            raise ValueError("Adapter layer indices must lie within the encoder block range.")
        selected = sorted(raw)
        self.channels = int(channels)
        self.feed_forward = int(feed_forward)
        self.feed_forward_in = int(feed_forward if feed_forward_in is None else feed_forward_in)
        self.blocks = int(blocks)
        self.lora_rank = int(lora_rank)
        self.adapter_rank = int(adapter_rank)
        self.residual_adapters = bool(residual_adapters)
        self.layer_indices = tuple(selected)
        self.layers = nn.ModuleDict(
            {
                str(index): LayerAdapter(
                    self.channels,
                    self.feed_forward,
                    feed_forward_in=self.feed_forward_in,
                    lora_rank=self.lora_rank,
                    adapter_rank=self.adapter_rank,
                    residual_adapters=self.residual_adapters,
                )
                for index in self.layer_indices
            }
        )
        self._folded_cache: dict[tuple[int, int, torch.device, torch.dtype], dict[str, Tensor | None]] = {}

    def clear_folded_cache(self) -> None:
        """Drop any cached inference-folded weights."""
        self._folded_cache.clear()

    def train(self, mode: bool = True) -> EncoderAdapters:
        """Toggle training mode and clear cached folded weights when entering training."""
        if mode:
            self._folded_cache.clear()
        return super().train(mode)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        """Invalidate folded weights whenever adapter parameters are loaded."""
        self._folded_cache.clear()
        super()._load_from_state_dict(*args, **kwargs)

    @classmethod
    def from_encoder(
        cls,
        encoder: nn.Module,
        *,
        lora_rank: int = 16,
        adapter_rank: int = 32,
        residual_adapters: bool = True,
        layers: Sequence[int] | None = None,
    ) -> EncoderAdapters:
        """Inspect a frozen RF-DETR encoder and build matching adapters.

        Args:
            encoder: The RF-DETR ``DinoV2`` encoder wrapper (``base.backbone[0].encoder``).
            lora_rank: Rank of the q/k/v/o and fc1/fc2 low-rank deltas.
            adapter_rank: Rank of the residual bottlenecks before attention/MLP.
            residual_adapters: Whether to include the residual bottleneck adapters.
            layers: Block indices to adapt; defaults to every block.

        Returns:
            Adapters sized for this encoder.

        Raises:
            ValueError: If the encoder is not a supported windowed DINOv2 backbone.
        """
        inner = getattr(encoder, "encoder", None)
        block_list = getattr(getattr(inner, "encoder", None), "layer", None)
        if not isinstance(inner, nn.Module) or not isinstance(block_list, nn.ModuleList):
            raise ValueError("Depth encoder adapters require a windowed DINOv2 RF-DETR encoder.")
        hidden = int(cast(Any, inner).config.hidden_size)
        feed_forward, feed_forward_in = _feed_forward_widths(block_list[0], hidden)
        return cls(
            hidden,
            feed_forward,
            len(block_list),
            feed_forward_in=feed_forward_in,
            lora_rank=lora_rank,
            adapter_rank=adapter_rank,
            residual_adapters=residual_adapters,
            layers=layers,
        )

    def forward(self, features: Sequence[Tensor]) -> list[Tensor]:
        """Identity pass-through used only for module compatibility; use side-stream API."""
        return list(features)

    def get_layer(self, index: int) -> LayerAdapter | None:
        """Return the adapter for block ``index``, or ``None`` when that block is frozen.

        Args:
            index: Zero-based encoder block index.

        Returns:
            The block's adapter module or ``None``.
        """
        key = str(index)
        return cast(LayerAdapter, self.layers[key]) if key in self.layers else None

    def architecture(self) -> dict[str, Any]:
        """Return a JSON-safe description of the adapter configuration."""
        return {
            "kind": "depth-encoder-adapters",
            "channels": self.channels,
            "feed_forward": self.feed_forward,
            "feed_forward_in": self.feed_forward_in,
            "blocks": self.blocks,
            "layers": sorted(self.layer_indices),
            "lora_rank": self.lora_rank,
            "adapter_rank": self.adapter_rank,
            "residual_adapters": self.residual_adapters,
        }


class _LowRankDelta(nn.Module):
    """Zero-initialized low-rank update for a linear projection."""

    def __init__(self, out_features: int, in_features: int, rank: int) -> None:
        """Create down/up factors whose product is zero until trained.

        Args:
            out_features: Output width of the target linear layer.
            in_features: Input width of the target linear layer.
            rank: Bottleneck rank.
        """
        super().__init__()
        if rank < 1:
            raise ValueError("Low-rank delta rank must be positive.")
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.rank = int(rank)
        self.down = nn.Linear(self.in_features, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    @property
    def weight(self) -> Tensor:
        """Return the down-projection weight for shape-only access."""
        return self.down.weight

    def forward(self, inputs: Tensor) -> Tensor:
        """Return the low-rank delta for ``inputs``."""
        return cast(Tensor, self.up(self.down(inputs)))

    def merged_weight(self) -> Tensor:
        """Return the equivalent ``[out, in]`` weight delta ``up @ down``."""
        return self.up.weight @ self.down.weight


class _ResidualBottleneck(nn.Module):
    """Zero-initialized affine ``C -> rank -> C`` residual adapter on token features."""

    def __init__(self, channels: int, rank: int) -> None:
        """Create the bias-free bottleneck pair with a zero-initialized output projection.

        Args:
            channels: Token width.
            rank: Bottleneck width.
        """
        super().__init__()
        if rank < 1:
            raise ValueError("Bottleneck rank must be positive.")
        self.channels = int(channels)
        self.rank = int(rank)
        self.down = nn.Linear(self.channels, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.channels, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return the affine residual bottleneck delta for ``inputs``."""
        return cast(Tensor, self.up(self.down(inputs)))

    def merged_weight(self) -> Tensor:
        """Return the exact linear delta ``up @ down``."""
        return self.up.weight @ self.down.weight


def depth_encoder_features(
    encoder: nn.Module,
    images: Tensor,
    adapters: EncoderAdapters | None = None,
    *,
    checkpoint: bool = False,
) -> list[Tensor]:
    """Run the frozen DINOv2 encoder, optionally applying depth-only side-stream deltas.

    The base encoder weights are never mutated. With zero-initialized adapters this
    reproduces the original encoder features exactly; gradients flow only into the
    adapter parameters (the base parameters remain frozen by the caller).

    Args:
        encoder: The RF-DETR ``DinoV2`` encoder wrapper (``base.backbone[0].encoder``).
        images: Normalized ``[B,3,S,S]`` input batch.
        adapters: Optional depth-only adapters; ``None`` runs the frozen encoder path.
        checkpoint: Wrap adapted blocks in non-reentrant activation checkpointing.

    Returns:
        Encoder feature maps in the same order and layout as the original encoder.

    Raises:
        ValueError: If the encoder does not expose the supported windowed backbone.
    """
    inner = getattr(encoder, "encoder", None)
    block_list = getattr(getattr(inner, "encoder", None), "layer", None)
    config = getattr(inner, "config", None)
    if not isinstance(inner, nn.Module) or not isinstance(block_list, nn.ModuleList) or config is None:
        raise ValueError("Depth side-stream requires a windowed DINOv2 RF-DETR encoder.")
    if adapters is None:
        return list(cast(Any, encoder(images)))

    inner_any = cast(Any, inner)
    config_any = cast(Any, config)
    embeddings = cast(Tensor, inner_any.embeddings(images))
    hidden = embeddings
    hidden_states: list[Tensor] = []
    out_features = list(inner_any.out_features)
    stage_names = list(inner_any.stage_names)
    last_stage = out_features[-1] if out_features else None
    early_stop = int(last_stage[5:]) if isinstance(last_stage, str) and last_stage.startswith("stage") else None
    use_folded = not adapters.training and not torch.is_grad_enabled()
    for index, layer in enumerate(block_list):
        hidden_states.append(hidden)
        if early_stop is not None and index >= early_stop:
            break
        run_full_attention = index not in config_any.window_block_indexes
        adapter = adapters.get_layer(index)
        layer_any = cast(Any, layer)
        if adapter is None:
            hidden = cast(tuple[Tensor, ...], layer_any(hidden, False, run_full_attention))[0]
        elif use_folded:
            folded = _get_folded_block(adapters, id(encoder), index, layer_any, adapter)
            hidden = _folded_adapted_block(layer_any, hidden, folded, run_full_attention)
        elif checkpoint and torch.is_grad_enabled():
            hidden = torch.utils.checkpoint.checkpoint(
                _adapted_block,
                layer_any,
                hidden,
                adapter,
                run_full_attention,
                use_reentrant=False,
            )
        else:
            hidden = _adapted_block(layer_any, hidden, adapter, run_full_attention)
    hidden_states.append(hidden)
    return _features_from_hidden(inner_any, hidden_states, stage_names, out_features, images)


def merge_lora_weight(base_weight: Tensor, delta: Tensor) -> Tensor:
    """Fold a low-rank delta into a frozen linear weight.

    Args:
        base_weight: Original ``[out, in]`` weight.
        delta: Effective ``[out, in]`` delta (for example ``up @ down``).

    Returns:
        A new ``base_weight + delta`` tensor; the base tensor is not modified.
    """
    return (base_weight + delta).detach().clone()


def prune_layers(adapters: EncoderAdapters, keep: Iterable[int]) -> EncoderAdapters:
    """Return a copy of ``adapters`` that only adapts the requested blocks.

    Args:
        adapters: Source adapter module.
        keep: Block indices whose trained deltas should survive.

    Returns:
        A new adapter module with deltas cloned for the kept blocks and omitted for
        pruned ones. Kept blocks without an existing adapter are ignored.
    """
    kept = sorted({int(index) for index in keep if adapters.get_layer(int(index)) is not None})
    result = EncoderAdapters(
        adapters.channels,
        adapters.feed_forward,
        adapters.blocks,
        feed_forward_in=adapters.feed_forward_in,
        lora_rank=adapters.lora_rank,
        adapter_rank=adapters.adapter_rank,
        residual_adapters=adapters.residual_adapters,
        layers=kept,
    )
    mapping = dict(adapters.layers.named_children())
    for index in kept:
        result.layers[str(index)].load_state_dict(mapping[str(index)].state_dict(), strict=True)
    return result


def compress_adapters(
    adapters: EncoderAdapters,
    keep: Iterable[int],
    max_rank: int | None = None,
) -> EncoderAdapters:
    """Compress kept block deltas with truncated SVD and exact residual preservation.

    Args:
        adapters: Source adapter module.
        keep: Block indices to retain.
        max_rank: Maximum rank kept for each LoRA delta; ``None`` keeps its current rank.

    Returns:
        A new adapter module whose kept deltas approximate the originals with
        truncated SVD and whose pruned blocks are the identity.

    Raises:
        ValueError: If ``max_rank`` is present and not positive.
    """
    if max_rank is not None and max_rank < 1:
        raise ValueError("max_rank must be positive or None.")
    kept = sorted({int(index) for index in keep if adapters.get_layer(int(index)) is not None})
    lora_rank = adapters.lora_rank if max_rank is None else min(adapters.lora_rank, max_rank)
    adapter_rank = adapters.adapter_rank if max_rank is None else min(adapters.adapter_rank, max_rank)
    result = EncoderAdapters(
        adapters.channels,
        adapters.feed_forward,
        adapters.blocks,
        feed_forward_in=adapters.feed_forward_in,
        lora_rank=lora_rank,
        adapter_rank=adapter_rank,
        residual_adapters=adapters.residual_adapters,
        layers=kept,
    )
    for index in kept:
        source = adapters.get_layer(index)
        target = result.get_layer(index)
        assert source is not None and target is not None
        for name in ("q", "k", "v", "o", "fc1", "fc2"):
            source_delta = cast(_LowRankDelta, getattr(source, name))
            target_delta = cast(_LowRankDelta, getattr(target, name))
            _copy_svd(source_delta.merged_weight().detach(), target_delta)
        if adapters.residual_adapters:
            for name in ("attn_in", "mlp_in"):
                source_residual = cast(_ResidualBottleneck, getattr(source, name))
                target_residual = cast(_ResidualBottleneck, getattr(target, name))
                _copy_svd(source_residual.merged_weight().detach(), target_residual)
    return result


def _copy_svd(delta: Tensor, target: _LowRankDelta | _ResidualBottleneck) -> None:
    """Copy the truncated SVD of ``delta`` into a low-rank module's factors.

    Args:
        delta: Effective ``[out, in]`` delta weight matrix.
        target: Destination low-rank module whose rank is already sized.
    """
    u, s, vh = torch.linalg.svd(delta.to(torch.float64), full_matrices=False)
    rank = min(int(target.rank), int(s.numel()))
    factor = s[:rank].sqrt()
    down = (factor[:, None] * vh[:rank]).to(target.down.weight.dtype)
    up = (u[:, :rank] * factor[None, :]).to(target.up.weight.dtype)
    target.down.weight.data.copy_(down)
    target.up.weight.data.copy_(up)


def _feed_forward_widths(layer: nn.Module, channels: int) -> tuple[int, int]:
    """Read the first MLP projection output width and second projection input width.

    Args:
        layer: One windowed DINOv2 transformer block.
        channels: Hidden width fallback.

    Returns:
        ``(fc1_output_width, fc2_input_width)``; these differ for SwiGLU blocks.
    """
    mlp = getattr(layer, "mlp", None)
    first = getattr(mlp, "fc1", None)
    second = getattr(mlp, "fc2", None)
    if isinstance(first, nn.Linear):
        output = int(first.out_features)
        return output, int(second.in_features) if isinstance(second, nn.Linear) else output
    swiglu_in = getattr(mlp, "weights_in", None)
    swiglu_out = getattr(mlp, "weights_out", None)
    if isinstance(swiglu_in, nn.Linear):
        output = int(swiglu_in.out_features)
        return output, int(swiglu_out.in_features) if isinstance(swiglu_out, nn.Linear) else output
    return channels * 4, channels * 4


def _adapted_block(
    layer: Any,
    hidden: Tensor,
    adapter: LayerAdapter,
    run_full_attention: bool,
) -> Tensor:
    """Run one frozen block with depth-only deltas applied on the side stream.

    Args:
        layer: The frozen encoder transformer block.
        hidden: Token states shaped for one/many windows.
        adapter: Depth-only deltas for this block.
        run_full_attention: Whether the block reshapes windows into full attention.

    Returns:
        Token states after the block.
    """
    shortcut = hidden
    num_windows_squared = int(getattr(layer, "num_windows", 1)) ** 2
    if run_full_attention:
        batch_windows, tokens_per_window, channels = hidden.shape
        hidden = hidden.view(batch_windows // num_windows_squared, num_windows_squared * tokens_per_window, channels)
    normed = cast(Tensor, layer.norm1(hidden))
    if isinstance(adapter.attn_in, _ResidualBottleneck):
        normed = normed + adapter.attn_in(normed)
    attention = layer.attention
    self_attention = attention.attention
    query = _linear_with_delta(normed, self_attention.query, adapter.q)
    key = _linear_with_delta(normed, self_attention.key, adapter.k)
    value = _linear_with_delta(normed, self_attention.value, adapter.v)
    heads = int(self_attention.num_attention_heads)
    head_size = int(self_attention.attention_head_size)
    q = query.view(*normed.shape[:-1], heads, head_size).permute(0, 2, 1, 3)
    k = key.view(*normed.shape[:-1], heads, head_size).permute(0, 2, 1, 3)
    v = value.view(*normed.shape[:-1], heads, head_size).permute(0, 2, 1, 3)
    context = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    context = context.permute(0, 2, 1, 3).contiguous().view(*normed.shape[:-1], heads * head_size)
    attention_output = _linear_with_delta(context, attention.output.dense, adapter.o)
    if run_full_attention:
        batch_windows, tokens_per_window, channels = context.shape
        attention_output = attention_output.view(
            batch_windows * num_windows_squared, tokens_per_window // num_windows_squared, channels
        )
    attention_output = layer.layer_scale1(attention_output)
    hidden = layer.drop_path(attention_output) + shortcut
    normed_mlp = cast(Tensor, layer.norm2(hidden))
    if isinstance(adapter.mlp_in, _ResidualBottleneck):
        normed_mlp = normed_mlp + adapter.mlp_in(normed_mlp)
    mlp_output = _mlp_with_delta(layer.mlp, normed_mlp, adapter)
    layer_output = layer.layer_scale2(mlp_output)
    return cast(Tensor, layer.drop_path(layer_output) + hidden)


def _get_folded_block(
    adapters: EncoderAdapters,
    encoder_id: int,
    index: int,
    layer: Any,
    adapter: LayerAdapter,
) -> dict[str, Tensor | None]:
    """Return cached folded inference weights for one adapted encoder block."""
    self_attention = layer.attention.attention
    device = self_attention.query.weight.device
    dtype = self_attention.query.weight.dtype
    key = (encoder_id, index, device, dtype)
    cache = adapters._folded_cache  # noqa: SLF001
    cached = cache.get(key)
    if cached is not None:
        return cached
    deltas = adapter.merge_weights()
    eye = torch.eye(adapter.channels, device=device, dtype=dtype)
    attn_mix = (
        eye + deltas["attn_in"].to(device=device, dtype=dtype)
        if isinstance(adapter.attn_in, _ResidualBottleneck)
        else None
    )
    q_w = self_attention.query.weight + deltas["q"].to(device=device, dtype=dtype)
    k_w = self_attention.key.weight + deltas["k"].to(device=device, dtype=dtype)
    v_w = self_attention.value.weight + deltas["v"].to(device=device, dtype=dtype)
    if attn_mix is not None:
        q_w = q_w @ attn_mix
        k_w = k_w @ attn_mix
        v_w = v_w @ attn_mix
    qkv_weight = torch.cat((q_w, k_w, v_w), dim=0).detach()
    q_b, k_b, v_b = self_attention.query.bias, self_attention.key.bias, self_attention.value.bias
    qkv_bias = (
        torch.cat((q_b, k_b, v_b), dim=0).detach()
        if (q_b is not None and k_b is not None and v_b is not None)
        else None
    )
    o_weight = (layer.attention.output.dense.weight + deltas["o"].to(device=device, dtype=dtype)).detach()
    mlp = layer.mlp
    mlp_mix = (
        eye + deltas["mlp_in"].to(device=device, dtype=dtype)
        if isinstance(adapter.mlp_in, _ResidualBottleneck)
        else None
    )
    if isinstance(getattr(mlp, "fc1", None), nn.Linear) and isinstance(getattr(mlp, "fc2", None), nn.Linear):
        fc1_base, fc2_base = mlp.fc1, mlp.fc2
        is_swiglu = False
    elif isinstance(getattr(mlp, "weights_in", None), nn.Linear) and isinstance(
        getattr(mlp, "weights_out", None), nn.Linear
    ):
        fc1_base, fc2_base = mlp.weights_in, mlp.weights_out
        is_swiglu = True
    else:
        raise ValueError("Unsupported DINOv2 MLP layout for depth encoder adapters.")
    fc1_weight = fc1_base.weight + deltas["fc1"].to(device=device, dtype=dtype)
    if mlp_mix is not None:
        fc1_weight = fc1_weight @ mlp_mix
    fc2_weight = (fc2_base.weight + deltas["fc2"].to(device=device, dtype=dtype)).detach()
    folded: dict[str, Tensor | None] = {
        "qkv_weight": qkv_weight,
        "qkv_bias": qkv_bias,
        "o_weight": o_weight,
        "o_bias": layer.attention.output.dense.bias,
        "fc1_weight": fc1_weight.detach(),
        "fc1_bias": fc1_base.bias,
        "fc2_weight": fc2_weight,
        "fc2_bias": fc2_base.bias,
        "is_swiglu": torch.tensor(is_swiglu),
    }
    if len(cache) >= 256:
        cache.clear()
    cache[key] = folded
    return folded


def _folded_adapted_block(
    layer: Any,
    hidden: Tensor,
    folded: dict[str, Tensor | None],
    run_full_attention: bool,
) -> Tensor:
    """Run one adapted encoder block using folded QKV, output and MLP weights."""
    shortcut = hidden
    num_windows_squared = int(getattr(layer, "num_windows", 1)) ** 2
    if run_full_attention:
        batch_windows, tokens_per_window, channels = hidden.shape
        hidden = hidden.view(batch_windows // num_windows_squared, num_windows_squared * tokens_per_window, channels)
    normed = cast(Tensor, layer.norm1(hidden))
    self_attention = layer.attention.attention
    qkv_weight = folded["qkv_weight"]
    assert qkv_weight is not None
    qkv = F.linear(normed, qkv_weight, folded["qkv_bias"])
    query, key, value = qkv.chunk(3, dim=-1)
    heads = int(self_attention.num_attention_heads)
    head_size = int(self_attention.attention_head_size)
    q = query.view(*normed.shape[:-1], heads, head_size).permute(0, 2, 1, 3)
    k = key.view(*normed.shape[:-1], heads, head_size).permute(0, 2, 1, 3)
    v = value.view(*normed.shape[:-1], heads, head_size).permute(0, 2, 1, 3)
    context = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    context = context.permute(0, 2, 1, 3).contiguous().view(*normed.shape[:-1], heads * head_size)
    o_weight = folded["o_weight"]
    assert o_weight is not None
    attention_output = F.linear(context, o_weight, folded["o_bias"])
    if run_full_attention:
        batch_windows, tokens_per_window, channels = context.shape
        attention_output = attention_output.view(
            batch_windows * num_windows_squared, tokens_per_window // num_windows_squared, channels
        )
    attention_output = layer.layer_scale1(attention_output)
    hidden = layer.drop_path(attention_output) + shortcut
    normed_mlp = cast(Tensor, layer.norm2(hidden))
    fc1_weight = folded["fc1_weight"]
    fc2_weight = folded["fc2_weight"]
    assert fc1_weight is not None and fc2_weight is not None
    first = F.linear(normed_mlp, fc1_weight, folded["fc1_bias"])
    is_swiglu_flag = folded["is_swiglu"]
    if is_swiglu_flag is not None and bool(is_swiglu_flag.item()):
        x1, x2 = first.chunk(2, dim=-1)
        mlp_hidden = F.silu(x1) * x2
    else:
        activation = getattr(layer.mlp, "activation", F.gelu)
        mlp_hidden = activation(first)
    mlp_output = F.linear(mlp_hidden, fc2_weight, folded["fc2_bias"])
    layer_output = layer.layer_scale2(mlp_output)
    return cast(Tensor, layer.drop_path(layer_output) + hidden)


def _linear_with_delta(inputs: Tensor, layer: Any, delta: nn.Module) -> Tensor:
    """Apply a frozen linear layer plus its depth-only low-rank delta.

    Args:
        inputs: Input tensor.
        layer: Frozen linear module whose weight/bias are used read-only.
        delta: Zero-initialized low-rank delta recipe.

    Returns:
        The sum of the base projection and the delta.
    """
    projection: Tensor = F.linear(inputs, layer.weight, layer.bias)
    update: Tensor = cast(_LowRankDelta, delta)(inputs)
    return projection + update


def _mlp_with_delta(mlp: Any, inputs: Tensor, adapter: LayerAdapter) -> Tensor:
    """Apply a frozen MLP (plain or SwiGLU) plus depth-only low-rank deltas.

    Args:
        mlp: Frozen DINOv2 MLP module.
        inputs: Normalized token states.
        adapter: Block adapter holding fc1/fc2 deltas.

    Returns:
        MLP output with depth-only deltas.
    """
    if isinstance(getattr(mlp, "fc1", None), nn.Linear) and isinstance(getattr(mlp, "fc2", None), nn.Linear):
        first = _linear_with_delta(inputs, mlp.fc1, adapter.fc1)
        activation = getattr(mlp, "activation", F.gelu)
        hidden = activation(first)
        return _linear_with_delta(hidden, mlp.fc2, adapter.fc2)
    if isinstance(getattr(mlp, "weights_in", None), nn.Linear) and isinstance(
        getattr(mlp, "weights_out", None), nn.Linear
    ):
        first = _linear_with_delta(inputs, mlp.weights_in, adapter.fc1)
        x1, x2 = first.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return _linear_with_delta(hidden, mlp.weights_out, adapter.fc2)
    raise ValueError("Unsupported DINOv2 MLP layout for depth encoder adapters.")


def _features_from_hidden(
    inner: Any,
    hidden_states: list[Tensor],
    stage_names: list[str],
    out_features: list[str],
    images: Tensor,
) -> list[Tensor]:
    """Reshape selected token states into feature maps like the frozen backbone.

    Args:
        inner: The windowed DINOv2 backbone module.
        hidden_states: Token states before each block plus the final state.
        stage_names: Backbone stage names in order.
        out_features: Requested stage names to return.
        images: Original input batch, used for its spatial dimensions.

    Returns:
        Feature maps in the same layout as the original backbone.

    Raises:
        ValueError: If a requested stage is missing from the recorded states.
    """
    config = inner.config
    num_windows = int(getattr(config, "num_windows", 1))
    num_register_tokens = int(getattr(inner, "num_register_tokens", 0))
    patch_size = int(config.patch_size)
    batch_size, _, height, width = images.shape
    num_h_patches = height // patch_size
    num_w_patches = width // patch_size
    apply_layernorm = bool(getattr(config, "apply_layernorm", False))
    reshape_hidden_states = bool(getattr(config, "reshape_hidden_states", True))
    feature_maps: list[Tensor] = []
    for stage in out_features:
        if stage not in stage_names:
            raise ValueError(f"Encoder stage {stage!r} is not available in {stage_names}.")
        index = stage_names.index(stage)
        if index >= len(hidden_states):
            raise ValueError(f"Encoder stage {stage!r} was not reached by the side stream.")
        hidden = hidden_states[index]
        if apply_layernorm:
            hidden = cast(Tensor, inner.layernorm(hidden))
        if reshape_hidden_states:
            hidden = hidden[:, num_register_tokens + 1 :]
            if num_windows > 1:
                num_windows_squared = num_windows**2
                batch_windows, tokens_per_window, channels = hidden.shape
                num_h_patches_per_window = num_h_patches // num_windows
                num_w_patches_per_window = num_w_patches // num_windows
                hidden = hidden.reshape(
                    batch_windows // num_windows_squared,
                    num_windows_squared * tokens_per_window,
                    channels,
                )
                hidden = hidden.reshape(
                    (batch_windows // num_windows_squared) * num_windows,
                    num_windows,
                    num_h_patches_per_window,
                    num_w_patches_per_window,
                    channels,
                )
                hidden = hidden.permute(0, 2, 1, 3, 4)
            hidden = hidden.reshape(batch_size, num_h_patches, num_w_patches, -1)
            hidden = hidden.permute(0, 3, 1, 2).contiguous()
        feature_maps.append(hidden)
    return feature_maps
