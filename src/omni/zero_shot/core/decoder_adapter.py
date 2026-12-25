"""ZSD-only residual adapters applied to a frozen RF-DETR decoder side stream."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import Tensor, nn

__all__ = ["DecoderAdapterSideStream", "DecoderResidualAdapter"]


class DecoderResidualAdapter(nn.Module):
    """Identity-initialized bottleneck residual adapter for one decoder layer."""

    def __init__(self, hidden_dim: int, rank: int = 64, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_dim < 1 or rank < 1:
            raise ValueError("hidden_dim and rank must be positive.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1).")
        self.norm = nn.LayerNorm(hidden_dim)
        self.down = nn.Linear(hidden_dim, rank)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(rank, hidden_dim)
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, hidden: Tensor) -> Tensor:
        """Add a zero-gated residual update to decoded query features.

        Args:
            hidden: ``[..., hidden_dim]`` decoder-layer output.

        Returns:
            Tensor of the same shape with the residual update applied.
        """
        delta: Tensor = cast(Tensor, self.up(self.activation(self.down(self.norm(hidden)))))
        result: Tensor = hidden + self.scale.to(dtype=hidden.dtype) * cast(Tensor, self.dropout(delta))
        return result


class DecoderAdapterSideStream(nn.Module):
    """Run the frozen decoder layers with trainable residual adapters attached."""

    def __init__(self, num_layers: int, hidden_dim: int, rank: int = 64, dropout: float = 0.0) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive.")
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.adapters = nn.ModuleList(
            [DecoderResidualAdapter(hidden_dim, rank=rank, dropout=dropout) for _ in range(num_layers)]
        )

    def forward(
        self,
        transformer: nn.Module,
        srcs: Sequence[Tensor],
        masks: Sequence[Tensor] | None,
        positions: Sequence[Tensor],
        refpoint_embed: Tensor,
        query_feat: Tensor,
    ) -> tuple[Any, ...]:
        """Invoke ``transformer`` with one residual adapter after every decoder layer.

        The frozen transformer weights are never modified; adapters are attached
        only for this call with temporary forward hooks and removed even on error.

        Args:
            transformer: Frozen RF-DETR transformer whose decoder layers are adapted.
            srcs: Per-level projected encoder feature maps.
            masks: Per-level padding masks, or ``None`` for unpadded inputs.
            positions: Per-level positional embeddings.
            refpoint_embed: Selected normalized reference embeddings.
            query_feat: Selected normalized query embeddings.

        Returns:
            The unfiltered output tuple from ``transformer(...)``.

        Raises:
            ValueError: If the transformer decoder layer count does not match the adapters.
            TypeError: If an adapted decoder layer returns a non-tensor output.
        """
        decoder = getattr(transformer, "decoder", None)
        layers = getattr(decoder, "layers", None)
        if layers is None or len(layers) != len(self.adapters):
            count = len(layers) if layers is not None else 0
            raise ValueError(f"Decoder adapter expects {len(self.adapters)} layers, got {count}.")
        handles = []
        try:
            for layer, adapter_module in zip(layers, self.adapters, strict=True):
                adapter = cast(DecoderResidualAdapter, adapter_module)
                handles.append(layer.register_forward_hook(self._hook_for(adapter)))
            return cast(tuple[Any, ...], transformer(srcs, masks, positions, refpoint_embed, query_feat))
        finally:
            for handle in handles:
                handle.remove()

    @staticmethod
    def _hook_for(adapter: DecoderResidualAdapter) -> Any:
        """Build a forward hook that applies one residual adapter to layer output.

        Args:
            adapter: Trainable residual adapter owned by this side stream.

        Returns:
            Hook callable accepted by ``register_forward_hook``.
        """

        def apply(_module: nn.Module, _inputs: Any, output: Any) -> Tensor:
            """Replace a decoder layer's tensor output with its adapted output.

            Args:
                _module: Hooked frozen decoder layer.
                _inputs: Layer positional inputs, unused by the residual adapter.
                output: Layer output tensor to adapt.

            Returns:
                Adapter residual applied to the layer output.

            Raises:
                TypeError: If the decoder layer returned a non-tensor output.
            """
            if not isinstance(output, Tensor):
                raise TypeError("Decoder adapters require tensor decoder-layer outputs.")
            return cast(Tensor, adapter(output))

        return apply
