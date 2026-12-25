"""ZSD-only residual adapters applied to a frozen RF-DETR decoder side stream."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import Tensor, nn

__all__ = [
    "DecoderAdapterSideStream",
    "DecoderResidualAdapter",
    "parse_decoder_adapter_layers",
    "parse_decoder_adapter_sites",
    "validate_decoder_adapter_layers",
]

_SITE_ORDER = ("layer", "self_attn", "cross_attn", "ffn")
_SUBLAYER_SITES = ("self_attn", "cross_attn", "ffn")
_SITE_TARGETS: dict[str, tuple[str, ...]] = {
    "layer": (),
    "self_attn": ("self_attn",),
    "cross_attn": ("cross_attn",),
    "ffn": ("linear2",),
}


def parse_decoder_adapter_sites(sites: str | Sequence[str]) -> tuple[str, ...]:
    """Normalize adapter site names into a unique canonical order.

    Args:
        sites: Comma-separated string or sequence containing ``layer``,
            ``self_attn``, ``cross_attn``, ``ffn``, or shorthands ``all`` and
            ``sublayers``.

    Returns:
        Canonical unique site names in input order.

    Raises:
        ValueError: If the input is empty or contains an unknown site.
    """
    if isinstance(sites, str):
        tokens = [token.strip() for token in sites.split(",")]
    else:
        tokens = [str(item).strip() for item in sites]
    if not tokens or any(not token for token in tokens):
        raise ValueError("Decoder adapter sites must be a non-empty list.")
    expanded: list[str] = []
    aliases = {"all": _SITE_ORDER, "sublayers": _SUBLAYER_SITES}
    for token in tokens:
        names = aliases.get(token, (token,))
        for name in names:
            if name not in _SITE_ORDER:
                raise ValueError(
                    f"Unknown decoder adapter site {name!r}; choose from {', '.join(_SITE_ORDER)}, all or sublayers."
                )
            if name not in expanded:
                expanded.append(name)
    return tuple(expanded)


def validate_decoder_adapter_layers(layers: str | Sequence[int] | None) -> None:
    """Validate a decoder-layer selector without resolving a layer count.

    Args:
        layers: ``all``, ``firstN``, ``lastN``, comma-separated zero-based
            indices, a sequence of indices, or ``None`` meaning all layers.

    Raises:
        ValueError: If the selector is empty or malformed.
    """
    if layers is None:
        return
    if isinstance(layers, str):
        _validate_decoder_adapter_layer_spec(layers)
        return
    if not layers:
        raise ValueError("Decoder adapter layers must not be empty.")
    for value in layers:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("Decoder adapter layer indices must be nonnegative integers.")
    if len(set(layers)) != len(layers):
        raise ValueError("Decoder adapter layer selectors must be unique.")


def _validate_decoder_adapter_layer_spec(spec: str) -> None:
    """Validate one string decoder-layer selector.

    Args:
        spec: Selector text such as ``all``, ``last2`` or ``0,2``.

    Raises:
        ValueError: If the selector is empty, repeated or malformed.
    """
    text = spec.strip()
    if not text:
        raise ValueError("Decoder adapter layers must not be empty.")
    tokens = [token.strip() for token in text.split(",")]
    if any(not token for token in tokens):
        raise ValueError("Decoder adapter layers contain an empty index.")
    if "all" in tokens:
        if len(tokens) != 1:
            raise ValueError("Decoder adapter layers 'all' cannot be combined with other selectors.")
        return
    if len(tokens) == 1 and (tokens[0].startswith("first") or tokens[0].startswith("last")):
        prefix = "first" if tokens[0].startswith("first") else "last"
        suffix = tokens[0][len(prefix) :]
        if not suffix.isdigit() or int(suffix) < 1:
            raise ValueError(f"Invalid decoder adapter layer selector {tokens[0]!r}.")
        return
    indices: list[int] = []
    for token in tokens:
        if not token.isdigit():
            raise ValueError(f"Invalid decoder adapter layer selector {token!r}.")
        indices.append(int(token))
    if len(set(indices)) != len(indices):
        raise ValueError("Decoder adapter layer selectors must be unique.")


def parse_decoder_adapter_layers(
    layers: str | Sequence[int] | None,
    num_layers: int,
) -> tuple[int, ...]:
    """Resolve a decoder-layer selector against an actual decoder depth.

    Args:
        layers: ``all``, ``firstN``, ``lastN``, comma-separated zero-based
            indices, a sequence of indices, or ``None`` meaning all layers.
        num_layers: Number of decoder layers in the frozen transformer.

    Returns:
        Sorted unique zero-based layer indices.

    Raises:
        ValueError: If the selector is malformed, selects no layer, or names an
            index outside ``[0, num_layers)``.
    """
    if num_layers < 1:
        raise ValueError("num_layers must be positive.")
    validate_decoder_adapter_layers(layers)
    if layers is None:
        return tuple(range(num_layers))
    if isinstance(layers, str):
        spec = layers.strip()
        if spec == "all":
            return tuple(range(num_layers))
        if spec.startswith("first") or spec.startswith("last"):
            prefix = "first" if spec.startswith("first") else "last"
            count = min(int(spec[len(prefix) :]), num_layers)
            if prefix == "first":
                return tuple(range(count))
            return tuple(range(num_layers - count, num_layers))
        indices = [int(token) for token in spec.split(",")]
    else:
        indices = [int(value) for value in layers]
    selected = tuple(sorted(set(indices)))
    bad = [index for index in selected if index >= num_layers]
    if bad:
        raise ValueError(f"Decoder adapter layers {bad} are outside [0, {num_layers}).")
    if not selected:
        raise ValueError("Decoder adapter layer selection is empty.")
    return selected


class DecoderResidualAdapter(nn.Module):
    """Identity-initialized bottleneck residual adapter for one decoder site."""

    def __init__(self, hidden_dim: int, rank: int = 64, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_dim < 1 or rank < 1:
            raise ValueError("hidden_dim and rank must be positive.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1).")
        self.hidden_dim = hidden_dim
        self.norm = nn.LayerNorm(hidden_dim)
        self.down = nn.Linear(hidden_dim, rank)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(rank, hidden_dim)
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, hidden: Tensor) -> Tensor:
        """Add a zero-gated residual update to decoded query features.

        Args:
            hidden: ``[..., hidden_dim]`` decoder tensor.

        Returns:
            Tensor of the same shape with the residual update applied.
        """
        delta: Tensor = cast(Tensor, self.up(self.activation(self.down(self.norm(hidden)))))
        result: Tensor = hidden + self.scale.to(dtype=hidden.dtype) * cast(Tensor, self.dropout(delta))
        return result


class DecoderAdapterSideStream(nn.Module):
    """Run the frozen decoder layers with trainable residual adapters attached."""

    def __init__(
        self,
        num_layers: int,
        hidden_dim: int,
        rank: int = 64,
        dropout: float = 0.0,
        *,
        sites: str | Sequence[str] = "layer",
        layers: str | Sequence[int] | None = "all",
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive.")
        if hidden_dim < 1 or rank < 1:
            raise ValueError("hidden_dim and rank must be positive.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1).")
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.dropout = dropout
        self.sites = parse_decoder_adapter_sites(sites)
        self.layer_ids = parse_decoder_adapter_layers(layers, num_layers)
        self.adapters = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        site: DecoderResidualAdapter(hidden_dim, rank=rank, dropout=dropout)
                        for site in self.sites
                    }
                )
                if layer_id in self.layer_ids
                else nn.ModuleDict()
                for layer_id in range(num_layers)
            ]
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
        """Invoke ``transformer`` with residual adapters at the configured sites.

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
            ValueError: If the decoder layer count or a configured site module
                does not match the frozen transformer.
            TypeError: If an adapted site returns a non-tensor output.
        """
        decoder = getattr(transformer, "decoder", None)
        layers = getattr(decoder, "layers", None)
        if layers is None or len(layers) != self.num_layers:
            count = len(layers) if layers is not None else 0
            raise ValueError(f"Decoder adapter expects {self.num_layers} layers, got {count}.")
        targets: list[tuple[nn.Module, DecoderResidualAdapter, str, int]] = []
        for layer_id in self.layer_ids:
            layer = layers[layer_id]
            site_adapters = cast(nn.ModuleDict, self.adapters[layer_id])
            for site in self.sites:
                target = self._resolve_site_module(layer, site, layer_id)
                adapter = cast(DecoderResidualAdapter, site_adapters[site])
                targets.append((target, adapter, site, layer_id))
        handles = []
        try:
            for target, adapter, site, layer_id in targets:
                handles.append(target.register_forward_hook(self._hook_for(adapter, site, layer_id)))
            return cast(tuple[Any, ...], transformer(srcs, masks, positions, refpoint_embed, query_feat))
        finally:
            for handle in handles:
                handle.remove()

    @staticmethod
    def _resolve_site_module(layer: nn.Module, site: str, layer_id: int) -> nn.Module:
        """Resolve one configured hook target inside a frozen decoder layer.

        Args:
            layer: Frozen decoder layer module.
            site: Adapter site name from ``self.sites``.
            layer_id: Zero-based decoder layer index for error messages.

        Returns:
            The module whose forward output the adapter receives.

        Raises:
            ValueError: If the module path is absent from the decoder layer.
        """
        target: Any = layer
        path = _SITE_TARGETS[site]
        for attribute in path:
            target = getattr(target, attribute, None)
            if not isinstance(target, nn.Module):
                dotted = ".".join(("layers", str(layer_id), *path))
                raise ValueError(f"Decoder adapter site {site!r} requires module path {dotted}.")
        return cast(nn.Module, target)

    @staticmethod
    def _hook_for(adapter: DecoderResidualAdapter, site: str, layer_id: int) -> Any:
        """Build a forward hook that applies one residual adapter at a site.

        Args:
            adapter: Trainable residual adapter owned by this side stream.
            site: Adapter site name for error messages.
            layer_id: Zero-based decoder layer index for error messages.

        Returns:
            Hook callable accepted by ``register_forward_hook``.
        """

        def apply(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            """Replace a frozen site's tensor output with its adapted output.

            Args:
                _module: Hooked frozen layer or decoder submodule.
                _inputs: Positional inputs, unused by the residual adapter.
                output: Site output tensor, or a tuple whose first element is
                    the output tensor (as returned by multi-head attention).

            Returns:
                Adapter residual applied to the site output, preserving tuple
                structure when present.

            Raises:
                TypeError: If the hooked site returned an unsupported output or
                    a non-tensor first element.
                ValueError: If the tensor's last dimension differs from the adapter width.
            """
            if isinstance(output, tuple):
                if not output or not isinstance(output[0], Tensor):
                    raise TypeError(f"Decoder adapter site {site!r} on layer {layer_id} must return a tensor.")
                tensor = output[0]
                adapted = _adapt_tensor(adapter, tensor, site, layer_id)
                return (adapted, *output[1:])
            if not isinstance(output, Tensor):
                raise TypeError(f"Decoder adapter site {site!r} on layer {layer_id} must return a tensor.")
            return _adapt_tensor(adapter, output, site, layer_id)

        return apply


def _adapt_tensor(adapter: DecoderResidualAdapter, tensor: Tensor, site: str, layer_id: int) -> Tensor:
    """Apply one adapter to a tensor after validating its width.

    Args:
        adapter: Trainable residual adapter for the site.
        tensor: Site output tensor to adapt.
        site: Adapter site name for error messages.
        layer_id: Zero-based decoder layer index for error messages.

    Returns:
        The adapted tensor.

    Raises:
        ValueError: If the tensor's last dimension differs from the adapter width.
    """
    if tensor.ndim < 1 or tensor.shape[-1] != adapter.hidden_dim:
        raise ValueError(
            f"Decoder adapter site {site!r} on layer {layer_id} returned shape {tuple(tensor.shape)}; "
            f"expected last dimension {adapter.hidden_dim}."
        )
    return cast(Tensor, adapter(tensor))
