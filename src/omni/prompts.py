"""Small region encoder and cached prompts; no second deployed image encoder."""

import hashlib
import math
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torchvision.ops import roi_align  # type: ignore[import-untyped]

SIGLIP_MODEL = "google/siglip2-base-patch16-224"
SIGLIP_DIM = 768
TEXT_ATTENTION_BOTTLENECK = 64


def fingerprint(module: nn.Module) -> str:
    """Identify exact weights/buffers, including changes after adapter optimization."""
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class PromptSupport:
    """Cached CPU class vectors; labels index the prompt outputs, not COCO IDs.

    ``space='raw'`` is training-free visual matching. ``space='siglip2'`` uses
    the untrained alignment adapter and is experimental, including text prompts.
    Re-encode visual supports after changing their base/adapter weights.
    """

    labels: tuple[str, ...]
    embeddings: Tensor
    space: str
    feature_key: str
    adapter_key: str | None = None
    source: str = "visual"


class TextCrossAttention(nn.Module):
    """Zero-initialized single-head cross-attention from queries to class text."""

    def __init__(self, dim: int = SIGLIP_DIM, bottleneck: int = TEXT_ATTENTION_BOTTLENECK) -> None:
        super().__init__()
        if dim < 1 or bottleneck < 1:
            raise ValueError("dim and bottleneck must be positive.")
        self.dim = dim
        self.bottleneck = bottleneck
        self.query_norm = nn.LayerNorm(dim)
        self.key_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, bottleneck)
        self.k_proj = nn.Linear(dim, bottleneck)
        self.v_proj = nn.Linear(dim, bottleneck)
        self.out_proj = nn.Linear(bottleneck, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, embeddings: Tensor, text_embeddings: Tensor) -> Tensor:
        """Add a zero-initialized query-to-text attention residual.

        Args:
            embeddings: Normalized query embeddings ``[Q, dim]``.
            text_embeddings: Normalized class text embeddings ``[C, dim]``.

        Returns:
            Query embeddings with the text-context residual added.
        """
        query = self.q_proj(self.query_norm(embeddings))
        keys_source = self.key_norm(text_embeddings)
        keys = self.k_proj(keys_source)
        values = self.v_proj(keys_source)
        logits = query @ keys.T / math.sqrt(self.bottleneck)
        context = cast(Tensor, logits.softmax(dim=-1) @ values)
        return embeddings + cast(Tensor, self.out_proj(context))


class PromptHead(nn.Module):
    """Pool final raw RF-DETR regions and optionally project to SigLIP 2 space.

    Region features are layer-normalized, optionally fused with the matching
    detector query vector through a zero-initialized tanh gate (so a fresh head
    starts as the plain pooled-region adapter), then passed through a dropout
    adapter and L2-normalized. The projection starts randomly: it is not a
    pretrained zero-shot detector. Train this sibling module without unfreezing
    any part of the base.
    """

    def __init__(
        self,
        *,
        feature_dim: int = 384,
        query_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.query_dim = query_dim
        self.input_norm = nn.LayerNorm(feature_dim)
        self.query_norm = nn.LayerNorm(query_dim)
        self.query_proj = nn.Linear(query_dim, feature_dim)
        self.query_gate = nn.Parameter(torch.zeros(1))
        self.query_gate_mlp = nn.Sequential(
            nn.Linear(query_dim, 32),
            nn.GELU(),
            nn.Linear(32, feature_dim),
        )
        gate_output = self.query_gate_mlp[2]
        if isinstance(gate_output, nn.Linear):
            nn.init.zeros_(gate_output.weight)
            nn.init.zeros_(gate_output.bias)
        self.adapter = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, SIGLIP_DIM),
        )
        self.text_cross_attn = TextCrossAttention(SIGLIP_DIM)
        self.prompt_head_improvements = True
        self.decoder_adapter: nn.Module | None = None
        self.decoder_adapter_active = False

    def set_prompt_head_improvements(self, enabled: bool) -> None:
        """Enable or disable query-gated fusion and query-to-text cross-attention.

        Args:
            enabled: Whether the newer prompt-head paths are active.
        """
        self.prompt_head_improvements = bool(enabled)

    def enable_decoder_adapter(
        self,
        *,
        num_layers: int,
        hidden_dim: int,
        rank: int = 64,
        dropout: float = 0.0,
        sites: str | tuple[str, ...] = "layer",
        layers: str | tuple[int, ...] | None = "all",
        kind: str = "residual",
        transformer: nn.Module | None = None,
    ) -> nn.Module:
        """Attach a ZSD-only decoder side stream to this head.

        Args:
            num_layers: Number of frozen decoder layers in the transformer.
            hidden_dim: Decoder hidden width (``d_model``).
            rank: Bottleneck rank for residual or LoRA adapters.
            dropout: Dropout inside each adapter.
            sites: Decoder sites: residual uses ``layer``, ``self_attn``,
                ``cross_attn``, ``ffn``; LoRA uses ``cross_attn``, ``ffn`` or
                ``all``.
            layers: Decoder layers to adapt: ``all``, ``firstN``, ``lastN``,
                comma-separated zero-based indices, or a sequence of indices.
            kind: ``residual`` post-output adapters or ``lora`` projection deltas.
            transformer: Frozen transformer needed to size LoRA projection adapters.

        Returns:
            The attached decoder adapter module.

        Raises:
            ValueError: If an existing adapter has a different configuration or
                LoRA is requested without a transformer.
        """
        from omni.zero_shot.core.decoder_adapter import (
            DecoderAdapterSideStream,
            DecoderLoRASideStream,
            parse_decoder_adapter_layers,
            parse_decoder_adapter_sites,
        )

        if kind not in {"residual", "lora"}:
            raise ValueError("Decoder adapter kind must be 'residual' or 'lora'.")
        parsed_sites = parse_decoder_adapter_sites(sites, kind=kind)
        parsed_layers = parse_decoder_adapter_layers(layers, num_layers)
        existing: Any = self.decoder_adapter
        if existing is not None:
            current = (
                existing.num_layers,
                existing.hidden_dim,
                existing.rank,
                existing.dropout,
                existing.kind,
                existing.sites,
                existing.layer_ids,
            )
            requested = (num_layers, hidden_dim, rank, dropout, kind, parsed_sites, parsed_layers)
            if current != requested:
                raise ValueError("Decoder adapter is already attached with a different configuration.")
            return cast(nn.Module, self.decoder_adapter)
        if kind == "lora" and transformer is None:
            raise ValueError("LoRA decoder adapters require the frozen transformer to size projections.")
        device = next(self.adapter.parameters()).device
        dtype = next(self.adapter.parameters()).dtype
        decoder_adapter: nn.Module
        if kind == "lora":
            decoder_adapter = DecoderLoRASideStream(
                num_layers=num_layers,
                hidden_dim=hidden_dim,
                rank=rank,
                dropout=dropout,
                sites=parsed_sites,
                layers=parsed_layers,
                transformer=transformer,
            ).to(device=device, dtype=dtype)
        else:
            decoder_adapter = DecoderAdapterSideStream(
                num_layers=num_layers,
                hidden_dim=hidden_dim,
                rank=rank,
                dropout=dropout,
                sites=parsed_sites,
                layers=parsed_layers,
            ).to(device=device, dtype=dtype)
        self.decoder_adapter = decoder_adapter
        return decoder_adapter

    def set_decoder_adapter_active(self, active: bool) -> None:
        """Enable or disable the attached decoder side stream without removing weights.

        Args:
            active: Whether ZSD query encoding should run the decoder adapters.

        Raises:
            ValueError: If enabling a head that has no decoder adapter attached.
        """
        if active and self.decoder_adapter is None:
            raise ValueError("Cannot activate decoder adapter before attaching it.")
        self.decoder_adapter_active = bool(active and self.decoder_adapter is not None)

    @staticmethod
    def pool_regions(feature: Tensor, boxes: list[Tensor]) -> Tensor:
        """Pool normalized xyxy boxes; return [total_regions,384] in batch order.

        ROIs use the existing feature map, not separately encoded crops. Bounding
        coordinates must already be clipped to [0,1]; empty candidates are rejected
        during image-level postprocessing. Float32 pooling also supports CPU use.
        """
        height, width = feature.shape[-2:]
        scale = feature.new_tensor([width, height, width, height], dtype=torch.float32)
        regions = roi_align(feature.float(), [box.float() * scale for box in boxes], 7, aligned=True)
        return regions.mean(dim=(-2, -1))  # type: ignore[no-any-return]

    def forward(self, features: Tensor, queries: Tensor | None = None) -> Tensor:
        """Return normalized region embeddings for distillation or prompt matching.

        Args:
            features: ``[N,384]`` pooled region features.
            queries: Optional ``[N,query_dim]`` decoder query vectors to fuse.

        Returns:
            ``[N,SIGLIP_DIM]`` L2-normalized embeddings in float32.

        Raises:
            ValueError: If ``queries`` has a different width than ``query_dim``.
        """
        dtype = next(self.adapter.parameters()).dtype
        hidden = self.input_norm(features.to(dtype))
        if queries is not None:
            if queries.shape[-1] != self.query_dim:
                raise ValueError(f"Query width {queries.shape[-1]} does not match the head's {self.query_dim}.")
            normalized_query = self.query_norm(queries.to(dtype))
            if self.prompt_head_improvements:
                gate = (self.query_gate.to(dtype) + self.query_gate_mlp(normalized_query)).tanh()
            else:
                gate = self.query_gate.to(dtype).tanh()
            hidden = hidden + gate * self.query_proj(normalized_query)
        projected: Tensor = self.adapter(hidden)
        return F.normalize(projected.float(), dim=-1)

    def refine(self, embeddings: Tensor, text_embeddings: Tensor) -> Tensor:
        """Refine normalized region embeddings with query-to-text cross-attention.

        Args:
            embeddings: Normalized region embeddings ``[N,SIGLIP_DIM]``.
            text_embeddings: Class text embeddings ``[C,SIGLIP_DIM]``.

        Returns:
            L2-normalized refined region embeddings in float32.
        """
        if not self.prompt_head_improvements:
            return embeddings
        text = F.normalize(
            text_embeddings.to(device=embeddings.device, dtype=embeddings.dtype),
            dim=-1,
        )
        updated = self.text_cross_attn(embeddings, text)
        return F.normalize(updated.float(), dim=-1)

    def score(
        self,
        features: Tensor,
        text_embeddings: Tensor,
        queries: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return refined embeddings and cosine scores for one class bank.

        Args:
            features: ``[N,feature_dim]`` pooled region features.
            text_embeddings: ``[C,SIGLIP_DIM]`` class text embeddings.
            queries: Optional ``[N,query_dim]`` decoder query vectors to fuse.

        Returns:
            ``(embedding, scores)`` with normalized ``[N,SIGLIP_DIM]`` refined
            embeddings and ``[N,C]`` cosine scores in float32.
        """
        text = F.normalize(text_embeddings.to(device=features.device), dim=-1)
        refined = self.refine(self.forward(features, queries=queries), text)
        return refined, refined @ text.T


@torch.no_grad()
def encode_siglip_text(labels: tuple[str, ...]) -> Tensor:
    """Load only the frozen text tower, encode once on CPU, then discard it.

    Hugging Face may download a combined checkpoint, but no SigLIP image tower is
    registered in Omni or executed here. The selected checkpoint's projected text
    width is checked, rather than silently accepting a different embedding space.
    Labels are lowercased before tokenization to match SigLIP 2's pretraining, and
    the returned float32 vectors are L2-normalized on CPU.
    """
    from transformers import AutoConfig, AutoTokenizer, SiglipTextModel

    tokenizer = AutoTokenizer.from_pretrained(SIGLIP_MODEL)
    # This fixed-resolution SigLIP 2 checkpoint uses the `siglip` architecture.
    # AutoModel does not register its standalone text config; load that tower
    # explicitly. Unused vision/logit keys in the combined checkpoint are expected.
    config = AutoConfig.from_pretrained(SIGLIP_MODEL)
    encoder: Any = SiglipTextModel.from_pretrained(SIGLIP_MODEL, config=config.text_config)
    encoder.eval().requires_grad_(False)
    # SigLIP 2 uses a case-sensitive Gemma tokenizer pretrained on lowercased text.
    normalized_labels = [label.lower() for label in labels]
    tokens = tokenizer(normalized_labels, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
    vectors: Tensor = encoder(**tokens).pooler_output
    if vectors.shape[-1] != SIGLIP_DIM:
        raise ValueError("Unexpected SigLIP 2 text dimension; the region adapter must match its checkpoint.")
    return F.normalize(vectors.float(), dim=-1).cpu()
