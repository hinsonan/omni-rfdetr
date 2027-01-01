"""Small region encoder and cached prompts; no second deployed image encoder."""

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torchvision.ops import roi_align  # type: ignore[import-untyped]

from omni.core.runtime import fingerprint

SIGLIP_MODEL = "google/siglip2-base-patch16-224"
SIGLIP_DIM = 768
TEXT_ATTENTION_BOTTLENECK = 64
TEXT_ADAPTER_BOTTLENECK = 128
TEMPLATE_WEIGHT_HIDDEN = 32
ENCODER_LEVELS = 4
LEVEL_FUSION_BOTTLENECK = 64


def calibrate_prompt_scores(
    scores: Tensor,
    logit_scale: float | None = None,
    logit_bias: float | None = None,
    *,
    class_bias: Tensor | None = None,
) -> Tensor:
    """Map cosine prompt scores to calibrated probabilities with a learned sigmoid.

    Args:
        scores: Raw cosine similarity scores of any shape.
        logit_scale: Optional log-temperature; ``exp(logit_scale)`` multiplies scores.
        logit_bias: Optional scalar bias added before the sigmoid.
        class_bias: Optional per-class additive offset applied to logits or raw scores.

    Returns:
        Float32 calibrated probabilities when either calibration scalar is given,
        otherwise the scores with any ``class_bias`` applied.
    """
    values = scores.float()
    if logit_scale is not None or logit_bias is not None:
        scale_val = math.exp(float(logit_scale)) if logit_scale is not None else 1.0
        bias_val = float(logit_bias) if logit_bias is not None else 0.0
        logits = scale_val * values + bias_val
        if class_bias is not None:
            logits = logits + class_bias.to(device=logits.device, dtype=logits.dtype)
        return torch.sigmoid(logits)
    if class_bias is not None:
        return values + class_bias.to(device=values.device, dtype=values.dtype)
    return values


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
    template_embeddings: Tensor | None = None
    templates: tuple[str, ...] = ()
    prepared: bool = False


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


class TextAdapter(nn.Module):
    """Zero-initialized low-rank residual adapter for frozen SigLIP text vectors."""

    def __init__(self, dim: int = SIGLIP_DIM, bottleneck: int = TEXT_ADAPTER_BOTTLENECK) -> None:
        super().__init__()
        if dim < 1 or bottleneck < 1:
            raise ValueError("dim and bottleneck must be positive.")
        self.input_norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, embeddings: Tensor) -> Tensor:
        """Return L2-normalized text embeddings with a residual adapter update.

        Args:
            embeddings: Normalized class text embeddings ``[C, dim]``.

        Returns:
            Adapted L2-normalized embeddings of the same shape.
        """
        base = F.normalize(embeddings, dim=-1)
        hidden = F.gelu(self.down(self.input_norm(base)))
        return F.normalize(base + self.up(hidden), dim=-1)


class TemplateWeighter(nn.Module):
    """Learn a query-independent mix over per-template class embeddings.

    The scorer is zero-initialized, so the initial softmax weights are uniform
    and the folded output equals the plain average of the template vectors.
    """

    def __init__(self, dim: int = SIGLIP_DIM, hidden: int = TEMPLATE_WEIGHT_HIDDEN) -> None:
        super().__init__()
        if dim < 1 or hidden < 1:
            raise ValueError("dim and hidden must be positive.")
        self.input_norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, hidden)
        self.up = nn.Linear(hidden, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, template_embeddings: Tensor) -> Tensor:
        """Fold per-template vectors into one normalized vector per class.

        Args:
            template_embeddings: ``[C, K, dim]`` per-template class vectors.

        Returns:
            L2-normalized ``[C, dim]`` folded class vectors.
        """
        if template_embeddings.ndim != 3:
            raise ValueError("template_embeddings must have shape [classes, templates, dim].")
        unit = F.normalize(template_embeddings, dim=-1)
        logits = self.up(F.gelu(self.down(self.input_norm(unit)))).squeeze(-1)
        weights = logits.softmax(dim=-1).unsqueeze(-1)
        folded = (weights * template_embeddings).sum(dim=1)
        return F.normalize(folded, dim=-1)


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
        encoder_levels: int = ENCODER_LEVELS,
    ) -> None:
        super().__init__()
        if feature_dim < 1 or query_dim < 1 or encoder_levels < 1:
            raise ValueError("feature_dim, query_dim and encoder_levels must be positive.")
        self.feature_dim = feature_dim
        self.query_dim = query_dim
        self.encoder_levels = encoder_levels
        self.use_multi_level = True
        self.use_text_adapter = True
        self.use_template_weighting = True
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
        self.text_adapter = TextAdapter(SIGLIP_DIM)
        self.template_weighter = TemplateWeighter(SIGLIP_DIM)
        self.level_fusions = nn.ModuleList(
            [_level_fusion(feature_dim) for _ in range(max(0, encoder_levels - 1))]
        )

    def configure(
        self,
        *,
        multi_level: bool = True,
        text_adapter: bool = True,
        template_weighting: bool = True,
    ) -> None:
        """Enable or disable the optional real-time prompt-head components.

        Args:
            multi_level: Pool and fuse all frozen encoder levels instead of the deepest.
            text_adapter: Apply the cached residual text adapter before scoring.
            template_weighting: Fold per-template text vectors with learned weights.
        """
        self.use_multi_level = bool(multi_level)
        self.use_text_adapter = bool(text_adapter)
        self.use_template_weighting = bool(template_weighting)

    @staticmethod
    def _pool_map(feature: Tensor, boxes: list[Tensor]) -> Tensor:
        """Pool one feature map at normalized xyxy boxes into a region vector.

        Args:
            feature: ``[B, D, H, W]`` feature map.
            boxes: Per-image ``[N, 4]`` normalized xyxy boxes.

        Returns:
            ``[total_regions, D]`` pooled region features.
        """
        height, width = feature.shape[-2:]
        scale = feature.new_tensor([width, height, width, height], dtype=torch.float32)
        regions = roi_align(feature.float(), [box.float() * scale for box in boxes], 7, aligned=True)
        return regions.mean(dim=(-2, -1))  # type: ignore[no-any-return]

    @staticmethod
    def _pool_map_batched(feature: Tensor, boxes: Tensor) -> Tensor:
        """Pool one map over a batched normalized xyxy box tensor without batch loops.

        Args:
            feature: ``[B, D, H, W]`` feature map.
            boxes: ``[B, N, 4]`` normalized xyxy boxes.

        Returns:
            ``[B*N, D]`` pooled region features in batch-then-box order.
        """
        height, width = feature.shape[-2:]
        count = int(boxes.shape[1])
        scale = feature.new_tensor([width, height, width, height], dtype=torch.float32)
        flat = boxes.reshape(-1, 4).float() * scale
        indices = torch.div(
            torch.arange(flat.shape[0], device=boxes.device, dtype=flat.dtype),
            count,
            rounding_mode="floor",
        )
        rois = torch.cat((indices.unsqueeze(1), flat), dim=1)
        regions = roi_align(feature.float(), rois, 7, aligned=True)
        return regions.mean(dim=(-2, -1)).to(dtype=feature.dtype)  # type: ignore[no-any-return]

    def pool_regions_batched(self, features: Tensor | Sequence[Tensor], boxes: Tensor) -> Tensor:
        """Pool normalized ``[B, N, 4]`` boxes across encoder maps for tracing/export.

        Args:
            features: One ``[B, D, H, W]`` map or a shallowest-first sequence of maps.
            boxes: ``[B, N, 4]`` normalized xyxy boxes on the model device.

        Returns:
            ``[B*N, D]`` fused region features in batch-then-box order.

        Raises:
            ValueError: If the box tensor is malformed or too many maps are supplied.
        """
        if boxes.ndim != 3 or int(boxes.shape[-1]) != 4:
            raise ValueError("Batched boxes must be shaped [B, N, 4].")
        if isinstance(features, Tensor):
            return self._pool_map_batched(features, boxes)
        maps = list(features)
        if not maps:
            raise ValueError("At least one encoder feature map is required.")
        if not self.use_multi_level or len(maps) == 1:
            return self._pool_map_batched(maps[-1], boxes)
        if len(maps) > self.encoder_levels:
            raise ValueError(f"Prompt head accepts at most {self.encoder_levels} encoder levels.")
        pooled = [self._pool_map_batched(feature, boxes) for feature in maps]
        fused = pooled[-1]
        for index in range(len(pooled) - 1):
            fused = fused + self.level_fusions[index](pooled[index])
        return fused

    def pool_regions(self, features: Tensor | Sequence[Tensor], boxes: list[Tensor]) -> Tensor:
        """Pool normalized xyxy boxes; return ``[total_regions, feature_dim]`` in batch order.

        ROIs use the existing feature maps, not separately encoded crops. A
        sequence of encoder maps is pooled and fused with zero-initialized
        residual projections from the shallower levels into the deepest map.
        Bounding coordinates must already be clipped to ``[0,1]``; empty
        candidates are rejected during image-level postprocessing. Float32
        pooling also supports CPU use.

        Args:
            features: One ``[B, D, H, W]`` map or a shallowest-first sequence of maps.
            boxes: Per-image ``[N, 4]`` normalized xyxy boxes.

        Returns:
            ``[total_regions, D]`` pooled region features.

        Raises:
            ValueError: If more maps are supplied than the head was configured for.
        """
        if isinstance(features, Tensor):
            return self._pool_map(features, boxes)
        maps = list(features)
        if not maps:
            raise ValueError("At least one encoder feature map is required.")
        if not self.use_multi_level or len(maps) == 1:
            return self._pool_map(maps[-1], boxes)
        if len(maps) > self.encoder_levels:
            raise ValueError(f"Prompt head accepts at most {self.encoder_levels} encoder levels.")
        pooled = [self._pool_map(feature, boxes) for feature in maps]
        fused = pooled[-1]
        for index in range(len(pooled) - 1):
            fusion = self.level_fusions[index]
            fused = fused + fusion(pooled[index])
        return fused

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
            gate = (self.query_gate.to(dtype) + self.query_gate_mlp(normalized_query)).tanh()
            hidden = hidden + gate * self.query_proj(normalized_query)
        projected: Tensor = self.adapter(hidden)
        return F.normalize(projected.float(), dim=-1)

    def prepare_text(
        self,
        text_embeddings: Tensor,
        template_embeddings: Tensor | None = None,
    ) -> Tensor:
        """Fold and adapt one class bank for scoring, ready to cache per vocabulary.

        Args:
            text_embeddings: Frozen class bank ``[C, SIGLIP_DIM]``.
            template_embeddings: Optional ``[C, K, SIGLIP_DIM]`` per-template vectors.

        Returns:
            L2-normalized adapted class vectors ``[C, SIGLIP_DIM]`` in float32.
        """
        dtype = next(self.adapter.parameters()).dtype
        device = next(self.adapter.parameters()).device
        if template_embeddings is not None and self.use_template_weighting:
            text = self.template_weighter(template_embeddings.to(device=device, dtype=dtype))
        else:
            text = F.normalize(text_embeddings.to(device=device, dtype=dtype), dim=-1)
        if self.use_text_adapter:
            text = self.text_adapter(text)
        return F.normalize(text.float(), dim=-1)

    def refine(
        self,
        embeddings: Tensor,
        text_embeddings: Tensor,
        *,
        prepared: bool = False,
    ) -> Tensor:
        """Refine normalized region embeddings with query-to-text cross-attention.

        Args:
            embeddings: Normalized region embeddings ``[N,SIGLIP_DIM]``.
            text_embeddings: Class text embeddings ``[C,SIGLIP_DIM]``, either raw
                frozen vectors or vectors already folded/adapted by ``prepare_text``.
            prepared: Whether ``text_embeddings`` already passed ``prepare_text``.

        Returns:
            L2-normalized refined region embeddings in float32.
        """
        attn_dtype = next(self.text_cross_attn.parameters()).dtype
        work = embeddings.to(dtype=attn_dtype)
        if prepared:
            text = F.normalize(
                text_embeddings.to(device=work.device, dtype=attn_dtype),
                dim=-1,
            )
        else:
            text = self.prepare_text(text_embeddings).to(device=work.device, dtype=attn_dtype)
        updated = self.text_cross_attn(work, text)
        return F.normalize(updated.float(), dim=-1)

    def score(
        self,
        features: Tensor,
        text_embeddings: Tensor,
        queries: Tensor | None = None,
        *,
        template_embeddings: Tensor | None = None,
        prepared: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return refined embeddings and cosine scores for one class bank.

        Args:
            features: ``[N,feature_dim]`` pooled region features.
            text_embeddings: ``[C,SIGLIP_DIM]`` class text embeddings.
            queries: Optional ``[N,query_dim]`` decoder query vectors to fuse.
            template_embeddings: Optional ``[C, K, SIGLIP_DIM]`` per-template vectors.
            prepared: Whether ``text_embeddings`` already passed ``prepare_text``.

        Returns:
            ``(embedding, scores)`` with normalized ``[N,SIGLIP_DIM]`` refined
            embeddings and ``[N,C]`` cosine scores in float32.
        """
        if prepared:
            text = F.normalize(
                text_embeddings.to(device=features.device, dtype=features.dtype),
                dim=-1,
            )
        else:
            text = self.prepare_text(text_embeddings, template_embeddings).to(device=features.device)
        refined = self.refine(self.forward(features, queries=queries), text, prepared=True)
        return refined, refined @ text.to(dtype=refined.dtype).T


def _level_fusion(feature_dim: int) -> nn.Module:
    """Build a zero-initialized bottleneck residual fusion for one encoder level.

    Args:
        feature_dim: Width of one pooled encoder map.

    Returns:
        A sequential module whose final linear layer starts at zero.
    """
    fusion = nn.Sequential(
        nn.Linear(feature_dim, LEVEL_FUSION_BOTTLENECK),
        nn.GELU(),
        nn.Linear(LEVEL_FUSION_BOTTLENECK, feature_dim),
    )
    output = fusion[2]
    if isinstance(output, nn.Linear):
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
    return fusion


@torch.no_grad()
def prepare_text_support(support: PromptSupport, prompt_head: Any) -> PromptSupport:
    """Fold and adapt one SigLIP text support bank for cached scoring.

    Args:
        support: Prompt support to prepare; visual/raw or already prepared banks pass through.
        prompt_head: Prompt head exposing ``prepare_text``; skipped when absent.

    Returns:
        A support with CPU embeddings prepared once and marked ``prepared=True``.
    """
    if support.prepared or support.space != "siglip2" or support.source != SIGLIP_MODEL:
        return support
    prepare = getattr(prompt_head, "prepare_text", None)
    if not callable(prepare):
        reason = "no prompt head was provided" if prompt_head is None else "the prompt head cannot prepare text"
        warnings.warn(
            f"prepare_text_support() returned the SigLIP text bank unchanged because {reason}. "
            "Prompt scores remain raw cosine similarities in [-1, 1] instead of calibrated or "
            "prepared scores; load a prompt-enabled model bundle before preparing support.",
            stacklevel=2,
        )
        return support
    prepared = prepare(support.embeddings, support.template_embeddings)
    return replace(
        support,
        embeddings=prepared.detach().cpu(),
        adapter_key=fingerprint(prompt_head),
        prepared=True,
    )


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
    from transformers.utils import logging as hf_logging

    previous_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()  # type: ignore[no-untyped-call]
    try:
        tokenizer = AutoTokenizer.from_pretrained(SIGLIP_MODEL)
        # This fixed-resolution SigLIP 2 checkpoint uses the `siglip` architecture.
        # AutoModel does not register its standalone text config; load that tower
        # explicitly. Unused vision/logit keys in the combined checkpoint are expected.
        config = AutoConfig.from_pretrained(SIGLIP_MODEL)
        encoder: Any = SiglipTextModel.from_pretrained(SIGLIP_MODEL, config=config.text_config)
    finally:
        hf_logging.set_verbosity(previous_verbosity)
    encoder.eval().requires_grad_(False)
    # SigLIP 2 uses a case-sensitive Gemma tokenizer pretrained on lowercased text.
    normalized_labels = [label.lower() for label in labels]
    tokens = tokenizer(normalized_labels, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
    vectors: Tensor = encoder(**tokens).pooler_output
    if vectors.shape[-1] != SIGLIP_DIM:
        raise ValueError("Unexpected SigLIP 2 text dimension; the region adapter must match its checkpoint.")
    return F.normalize(vectors.float(), dim=-1).cpu()
