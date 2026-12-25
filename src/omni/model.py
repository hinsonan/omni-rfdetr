"""Frozen RF-DETR Seg with optional depth and visual/text prompt branches."""

import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from PIL import Image
from rfdetr import (
    RFDETRSeg2XLarge,
    RFDETRSegLarge,
    RFDETRSegMedium,
    RFDETRSegNano,
    RFDETRSegSmall,
    RFDETRSegXLarge,
)
from rfdetr.utilities.tensors import NestedTensor, nested_tensor_from_tensor_list
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torchvision.ops import batched_nms  # type: ignore[import-untyped]
from torchvision.transforms import functional as tvf  # type: ignore[import-untyped]

from omni.depth.encoder import EncoderAdapters, depth_encoder_features
from omni.depth.head import DA_V2_CHANNELS, DepthHead
from omni.prompts import SIGLIP_DIM, SIGLIP_MODEL, PromptHead, PromptSupport, encode_siglip_text, fingerprint


class OmniRFDETR(nn.Module):
    """Reuse a complete Seg checkpoint with optional trainable sibling heads.

    ``forward`` accepts already-preprocessed batches and exposes raw model tensors.
    ``predict`` handles one ordinary image and returns filtered, image-sized results.
    """

    def __init__(
        self,
        variant: str = "seg-nano",
        *,
        weights: str | Path | None = None,
        device: str | torch.device | None = None,
        depth: bool = False,
        depth_pretrained: bool = True,
        depth_adapters: bool = False,
        depth_attention: int = 0,
        depth_rgb_refiner: bool = True,
        depth_rgb_pyramid: int = 4,
        depth_attention_dim: int | None = None,
        depth_attention_rope: bool = True,
        depth_cross_stage: bool = True,
        depth_film: bool = True,
        depth_encoder_adapters: bool = False,
        depth_encoder_lora_rank: int = 16,
        depth_encoder_adapter_rank: int = 32,
        depth_encoder_residual_adapters: bool = True,
        depth_encoder_layers: Sequence[int] | None = None,
        depth_encoder_checkpointing: bool = False,
        prompts: bool = False,
    ) -> None:
        """Load frozen Seg weights; optionally attach a trainable DA-V2 Small decoder.

        ``depth=True`` enables depth for any supported Seg size. ``depth_pretrained=False``
        initializes its decoder randomly instead of downloading DA-V2 Small.
        Neither option loads a depth head trained on RF-DETR features.
        ``depth_adapters``/``depth_attention`` add depth-only capacity that starts as the
        identity, so both work on every variant and disturb no trained decoder. The
        depth-only RGB refiner/pyramid and scene upgrades are likewise identity at
        initialization; ``depth_attention_dim`` optionally shrinks the scene tokens.
        ``depth_encoder_adapters`` adds zero-initialized depth-only LoRA/residual
        deltas over the frozen encoder on a side stream; the detector/segmentation
        path keeps reading the original frozen weights. ``prompts=True`` adds raw
        visual matching and a random SigLIP-space adapter; it does not load a
        pretrained open-vocabulary detector.
        """
        super().__init__()
        # Seg models already contain trained box/class AND mask heads. Use their
        # original architectures instead of attaching mask weights to a Detect model.
        variants = {
            "seg-nano": RFDETRSegNano,
            "seg-small": RFDETRSegSmall,
            "seg-medium": RFDETRSegMedium,
            "seg-large": RFDETRSegLarge,
            "seg-xlarge": RFDETRSegXLarge,
            "seg-2xlarge": RFDETRSeg2XLarge,
        }
        if variant not in variants:
            raise ValueError(f"Unknown variant {variant!r}; choose from {tuple(variants)}.")
        if weights is not None and not Path(weights).is_file():
            raise FileNotFoundError(weights)
        # Omit unset options: upstream then chooses its official pretrained checkpoint
        # and default device. Passing pretrain_weights=None would disable weight loading.
        options: dict[str, Any] = {}
        if weights is not None:
            options["pretrain_weights"] = str(Path(weights).resolve())
        if device is not None:
            options["device"] = str(device)
        # RF-DETR checkpoints may include TorchVersion as harmless version
        # metadata. PyTorch's weights-only loader (the default since 2.6) rejects it
        # unless explicitly allowlisted; keep the rest of the checkpoint under
        # weights-only loading rather than opting into unrestricted pickle
        # deserialization.
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            loaded = variants[variant](**options)
        # Upstream has two wrappers: RFDETR.model is a context; context.model is the
        # actual nn.Module. Register that module once so .to() and state_dict() work.
        assert loaded.model.model is not None
        self.base = loaded.model.model
        self.postprocess = loaded.model.postprocess
        self.config = loaded.model_config
        # Retain the checkpoint's input normalization and original output decoder.
        self.means, self.stds = loaded.means, loaded.stds
        self.variant = variant
        # Freezing stops parameter gradients; eval() separately disables training-time
        # behavior, including extra query groups and dropout.
        self.base.requires_grad_(False)
        if not depth and (
            depth_encoder_adapters
            or depth_encoder_layers is not None
            or depth_encoder_lora_rank != 16
            or depth_encoder_adapter_rank != 32
            or not depth_encoder_residual_adapters
            or depth_encoder_checkpointing
        ):
            raise ValueError("Depth encoder adapter options require depth=True.")
        if depth_encoder_lora_rank < 1 or depth_encoder_adapter_rank < 1:
            raise ValueError("Depth encoder adapter ranks must be positive.")
        encoder_adapters = None
        if depth and depth_encoder_adapters:
            backbone_module: Any = self.base.backbone[0]
            encoder_adapters = EncoderAdapters.from_encoder(
                backbone_module.encoder,
                lora_rank=depth_encoder_lora_rank,
                adapter_rank=depth_encoder_adapter_rank,
                residual_adapters=depth_encoder_residual_adapters,
                layers=depth_encoder_layers,
            )
        self.depth_encoder_checkpointing = bool(depth_encoder_checkpointing)
        # Every supported variant exposes four same-width encoder maps on one spatial
        # grid; the grid differs across sizes, which the DPT decoder accepts as is.
        # Read the width from the encoder rather than assuming one, so the depth-only
        # layers keep working if a future checkpoint is wider than DA-V2's 384.
        self.depth_head = (
            DepthHead(
                pretrained=depth_pretrained,
                adapters=depth_adapters,
                attention_blocks=depth_attention,
                channels=_encoder_channels(self.base),
                rgb_refiner=depth_rgb_refiner,
                rgb_pyramid_levels=depth_rgb_pyramid,
                attention_dim=depth_attention_dim,
                attention_rope=depth_attention_rope,
                cross_stage=depth_cross_stage,
                film=depth_film,
                encoder_adapters=encoder_adapters,
            )
            if depth
            else None
        )
        query_dim = int(getattr(self.base.transformer, "d_model", 256))
        self.prompt_head = PromptHead(query_dim=query_dim) if prompts else None
        # Hash the frozen encoder once. Cached visual prototypes must not silently
        # cross variants/checkpoints; adapter fingerprints are checked separately.
        backbone: Any = self.base.backbone[0]
        self._feature_key = f"{variant}:{self.config.resolution}:{fingerprint(backbone.encoder)}" if prompts else ""
        # Upstream builds on CPU initially; place our registered modules on the chosen device.
        self.to(loaded.model.device)
        self.eval()

    @classmethod
    def from_pretrained(
        cls,
        variant: str = "seg-nano",
        *,
        weights: str | Path | None = None,
        device: str | torch.device | None = None,
        depth: bool = False,
        depth_pretrained: bool = True,
        depth_adapters: bool = False,
        depth_attention: int = 0,
        depth_rgb_refiner: bool = True,
        depth_rgb_pyramid: int = 4,
        depth_attention_dim: int | None = None,
        depth_attention_rope: bool = True,
        depth_cross_stage: bool = True,
        depth_film: bool = True,
        depth_encoder_adapters: bool = False,
        depth_encoder_lora_rank: int = 16,
        depth_encoder_adapter_rank: int = 32,
        depth_encoder_residual_adapters: bool = True,
        depth_encoder_layers: Sequence[int] | None = None,
        depth_encoder_checkpointing: bool = False,
        prompts: bool = False,
    ) -> "OmniRFDETR":
        """Download/cache an official Seg checkpoint, or load compatible local base weights."""
        # A convenience constructor, not a separate checkpoint-loading implementation.
        return cls(
            variant,
            weights=weights,
            device=device,
            depth=depth,
            depth_pretrained=depth_pretrained,
            depth_adapters=depth_adapters,
            depth_attention=depth_attention,
            depth_rgb_refiner=depth_rgb_refiner,
            depth_rgb_pyramid=depth_rgb_pyramid,
            depth_attention_dim=depth_attention_dim,
            depth_attention_rope=depth_attention_rope,
            depth_cross_stage=depth_cross_stage,
            depth_film=depth_film,
            depth_encoder_adapters=depth_encoder_adapters,
            depth_encoder_lora_rank=depth_encoder_lora_rank,
            depth_encoder_adapter_rank=depth_encoder_adapter_rank,
            depth_encoder_residual_adapters=depth_encoder_residual_adapters,
            depth_encoder_layers=depth_encoder_layers,
            depth_encoder_checkpointing=depth_encoder_checkpointing,
            prompts=prompts,
        )

    @property
    def feature_key(self) -> str:
        """Return the base/variant/resolution fingerprint required by PromptSupport."""
        return self._feature_key

    @torch.no_grad()
    def encode_support(
        self,
        images: Sequence[Image.Image | str | Path],
        boxes: Sequence[Tensor],
        labels: Sequence[Sequence[str]],
        *,
        space: str = "raw",
        aggregate: Literal["per_box", "per_image"] = "per_box",
    ) -> PromptSupport:
        """Cache boxed visual examples; boxes are original-image pixel xyxy.

        ``boxes[i]`` is [Ni,4], with one string label per box. Multiple images and
        examples per class are averaged. ``raw`` requires no adapter training;
        ``siglip2`` exercises the random adapter and has no validated alignment.
        Only the base encoder runs on supports, never its detector/mask heads.

        Args:
            images: Original-image inputs accepted by ``_prepare_image``.
            boxes: Per-image ``[Ni,4]`` boxes in original-image pixel xyxy.
            labels: Per-image nonempty string labels, one per box.
            space: ``raw`` for pooled regions, ``siglip2`` for adapted vectors.
            aggregate: ``per_box`` averages every region equally; ``per_image``
                averages regions within each image per class first, so a support
                image with many boxes cannot outvote one with a single box.

        Returns:
            CPU prototypes whose labels follow first-appearance order.
        """
        if self.prompt_head is None:
            raise ValueError("Construct the model with prompts=True to encode supports.")
        if space not in {"raw", "siglip2"}:
            raise ValueError("Support space must be 'raw' or 'siglip2'.")
        if aggregate not in {"per_box", "per_image"}:
            raise ValueError("Support aggregate must be 'per_box' or 'per_image'.")
        if not images or len(images) != len(boxes) or len(images) != len(labels):
            raise ValueError("Provide equally sized, nonempty images, boxes and labels sequences.")
        vectors: list[Tensor] = []
        names: list[str] = []
        backbone: Any = self.base.backbone[0]
        for image, regions, region_labels in zip(images, boxes, labels, strict=True):
            image, tensor = self._prepare_image(image)
            regions = torch.as_tensor(regions, device=tensor.device, dtype=torch.float32)
            if regions.ndim != 2 or regions.shape[1] != 4 or not len(regions) or len(regions) != len(region_labels):
                raise ValueError("Each support image needs nonempty [N,4] boxes and N string labels.")
            if any(not isinstance(label, str) or not label.strip() for label in region_labels):
                raise ValueError("Support labels must be nonempty strings.")
            scale = regions.new_tensor([image.width, image.height, image.width, image.height])
            regions = regions / scale
            if not torch.isfinite(regions).all() or (regions < -1e-4).any() or (regions > 1 + 1e-4).any():
                raise ValueError("Support boxes must have positive area and lie inside the original image.")
            regions = regions.clamp(0.0, 1.0)
            if (regions[:, 2:] <= regions[:, :2]).any():
                raise ValueError("Support boxes must have positive area and lie inside the original image.")
            feature = backbone.encoder(tensor.unsqueeze(0))[-1]
            pooled = self.prompt_head.pool_regions(feature, [regions])
            vectors.append(F.normalize(pooled, dim=-1) if space == "raw" else self.prompt_head(pooled))
            names.extend(region_labels)
        classes = tuple(dict.fromkeys(names))
        if aggregate == "per_image":
            # Collapse each image's boxes per class before averaging across images.
            # The adapter (if any) was already applied per region above, so this
            # only changes weighting, never the embedding space.
            per_image: list[dict[str, Tensor]] = []
            for vector, region_labels in zip(vectors, labels, strict=True):
                per_image.append(
                    {
                        label: vector[[name == label for name in region_labels]].mean(0)
                        for label in dict.fromkeys(region_labels)
                    }
                )
            prototypes = torch.stack(
                [torch.stack([means[label] for means in per_image if label in means]).mean(0) for label in classes]
            )
        else:
            features = torch.cat(vectors)
            prototypes = torch.stack([features[[name == label for name in names]].mean(0) for label in classes])
        if space == "siglip2":
            warnings.warn("The region adapter is randomly initialized unless you loaded trained weights.", stacklevel=2)
        return PromptSupport(
            classes,
            F.normalize(prototypes, dim=-1).cpu(),
            space,
            self._feature_key,
            fingerprint(self.prompt_head) if space == "siglip2" else None,
        )

    @torch.no_grad()
    def encode_text(self, labels: Sequence[str], *, allow_untrained: bool = False) -> PromptSupport:
        """Encode SigLIP 2 text vectors; alignment to our region adapter is untrained.

        Explicit opt-in prevents presenting random projection scores as pretrained
        zero-shot detection. This release does not supply a trained prompt adapter.
        """
        if self.prompt_head is None:
            raise ValueError("Construct the model with prompts=True to encode text.")
        if not allow_untrained:
            raise ValueError("Text alignment is untrained in this release; use allow_untrained=True for a wiring demo.")
        if isinstance(labels, str) or not labels or any(not isinstance(s, str) or not s.strip() for s in labels):
            raise ValueError("Provide a nonempty sequence of nonempty text labels.")
        if len(set(labels)) != len(labels):
            raise ValueError("Text labels must be unique.")
        warnings.warn(
            "UNTRAINED text alignment: scores are not meaningful zero-shot detection confidence.", stacklevel=2
        )
        names = tuple(labels)
        return PromptSupport(names, encode_siglip_text(names), "siglip2", self._feature_key, source=SIGLIP_MODEL)

    def _validate_support(self, support: PromptSupport) -> None:
        """Reject incompatible, stale or malformed cached prompt vectors."""
        assert self.prompt_head is not None
        if support.feature_key != self._feature_key:
            raise ValueError("Support belongs to another base/variant; re-encode it with this model.")
        width = 384 if support.space == "raw" else SIGLIP_DIM
        if (
            support.space not in {"raw", "siglip2"}
            or support.source not in {"visual", SIGLIP_MODEL}
            or (support.space == "raw" and support.source != "visual")
            or not support.labels
            or len(set(support.labels)) != len(support.labels)
            or support.embeddings.shape != (len(support.labels), width)
            or not torch.isfinite(support.embeddings).all()
            or (support.embeddings.norm(dim=-1) < 1e-6).any()
        ):
            raise ValueError("Malformed prompt support vectors.")
        if (
            support.space == "siglip2"
            and support.source == "visual"
            and support.adapter_key != fingerprint(self.prompt_head)
        ):
            raise ValueError("Adapter weights changed; re-encode cached prompts.")

    @torch.no_grad()
    def encode_queries(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Return normalized xyxy query boxes [B,Q,4] and pooled 384-d regions [B*Q,384].

        Boxes come from the frozen detector and are not regressed here. Regions are
        pooled from the final (deepest) raw encoder map in batch-then-query order, so
        callers can reshape them to ``[B,Q,384]`` when they need per-image structure.

        Args:
            images: Normalized ``[B,3,S,S]`` batch; ``S`` must equal ``config.resolution``.

        Returns:
            A tuple ``(boxes, pooled)``: ``boxes`` is ``[B,Q,4]`` normalized xyxy
            clamped to ``[0,1]``; ``pooled`` is ``[B*Q,384]``.

        Raises:
            ValueError: If prompts are disabled or the image batch has the wrong shape.
        """
        boxes, pooled, _, _ = self.encode_queries_with_context(images)
        return boxes, pooled

    def enable_decoder_adapter(
        self,
        *,
        rank: int = 64,
        dropout: float = 0.0,
        sites: str | tuple[str, ...] = "layer",
        layers: str | tuple[int, ...] | None = "all",
        kind: str = "residual",
    ) -> nn.Module:
        """Attach a ZSD-only decoder adapter sized from the frozen decoder.

        Args:
            rank: Bottleneck rank for each decoder adapter.
            dropout: Dropout inside each adapter.
            sites: Decoder sites: residual uses ``layer``, ``self_attn``,
                ``cross_attn``, ``ffn``; LoRA uses ``cross_attn``, ``ffn`` or
                ``all``.
            layers: Decoder layers to adapt: ``all``, ``firstN``, ``lastN``,
                comma-separated zero-based indices, or a sequence of indices.
            kind: ``residual`` post-output adapters or ``lora`` projection deltas.

        Returns:
            The attached decoder adapter module.

        Raises:
            ValueError: If prompts are disabled or the base exposes no decoder layers.
        """
        if self.prompt_head is None:
            raise ValueError("Construct the model with prompts=True to enable decoder adapters.")
        transformer: Any = getattr(self.base, "transformer", None)
        decoder: Any = getattr(transformer, "decoder", None)
        decoder_layers: Any = getattr(decoder, "layers", None)
        hidden_dim = getattr(transformer, "d_model", None)
        if decoder_layers is None or hidden_dim is None:
            raise ValueError("Frozen RF-DETR transformer has no decoder layers for adapter attachment.")
        return self.prompt_head.enable_decoder_adapter(
            num_layers=len(decoder_layers),
            hidden_dim=int(hidden_dim),
            rank=rank,
            dropout=dropout,
            sites=sites,
            layers=layers,
            kind=kind,
            transformer=transformer,
        )

    def set_decoder_adapter_active(self, active: bool) -> None:
        """Toggle the attached ZSD decoder side stream without changing frozen base outputs.

        Args:
            active: Whether ZSD query encoding should run the decoder adapters.

        Raises:
            ValueError: If prompts are disabled.
        """
        if self.prompt_head is None:
            raise ValueError("Construct the model with prompts=True to toggle decoder adapters.")
        self.prompt_head.set_decoder_adapter_active(active)

    def encode_queries_with_context(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return query boxes, pooled backbone regions, decoder queries and feature map.

        When the ZSD decoder adapter is active, boxes are still read from the frozen
        base decoder while returned ``queries`` come from the adapted side stream.
        Inactive models and all fixed-class ``det``/``seg`` forward paths keep the
        original frozen behavior.

        Args:
            images: Normalized ``[B,3,S,S]`` batch; ``S`` must equal ``config.resolution``.

        Returns:
            A tuple ``(boxes, pooled, queries, feature_map)`` where ``boxes`` is
            ``[B,Q,4]`` normalized xyxy clamped to ``[0,1]``, ``pooled`` is ``[B*Q,384]``,
            ``queries`` is ``[B*Q,D]`` final decoder embeddings, and ``feature_map`` is
            the final (deepest) raw encoder map ``[B,384,Hf,Wf]`` for optional GT-box
            pooling.

        Raises:
            ValueError: If prompts are disabled or the image batch has the wrong shape.
        """
        if self.prompt_head is None:
            raise ValueError("Construct the model with prompts=True to encode queries.")
        size = self.config.resolution
        if images.ndim != 4 or images.shape[1:] != (3, size, size):
            raise ValueError(f"Expected normalized images shaped [B, 3, {size}, {size}].")
        if bool(getattr(self.prompt_head, "decoder_adapter_active", False)):
            return self._encode_queries_with_decoder_adapter(images)
        with torch.no_grad():
            out, raw_features = self._frozen_forward(images, {"det"})
            center, extent = out["pred_boxes"].chunk(2, dim=-1)
            boxes = torch.cat((center - extent / 2, center + extent / 2), dim=-1).clamp(0, 1)
            feature_map = raw_features[-1]
            pooled = self.prompt_head.pool_regions(feature_map, list(boxes))
            queries = out["queries"].reshape(-1, out["queries"].shape[-1])
        return boxes, pooled, queries, feature_map

    def train(self, mode: bool = True) -> "OmniRFDETR":
        """Keep the pretrained base in evaluation mode during sibling-head training."""
        # nn.Module.train() recursively changes every child. Undo that change for the
        # frozen base; the trainable depth/prompt heads still follow `mode`.
        super().train(mode)
        self.base.eval()
        return self

    def forward(
        self,
        images: Tensor,
        *,
        tasks: Iterable[str] = ("det", "seg"),
        support: PromptSupport | None = None,
    ) -> dict[str, Tensor]:
        """Run normalized BCHW images; return requested detector/depth tensors.

        Inputs must use the checkpoint's normalization and native square resolution.
        Detector outputs are frozen. ``pred_depth`` is trainable relative inverse
        depth [B,S,S], not meters; a transferred head still requires adaptation.
        Prompt tasks require cached support and expose per-query cosine scores and
        embeddings. Only adapted embeddings have trainable parameters.
        B = batch size, S = native square resolution, Q = object-query count,
        D = query width, L = decoder layers.
        """
        # Accept either "det" or a collection such as {"det", "seg"}. Do not silently
        # return untrained predictions for capabilities that have not been implemented.
        tasks = {tasks} if isinstance(tasks, str) else set(tasks)
        if not tasks or not tasks <= {"det", "seg", "depth", "prompt_det", "prompt_seg"}:
            raise ValueError(
                "Available tasks: 'det', 'seg', 'depth', 'prompt_det', 'prompt_seg'. Pose is not implemented."
            )
        if "depth" in tasks and self.depth_head is None:
            raise ValueError("Depth is not enabled; construct the model with depth=True.")
        prompting = bool(tasks & {"prompt_det", "prompt_seg"})
        if prompting:
            if self.prompt_head is None or support is None:
                raise ValueError("Prompt tasks require prompts=True and encoded support.")
            self._validate_support(support)
        elif support is not None:
            raise ValueError("Support was provided without requesting a prompt task.")
        size = self.config.resolution
        if images.ndim != 4 or images.shape[1:] != (3, size, size):
            raise ValueError(f"Expected normalized images shaped [B, 3, {size}, {size}].")
        adapting = (
            "depth" in tasks
            and self.depth_head is not None
            and self.depth_head.encoder_adapters is not None
        )
        if adapting:
            assert self.depth_head is not None and self.depth_head.encoder_adapters is not None
            detector_tasks = bool(tasks & {"det", "seg", "prompt_det", "prompt_seg"})
            if detector_tasks:
                # Detector/segmentation always read the unmodified frozen encoder.
                out, raw_features = self._frozen_forward(images, tasks)
            else:
                out, raw_features = {}, []
            backbone: Any = self.base.backbone[0]
            # Deliberately outside no_grad(): adapter deltas train on the side stream
            # while the frozen base parameters stay untouched.
            adapted = depth_encoder_features(
                backbone.encoder,
                images,
                self.depth_head.encoder_adapters,
                checkpoint=self.depth_encoder_checkpointing,
            )
            out["pred_depth"] = self.depth_head(adapted, (size, size), rgb=images)
        else:
            out, raw_features = self._frozen_forward(images, tasks)
            if "depth" in tasks:
                assert self.depth_head is not None
                # Deliberately outside no_grad(): frozen encoder features are constants,
                # but decoder parameters must receive gradients during head training.
                out["pred_depth"] = self.depth_head(raw_features, (size, size), rgb=images)
        if prompting:
            assert self.prompt_head is not None and support is not None
            center, extent = out["pred_boxes"].chunk(2, dim=-1)
            boxes = torch.cat((center - extent / 2, center + extent / 2), dim=-1).clamp(0, 1)
            pooled = self.prompt_head.pool_regions(raw_features[-1], list(boxes))
            queries = out["queries"].reshape(-1, out["queries"].shape[-1])
            if support.space == "raw":
                embeddings = F.normalize(pooled.float(), dim=-1)
                embeddings = embeddings.reshape(images.shape[0], boxes.shape[1], -1)
                prototypes = F.normalize(support.embeddings.to(embeddings), dim=-1)
                scores = embeddings @ prototypes.T
            else:
                prototypes = F.normalize(support.embeddings.to(pooled), dim=-1)
                scorer = getattr(self.prompt_head, "score", None)
                if callable(scorer):
                    embeddings, raw_scores = scorer(pooled, prototypes, queries=queries)
                    scores = raw_scores.reshape(images.shape[0], boxes.shape[1], -1)
                else:
                    embeddings = self.prompt_head(pooled, queries=queries)
                    scores = embeddings @ prototypes.T
                embeddings = embeddings.reshape(images.shape[0], boxes.shape[1], -1)
            out["prompt_embeddings"] = embeddings
            out["prompt_scores"] = scores.clamp(-1, 1)
        return out

    @torch.no_grad()
    def _frozen_forward(self, images: Tensor, tasks: set[str]) -> tuple[dict[str, Tensor], list[Tensor]]:
        """Extract once; skip projector, transformer and masks for depth-only calls.

        All work runs under ``torch.no_grad``, so the returned maps carry no graph; the caller
        applies trainable heads outside this method.

        Args:
            images: Normalized ``[B,3,S,S]`` batch; ``S`` must equal ``config.resolution``.
            tasks: Requested tasks; only ``det``, ``seg`` and ``prompt_*`` run the detector path.

        Returns:
            A tuple of:
                out: Detector outputs keyed ``pred_logits``, ``pred_boxes``, ``queries`` and, for
                    segmentation, ``pred_masks``; empty for depth-only calls.
                raw_features: Encoder maps ``[B,D,Hf,Wf]`` in encoder order, shallowest
                    first; all four share one grid, and the first feeds the finest DPT scale.
        """
        size = self.config.resolution
        if not tasks & {"det", "seg", "prompt_det", "prompt_seg"}:
            # RF-DETR's NestedTensor bundles images with a padding mask (True = padding).
            # Our equally sized square inputs need no padding, so their masks are all False.
            samples = nested_tensor_from_tensor_list(images)
            backbone: Any = self.base.backbone[0]
            raw_features = list(backbone.encoder(samples.tensors))
            return {}, raw_features
        srcs, masks, positions, raw_features = self._decoder_inputs(images)
        # Inference uses the first Q learned query/reference embeddings, not the
        # additional groups used by upstream detector training. The transformer returns
        # per-layer queries [L,B,Q,D] and box references (possibly shared across layers).
        queries, references = self.base.transformer(
            srcs,
            masks,
            positions,
            self.base.refpoint_embed.weight[: self.base.num_queries],
            self.base.query_feat.weight[: self.base.num_queries],
        )[:2]
        assert queries is not None and references is not None
        boxes = self._boxes_from_queries(queries, references)
        # [-1] selects the FINAL decoder layer, not the last batch item. Class logits
        # are raw scores; postprocessing applies sigmoid and selects query/class pairs.
        out = {
            "pred_logits": self.base.class_embed(queries)[-1],
            "pred_boxes": boxes[-1],
            "queries": queries[-1],
        }
        if tasks & {"seg", "prompt_seg"}:
            assert self.base.segmentation_head is not None
            # The mask head pairs each spatial block with a decoder layer, so pass
            # ALL query layers and keep only its final [B,Q,Hm,Wm] mask logits.
            # Passing queries[-1:] here would incorrectly run just one spatial block.
            out["pred_masks"] = self.base.segmentation_head(srcs[0], queries, (size, size))[-1]
        # For boxes-only calls, the mask head is never executed (rather than merely
        # computing masks and discarding them). `queries` stays in the output for the
        # prompt/query heads.
        return out, raw_features

    def _decoder_inputs(
        self, images: Tensor
    ) -> tuple[list[Tensor], list[Tensor | None], list[Tensor], list[Tensor]]:
        """Project frozen encoder maps and compute masks and positional embeddings.

        Args:
            images: Normalized ``[B,3,S,S]`` batch with native square resolution.

        Returns:
            ``(srcs, masks, positions, raw_features)`` where ``raw_features`` are the
            unprojected encoder maps shallowest-first.
        """
        samples = nested_tensor_from_tensor_list(images)
        backbone: Any = self.base.backbone[0]
        raw_features = list(backbone.encoder(samples.tensors))
        features = [
            NestedTensor(feature, backbone._level_mask(samples, feature), samples.no_padding)
            for feature in backbone.projector(raw_features)
        ]
        positions = [
            self.base.backbone[1](feature, align_dim_orders=False).to(feature.tensors.dtype) for feature in features
        ]
        srcs: list[Tensor] = [feature.tensors for feature in features]
        masks: list[Tensor | None] = [feature.mask for feature in features]
        position_list: list[Tensor] = positions
        return srcs, masks, position_list, raw_features

    def _boxes_from_queries(self, queries: Tensor, references: Tensor) -> Tensor:
        """Convert per-layer decoder queries and references into normalized boxes.

        Args:
            queries: ``[L,B,Q,D]`` decoder layer hidden states.
            references: ``[L,B,Q,4]`` reference boxes matching ``queries``.

        Returns:
            ``[L,B,Q,4]`` boxes in normalized center-size parameterization.
        """
        delta: Tensor = self.base.bbox_embed(queries)
        if self.base.bbox_reparam:
            boxes: Tensor = torch.cat(
                (
                    delta[..., :2] * references[..., 2:] + references[..., :2],
                    delta[..., 2:].exp() * references[..., 2:],
                ),
                dim=-1,
            )
            return boxes
        sigmoid_boxes: Tensor = (delta + references).sigmoid()
        return sigmoid_boxes

    def _encode_queries_with_decoder_adapter(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Run frozen boxes and adapted ZSD decoder queries on one image batch.

        Args:
            images: Validated normalized ``[B,3,S,S]`` batch.

        Returns:
            ``(boxes, pooled, queries, feature_map)`` with frozen boxes and adapted queries.

        Raises:
            ValueError: If the adapted side stream returns no decoder queries.
        """
        if self.prompt_head is None:
            raise ValueError("Construct the model with prompts=True to encode queries.")
        with torch.no_grad():
            srcs, masks, positions, raw_features = self._decoder_inputs(images)
            transformer: Any = self.base.transformer
            refpoint_embed = self.base.refpoint_embed.weight[: self.base.num_queries]
            query_feat = self.base.query_feat.weight[: self.base.num_queries]
            base_queries, base_references = transformer(
                srcs,
                masks,
                positions,
                refpoint_embed,
                query_feat,
            )[:2]
            assert base_queries is not None and base_references is not None
            center_size = self._boxes_from_queries(base_queries, base_references)[-1]
            center, extent = center_size.chunk(2, dim=-1)
            boxes = torch.cat((center - extent / 2, center + extent / 2), dim=-1).clamp(0, 1)
            feature_map = raw_features[-1]
            pooled = self.prompt_head.pool_regions(feature_map, list(boxes))
        adapter = self.prompt_head.decoder_adapter
        if adapter is None:
            raise ValueError("Decoder adapter is active but not attached.")
        adapted_outputs = adapter(transformer, srcs, masks, positions, refpoint_embed, query_feat)
        adapted_queries = adapted_outputs[0]
        if not isinstance(adapted_queries, Tensor):
            raise ValueError("Decoder adapter side stream returned no decoder queries.")
        queries = adapted_queries[-1].reshape(-1, adapted_queries.shape[-1])
        return boxes, pooled, queries, feature_map

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image | str | Path,
        *,
        tasks: Iterable[str] = ("det", "seg"),
        threshold: float = 0.5,
        support: PromptSupport | None = None,
        prompt_threshold: float = 0.5,
        prompt_top_k: int = 100,
        prompt_nms_iou: float = 0.5,
    ) -> dict[str, Tensor]:
        """Predict one PIL/local image; return CPU tensors in original-image coordinates.

        Keys are boxes (N,4 xyxy), scores, labels (checkpoint class IDs), and optional
        boolean masks (N,H,W), and/or relative inverse ``depth`` (H,W), larger = nearer.
        Prompt results have separate ``prompt_*`` keys; their cosine scores are
        not probabilities and labels index ``support.labels``, not COCO classes.
        Download remote images explicitly before calling this method.
        """
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        if not -1 <= prompt_threshold <= 1 or not 0 <= prompt_nms_iou <= 1 or prompt_top_k < 0:
            raise ValueError("Use prompt_threshold in [-1,1], prompt_nms_iou in [0,1] and prompt_top_k >= 0.")
        tasks = {tasks} if isinstance(tasks, str) else set(tasks)
        image, tensor = self._prepare_image(image)
        device = tensor.device
        outputs = self(tensor.unsqueeze(0), tasks=tasks, support=support)
        sizes = torch.tensor([[image.height, image.width]], device=device)
        # Independent selection: prompt-only requests must not return COCO-selected
        # objects, and prompt masks must not accidentally change COCO boxes-only routing.
        standard = {key: value for key, value in outputs.items() if key != "pred_masks" or "seg" in tasks}
        result = self.postprocess(standard, sizes, score_threshold=threshold)[0] if tasks & {"det", "seg"} else {}
        if result:
            keep = result["scores"] > threshold
            result = {key: value[keep].cpu() for key, value in result.items()}
        if "masks" in result:
            result["masks"] = result["masks"].squeeze(1)
        if "prompt_scores" in outputs:
            score_matrix = outputs["prompt_scores"][0]
            center, extent = outputs["pred_boxes"][0].split(2, dim=-1)
            boxes = torch.cat((center - extent / 2, center + extent / 2), dim=-1).clamp(0, 1)
            valid = torch.isfinite(boxes).all(-1) & (boxes[:, 2:] > boxes[:, :2]).all(-1)
            query_ids, labels = torch.where(valid[:, None] & (score_matrix > prompt_threshold))
            scores = score_matrix[query_ids, labels]
            selected = batched_nms(boxes[query_ids].float(), scores.float(), labels, prompt_nms_iou)
            selected = selected[:prompt_top_k]
            ids = query_ids[selected]
            chosen_labels = labels[selected]
            chosen_scores = scores[selected]
            result.update(
                prompt_boxes=(boxes[ids] * boxes.new_tensor([image.width, image.height] * 2)).cpu(),
                prompt_scores=chosen_scores.cpu(),
                prompt_labels=chosen_labels.cpu(),
                prompt_query_ids=ids.cpu(),
            )
            if "prompt_seg" in tasks:
                # Query indices, not COCO class-ranked indices, bind masks to boxes.
                masks = outputs["pred_masks"][0, ids].unsqueeze(1)
                result["prompt_masks"] = (
                    F.interpolate(masks, (image.height, image.width), mode="bilinear", align_corners=False)[:, 0] > 0
                    if len(ids)
                    else torch.empty((0, image.height, image.width), device=device, dtype=torch.bool)
                ).cpu()
        if "pred_depth" in outputs:
            result["depth"] = F.interpolate(
                outputs["pred_depth"].unsqueeze(1),
                size=(image.height, image.width),
                mode="bilinear",
                align_corners=False,
            )[0, 0].cpu()
        return result

    def prepare_image(self, image: Image.Image | str | Path) -> tuple[Image.Image, Tensor]:
        """Prepare one image exactly as inference does; return the PIL image and normalized tensor."""
        return self._prepare_image(image)

    def _prepare_image(self, image: Image.Image | str | Path) -> tuple[Image.Image, Tensor]:
        """Use identical image loading/geometry/normalization for support and query."""
        # Convert grayscale/RGBA images to three RGB channels. The context manager
        # closes files opened here without closing a caller-owned PIL image.
        if not isinstance(image, Image.Image):
            with Image.open(image) as source:
                image = source.convert("RGB")
        else:
            image = image.convert("RGB")
        # Read the actual parameter device so predict still works after model.to(...).
        device = next(self.base.parameters()).device
        # Convert uint8 RGB to float CHW in [0,1]. Match upstream inference: stretch
        # to the native square resolution without letterboxing, then normalize channels.
        # antialias=False is intentional and matches RF-DETR's tensor resize.
        tensor = tvf.to_tensor(image).to(device)
        size = self.config.resolution
        tensor = tvf.normalize(tvf.resize(tensor, [size, size], antialias=False), self.means, self.stds)
        return image, tensor


def _encoder_channels(base: nn.Module) -> int:
    """Read the frozen encoder's stage width, falling back to DA-V2's own width.

    Args:
        base: The RF-DETR module registered as ``OmniRFDETR.base``.

    Returns:
        Channel count shared by the four encoder maps the depth head consumes.
    """
    backbone = getattr(base, "backbone", None)
    encoder = getattr(backbone[0], "encoder", None) if isinstance(backbone, nn.ModuleList) else None
    for owner in (encoder, getattr(encoder, "encoder", None)):
        width = getattr(owner, "embed_dim", None)
        if isinstance(width, int) and width > 0:
            return width
    return DA_V2_CHANNELS
