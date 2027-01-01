"""Frozen RF-DETR Seg with optional depth and visual/text prompt branches."""

import logging
import math
import types
import warnings
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torchvision.ops import batched_nms  # type: ignore[import-untyped]
from torchvision.transforms import functional as tvf  # type: ignore[import-untyped]

from omni.core.runtime import NATIVE_RESOLUTION, fingerprint
from omni.models.depth_encoder import EncoderAdapters, depth_encoder_features
from omni.models.depth_head import DA_V2_CHANNELS, DepthHead, canonicalize_depth
from omni.models.prompts import (
    SIGLIP_DIM,
    SIGLIP_MODEL,
    PromptHead,
    PromptSupport,
    calibrate_prompt_scores,
    encode_siglip_text,
    prepare_text_support,
)

# RF-DETR scripts torch losses at import time on Python < 3.14, emitting a
# deprecation warning that has nothing to do with this package's inference path.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*", category=FutureWarning)
    warnings.filterwarnings("ignore", message=r"The platform model downloads requires.*", category=ImportWarning)
    from rfdetr import (
        RFDETRSeg2XLarge,
        RFDETRSegLarge,
        RFDETRSegMedium,
        RFDETRSegNano,
        RFDETRSegSmall,
        RFDETRSegXLarge,
    )
    from rfdetr.assets.coco_classes import COCO_CLASS_NAMES, COCO_CLASSES
    from rfdetr.utilities.tensors import NestedTensor

#: Canonical tensor inference paths in deterministic order.
TENSOR_PATHS: tuple[str, ...] = ("det", "seg", "depth", "prompt_det", "prompt_seg")
_PROMPT_HEAD_HINT = (
    "Prompt tasks are unavailable because this model has no prompt head. "
    "Load a prompt-enabled model bundle (for example hinsonan/omni-rf-detr-nano) "
    "or attach a trained prompt head."
)
_PROMPT_SUPPORT_HINT = (
    "Prompt tasks require cached class support. Pass "
    "support=prepare_text_support(bank.support(model), model.prompt_head) after "
    "bank = build_text_bank(names) for text prompts, or "
    "support=model.encode_support(images, boxes, labels) for visual few-shot examples."
)
_FROZEN_LOAD_WARNING_MESSAGES = (
    "Using a different number of positional encodings than DINOv2",
    "Using patch size",
)


def tensor_path_names(paths: Sequence[str]) -> tuple[str, ...]:
    """Return deterministic output tensor names for a canonical path set.

    Args:
        paths: Canonical inference path names from :data:`TENSOR_PATHS`.

    Returns:
        Output tensor names in fixed order: ``boxes``, ``logits``, ``masks``,
        ``depth``, ``prompt_boxes``, ``prompt_scores``.

    Raises:
        ValueError: If any path is unknown.
    """
    selected = set(paths)
    unknown = selected - set(TENSOR_PATHS)
    if unknown:
        raise ValueError(f"Unknown tensor paths: {tuple(sorted(unknown))}.")
    names: list[str] = []
    if selected & {"det", "seg"}:
        names.extend(("boxes", "logits"))
    if "seg" in selected or ("prompt_seg" in selected and "seg" not in selected):
        names.append("masks")
    if "depth" in selected:
        names.append("depth")
    if selected & {"prompt_det", "prompt_seg"}:
        names.extend(("prompt_boxes", "prompt_scores"))
    if "seg" in selected and "prompt_seg" in selected:
        names.append("prompt_masks")
    return tuple(names)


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
        resolution: int | None = None,
        depth: bool = False,
        depth_pretrained: bool = True,
        depth_resolution: int | None = None,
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
        pretrained open-vocabulary detector. ``resolution`` optionally overrides
        the variant's native square input size while keeping the same pretrained
        weights; it must be divisible by the variant's patch size times its window
        count (12 for seg-nano, 24 for the other Seg variants). ``depth_resolution``
        optionally runs the depth path at a different square input size on the same
        frozen encoder weights.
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
        config_class = getattr(variants[variant], "_model_config_class", None)
        step = None
        if config_class is not None:
            defaults = config_class()
            step = int(defaults.patch_size) * int(defaults.num_windows)
        for label, value in (("resolution", resolution), ("depth_resolution", depth_resolution)):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{label} must be a positive integer.")
            if step is not None and value % step:
                raise ValueError(f"{label} must be a multiple of {step} for {variant}; got {value}.")
        if resolution is not None:
            options["resolution"] = resolution
        # RF-DETR checkpoints may include TorchVersion as harmless version
        # metadata. PyTorch's weights-only loader (the default since 2.6) rejects it
        # unless explicitly allowlisted; keep the rest of the checkpoint under
        # weights-only loading rather than opting into unrestricted pickle
        # deserialization.
        with _quiet_frozen_load(), torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            loaded = variants[variant](**options)
        # Upstream has two wrappers: RFDETR.model is a context; context.model is the
        # actual nn.Module. Register that module once so .to() and state_dict() work.
        assert loaded.model.model is not None
        self.base = loaded.model.model
        self.class_names = _base_class_names(loaded)
        self.postprocess = loaded.model.postprocess
        self.config = loaded.model_config
        config_resolution = int(self.config.resolution)
        native_resolution = int(NATIVE_RESOLUTION.get(variant, config_resolution))
        self.native_resolution = native_resolution
        self.prompt_resolution = config_resolution if prompts else None
        self.dual_resolution = bool(prompts and config_resolution != native_resolution)
        self.closed_set_resolution = native_resolution if self.dual_resolution else config_resolution
        self.input_resolution = self.closed_set_resolution
        self.depth_resolution = (
            int(depth_resolution)
            if depth_resolution is not None
            else (native_resolution if depth and self.dual_resolution else config_resolution)
        )
        self._resolution_embeddings = nn.ParameterDict()
        extra_resolutions = sorted(
            {
                resolution
                for resolution in (self.closed_set_resolution, self.depth_resolution if depth else None)
                if resolution is not None and resolution != config_resolution
            }
        )
        if extra_resolutions:
            self._install_resolution_embeddings(
                variants,
                variant,
                options,
                weights,
                native_resolution,
                extra_resolutions,
            )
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
            or depth_resolution is not None
        ):
            raise ValueError("Depth encoder adapter options and depth_resolution require depth=True.")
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
        self.prompt_logit_scale: float | None = None
        self.prompt_logit_bias: float | None = None
        # Hash the frozen encoder once. Cached visual prototypes must not silently
        # cross variants/checkpoints; adapter fingerprints are checked separately.
        backbone: Any = self.base.backbone[0]
        self._feature_key = f"{variant}:{self.config.resolution}:{fingerprint(backbone.encoder)}" if prompts else ""
        # Upstream builds on CPU initially; place our registered modules on the chosen device.
        self.to(loaded.model.device)
        self.eval()

    def _install_resolution_embeddings(
        self,
        variants: dict[str, Any],
        variant: str,
        options: dict[str, Any],
        weights: str | Path | None,
        native_resolution: int,
        extra_resolutions: Sequence[int],
    ) -> None:
        """Install per-resolution DINOv2 position tables without duplicating weights."""
        embeddings: Any = _dino_embeddings(self.base)
        patch_size = int(embeddings.patch_size)
        native_pe = _native_position_embeddings(variants, variant, options, weights, native_resolution, patch_size)
        for resolution in extra_resolutions:
            table = resize_position_embeddings(native_pe, patch_size, int(resolution))
            self._resolution_embeddings[str(int(resolution))] = nn.Parameter(table, requires_grad=False)
        original = embeddings.interpolate_pos_encoding
        model = self

        def interpolate_pos_encoding(
            module: Any, tokens: Tensor, height: int, width: int
        ) -> Tensor:
            """Select the exact position table for a configured resolution."""
            if int(height) == int(width):
                key = str(int(height))
                if int(height) == int(model.config.resolution):
                    return cast(Tensor, module.position_embeddings)
                if key in model._resolution_embeddings:
                    return cast(Tensor, model._resolution_embeddings[key])
            return cast(Tensor, original(tokens, height, width))

        embeddings.interpolate_pos_encoding = types.MethodType(interpolate_pos_encoding, embeddings)

    def position_embedding_for_resolution(self, resolution: int) -> Tensor:
        """Return the DINOv2 position table for one configured square resolution."""
        key = str(int(resolution))
        if int(resolution) == int(self.config.resolution):
            return cast(Tensor, _dino_embeddings(self.base).position_embeddings)
        if key in self._resolution_embeddings:
            return cast(Tensor, self._resolution_embeddings[key])
        raise ValueError(f"No position table is configured for resolution {resolution}.")

    @classmethod
    def from_pretrained(
        cls,
        variant: str = "seg-nano",
        *,
        weights: str | Path | None = None,
        device: str | torch.device | None = None,
        resolution: int | None = None,
        depth: bool = False,
        depth_pretrained: bool = True,
        depth_resolution: int | None = None,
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
            resolution=resolution,
            depth=depth,
            depth_pretrained=depth_pretrained,
            depth_resolution=depth_resolution,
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

    @property
    def classes(self) -> dict[int, str]:
        """Return the detector label-ID to class-name mapping for det/seg outputs."""
        config = getattr(self, "config", None)
        num_classes = int(getattr(config, "num_classes", 0)) or None
        return _class_mapping(getattr(self, "class_names", ()), num_classes)

    def set_prompt_calibration(self, logit_scale: float, logit_bias: float = 0.0) -> None:
        """Store the learned prompt calibration applied by ``predict``.

        The values come from a zero-shot head checkpoint and remain plain Python
        floats, so they do not change parameter state or base fingerprints.

        Args:
            logit_scale: Raw log-temperature from the checkpoint.
            logit_bias: Scalar logit bias from the checkpoint.

        Raises:
            ValueError: If either calibration value is not finite.
        """
        scale = float(logit_scale)
        bias = float(logit_bias)
        if not math.isfinite(scale) or not math.isfinite(bias):
            raise ValueError("Prompt calibration values must be finite.")
        self.prompt_logit_scale = scale
        self.prompt_logit_bias = bias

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
            raise ValueError(
                "This model has no prompt head. Load a prompt-enabled model bundle to encode supports."
            )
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
            _, prompt_tensor = self._resolution_inputs(tensor.unsqueeze(0))
            encoder_maps = list(backbone.encoder(prompt_tensor))
            pooled = self.prompt_head.pool_regions(
                encoder_maps[-1] if space == "raw" else encoder_maps,
                [regions],
            )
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
        if space == "siglip2" and getattr(self, "prompt_logit_scale", None) is None:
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
            raise ValueError(
                "This model has no prompt head. Load a prompt-enabled model bundle to encode text."
            )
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
        pooled and fused from the frozen encoder maps in batch-then-query order, so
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

    def encode_queries_with_context(
        self, images: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, list[Tensor]]:
        """Return query boxes, pooled backbone regions, decoder queries and feature maps.

        Args:
            images: Normalized ``[B,3,S,S]`` batch; ``S`` must equal ``config.resolution``.

        Returns:
            A tuple ``(boxes, pooled, queries, feature_maps)`` where ``boxes`` is
            ``[B,Q,4]`` normalized xyxy clamped to ``[0,1]``, ``pooled`` is ``[B*Q,384]``
            fused from all encoder levels, ``queries`` is ``[B*Q,D]`` final decoder
            embeddings, and ``feature_maps`` is the shallowest-first list of raw
            ``[B,384,Hf,Wf]`` encoder maps for optional GT-box pooling.

        Raises:
            ValueError: If prompts are disabled or the image batch has the wrong shape.
        """
        if self.prompt_head is None:
            raise ValueError(
                "This model has no prompt head. Load a prompt-enabled model bundle to encode queries."
            )
        _, prompt_images = self._resolution_inputs(images)
        out, raw_features = self._frozen_forward(prompt_images, {"det"})
        center, extent = out["pred_boxes"].chunk(2, dim=-1)
        boxes = torch.cat((center - extent / 2, center + extent / 2), dim=-1).clamp(0, 1)
        pooled = self.prompt_head.pool_regions(raw_features, list(boxes))
        queries = out["queries"].reshape(-1, out["queries"].shape[-1])
        return boxes, pooled, queries, raw_features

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
        Detector outputs are frozen. ``pred_depth`` is per-image normalized relative
        inverse depth [B,S,S] in [0,1] during evaluation (raw during training), not
        meters; a transferred head still requires adaptation.
        Prompt tasks require cached support and expose per-query cosine scores and
        embeddings. Only adapted embeddings have trainable parameters.
        B = batch size, S = native square resolution, Q = object-query count,
        D = query width, L = decoder layers.
        """
        # Accept either "det" or a collection such as {"det", "seg"}. Do not silently
        # return untrained predictions for capabilities that have not been implemented.
        tasks = _requested_tasks(tasks)
        if "depth" in tasks and self.depth_head is None:
            raise ValueError("Depth is not enabled; construct the model with depth=True.")
        prompting = bool(self._validate_prompt_request(tasks, support))
        if prompting:
            assert self.prompt_head is not None and support is not None
            self._validate_support(support)
        elif support is not None:
            raise ValueError("Support was provided without requesting a prompt task.")
        size = int(self.config.resolution)
        closed_size = int(getattr(self, "closed_set_resolution", size))
        expected_size = size if prompting else closed_size
        if images.ndim != 4 or images.shape[1] != 3 or images.shape[2] != images.shape[3]:
            raise ValueError(f"Expected normalized images shaped [B, 3, {expected_size}, {expected_size}].")
        detector_tasks = bool(tasks & {"det", "seg", "prompt_det", "prompt_seg"})
        image_size = int(images.shape[-1])
        if detector_tasks and image_size != expected_size:
            raise ValueError(f"Expected normalized images shaped [B, 3, {expected_size}, {expected_size}].")
        if "depth" in tasks and image_size not in {expected_size, int(self.depth_resolution)}:
            raise ValueError(
                f"Expected normalized images shaped [B, 3, {expected_size}, {expected_size}] or "
                f"[B, 3, {self.depth_resolution}, {self.depth_resolution}]."
            )
        out: dict[str, Tensor] = {}
        raw_features: list[Tensor] = []
        if detector_tasks:
            # Detector/segmentation always read the unmodified frozen encoder.
            out, raw_features = self._frozen_forward(images, tasks)
        if "depth" in tasks:
            out["pred_depth"] = self._depth_prediction(images, raw_features, detector_tasks=detector_tasks)
        if prompting:
            assert self.prompt_head is not None and support is not None
            center, extent = out["pred_boxes"].chunk(2, dim=-1)
            boxes = torch.cat((center - extent / 2, center + extent / 2), dim=-1).clamp(0, 1)
            queries = out["queries"].reshape(-1, out["queries"].shape[-1])
            if support.space == "raw":
                pooled = self.prompt_head.pool_regions(raw_features[-1], list(boxes))
                embeddings = F.normalize(pooled.float(), dim=-1)
                embeddings = embeddings.reshape(images.shape[0], boxes.shape[1], -1)
                prototypes = F.normalize(support.embeddings.to(embeddings), dim=-1)
                scores = embeddings @ prototypes.T
            else:
                support = prepare_text_support(support, self.prompt_head)
                pooled = self.prompt_head.pool_regions(raw_features, list(boxes))
                prototypes = F.normalize(support.embeddings.to(pooled), dim=-1)
                scorer = getattr(self.prompt_head, "score", None)
                if callable(scorer):
                    embeddings, raw_scores = scorer(
                        pooled,
                        prototypes,
                        queries=queries,
                        prepared=support.prepared or support.source != SIGLIP_MODEL,
                    )
                    scores = raw_scores.reshape(images.shape[0], boxes.shape[1], -1)
                else:
                    embeddings = self.prompt_head(pooled, queries=queries)
                    scores = embeddings @ prototypes.T
                embeddings = embeddings.reshape(images.shape[0], boxes.shape[1], -1)
            out["prompt_embeddings"] = embeddings
            out["prompt_scores"] = scores.clamp(-1, 1)
        return out

    @torch.no_grad()
    def tensor_forward(
        self,
        images: Tensor,
        paths: Sequence[str],
        prototypes: Tensor | None = None,
    ) -> tuple[Tensor, ...]:
        """Run one tensor-only forward for a canonical subset of inference paths.

        Args:
            images: Normalized ``[B,3,S,S]`` batch; ``S`` must equal ``config.resolution``.
            paths: Canonical path names (see :data:`TENSOR_PATHS`), e.g.
                ``("depth", "prompt_det")``.
            prototypes: Prepared normalized prompt class bank ``[C,768]`` (or raw
                visual bank ``[C,384]``); required when prompt paths are requested.

        Returns:
            Tensors ordered by :func:`tensor_path_names`: normalized center-size
            ``boxes`` and raw ``logits`` for ``det``/``seg``; raw ``masks`` for
            ``seg``/``prompt_seg``; per-image normalized relative inverse ``depth``
            in ``[0, 1]``; normalized xyxy ``prompt_boxes`` and calibrated (or raw)
            ``prompt_scores``.

        Raises:
            ValueError: If paths, heads, input shape or prototypes are invalid.
        """
        selected = set(paths)
        tensor_path_names(tuple(paths))
        if not selected:
            raise ValueError("At least one tensor path is required.")
        if "depth" in selected and self.depth_head is None:
            raise ValueError("Depth is not enabled; construct the model with depth=True.")
        prompt = bool(selected & {"prompt_det", "prompt_seg"})
        if prompt:
            self._validate_prototypes(prototypes)
        native_images, prompt_images = self._resolution_inputs(images)
        closed_size = int(self.closed_set_resolution)
        closed_detector_paths = selected & {"det", "seg"}
        out_closed, features_closed = (
            self._frozen_forward(native_images, closed_detector_paths) if closed_detector_paths else ({}, [])
        )
        out_prompt: dict[str, Tensor] = {}
        features_prompt: list[Tensor] = []
        if prompt:
            prompt_detector_paths = {"prompt_det"} | ({"prompt_seg"} if "prompt_seg" in selected else set())
            out_prompt, features_prompt = self._frozen_forward(prompt_images, prompt_detector_paths)
        outputs: dict[str, Tensor] = {}
        if selected & {"det", "seg"}:
            outputs["boxes"] = out_closed["pred_boxes"]
            outputs["logits"] = out_closed["pred_logits"]
        if "seg" in selected:
            outputs["masks"] = out_closed["pred_masks"]
        elif "prompt_seg" in selected:
            outputs["masks"] = out_prompt["pred_masks"]
        if "depth" in selected:
            depth = self._depth_prediction(
                native_images,
                features_closed,
                detector_tasks=bool(closed_detector_paths),
            )
            if self.depth_resolution != closed_size:
                depth = F.interpolate(
                    depth.unsqueeze(1), size=(closed_size, closed_size), mode="bilinear", align_corners=False
                )[:, 0]
            outputs["depth"] = canonicalize_depth(depth) if self.training else depth
        if prompt:
            assert prototypes is not None
            boxes, scores = self._prompt_tensor_outputs(
                out_prompt, features_prompt, prototypes=prototypes, batch=images.shape[0]
            )
            outputs["prompt_boxes"] = boxes
            outputs["prompt_scores"] = scores
            if "prompt_seg" in selected and "seg" in selected:
                outputs["prompt_masks"] = out_prompt["pred_masks"]
        return tuple(outputs[name] for name in tensor_path_names(tuple(paths)))

    def _validate_prompt_request(self, tasks: set[str], support: PromptSupport | None) -> set[str]:
        """Return requested prompt tasks after validating head and support availability."""
        prompt_tasks = tasks & {"prompt_det", "prompt_seg"}
        if prompt_tasks and hasattr(self, "prompt_head") and self.prompt_head is None:
            raise ValueError(_PROMPT_HEAD_HINT)
        if prompt_tasks and support is None:
            raise ValueError(_PROMPT_SUPPORT_HINT)
        return prompt_tasks

    def _validate_prototypes(self, prototypes: Tensor | None) -> None:
        """Validate a prompt prototype bank before running prompt tensor paths."""
        if self.prompt_head is None:
            raise ValueError(_PROMPT_HEAD_HINT)
        if prototypes is None:
            raise ValueError(
                "Prompt paths require prepared prototypes. Build them with "
                "support=prepare_text_support(bank.support(model), model.prompt_head) or "
                "support=model.encode_support(images, boxes, labels)."
            )
        if prototypes.ndim != 2 or int(prototypes.shape[0]) < 1:
            raise ValueError("Prototypes must be a nonempty [classes, dim] tensor.")
        if int(prototypes.shape[-1]) not in {SIGLIP_DIM, self.prompt_head.feature_dim}:
            raise ValueError(f"Prototypes must have width {SIGLIP_DIM} or {self.prompt_head.feature_dim}.")

    def _resolution_inputs(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Validate graph input size and return native and prompt-resolution inputs."""
        allowed_sizes = {int(self.closed_set_resolution)}
        if self.dual_resolution:
            allowed_sizes.add(int(self.config.resolution))
        if images.ndim != 4 or images.shape[1] != 3 or images.shape[2] != images.shape[3]:
            raise ValueError(
                f"Expected normalized square images shaped [B, 3, S, S] with S in {sorted(allowed_sizes)}."
            )
        input_size = int(images.shape[-1])
        if input_size not in allowed_sizes:
            raise ValueError(
                f"Expected normalized square images shaped [B, 3, S, S] with S in {sorted(allowed_sizes)}."
            )
        closed_size = int(self.closed_set_resolution)
        prompt_size = int(self.config.resolution)
        native_images = (
            images
            if input_size == closed_size
            else F.interpolate(images, size=(closed_size, closed_size), mode="bilinear", align_corners=False)
        )
        prompt_images = (
            images
            if input_size == prompt_size
            else F.interpolate(native_images, size=(prompt_size, prompt_size), mode="bilinear", align_corners=False)
        )
        return native_images, prompt_images

    def _prompt_tensor_outputs(
        self,
        out: dict[str, Tensor],
        raw_features: list[Tensor],
        *,
        prototypes: Tensor,
        batch: int,
    ) -> tuple[Tensor, Tensor]:
        """Return normalized prompt boxes and calibrated/raw prompt scores."""
        assert self.prompt_head is not None
        assert "pred_boxes" in out and "queries" in out
        center, extent = out["pred_boxes"].chunk(2, dim=-1)
        boxes = torch.cat((center - extent / 2, center + extent / 2), dim=-1).clamp(0, 1)
        bank = F.normalize(prototypes.to(device=boxes.device, dtype=torch.float32), dim=-1)
        box_count = int(boxes.shape[1])
        if int(bank.shape[-1]) == SIGLIP_DIM:
            pooled = self.prompt_head.pool_regions_batched(raw_features, boxes)
            queries = out["queries"].reshape(-1, out["queries"].shape[-1])
            _, raw_scores = self.prompt_head.score(pooled, bank, queries=queries, prepared=True)
            scores = raw_scores.reshape(batch, box_count, -1).clamp(-1, 1)
            if self.prompt_logit_scale is not None or self.prompt_logit_bias is not None:
                scores = calibrate_prompt_scores(scores, self.prompt_logit_scale, self.prompt_logit_bias)
            return boxes, scores
        pooled = self.prompt_head.pool_regions_batched(raw_features[-1], boxes)
        embeddings = F.normalize(pooled.float(), dim=-1).reshape(batch, box_count, -1)
        return boxes, (embeddings @ bank.T).clamp(-1, 1)

    def _depth_images(self, images: Tensor, depth_size: int) -> Tensor:
        """Resize a normalized batch to the depth input size when needed.

        Args:
            images: Normalized ``[B,3,S,S]`` batch.
            depth_size: Target square depth input size.

        Returns:
            ``images`` unchanged at the target size, otherwise bilinearly resized.
        """
        if int(images.shape[-1]) == depth_size:
            return images
        return F.interpolate(images, size=(depth_size, depth_size), mode="bilinear", align_corners=False)

    def _depth_prediction(
        self, images: Tensor, raw_features: list[Tensor], *, detector_tasks: bool
    ) -> Tensor:
        """Run the depth branch at ``depth_resolution`` on the frozen encoder.

        Args:
            images: Normalized ``[B,3,S,S]`` batch at the model or depth resolution.
            raw_features: Encoder maps from a same-size detector pass, when available.
            detector_tasks: Whether the caller also ran detector/prompt tasks.

        Returns:
            Relative inverse depth at the depth resolution, normalized per image to
            ``[0, 1]`` during evaluation.
        """
        assert self.depth_head is not None
        depth_size = self.depth_resolution
        depth_images = self._depth_images(images, depth_size)
        if self.depth_head.encoder_adapters is not None:
            backbone: Any = self.base.backbone[0]
            # Deliberately outside no_grad(): adapter deltas train on the side stream
            # while the frozen base parameters stay untouched.
            adapted = depth_encoder_features(
                backbone.encoder,
                depth_images,
                self.depth_head.encoder_adapters,
                checkpoint=self.depth_encoder_checkpointing,
            )
            prediction: Tensor = self.depth_head(adapted, (depth_size, depth_size), rgb=depth_images)
            return prediction
        if detector_tasks and int(images.shape[-1]) == depth_size and raw_features:
            depth_features = raw_features
        else:
            _, depth_features = self._frozen_forward(depth_images, set())
        # Deliberately outside no_grad(): frozen encoder features are constants,
        # but decoder parameters must receive gradients during head training.
        prediction = self.depth_head(depth_features, (depth_size, depth_size), rgb=depth_images)
        return prediction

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
        size = int(images.shape[-1])
        if not tasks & {"det", "seg", "prompt_det", "prompt_seg"}:
            # RF-DETR's NestedTensor bundles images with a padding mask (True = padding).
            # Our equally sized square inputs need no padding, so their masks are all False.
            samples = self._nested_images(images)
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
        samples = self._nested_images(images)
        backbone: Any = self.base.backbone[0]
        raw_features = list(backbone.encoder(samples.tensors))
        features = [
            NestedTensor(
                feature,
                feature.new_zeros(
                    (feature.shape[0], feature.shape[2], feature.shape[3]),
                    dtype=torch.bool,
                ),
                samples.no_padding,
            )
            for feature in backbone.projector(raw_features)
        ]
        positions = [
            self.base.backbone[1](feature, align_dim_orders=False).to(feature.tensors.dtype) for feature in features
        ]
        srcs: list[Tensor] = [feature.tensors for feature in features]
        masks: list[Tensor | None] = [feature.mask for feature in features]
        position_list: list[Tensor] = positions
        return srcs, masks, position_list, raw_features

    @staticmethod
    def _nested_images(images: Tensor) -> NestedTensor:
        """Wrap an equally sized square BCHW batch without per-image padding loops."""
        return NestedTensor(images.contiguous(), None, True)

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
        boolean masks (N,H,W), and/or per-image normalized relative inverse ``depth``
        (H,W) in ``[0, 1]``, larger = nearer. Prompt results have separate ``prompt_*``
        keys and labels index ``support.labels``.
        When checkpoint calibration is loaded and ``support`` is a SigLIP2 bank,
        ``prompt_scores`` are calibrated probabilities and ``prompt_threshold`` is a
        probability in [0,1]; raw visual supports keep cosine scores and thresholds
        in [-1,1]. Download remote images explicitly before calling this method.
        """
        tasks = _requested_tasks(tasks)
        prompt_tasks = self._validate_prompt_request(tasks, support)
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        calibrated = (
            support is not None
            and support.space == "siglip2"
            and (self.prompt_logit_scale is not None or self.prompt_logit_bias is not None)
        )
        if calibrated:
            valid_prompt_threshold = 0.0 <= prompt_threshold <= 1.0
            range_message = "[0,1]"
        else:
            valid_prompt_threshold = -1.0 <= prompt_threshold <= 1.0
            range_message = "[-1,1]"
        if not valid_prompt_threshold or not 0 <= prompt_nms_iou <= 1 or prompt_top_k < 0:
            raise ValueError(
                f"Use prompt_threshold in {range_message}, prompt_nms_iou in [0,1] and prompt_top_k >= 0."
            )
        closed_tasks = tasks & {"det", "seg", "depth"}
        if getattr(self, "dual_resolution", False):
            image, tensor = self._prepare_image(image, resolution=self.closed_set_resolution)
            device = tensor.device
            closed_outputs = (
                self(tensor.unsqueeze(0), tasks=closed_tasks, support=None) if closed_tasks else {}
            )
            prompt_outputs: dict[str, Tensor] = {}
            if prompt_tasks:
                prompt_tensor = tensor.unsqueeze(0)
                if int(prompt_tensor.shape[-1]) != int(self.config.resolution):
                    prompt_tensor = F.interpolate(
                        prompt_tensor,
                        size=(int(self.config.resolution), int(self.config.resolution)),
                        mode="bilinear",
                        align_corners=False,
                    )
                prompt_outputs = self(prompt_tensor, tasks=prompt_tasks, support=support)
        elif "depth" in tasks and self.depth_resolution != self.config.resolution:
            image, tensor = self._prepare_image(image)
            _, depth_tensor = self._prepare_image(image, resolution=self.depth_resolution)
            device = tensor.device
            other_tasks = tasks - {"depth"}
            closed_outputs = self(tensor.unsqueeze(0), tasks=other_tasks, support=support) if other_tasks else {}
            depth_outputs = self(depth_tensor.unsqueeze(0), tasks={"depth"})
            closed_outputs["pred_depth"] = depth_outputs["pred_depth"]
            prompt_outputs = closed_outputs
        else:
            image, tensor = self._prepare_image(image)
            device = tensor.device
            shared_outputs = self(tensor.unsqueeze(0), tasks=tasks, support=support)
            closed_outputs = shared_outputs
            prompt_outputs = shared_outputs
        outputs = closed_outputs
        sizes = torch.tensor([[image.height, image.width]], device=device)
        # Independent selection: prompt-only requests must not return COCO-selected
        # objects, and prompt masks must not accidentally change COCO boxes-only routing.
        standard = {key: value for key, value in closed_outputs.items() if key != "pred_masks" or "seg" in tasks}
        result = self.postprocess(standard, sizes, score_threshold=threshold)[0] if tasks & {"det", "seg"} else {}
        if result:
            keep = result["scores"] > threshold
            result = {key: value[keep].cpu() for key, value in result.items()}
        if "masks" in result:
            result["masks"] = result["masks"].squeeze(1)
        if "prompt_scores" in prompt_outputs:
            raw_scores = prompt_outputs["prompt_scores"][0]
            score_matrix = (
                calibrate_prompt_scores(raw_scores, self.prompt_logit_scale, self.prompt_logit_bias)
                if calibrated
                else raw_scores.float()
            )
            center, extent = prompt_outputs["pred_boxes"][0].chunk(2, dim=-1)
            boxes = torch.cat((center - extent / 2, center + extent / 2), dim=-1).clamp(0, 1)
            pixel_boxes = boxes * boxes.new_tensor([image.width, image.height] * 2)
            valid = torch.isfinite(pixel_boxes).all(-1) & (pixel_boxes[:, 2:] > pixel_boxes[:, :2]).all(-1)
            keep = (score_matrix > prompt_threshold) & torch.isfinite(score_matrix) & valid[:, None]
            flat_indices = torch.nonzero(keep, as_tuple=False)
            flat_scores = score_matrix[keep]
            pre_nms_k = max(prompt_top_k * 10, 1000)
            if len(flat_scores) > pre_nms_k:
                flat_scores, top = torch.topk(flat_scores, pre_nms_k)
                flat_indices = flat_indices[top]
            if len(flat_scores) and prompt_top_k > 0:
                query_ids = flat_indices[:, 0]
                labels = flat_indices[:, 1]
                selected = batched_nms(
                    pixel_boxes[query_ids].float(),
                    flat_scores.float(),
                    labels,
                    prompt_nms_iou,
                )[:prompt_top_k]
                ids = query_ids[selected]
                chosen_labels = labels[selected]
                chosen_scores = flat_scores[selected]
            else:
                ids = torch.empty(0, dtype=torch.long, device=device)
                chosen_labels = ids
                chosen_scores = score_matrix.new_zeros((0,))
            result.update(
                prompt_boxes=pixel_boxes[ids].cpu(),
                prompt_scores=chosen_scores.cpu(),
                prompt_labels=chosen_labels.cpu().to(torch.int64),
                prompt_query_ids=ids.cpu(),
            )
            if "prompt_seg" in tasks:
                # Query indices, not COCO class-ranked indices, bind masks to boxes.
                masks = prompt_outputs["pred_masks"][0, ids].unsqueeze(1)
                result["prompt_masks"] = (
                    F.interpolate(masks, (image.height, image.width), mode="bilinear", align_corners=False)[:, 0] > 0
                    if len(ids)
                    else torch.empty((0, image.height, image.width), device=device, dtype=torch.bool)
                ).cpu()
        if "pred_depth" in outputs:
            depth = F.interpolate(
                outputs["pred_depth"].unsqueeze(1),
                size=(image.height, image.width),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            result["depth"] = canonicalize_depth(depth.unsqueeze(0))[0].cpu()
        return result

    @torch.inference_mode()
    def predict_batch(
        self,
        images: Sequence[Image.Image | str | Path],
        *,
        tasks: Iterable[str] = ("det", "seg"),
        threshold: float = 0.5,
        support: PromptSupport | None = None,
        prompt_threshold: float = 0.5,
        prompt_top_k: int = 100,
        prompt_nms_iou: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Predict a sequence of images, returning one ``predict`` result per image.

        Accepts the same options as :meth:`predict` and applies them identically to
        each image. Results are ordered like ``images`` and are not pooled across
        images.

        Args:
            images: PIL images or local image paths.
            tasks: Canonical task names accepted by :meth:`predict`.
            threshold: Detector score threshold in ``[0, 1]``.
            support: Optional cached prompt support for prompt tasks.
            prompt_threshold: Prompt score threshold for the chosen score space.
            prompt_top_k: Maximum prompt detections per image.
            prompt_nms_iou: Prompt NMS IoU threshold in ``[0, 1]``.

        Returns:
            A list with one prediction dictionary per input image.
        """
        task_tuple = (tasks,) if isinstance(tasks, str) else tuple(tasks)
        return [
            self.predict(
                image,
                tasks=task_tuple,
                threshold=threshold,
                support=support,
                prompt_threshold=prompt_threshold,
                prompt_top_k=prompt_top_k,
                prompt_nms_iou=prompt_nms_iou,
            )
            for image in images
        ]

    def prepare_image(self, image: Image.Image | str | Path) -> tuple[Image.Image, Tensor]:
        """Prepare one image at the primary input resolution as inference does."""
        return self._prepare_image(image, resolution=int(getattr(self, "input_resolution", self.config.resolution)))

    def _prepare_image(
        self, image: Image.Image | str | Path, *, resolution: int | None = None
    ) -> tuple[Image.Image, Tensor]:
        """Use identical image loading, geometry and normalization at one square size."""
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
        size = self.config.resolution if resolution is None else int(resolution)
        tensor = tvf.normalize(tvf.resize(tensor, [size, size], antialias=False), self.means, self.stds)
        return image, tensor


class _FrozenLoadLogFilter(logging.Filter):
    """Drop expected frozen-backbone construction warnings from RF-DETR."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Return whether the record is unrelated to frozen-backbone loading."""
        message = record.getMessage()
        return not any(message.startswith(prefix) for prefix in _FROZEN_LOAD_WARNING_MESSAGES)


@contextmanager
def _quiet_frozen_load() -> Iterator[None]:
    """Silence upstream jit deprecation and expected frozen-backbone load warnings."""
    logger = logging.getLogger("rf-detr")
    suppress = _FrozenLoadLogFilter()
    logger.addFilter(suppress)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*", category=FutureWarning)
            warnings.filterwarnings(
                "ignore", message=r"The platform model downloads requires.*", category=ImportWarning
            )
            warnings.filterwarnings("ignore", message=r"Using a different number of positional encodings.*")
            warnings.filterwarnings("ignore", message=r"Using patch size \d+ instead of 14.*")
            yield
    finally:
        logger.removeFilter(suppress)


def _requested_tasks(tasks: Iterable[str]) -> set[str]:
    """Normalize requested task names and reject unknown or empty sets."""
    requested = {tasks} if isinstance(tasks, str) else set(tasks)
    valid = ", ".join(TENSOR_PATHS)
    if not requested:
        raise ValueError(f"At least one task is required. Valid tasks: {valid}.")
    unknown = requested - set(TENSOR_PATHS)
    if unknown:
        names = ", ".join(sorted(str(name) for name in unknown))
        raise ValueError(f"Unknown task(s): {names}. Valid tasks: {valid}.")
    return requested


def _base_class_names(loaded: Any) -> tuple[str, ...]:
    """Read the detector class vocabulary from the loaded RF-DETR wrapper."""
    candidates: list[Any] = [getattr(loaded, "class_names", None)]
    context = getattr(loaded, "model", None)
    candidates.append(getattr(context, "class_names", None))
    base = getattr(context, "model", None)
    candidates.append(getattr(base, "class_names", None))
    for names in candidates:
        if isinstance(names, (list, tuple)) and all(isinstance(name, str) for name in names):
            return tuple(names)
    return ()


def _class_mapping(names: Sequence[str], num_classes: int | None = None) -> dict[int, str]:
    """Map detector label IDs to class names for COCO or custom vocabularies."""
    if not names:
        return {}
    if tuple(names) == tuple(COCO_CLASS_NAMES) and (num_classes is None or num_classes > len(names)):
        return {int(coco_id): name for coco_id, name in zip(sorted(COCO_CLASSES), names, strict=True)}
    return dict(enumerate(names))


def _dino_embeddings(base: nn.Module) -> nn.Module:
    """Return the DINOv2 embedding module that owns position embeddings."""
    for module in base.modules():
        if hasattr(module, "position_embeddings") and hasattr(module, "interpolate_pos_encoding"):
            return module
    raise ValueError("Base model does not expose DINOv2 position embeddings.")


def _native_position_embeddings(
    variants: dict[str, Any],
    variant: str,
    options: dict[str, Any],
    weights: str | Path | None,
    native_resolution: int,
    patch_size: int,
) -> Tensor:
    """Load the checkpoint's native-resolution DINOv2 position table."""
    expected = (native_resolution // patch_size) ** 2 + 1
    if weights is not None and Path(weights).is_file():
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            payload = torch.load(Path(weights), map_location="cpu", weights_only=True)
        state = payload.get("model", payload) if isinstance(payload, dict) else None
        if isinstance(state, dict):
            for key, value in state.items():
                if str(key).endswith("embeddings.position_embeddings") and isinstance(value, Tensor):
                    if value.ndim == 3 and int(value.shape[1]) == expected:
                        return value.detach().to(dtype=torch.float32).clone()
                    if value.ndim == 3:
                        return resize_position_embeddings(value.detach().float(), patch_size, native_resolution)
    native_options = {key: value for key, value in options.items() if key != "resolution"}
    native_options["device"] = "cpu"
    with _quiet_frozen_load():
        loaded = variants[variant](**native_options)
    module = getattr(getattr(loaded, "model", None), "model", None) or loaded
    for name, parameter in module.named_parameters():
        if name.endswith("embeddings.position_embeddings"):
            return cast(Tensor, parameter.detach().to(dtype=torch.float32).clone())
    raise ValueError("Could not locate native DINOv2 position embeddings.")


def resize_position_embeddings(position_embeddings: Tensor, patch_size: int, size: int) -> Tensor:
    """Bicubically resize one DINOv2 position table to a square input size."""
    grid = int(math.isqrt(position_embeddings.shape[1] - 1))
    target = int(size) // int(patch_size)
    if grid * grid == position_embeddings.shape[1] - 1 and grid == target:
        return position_embeddings
    dim = position_embeddings.shape[-1]
    class_position = position_embeddings[:, 0]
    patch_position = position_embeddings[:, 1:].reshape(1, grid, grid, dim).permute(0, 3, 1, 2)
    resized = F.interpolate(
        patch_position.float(),
        size=(target, target),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).to(position_embeddings.dtype)
    resized = resized.permute(0, 2, 3, 1).reshape(1, target * target, dim)
    return torch.cat((class_position.unsqueeze(0), resized), dim=1)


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
