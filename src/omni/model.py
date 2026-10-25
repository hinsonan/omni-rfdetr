"""Frozen RF-DETR Seg with optional masks and a trainable relative-depth decoder."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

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
from torchvision.transforms import functional as tvf  # type: ignore[import-untyped]


class _DepthAnythingHead(nn.Module):
    """Reuse DA-V2 Small's DPT decoder, not its encoder, on four RF-DETR maps.

    Matching stage/channel shapes permit weight transfer, not out-of-the-box depth
    quality: the decoder must be adapted to the frozen RF-DETR feature distribution.
    """

    def __init__(self, *, pretrained: bool) -> None:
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
        # This controls interpolation only (no learned weights). Supply the requested
        # output dimensions to head.forward rather than DA's original stride-14 size.
        self.head.patch_size = 1

    def forward(self, features: list[Tensor], output_size: tuple[int, int]) -> Tensor:
        """Return nonnegative relative inverse depth [B,H/4,W/4], larger = nearer."""
        if len(features) != 4 or any(feature.ndim != 4 or feature.shape[1] != 384 for feature in features):
            raise ValueError("Depth Anything V2 Small requires four [B,384,Hf,Wf] encoder maps.")
        # RF-DETR already returns normalized BCHW maps without CLS tokens. Skip only
        # HF's token-to-map reshape; keep all pretrained projection/reassembly layers.
        reassembled = [
            layer(feature) for layer, feature in zip(self.neck.reassemble_stage.layers, features, strict=True)
        ]
        projected = [conv(feature) for conv, feature in zip(self.neck.convs, reassembled, strict=True)]
        fused = self.neck.fusion_stage(projected)
        return self.head(fused, *output_size)  # type: ignore[no-any-return]


class OmniRFDETR(nn.Module):
    """Reuse a complete Seg checkpoint with an optional trainable depth decoder.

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
    ) -> None:
        """Load frozen Seg weights; optionally attach a trainable DA-V2 Small decoder.

        ``depth=True`` enables depth for any supported Seg size. ``depth_pretrained=False``
        initializes its decoder randomly instead of downloading DA-V2 Small.
        Neither option loads a depth head trained on RF-DETR features.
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
        # behavior, including extra query groups and BatchNorm running-stat updates.
        self.base.requires_grad_(False)
        # All six Seg sizes expose four 384-channel maps. Their spatial grids differ,
        # but the same DPT decoder accepts each grid without channel adapters.
        self.depth_head = _DepthAnythingHead(pretrained=depth_pretrained) if depth else None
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
    ) -> "OmniRFDETR":
        """Download/cache an official Seg checkpoint, or load compatible local base weights."""
        # A convenience constructor, not a separate checkpoint-loading implementation.
        return cls(variant, weights=weights, device=device, depth=depth, depth_pretrained=depth_pretrained)

    def train(self, mode: bool = True) -> "OmniRFDETR":
        """Keep the pretrained base in evaluation mode during depth-head training."""
        # nn.Module.train() recursively changes every child. Undo that change for the
        # frozen base; any future trainable sibling heads can still follow `mode`.
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, images: Tensor, *, tasks: Iterable[str] = ("det", "seg")) -> dict[str, Tensor]:
        """Run normalized BCHW images; return requested detector/depth tensors.

        Inputs must use the checkpoint's normalization and native square resolution.
        Detector outputs are frozen. ``pred_depth`` is trainable relative inverse
        depth [B,H/4,W/4], not meters; a transferred head still requires adaptation.
        B = batch size, Q = object-query count, D = query width, L = decoder layers.
        """
        # Accept either "det" or a collection such as {"det", "seg"}. Do not silently
        # return untrained predictions for capabilities that have not been implemented.
        tasks = {tasks} if isinstance(tasks, str) else set(tasks)
        if not tasks or not tasks <= {"det", "seg", "depth"}:
            raise ValueError("Available tasks are 'det', 'seg' and 'depth'; pose and prompts are not implemented.")
        if "depth" in tasks and self.depth_head is None:
            raise ValueError("Depth is not enabled; construct the model with depth=True.")
        size = self.config.resolution
        if images.ndim != 4 or images.shape[1:] != (3, size, size):
            raise ValueError(f"Expected normalized images shaped [B, 3, {size}, {size}].")
        out, raw_features = self._frozen_forward(images, tasks)
        if "depth" in tasks:
            assert self.depth_head is not None
            # Deliberately outside no_grad(): frozen encoder features are constants,
            # but decoder parameters must receive gradients during head training.
            out["pred_depth"] = self.depth_head(raw_features, (size // 4, size // 4))
        return out

    @torch.no_grad()
    def _frozen_forward(self, images: Tensor, tasks: set[str]) -> tuple[dict[str, Tensor], list[Tensor]]:
        """Extract once; skip projector, transformer and masks for depth-only calls."""
        size = self.config.resolution
        # RF-DETR's NestedTensor bundles images with a padding mask (True = padding).
        # Our equally sized square inputs need no padding, so their masks are all False.
        samples = nested_tensor_from_tensor_list(images)
        backbone: Any = self.base.backbone[0]
        raw_features = list(backbone.encoder(samples.tensors))
        if not tasks & {"det", "seg"}:
            return {}, raw_features
        # Mirror Backbone + Joiner without rerunning the encoder. Depth reads raw
        # maps; the pretrained detector still receives its original projected maps.
        features = [
            NestedTensor(feature, backbone._level_mask(samples, feature), samples.no_padding)
            for feature in backbone.projector(raw_features)
        ]
        positions = [
            self.base.backbone[1](feature, align_dim_orders=False).to(feature.tensors.dtype) for feature in features
        ]
        # Each map is [B, D, Hf, Wf]; its padding mask is [B, Hf, Wf]. Positions
        # tell the transformer where each feature lies in the image.
        srcs = [feature.tensors for feature in features]
        masks = [feature.mask for feature in features]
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
        # Mirror LWDETR.forward's box math exactly. Each query predicts four values:
        # center-x/center-y offsets and width/height adjustments, relative to its reference.
        delta = self.base.bbox_embed(queries)
        if self.base.bbox_reparam:
            # Center offsets are scaled by reference width/height; exp turns predicted
            # log-scale adjustments into positive width/height multipliers. These are
            # image-relative cxcywh coordinates, not pixels, and need not stay in [0,1].
            boxes = torch.cat(
                (
                    delta[..., :2] * references[..., 2:] + references[..., :2],
                    delta[..., 2:].exp() * references[..., 2:],
                ),
                dim=-1,
            )
        else:
            # Alternate upstream parameterization: add offsets in logit space, then
            # sigmoid to obtain normalized cxcywh coordinates.
            boxes = (delta + references).sigmoid()
        # [-1] selects the FINAL decoder layer, not the last batch item. Class logits
        # are raw scores; postprocessing applies sigmoid and selects query/class pairs.
        out = {
            "pred_logits": self.base.class_embed(queries)[-1],
            "pred_boxes": boxes[-1],
            "queries": queries[-1],
        }
        if "seg" in tasks:
            assert self.base.segmentation_head is not None
            # The mask head pairs each spatial block with a decoder layer, so pass
            # ALL query layers and keep only its final [B,Q,Hm,Wm] mask logits.
            # Passing queries[-1:] here would incorrectly run just one spatial block.
            out["pred_masks"] = self.base.segmentation_head(srcs[0], queries, (size, size))[-1]
        # For boxes-only calls, the mask head is never executed (rather than merely
        # computing masks and discarding them). `queries` is available for future heads.
        return out, raw_features

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image | str | Path,
        *,
        tasks: Iterable[str] = ("det", "seg"),
        threshold: float = 0.5,
    ) -> dict[str, Tensor]:
        """Predict one PIL/local image; return CPU tensors in original-image coordinates.

        Keys are boxes (N,4 xyxy), scores, labels (checkpoint class IDs), and optional
        boolean masks (N,H,W), and/or relative inverse ``depth`` (H,W), larger = nearer.
        Download remote images explicitly before calling this method.
        """
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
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
        # Add the batch axis: [3,H,W] -> [1,3,H,W]. No file/URL processing occurs in forward.
        outputs = self(tensor.unsqueeze(0), tasks=tasks)
        # Upstream expects original sizes in (height,width) order. It selects detections,
        # converts boxes to pixel xyxy, and resizes/thresholds masks to the original image.
        sizes = torch.tensor([[image.height, image.width]], device=device)
        result = self.postprocess(outputs, sizes, score_threshold=threshold)[0] if "pred_boxes" in outputs else {}
        # Upstream applies score_threshold early only on its mask path. Filter here as
        # well so boxes-only calls obey the same strict score > threshold rule.
        # Apply the same row selection to boxes/scores/labels/masks, then transfer to CPU
        # for convenient NumPy conversion, visualization and downstream application code.
        if result:
            keep = result["scores"] > threshold
            result = {key: value[keep].cpu() for key, value in result.items()}
        if "masks" in result:
            # Remove only the singleton mask-channel axis: [N,1,H,W] -> [N,H,W].
            # Unlike plain squeeze(), this preserves N even when there is one detection.
            result["masks"] = result["masks"].squeeze(1)
        if "pred_depth" in outputs:
            # Depth is a dense map, not a per-detection row; never apply score filtering.
            result["depth"] = F.interpolate(
                outputs["pred_depth"].unsqueeze(1),
                size=(image.height, image.width),
                mode="bilinear",
                align_corners=False,
            )[0, 0].cpu()
        return result
