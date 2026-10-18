"""Frozen pretrained RF-DETR Seg with optional mask execution."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from rfdetr import RFDETRSegLarge, RFDETRSegMedium, RFDETRSegNano, RFDETRSegSmall
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list
from torch import Tensor, nn
from torchvision.transforms import functional as tvf  # type: ignore[import-untyped]


class OmniRFDETR(nn.Module):
    """Reuse a complete Seg checkpoint; depth, pose and prompts are not implemented yet.

    ``forward`` accepts already-preprocessed batches and exposes raw model tensors.
    ``predict`` handles one ordinary image and returns filtered, image-sized results.
    """

    def __init__(
        self,
        variant: str = "seg-nano",
        *,
        weights: str | Path | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        """Load official weights, or a compatible local Seg checkpoint, using RF-DETR's loader."""
        super().__init__()
        # Seg models already contain trained box/class AND mask heads. Use their
        # original architectures instead of attaching mask weights to a Detect model.
        variants = {
            "seg-nano": RFDETRSegNano,
            "seg-small": RFDETRSegSmall,
            "seg-medium": RFDETRSegMedium,
            "seg-large": RFDETRSegLarge,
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
    ) -> "OmniRFDETR":
        """Download/cache an official Seg checkpoint, or load compatible local base weights."""
        # A convenience constructor, not a separate checkpoint-loading implementation.
        return cls(variant, weights=weights, device=device)

    def train(self, mode: bool = True) -> "OmniRFDETR":
        """Keep the pretrained base in evaluation mode even during future head training."""
        # nn.Module.train() recursively changes every child. Undo that change for the
        # frozen base; any future trainable sibling heads can still follow `mode`.
        super().train(mode)
        self.base.eval()
        return self

    @torch.no_grad()
    def forward(self, images: Tensor, *, tasks: Iterable[str] = ("det", "seg")) -> dict[str, Tensor]:
        """Run normalized BCHW images; return raw logits, cxcywh boxes, queries and optional masks.

        Inputs must use the checkpoint's normalization and native square resolution.
        All outputs are frozen features; this method does not train task heads.
        B = batch size, Q = object-query count, D = query width, L = decoder layers.
        """
        # Accept either "det" or a collection such as {"det", "seg"}. Do not silently
        # return untrained predictions for capabilities that have not been implemented.
        tasks = {tasks} if isinstance(tasks, str) else set(tasks)
        if not tasks or not tasks <= {"det", "seg"}:
            raise ValueError("Only 'det' and 'seg' are available; depth, pose and prompts need trained heads.")
        size = self.config.resolution
        if images.ndim != 4 or images.shape[1:] != (3, size, size):
            raise ValueError(f"Expected normalized images shaped [B, 3, {size}, {size}].")

        # RF-DETR's NestedTensor bundles images with a padding mask (True = padding).
        # Our equally sized square inputs need no padding, so their masks are all False.
        samples = nested_tensor_from_tensor_list(images)
        # `base.backbone` includes the encoder, projector and positional encoding.
        # These are projected spatial maps, NOT the encoder's four raw stage outputs.
        # Standard Seg variants have no separate keypoint cross-attention features (_).
        features, positions, _ = self.base.backbone(samples)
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
        return out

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
        boolean masks (N,H,W). Download remote images explicitly before calling this method.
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
        result = self.postprocess(outputs, sizes, score_threshold=threshold)[0]
        # Upstream applies score_threshold early only on its mask path. Filter here as
        # well so boxes-only calls obey the same strict score > threshold rule.
        keep = result["scores"] > threshold
        # Apply the same row selection to boxes/scores/labels/masks, then transfer to CPU
        # for convenient NumPy conversion, visualization and downstream application code.
        result = {key: value[keep].cpu() for key, value in result.items()}
        if "masks" in result:
            # Remove only the singleton mask-channel axis: [N,1,H,W] -> [N,H,W].
            # Unlike plain squeeze(), this preserves N even when there is one detection.
            result["masks"] = result["masks"].squeeze(1)
        return result
