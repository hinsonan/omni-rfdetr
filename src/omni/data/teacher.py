"""Pinned DA3MONO-LARGE teacher: preprocessing, inference and provenance."""

from __future__ import annotations

import importlib.metadata
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from omni.core.storage import safe_path, sha256

TEACHER = "depth-anything/DA3MONO-LARGE"
MODEL_REVISION = "f465978e618db8cc79c83b8bbf24964857db1875"
CODE_REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
INSTALL_SOURCE = f"git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@{CODE_REVISION}"


@dataclass
class PreparedImage:
    """One source image, complete field of view, and its teacher-normalized tensor."""

    row: dict[str, Any]
    tensor: Tensor
    original_wh: tuple[int, int]


def prepare_image(asset: dict[str, Any], root: Path, resolution: int) -> PreparedImage:
    """Match DA3 upper-bound resize/patch rounding, without batch-dependent crops."""
    import cv2

    path = safe_path(root, asset["path"])
    if sha256(path) != asset["sha256"]:
        raise ValueError(f"Source image changed: {path}")
    with Image.open(path) as original:
        # Keep the raw pixel orientation: published RGB assets and annotation
        # geometry are never EXIF-transposed, so rotating only the teacher would
        # misalign every label for images whose orientation tag is not 1.
        rgb = np.asarray(original.convert("RGB"))
        width, height = original.size
    scale = resolution / max(width, height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    snapped_w, snapped_h = ((new_w + 7) // 14) * 14, ((new_h + 7) // 14) * 14
    if min(snapped_w, snapped_h) < 14:
        raise ValueError(f"Image is too thin for a full-field-of-view teacher grid: {path}")
    if (snapped_w, snapped_h) != (width, height):
        upscale = snapped_w > width or snapped_h > height
        rgb = cv2.resize(rgb, (snapped_w, snapped_h), interpolation=cv2.INTER_CUBIC if upscale else cv2.INTER_AREA)
    normalized = rgb.astype(np.float32) / 255.0
    normalized -= np.array([0.485, 0.456, 0.406], np.float32)
    normalized /= np.array([0.229, 0.224, 0.225], np.float32)
    return PreparedImage(asset, torch.from_numpy(normalized.transpose(2, 0, 1).copy()), (width, height))


class Teacher:
    """Load only the pinned Apache-2.0 DA3 inference core, not app/export stacks."""

    def __init__(self, device: torch.device, precision: str) -> None:
        # Explicit fp32 is the accuracy/reference path. Keep TF32 convolution
        # acceleration for mixed-precision throughput, but never silently use it
        # when the caller requested full precision.
        torch.backends.cudnn.allow_tf32 = device.type == "cuda" and precision != "fp32"
        torch.backends.cuda.matmul.allow_tf32 = False
        create_object, omegaconf = _import_da3()
        files = download_teacher_files()
        self.model = _load_teacher_model(files, create_object, omegaconf, device)
        self.device, self.precision = device, precision
        self.provenance = _teacher_provenance(files, device)

    @torch.inference_mode()
    def predict(
        self, batch: list[PreparedImage], label_size: int, sky_threshold: float
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Independent images in B, one view each; raw DPT with sky invalidated.

        Do not call the high-level multi-view API: it crops mixed aspect ratios and
        fills sky using a batch-global quantile, both undesirable for cached labels.
        """
        images = torch.stack([item.tensor for item in batch])
        if self.device.type == "cuda":
            images = images.pin_memory()
        images = images.to(self.device, non_blocking=True)
        dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        with torch.autocast(self.device.type, dtype=dtype, enabled=self.precision != "fp32"):
            features, _ = self.model.backbone(images[:, None], export_feat_layers=[], ref_view_strategy="first")
        # Official DA3 runs its DPT in float32. Disable cuDNN TF32 around the head
        # so float32 convolutions stay full precision even under bf16/fp16 backbone runs.
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        try:
            output = self.model.head(
                [(feature[0].float(),) for feature in features], images.shape[-2], images.shape[-1], patch_start_idx=0
            )
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        depth, sky = output["depth"][:, 0].float(), output["sky"][:, 0].float()
        is_sky = torch.isfinite(sky) & (sky >= sky_threshold)
        valid = torch.isfinite(depth) & (depth > 1e-6) & torch.isfinite(sky) & (sky < sky_threshold)
        inverse = torch.where(valid, depth.reciprocal(), 0)
        downsampling = label_size < depth.shape[-2] or label_size < depth.shape[-1]
        weights = F.interpolate(
            valid[:, None].float(),
            (label_size, label_size),
            mode="bilinear",
            align_corners=False,
            antialias=downsampling,
        )
        inverse = F.interpolate(
            inverse[:, None],
            (label_size, label_size),
            mode="bilinear",
            align_corners=False,
            antialias=downsampling,
        )
        sky_weights = F.interpolate(
            is_sky[:, None].float(),
            (label_size, label_size),
            mode="bilinear",
            align_corners=False,
            antialias=downsampling,
        )
        # Weighted interpolation prevents invalid sky/numerical values from bleeding
        # into valid labels. Keep only fully supported interpolation neighborhoods.
        inverse = inverse / weights.clamp_min(1e-6)
        valid_out = (weights > 0.999) & torch.isfinite(inverse) & (inverse > 0)
        sky_out = sky_weights > 0.5
        return torch.where(valid_out, inverse, 0)[:, 0].cpu(), valid_out[:, 0].cpu(), sky_out[:, 0].cpu()


def _import_da3() -> tuple[Any, Any]:
    """Import the DA3 inference core after checking the installed source revision.

    Returns:
        A tuple of:
            create_object: Config factory from ``depth_anything_3.cfg``.
            omegaconf: The ``OmegaConf`` module used to build the config.

    Raises:
        ValueError: If DA3 is missing or was installed from another commit.
    """
    try:
        distribution = importlib.metadata.distribution("depth-anything-3")
        direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
        if direct_url.get("vcs_info", {}).get("commit_id") != CODE_REVISION:
            raise ValueError("The DA3 installation is not the tested pinned source revision.")
        from depth_anything_3.cfg import create_object
        from omegaconf import OmegaConf
    except (ImportError, ValueError) as error:
        raise ValueError(
            'Install minimal dependencies with `python -m pip install -e ".[pseudo]"`, then '
            f'`python -m pip install --no-deps "{INSTALL_SOURCE}"`. {error}'
        ) from error
    return create_object, OmegaConf


def download_teacher_files() -> dict[str, Path]:
    """Fetch the pinned teacher files and confirm the checkpoint is Apache-2.0.

    Returns:
        File name -> local path for the config, weights and model card.

    Raises:
        ValueError: If the pinned model card does not declare Apache-2.0.
    """
    from huggingface_hub import hf_hub_download

    files = {
        name: Path(hf_hub_download(TEACHER, name, revision=MODEL_REVISION))
        for name in ("config.json", "model.safetensors", "README.md")
    }
    if "license: apache-2.0" not in files["README.md"].read_text().lower():
        raise ValueError("Pinned teacher card does not declare Apache-2.0; refusing an unreviewed checkpoint.")
    return files


def _load_teacher_model(files: dict[str, Path], create_object: Any, omegaconf: Any, device: torch.device) -> Any:
    """Build the DA3MONO-LARGE model and load its pinned weights.

    Args:
        files: Downloaded teacher files, keyed by file name.
        create_object: DA3 config factory.
        omegaconf: Module used to materialize the config object.
        device: Device the model is moved to.

    Returns:
        The model in eval mode with gradients disabled.

    Raises:
        ValueError: If the checkpoint is not the monocular non-cross-view variant,
            or its state dict uses an unexpected namespace.
    """
    from safetensors.torch import load_file

    config = json.loads(files["config.json"].read_text())
    if config.get("model_name") != "da3mono-large" or config["config"]["net"]["alt_start"] != -1:
        raise ValueError("Expected the monocular, non-cross-view DA3MONO-LARGE checkpoint.")
    model: Any = create_object(omegaconf.create(config["config"]))
    weights = load_file(str(files["model.safetensors"]), device="cpu")
    if not weights or any(not key.startswith("model.") for key in weights):
        raise ValueError("Unexpected teacher state-dict namespace.")
    model.load_state_dict({key.removeprefix("model."): value for key, value in weights.items()}, strict=True)
    del weights
    return model.eval().requires_grad_(False).to(device)


def _teacher_provenance(files: dict[str, Path], device: torch.device) -> dict[str, Any]:
    """Record the exact teacher artifacts and runtime flags used for labels.

    Args:
        files: Downloaded teacher files whose digests and sizes are recorded.
        device: Device the model runs on; selects the reported GPU name.

    Returns:
        The provenance document stored with generated depth labels.
    """
    return {
        "model": TEACHER,
        "model_revision": MODEL_REVISION,
        "code_revision": CODE_REVISION,
        "license": "Apache-2.0",
        "license_source": f"https://huggingface.co/{TEACHER}/blob/{MODEL_REVISION}/README.md",
        "files": {name: {"sha256": sha256(path), "bytes": path.stat().st_size} for name, path in files.items()},
        "torch": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
    }
