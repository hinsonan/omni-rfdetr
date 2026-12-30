"""Model and teacher predictor loading for held-out depth evaluation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from omni.core.runtime import resolve_device_precision, runtime_metadata
from omni.core.storage import sha256
from omni.data.depth.teacher import Teacher, prepare_image
from omni.depth.core.checkpoint import load_depth_head
from omni.depth.core.metrics import EvaluationError
from omni.depth.eval.config import EvalConfig
from omni.depth.eval.io import asset_for_role

#: ``predict(image_path, row)`` returns an HxW float inverse-depth array.
Predictor = Callable[[Path, dict[str, Any]], Any]


def load_predictor(config: EvalConfig) -> tuple[Predictor, dict[str, Any]]:
    import torch

    device, precision = resolve_device_precision(config.device, config.precision, purpose="depth evaluation")
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    runtime = runtime_metadata(device, precision, config.seed, config.cpu_threads)
    if config.model == "omni":
        return _load_omni(config, device, precision, runtime)
    return _load_da3(config, device, precision, runtime)


def _autocast_dtype(precision: str) -> Any:
    """Autocast dtype for a resolved precision; ``None`` means full fp32."""
    import torch

    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return None


def _load_omni(
    config: EvalConfig, device: Any, precision: str, runtime: dict[str, Any]
) -> tuple[Predictor, dict[str, Any]]:
    """Build the Omni predictor and the provenance recorded for it.

    The head comes from ``--checkpoint`` when given, otherwise the transferred
    or random head is used and marked untrained; the model is frozen for inference.

    Args:
        config: Resolved evaluation config.
        device: Resolved torch device.
        precision: Resolved precision name; selects the autocast dtype.
        runtime: Runtime metadata merged into the returned provenance.

    Returns:
        The predictor returning native-resolution inverse depth.
        Provenance for ``run.json``, including base and depth-head fingerprints.

    Raises:
        ValueError: If the loaded model exposes no depth head.
    """
    import torch

    from omni.core.runtime import fingerprint
    from omni.depth.core.checkpoint import depth_head_architecture
    from omni.models.rfdetr import OmniRFDETR

    dtype = _autocast_dtype(precision)
    adapters, attention = config.depth_adapters, config.depth_attention
    head_options: dict[str, Any] = {}
    if config.checkpoint:
        # The stored tensors describe the head better than a flag does: an adapter
        # checkpoint cannot load into a plain head, and vice versa.
        stored = depth_head_architecture(config.checkpoint)
        if (config.depth_adapters or config.depth_attention) and (
            stored["adapters"] != adapters or stored["attention_blocks"] != attention
        ):
            raise ValueError(
                f"{config.checkpoint} holds adapters={stored['adapters']} "
                f"attention_blocks={stored['attention_blocks']}, but --depth-adapters/--depth-attention "
                "ask for another layout; drop the flags to follow the checkpoint."
            )
        adapters, attention = bool(stored["adapters"]), int(stored["attention_blocks"])
        stored_encoders = stored.get("encoder_adapters")
        encoder_options: dict[str, Any] = {"depth_encoder_adapters": stored_encoders is not None}
        if isinstance(stored_encoders, dict):
            layers = stored_encoders.get("layers")
            encoder_options.update(
                {
                    "depth_encoder_lora_rank": int(stored_encoders.get("lora_rank", 16)),
                    "depth_encoder_adapter_rank": int(stored_encoders.get("adapter_rank", 32)),
                    "depth_encoder_residual_adapters": bool(stored_encoders.get("residual_adapters", True)),
                    "depth_encoder_layers": [int(index) for index in layers] if layers is not None else None,
                }
            )
        head_options = {
            "depth_rgb_refiner": bool(stored.get("rgb_refiner", True)),
            "depth_rgb_pyramid": int(stored.get("rgb_pyramid_levels", 4)),
            "depth_attention_dim": (
                int(stored["attention_dim"])
                if attention > 0 and int(stored.get("attention_dim", 0)) > 0
                else None
            ),
            "depth_attention_rope": bool(stored.get("attention_use_rope", True)),
            "depth_cross_stage": bool(stored.get("cross_stage", True)),
            "depth_film": bool(stored.get("film", True)),
            **encoder_options,
        }
    model = OmniRFDETR(
        config.variant,
        weights=config.base_weights,
        device=device,
        depth=True,
        depth_pretrained=not (config.random_head or config.checkpoint),
        depth_adapters=adapters,
        depth_attention=attention,
        **head_options,
    )
    metadata: dict[str, Any] = (
        load_depth_head(model, config.checkpoint, allow_untrained=config.allow_untrained)
        if config.checkpoint
        else {
            "training_status": "untrained",
            "initialization": "random" if config.random_head else "transferred DA-V2 Small",
            "base_fingerprint": fingerprint(model.base),
        }
    )
    model.eval().requires_grad_(False)
    if model.depth_head is None:
        raise ValueError("Model has no depth head.")
    metadata.update(
        {
            "model": "omni",
            "variant": model.variant,
            "runtime": runtime,
            "depth_head_fingerprint": fingerprint(model.depth_head),
            "depth_head_architecture": model.depth_head.architecture,
            # ``depth/eval/predictors.py`` -> ``eval`` -> ``depth`` -> ``omni``.
            "model_source_sha256": sha256(Path(__file__).parents[2] / "models" / "rfdetr.py"),
            "input_resolution": model.config.resolution,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "preprocessing": "RF-DETR native square tensor resize antialias=False, checkpoint normalization",
        }
    )

    def predict(image_path: Path, row: dict[str, Any]) -> Any:
        with torch.inference_mode(), torch.autocast(device.type, dtype=dtype, enabled=precision != "fp32"):
            return model.predict(image_path, tasks=("depth",))["depth"].float().numpy()

    return predict, metadata


def _load_da3(
    config: EvalConfig, device: Any, precision: str, runtime: dict[str, Any]
) -> tuple[Predictor, dict[str, Any]]:
    """Build the DA3 teacher predictor and the provenance recorded for it.

    The teacher predicts raw monocular depth, so its reciprocal is resized back
    to native resolution and returned as inverse depth; no sky masking is applied.

    Args:
        config: Resolved evaluation config; ``process_res`` sets the resize.
        device: Resolved torch device.
        precision: Resolved precision name; selects the autocast dtype.
        runtime: Runtime metadata merged into the returned provenance.

    Returns:
        The predictor returning native-resolution inverse depth.
        Provenance for ``run.json``, including the teacher's own record.

    Raises:
        EvaluationError: From the returned predictor if a raw depth map is not
            finite and positive everywhere.
    """
    import torch
    from torch.nn import functional as functional

    dtype = _autocast_dtype(precision)
    teacher = Teacher(device, precision)
    # Evaluation FP32 really disables TF32; mixed precision records the teacher's choice.
    metadata = {
        "model": "da3",
        "teacher": teacher.provenance,
        "runtime": runtime,
        "process_res": config.process_res,
        "preprocessing": "pinned DA3 full-FoV upper-bound resize, no crop",
        "prediction": "raw monocular depth reciprocal; NO sky masking/filling; resize inverse to native",
    }
    root = config.root.expanduser().resolve()

    def predict(image_path: Path, row: dict[str, Any]) -> Any:
        prepared = prepare_image(asset_for_role(row, "rgb"), root, config.process_res)
        images = prepared.tensor[None].to(device)
        with torch.inference_mode():
            with torch.autocast(device.type, dtype=dtype, enabled=precision != "fp32"):
                features, _ = teacher.model.backbone(images[:, None], export_feat_layers=[], ref_view_strategy="first")
            raw = teacher.model.head(
                [(feature[0].float(),) for feature in features],
                images.shape[-2],
                images.shape[-1],
                patch_start_idx=0,
            )["depth"][0, 0].float()
            if not bool(torch.isfinite(raw).all()) or bool((raw <= 0).any()):
                raise EvaluationError(
                    "invalid_teacher_prediction", "DA3 raw depth must be finite and positive everywhere."
                )
            return (
                functional.interpolate(
                    raw.reciprocal()[None, None],
                    size=(prepared.original_wh[1], prepared.original_wh[0]),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                .cpu()
                .numpy()
            )

    return predict, metadata
