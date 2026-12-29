"""Export tensor inference path groups to TorchScript and ONNX."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import MethodType
from typing import Any, cast

import torch
from rfdetr.models.backbone.dinov2 import DinoV2
from rfdetr.models.heads.segmentation import DepthwiseConvBlock
from torch.nn import functional as functional

from omni.core.storage import atomic_json, sha256
from omni.inference.wrappers import (
    artifact_stem,
    build_path_module,
    make_inputs,
    normalize_groups,
    resolve_dtype,
    wrapper_input_names,
)
from omni.models.rfdetr import OmniRFDETR, tensor_path_names

#: Serialized export formats supported by :func:`export_paths`.
EXPORT_FORMATS: tuple[str, ...] = ("torchscript", "onnx")
MANIFEST_KIND = "omni-inference-manifest"


def artifact_path(
    out_dir: Path,
    paths: Sequence[str],
    fmt: str,
    batch_size: int | str,
    *,
    dtype: str = "fp32",
) -> Path:
    """Return the deterministic artifact path for a path group, format, dtype and batch mode.

    Args:
        out_dir: Export directory.
        paths: Path group, e.g. ``("depth", "prompt_det")``.
        fmt: ``torchscript`` or ``onnx``.
        batch_size: Static integer batch size or ``"dynamic"``.
        dtype: Precision name (``fp32``, ``fp16`` or ``bf16``).

    Returns:
        Artifact path under ``out_dir``.

    Raises:
        ValueError: If the format, dtype or batch label is invalid.
    """
    if fmt not in EXPORT_FORMATS:
        raise ValueError(f"Unsupported export format {fmt!r}; choose from {EXPORT_FORMATS}.")
    dtype_name, _ = resolve_dtype(dtype)
    if isinstance(batch_size, bool) or (
        batch_size != "dynamic" and (not isinstance(batch_size, int) or batch_size < 1)
    ):
        raise ValueError("batch_size must be a positive integer or 'dynamic'.")
    label = "dynamic" if batch_size == "dynamic" else f"b{batch_size}"
    dtype_suffix = "" if dtype_name == "fp32" else f"_{dtype_name}"
    extension = ".pt" if fmt == "torchscript" else ".onnx"
    return Path(out_dir) / f"{artifact_stem(paths)}{dtype_suffix}_{label}{extension}"


def export_paths(
    model: OmniRFDETR,
    out_dir: Path,
    *,
    groups: Sequence[Sequence[str] | str] = (("depth",), ("zsd",)),
    formats: Sequence[str] = EXPORT_FORMATS,
    batch_sizes: Sequence[int] = (1,),
    dynamic_batch: bool = False,
    num_classes: int = 1203,
    opset: int = 17,
    dtype: str = "fp32",
) -> list[dict[str, Any]]:
    """Export one or more path groups to TorchScript and/or ONNX artifacts.

    Serialization runs on CPU for portable fp32 ONNX artifacts (or the model
    device for TorchScript and reduced-precision ONNX) and restores the model's
    original device and dtype afterward. Prompt vocabulary width is fixed to
    ``num_classes``; batch and spatial shapes follow the static size or
    dynamic-batch mode.

    Args:
        model: Combined or single-head eval-mode ``OmniRFDETR``.
        out_dir: Directory that receives artifacts and ``export_manifest.json``.
        groups: Path groups; each inner sequence becomes one combined graph.
        formats: Subset of :data:`EXPORT_FORMATS`.
        batch_sizes: Static batch sizes to export.
        dynamic_batch: Also export one dynamic-batch artifact per group.
        num_classes: Prompt vocabulary width used for tracing.
        opset: ONNX opset version.
        dtype: Export precision (``fp32``, ``fp16`` or ``bf16``).

    Returns:
        Manifest entry dictionaries for the artifacts written.

    Raises:
        ValueError: If arguments are invalid or no export mode is requested.
    """
    normalized_groups = normalize_groups(groups)
    chosen_formats = tuple(dict.fromkeys(formats))
    if not chosen_formats or any(fmt not in EXPORT_FORMATS for fmt in chosen_formats):
        raise ValueError(f"Formats must be a nonempty subset of {EXPORT_FORMATS}.")
    sizes = tuple(dict.fromkeys(int(size) for size in batch_sizes))
    if any(size < 1 for size in sizes):
        raise ValueError("batch_sizes must be positive integers.")
    if not sizes and not dynamic_batch:
        raise ValueError("Provide at least one static batch size or dynamic_batch=True.")
    if num_classes < 1 or opset < 1:
        raise ValueError("num_classes and opset must be positive.")
    dtype_name, target_dtype = resolve_dtype(dtype)
    output_dir = Path(out_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    first_param = next(model.parameters())
    original_device = first_param.device
    original_dtype = first_param.dtype
    model.eval()
    depth_resolution = int(getattr(model, "depth_resolution", int(model.config.resolution)))
    _prepare_backbones(model, int(model.config.resolution), depth_resolution)
    manifest_path = output_dir / "export_manifest.json"
    manifest = _read_manifest(manifest_path, model)
    with _export_safe_segmentation(model):
        try:
            entries = _export_groups(
                model,
                output_dir,
                normalized_groups,
                chosen_formats,
                original_device=original_device,
                sizes=sizes,
                dynamic_batch=dynamic_batch,
                num_classes=num_classes,
                opset=opset,
                dtype_name=dtype_name,
                target_dtype=target_dtype,
            )
        finally:
            model.to(device=original_device, dtype=original_dtype)
    manifest["model"] = {
        "variant": model.variant,
        "resolution": int(model.config.resolution),
        "depth_resolution": depth_resolution,
        "prompt_logit_scale": model.prompt_logit_scale,
        "prompt_logit_bias": model.prompt_logit_bias,
    }
    manifest["entries"] = _merge_entries(manifest.get("entries", []), entries)
    atomic_json(manifest_path, manifest, sort_keys=True, allow_nan=False)
    return entries


def _export_groups(
    model: OmniRFDETR,
    output_dir: Path,
    normalized_groups: tuple[tuple[str, ...], ...],
    chosen_formats: tuple[str, ...],
    *,
    original_device: torch.device,
    sizes: tuple[int, ...],
    dynamic_batch: bool,
    num_classes: int,
    opset: int,
    dtype_name: str,
    target_dtype: torch.dtype,
) -> list[dict[str, Any]]:
    """Trace/export every path group and batch mode into manifest entries."""
    entries: list[dict[str, Any]] = []
    for fmt in chosen_formats:
        if fmt == "torchscript":
            format_device = original_device
            export_dtype = target_dtype
        else:
            format_device = torch.device("cpu")
            export_dtype = torch.float32
        model.to(device=format_device, dtype=export_dtype)
        for paths in normalized_groups:
            wrapper = build_path_module(model, paths).to(device=format_device, dtype=export_dtype).eval()
            input_names = wrapper_input_names(paths)
            output_names = tensor_path_names(paths)
            modes: list[int | str] = list(sizes)
            if dynamic_batch:
                modes.append("dynamic")
            for mode in modes:
                example_batch = 2 if mode == "dynamic" else int(mode)
                inputs = make_inputs(
                    paths,
                    batch_size=example_batch,
                    resolution=int(model.config.resolution),
                    num_classes=num_classes,
                    device=format_device,
                    dtype=export_dtype,
                )
                path = artifact_path(output_dir, paths, fmt, mode, dtype=dtype_name)
                if path.exists():
                    path.unlink()
                if fmt == "torchscript":
                    traced = torch.jit.trace(wrapper, inputs, check_trace=False)  # type: ignore[no-untyped-call]
                    torch.jit.save(traced, str(path))
                else:
                    axes = _dynamic_axes(input_names, output_names) if mode == "dynamic" else None
                    torch.onnx.export(
                        wrapper,
                        inputs,
                        str(path),
                        input_names=list(input_names),
                        output_names=list(output_names),
                        dynamic_axes=axes,
                        opset_version=opset,
                        do_constant_folding=True,
                        dynamo=False,
                    )
                    _infer_onnx_shapes(path)
                    if target_dtype != torch.float32:
                        _convert_onnx_mixed_fp16(path)
                entry = {
                    "paths": list(paths),
                    "format": fmt,
                    "dtype": dtype_name,
                    "batch_size": mode,
                    "file": path.relative_to(output_dir).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "resolution": int(model.config.resolution),
                    "input_names": list(input_names),
                    "output_names": list(output_names),
                    "example_batch_size": example_batch,
                    "example_num_classes": num_classes,
                    "opset": opset if fmt == "onnx" else None,
                    "device": str(format_device),
                }
                entries.append(entry)
    return entries


def _infer_onnx_shapes(path: Path) -> None:
    """Populate static tensor shapes in an exported ONNX graph when onnx is available."""
    try:
        from onnx import shape_inference
    except ImportError:
        return
    shape_inference.infer_shapes_path(str(path), str(path))


def _convert_onnx_mixed_fp16(path: Path) -> None:
    """Convert an exported fp32 ONNX graph to mixed fp16 while keeping fp32 I/O."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model_proto = onnx.load(str(path))
    converted = convert_float_to_float16(model_proto, keep_io_types=True)
    onnx.save(converted, str(path))


def _prepare_backbones(model: OmniRFDETR, resolution: int, depth_resolution: int | None = None) -> None:
    """Freeze DINOv2 position encodings at the export grids to avoid bicubic AA ops."""
    other = depth_resolution if depth_resolution is not None and depth_resolution != resolution else None
    for module in model.modules():
        if not isinstance(module, DinoV2):
            continue
        if other is None:
            module.shape = (resolution, resolution)
            module.export()
        else:
            _freeze_two_grid_backbone(module, resolution, other)


def _freeze_two_grid_backbone(module: Any, resolution: int, depth_resolution: int) -> None:
    """Install static position tables for a backbone used at two input sizes."""
    embeddings = module.encoder.embeddings
    source = embeddings.position_embeddings.detach()
    patch_size = int(module.encoder.config.patch_size)
    names: dict[int, str] = {}
    for size in (resolution, depth_resolution):
        name = f"_export_pos_{size}"
        table = _resized_position_embeddings(source, patch_size, size)
        embeddings.register_buffer(name, table, persistent=False)
        names[size] = name
    old = embeddings.interpolate_pos_encoding

    def interpolate(
        self_mod: Any, tokens: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        """Return the precomputed table for either export grid, else interpolate."""
        key = (int(height), int(width))
        for size, name in names.items():
            if key == (size, size):
                result: torch.Tensor = getattr(self_mod, name)
                return result
        return cast(torch.Tensor, old(tokens, height, width))

    embeddings.interpolate_pos_encoding = MethodType(interpolate, embeddings)
    module.__dict__["_export"] = True
    module.shape = (resolution, resolution)


def _resized_position_embeddings(
    position_embeddings: torch.Tensor, patch_size: int, size: int
) -> torch.Tensor:
    """Bicubically resize one DINOv2 position table to a square input size."""
    grid = int(math.isqrt(position_embeddings.shape[1] - 1))
    target = size // patch_size
    if grid * grid == position_embeddings.shape[1] - 1 and grid == target:
        return position_embeddings
    dim = position_embeddings.shape[-1]
    class_position = position_embeddings[:, 0]
    patch_position = position_embeddings[:, 1:].reshape(1, grid, grid, dim).permute(0, 3, 1, 2)
    resized = functional.interpolate(
        patch_position.float(),
        size=(target, target),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).to(position_embeddings.dtype)
    resized = resized.permute(0, 2, 3, 1).reshape(1, target * target, dim)
    return torch.cat((class_position.unsqueeze(0), resized), dim=1)


@contextmanager
def _export_safe_segmentation(model: OmniRFDETR) -> Iterator[None]:
    """Temporarily use plain conv2d for custom-autograd mask depthwise blocks."""
    missing = object()
    patched: list[tuple[DepthwiseConvBlock, object]] = []
    for module in model.modules():
        if isinstance(module, DepthwiseConvBlock):
            original = module.__dict__.get("_depthwise_conv", missing)
            patched.append((module, original))
            setattr(module, "_depthwise_conv", MethodType(_traceable_depthwise_conv, module))  # noqa: B010
    try:
        yield
    finally:
        for module, original in patched:
            if original is missing:
                delattr(module, "_depthwise_conv")
            else:
                setattr(module, "_depthwise_conv", original)  # noqa: B010


def _traceable_depthwise_conv(block: DepthwiseConvBlock, x: torch.Tensor) -> torch.Tensor:
    """Run the mask block depthwise convolution as a traceable functional conv2d."""
    conv = block.dwconv
    return functional.conv2d(x, conv.weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)


def _dynamic_axes(input_names: Sequence[str], output_names: Sequence[str]) -> dict[str, dict[int, str]]:
    """Return ONNX dynamic-axis maps for batch and prompt class dimensions."""
    axes: dict[str, dict[int, str]] = {}
    for name in input_names:
        if name == "images":
            axes[name] = {0: "batch"}
        elif name == "prototypes":
            axes[name] = {0: "classes"}
    for name in output_names:
        axes[name] = {0: "batch"}
        if name == "prompt_scores":
            axes[name][2] = "classes"
    return axes


def _read_manifest(path: Path, model: OmniRFDETR) -> dict[str, Any]:
    """Load an existing export manifest or create a fresh one."""
    if path.is_file():
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            payload = None
        if (
            isinstance(payload, dict)
            and payload.get("schema") == 1
            and payload.get("kind") == MANIFEST_KIND
            and isinstance(payload.get("entries"), list)
        ):
            return payload
    return {
        "schema": 1,
        "kind": MANIFEST_KIND,
        "model": {
            "variant": model.variant,
            "resolution": int(model.config.resolution),
            "prompt_logit_scale": model.prompt_logit_scale,
            "prompt_logit_bias": model.prompt_logit_bias,
        },
        "entries": [],
    }


def _merge_entries(existing: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace matching path/format/batch/dtype entries and sort deterministically."""
    merged: dict[tuple[tuple[str, ...], str, str, str], dict[str, Any]] = {}
    for entry in [*existing, *new]:
        key = (
            tuple(entry.get("paths", ())),
            str(entry.get("format")),
            str(entry.get("batch_size")),
            str(entry.get("dtype", "fp32")),
        )
        merged[key] = entry
    return [merged[key] for key in sorted(merged)]
