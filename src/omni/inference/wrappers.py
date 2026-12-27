"""Tensor-only inference wrappers and path normalization for export and benchmarking."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from omni.models.prompts import SIGLIP_DIM
from omni.models.rfdetr import TENSOR_PATHS, OmniRFDETR

#: Friendly path aliases expanded to model tensor path names.
PATH_ALIASES: dict[str, str] = {"zsd": "prompt_det"}
#: Supported inference precision names mapped to PyTorch dtypes.
DTYPE_MAP: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}
#: Canonical precision names accepted by export and benchmark APIs.
DTYPES: tuple[str, ...] = tuple(DTYPE_MAP)


def resolve_dtype(dtype: str | torch.dtype) -> tuple[str, torch.dtype]:
    """Validate a precision name or torch dtype and return ``(name, torch_dtype)``."""
    if isinstance(dtype, torch.dtype):
        for name, value in DTYPE_MAP.items():
            if value == dtype:
                return name, value
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {DTYPES}.")
    normalized = str(dtype).strip().lower()
    if normalized not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {DTYPES}.")
    return normalized, DTYPE_MAP[normalized]


def normalize_paths(paths: Sequence[str] | str) -> tuple[str, ...]:
    """Expand aliases and ``all`` into canonical, deterministic tensor path names.

    Args:
        paths: One path name or a sequence of names; supports ``zsd`` and ``all``.

    Returns:
        Unique canonical paths in :data:`~omni.models.rfdetr.TENSOR_PATHS` order.

    Raises:
        ValueError: If the list is empty or contains an unknown path.
    """
    items = paths.replace(",", " ").split() if isinstance(paths, str) else list(paths)
    expanded: list[str] = []
    for item in items:
        name = str(item).strip().lower()
        if not name:
            continue
        if name == "all":
            expanded.extend(TENSOR_PATHS)
        else:
            expanded.append(PATH_ALIASES.get(name, name))
    unknown = sorted(set(expanded) - set(TENSOR_PATHS))
    if unknown:
        raise ValueError(f"Unknown inference paths: {tuple(unknown)}; choose from {(*TENSOR_PATHS, 'all', 'zsd')}.")
    result = tuple(name for name in TENSOR_PATHS if name in set(expanded))
    if not result:
        raise ValueError("At least one inference path is required.")
    return result


def normalize_groups(groups: Sequence[Sequence[str] | str]) -> tuple[tuple[str, ...], ...]:
    """Normalize one or more path groups into canonical tuples.

    Args:
        groups: Sequence of path name groups.

    Returns:
        Normalized path tuples without duplicate groups.

    Raises:
        ValueError: If no group is supplied.
    """
    if not groups:
        raise ValueError("At least one path group is required.")
    normalized = tuple(normalize_paths(group) for group in groups)
    return tuple(dict.fromkeys(normalized))


def is_prompt_group(paths: Sequence[str]) -> bool:
    """Return whether a canonical path group needs the prototypes input."""
    return bool(set(paths) & {"prompt_det", "prompt_seg"})


def wrapper_input_names(paths: Sequence[str]) -> tuple[str, ...]:
    """Return ONNX input names in positional order for one path group."""
    return ("images", "prototypes") if is_prompt_group(paths) else ("images",)


def artifact_stem(paths: Sequence[str]) -> str:
    """Return the deterministic filename stem for a normalized path group."""
    return "_".join(paths)


def validate_paths_for_model(model: OmniRFDETR, paths: Sequence[str]) -> None:
    """Reject paths whose heads are not attached to the model.

    Args:
        model: Combined or single-head ``OmniRFDETR`` instance.
        paths: Canonical path names.

    Raises:
        ValueError: If depth or prompt paths lack their trained heads.
    """
    if "depth" in paths and model.depth_head is None:
        raise ValueError("Depth path requested but the model has no depth head.")
    if is_prompt_group(paths) and model.prompt_head is None:
        raise ValueError("Prompt path requested but the model has no prompt head.")


class TensorPathsModule(nn.Module):
    """Traceable wrapper for image-only tensor paths (det, seg, depth)."""

    def __init__(self, model: OmniRFDETR, paths: Sequence[str]) -> None:
        super().__init__()
        self.paths = normalize_paths(paths)
        if is_prompt_group(self.paths):
            raise ValueError("Use PromptPathsModule for prompt paths.")
        validate_paths_for_model(model, self.paths)
        self.model = model

    def forward(self, images: Tensor) -> tuple[Tensor, ...]:
        """Return requested path outputs in deterministic order."""
        return self.model.tensor_forward(images, self.paths)


class PromptPathsModule(nn.Module):
    """Traceable wrapper for path groups that include prompt scoring."""

    def __init__(self, model: OmniRFDETR, paths: Sequence[str]) -> None:
        super().__init__()
        self.paths = normalize_paths(paths)
        if not is_prompt_group(self.paths):
            raise ValueError("Use TensorPathsModule for image-only paths.")
        validate_paths_for_model(model, self.paths)
        self.model = model

    def forward(self, images: Tensor, prototypes: Tensor) -> tuple[Tensor, ...]:
        """Return requested path outputs in deterministic order."""
        return self.model.tensor_forward(images, self.paths, prototypes)


def build_path_module(model: OmniRFDETR, paths: Sequence[str]) -> nn.Module:
    """Build the matching tensor-only wrapper for a normalized path group."""
    normalized = normalize_paths(paths)
    if is_prompt_group(normalized):
        return PromptPathsModule(model, normalized)
    return TensorPathsModule(model, normalized)


def make_inputs(
    paths: Sequence[str],
    *,
    batch_size: int,
    resolution: int,
    num_classes: int = 1203,
    device: str | torch.device = "cpu",
    dtype: str | torch.dtype = "fp32",
    seed: int = 0,
) -> tuple[Tensor, ...]:
    """Return deterministic normalized example inputs for one path group.

    Args:
        paths: Canonical path names.
        batch_size: Positive batch size for the generated images.
        resolution: Square input resolution.
        num_classes: Number of placeholder prompt class vectors.
        device: Device for the returned tensors.
        dtype: Tensor precision (``fp32``, ``fp16`` or ``bf16``).
        seed: Deterministic CPU RNG seed.

    Returns:
        ``(images,)`` or ``(images, prototypes)``.

    Raises:
        ValueError: If any size is not positive.
    """
    if batch_size < 1 or resolution < 1 or num_classes < 1:
        raise ValueError("batch_size, resolution and num_classes must be positive.")
    _, target_dtype = resolve_dtype(dtype)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    target = torch.device(device)
    images = torch.randn(batch_size, 3, resolution, resolution, generator=generator).to(
        device=target, dtype=target_dtype
    )
    if not is_prompt_group(normalize_paths(paths)):
        return (images,)
    prototypes = torch.randn(num_classes, SIGLIP_DIM, generator=generator)
    prototypes = torch.nn.functional.normalize(prototypes, dim=-1).to(device=target, dtype=target_dtype)
    return images, prototypes
