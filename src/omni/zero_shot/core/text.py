"""Frozen SigLIP 2 text banks for open-vocabulary prompt matching.

A bank is derived from the recipe and the ordered class list, never from image
data, so it can be rebuilt identically at evaluation time from its provenance.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from omni.core.storage import atomic_torch
from omni.models.prompts import SIGLIP_DIM, SIGLIP_MODEL, PromptSupport, encode_siglip_text

#: Default prompt ensemble for open-vocabulary detection text banks.
DEFAULT_TEMPLATES: tuple[str, ...] = (
    "a photo of a {class}",
    "a cropped photo of a {class}",
    "a close-up photo of a {class}",
    "a detailed photo of a {class}",
    "a {class} in the scene",
    "a photo of a small {class}",
    "a photo of a large {class}",
    "a clear photo of a {class}",
    "a photo of the {class} in the wild",
)


@dataclass(frozen=True)
class TextBank:
    """Ordered class names and their L2-normalized SigLIP 2 embeddings.

    ``names`` index the prompt outputs, not COCO ids. Newly built banks hash
    their ordered names, rendered prompts, provenance and resulting embeddings.
    Older saved banks retain their original digest when loaded. ``template_embeddings``
    optionally keeps the per-template class vectors before averaging so the prompt
    head can learn a folded template mix without storing extra runtime branches.
    """

    names: tuple[str, ...]
    embeddings: Tensor
    template: str
    model: str
    sha256: str
    dim: int = SIGLIP_DIM
    templates: tuple[str, ...] = ()
    template_embeddings: Tensor | None = None

    def __post_init__(self) -> None:
        """Reject banks whose names, shape or dtype cannot score prompts."""
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Bank names must be nonempty and unique.")
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(self.names):
            raise ValueError("Bank embeddings must be [classes, dim] in name order.")
        if self.embeddings.shape[1] != self.dim or self.embeddings.dtype != torch.float32:
            raise ValueError("Bank embeddings must be float32 with the declared dim.")
        if self.template_embeddings is not None:
            if (
                self.template_embeddings.ndim != 3
                or self.template_embeddings.shape[0] != len(self.names)
                or self.template_embeddings.shape[2] != self.dim
                or self.template_embeddings.dtype != torch.float32
            ):
                raise ValueError("Template embeddings must be float32 [classes, templates, dim].")
            if self.templates and self.template_embeddings.shape[1] != len(self.templates):
                raise ValueError("Template embeddings must match the declared template count.")

    def support(self, model: Any) -> PromptSupport:
        """Wrap this bank as cached text support for a prompt-enabled model."""
        return PromptSupport(
            labels=self.names,
            embeddings=self.embeddings.detach().cpu(),
            space="siglip2",
            feature_key=model.feature_key,
            source=SIGLIP_MODEL,
            template_embeddings=(
                self.template_embeddings.detach().cpu() if self.template_embeddings is not None else None
            ),
            templates=self.templates,
        )


def build_text_bank(
    names: Sequence[str],
    template: str = "a photo of a {class}",
    *,
    synonyms: Mapping[str, str] | None = None,
    templates: Sequence[str] | None = None,
    device: str | torch.device = "cpu",
) -> TextBank:
    """Encode one averaged, re-normalized SigLIP 2 vector per class.

    ``synonyms`` maps a display name to its canonical class; every display name
    is rendered as an extra prompt for that class. When ``templates`` is given it
    replaces the single ``template`` and the normalized per-template vectors are
    averaged before the final re-normalization.
    """
    classes = tuple(names)
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("Class names must be nonempty and unique.")
    rendered = tuple(templates) if templates else (template,)
    if not rendered or any("{class}" not in value for value in rendered):
        raise ValueError("Templates must contain a {class} placeholder.")
    mapping = dict(synonyms or {})
    prompts: list[str] = []
    spans: list[tuple[int, int]] = []
    for name in classes:
        displays = [display for display, canonical in mapping.items() if canonical == name]
        phrases = tuple(dict.fromkeys((name, *displays)))
        start = len(prompts)
        prompts.extend(value.format(**{"class": phrase}).lower() for phrase in phrases for value in rendered)
        spans.append((start, len(prompts)))
    vectors = F.normalize(encode_siglip_text(tuple(prompts)).float(), dim=-1)
    per_template: list[Tensor] = []
    for start, stop in spans:
        phrase_count = (stop - start) // len(rendered)
        grouped = vectors[start:stop].reshape(phrase_count, len(rendered), SIGLIP_DIM).mean(dim=0)
        per_template.append(grouped)
    template_embeddings = torch.stack(per_template)
    pooled = torch.stack([F.normalize(item.mean(dim=0), dim=-1) for item in per_template])
    if pooled.shape[-1] != SIGLIP_DIM:
        raise ValueError("Text bank width must match the region adapter.")
    return TextBank(
        names=classes,
        embeddings=pooled.to(device),
        template=template,
        model=SIGLIP_MODEL,
        sha256=_bank_digest(
            SIGLIP_MODEL, template, rendered, classes, prompts, spans, pooled, template_embeddings
        ),
        dim=SIGLIP_DIM,
        templates=rendered,
        template_embeddings=template_embeddings.to(device),
    )


def save_text_bank(bank: TextBank, path: Path) -> None:
    """Write a bank and its provenance atomically to one Torch file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch(
        target,
        {
            "schema": 1,
            "kind": "omni-text-bank",
            "names": list(bank.names),
            "embeddings": bank.embeddings.detach().cpu(),
            "template": bank.template,
            "model": bank.model,
            "sha256": bank.sha256,
            "dim": bank.dim,
            "templates": list(bank.templates),
            "template_embeddings": (
                bank.template_embeddings.detach().cpu() if bank.template_embeddings is not None else None
            ),
        },
    )


def load_text_bank(path: Path) -> TextBank:
    """Load a bank, strictly rejecting a foreign schema, kind or shape."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Text bank file must contain a mapping.")
    if payload.get("schema") != 1 or payload.get("kind") != "omni-text-bank":
        raise ValueError("Expected an Omni schema-1 text bank.")
    embeddings = payload.get("embeddings")
    if not isinstance(embeddings, Tensor):
        raise ValueError("Text bank embeddings must be a tensor.")
    template_embeddings = payload.get("template_embeddings")
    if template_embeddings is not None and not isinstance(template_embeddings, Tensor):
        raise ValueError("Text bank template embeddings must be a tensor when present.")
    raw_templates = payload.get("templates", [])
    templates = tuple(str(value) for value in raw_templates) if isinstance(raw_templates, list) else ()
    return TextBank(
        names=tuple(str(name) for name in payload["names"]),
        embeddings=embeddings.float(),
        template=str(payload["template"]),
        model=str(payload["model"]),
        sha256=str(payload["sha256"]),
        dim=int(payload["dim"]),
        templates=templates,
        template_embeddings=template_embeddings.float() if template_embeddings is not None else None,
    )


def _bank_digest(
    model: str,
    template: str,
    templates: Sequence[str],
    names: Sequence[str],
    prompts: Sequence[str],
    spans: Sequence[tuple[int, int]],
    embeddings: Tensor,
    template_embeddings: Tensor,
) -> str:
    """Hash ordered prompt provenance and the resulting float32 embeddings.

    Args:
        model: Text encoder identifier.
        template: Template recorded in the bank.
        templates: Templates actually used to render prompts.
        names: Class names in embedding order.
        prompts: Rendered prompts in encoding order.
        spans: Prompt ranges pooled for each class.
        embeddings: Pooled class vectors in name order.
        template_embeddings: Per-template class vectors before averaging.

    Returns:
        SHA-256 digest of the provenance and tensor bytes.
    """
    payload = {
        "model": model,
        "template": template,
        "templates": list(templates),
        "names": list(names),
        "prompts": list(prompts),
        "spans": list(spans),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    digest.update(embeddings.detach().cpu().contiguous().numpy().tobytes())
    digest.update(template_embeddings.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()
