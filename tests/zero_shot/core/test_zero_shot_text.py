"""Synthetic text banks: support wrapping, provenance and strict round-trip."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F  # noqa: N812

from omni.models.prompts import SIGLIP_MODEL
from omni.zero_shot.core.text import (
    DEFAULT_TEMPLATES,
    TextBank,
    build_text_bank,
    load_text_bank,
    save_text_bank,
)


class _StubModel:
    """Stand-in exposing only the public feature key."""

    def __init__(self, feature_key: str) -> None:
        self.feature_key = feature_key

    @property
    def _feature_key(self) -> str:
        raise AssertionError("support must read the public feature_key")


def _encode_prompts(prompts: tuple[str, ...]) -> torch.Tensor:
    """Produce deterministic, prompt-dependent vectors without downloading a model."""
    return torch.stack([
        torch.randn(768, generator=torch.Generator().manual_seed(sum(map(ord, prompt))))
        for prompt in prompts
    ])


@pytest.fixture
def bank() -> TextBank:
    """Return a three-class bank with unit-norm random embeddings."""
    torch.manual_seed(0)
    return TextBank(
        names=("cat", "dog", "bird"),
        embeddings=F.normalize(torch.randn(3, 768), dim=-1),
        template="a photo of a {class}",
        model=SIGLIP_MODEL,
        sha256="a" * 64,
    )


def test_support_exposes_labels_space_and_public_key(bank: TextBank) -> None:
    support = bank.support(_StubModel("seg-nano:312:deadbeef"))
    assert support.labels == ("cat", "dog", "bird")
    assert support.space == "siglip2"
    assert support.feature_key == "seg-nano:312:deadbeef"
    assert support.source == SIGLIP_MODEL
    assert support.embeddings.device.type == "cpu"
    torch.testing.assert_close(support.embeddings, bank.embeddings)


def test_save_load_round_trips_provenance(bank: TextBank, tmp_path: Path) -> None:
    path = tmp_path / "text_bank.pt"
    save_text_bank(bank, path)
    loaded = load_text_bank(path)
    assert loaded.names == bank.names
    assert loaded.template == bank.template
    assert loaded.model == bank.model
    assert loaded.sha256 == bank.sha256
    assert loaded.dim == bank.dim
    assert loaded.templates == bank.templates
    assert loaded.template_embeddings is None
    assert bank.template_embeddings is None
    torch.testing.assert_close(loaded.embeddings, bank.embeddings)


def test_bank_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError):
        TextBank(
            names=("cat", "dog"),
            embeddings=torch.zeros(3, 768),
            template="a photo of a {class}",
            model=SIGLIP_MODEL,
            sha256="b" * 64,
        )


def test_build_rejects_bad_recipe_before_encoding() -> None:
    with pytest.raises(ValueError):
        build_text_bank(("cat",), "no placeholder")
    with pytest.raises(ValueError):
        build_text_bank(("cat", "cat"))


def test_digest_tracks_order_synonyms_and_embeddings() -> None:
    with patch("omni.zero_shot.core.text.encode_siglip_text", side_effect=_encode_prompts):
        original = build_text_bank(("cat", "dog"))
        repeated = build_text_bank(("cat", "dog"))
        reordered = build_text_bank(("dog", "cat"))
        synonym = build_text_bank(("cat", "dog"), synonyms={"kitten": "cat"})
    with patch(
        "omni.zero_shot.core.text.encode_siglip_text", side_effect=lambda prompts: -_encode_prompts(prompts)
    ):
        changed_vectors = build_text_bank(("cat", "dog"))
    assert original.sha256 == repeated.sha256
    assert len({original.sha256, reordered.sha256, synonym.sha256, changed_vectors.sha256}) == 4


def test_build_lowercases_prompts_and_supports_multi_template_ensemble() -> None:
    captured: list[tuple[str, ...]] = []

    def record(prompts: tuple[str, ...]) -> torch.Tensor:
        captured.append(prompts)
        return _encode_prompts(prompts)

    with patch("omni.zero_shot.core.text.encode_siglip_text", side_effect=record):
        bank = build_text_bank(("Traffic Light",), templates=DEFAULT_TEMPLATES)
    assert len(captured) == 1
    assert len(captured[0]) == len(DEFAULT_TEMPLATES)
    assert all(prompt == prompt.lower() for prompt in captured[0])
    assert float(bank.embeddings[0].norm()) == pytest.approx(1.0, abs=5e-6)
    assert bank.templates == DEFAULT_TEMPLATES
    assert bank.template_embeddings is not None
    assert bank.template_embeddings.shape == (1, len(DEFAULT_TEMPLATES), 768)
    folded = F.normalize(bank.template_embeddings[0].mean(dim=0), dim=-1)
    torch.testing.assert_close(folded, bank.embeddings[0])


def test_template_embeddings_round_trip_and_support(tmp_path: Path) -> None:
    with patch("omni.zero_shot.core.text.encode_siglip_text", side_effect=_encode_prompts):
        bank = build_text_bank(("cat", "dog"), templates=DEFAULT_TEMPLATES)
    path = tmp_path / "templated.pt"
    save_text_bank(bank, path)
    loaded = load_text_bank(path)
    assert loaded.templates == DEFAULT_TEMPLATES
    assert loaded.template_embeddings is not None
    torch.testing.assert_close(loaded.template_embeddings, bank.template_embeddings)
    support = loaded.support(_StubModel("seg-nano:312:deadbeef"))
    assert support.templates == DEFAULT_TEMPLATES
    assert support.template_embeddings is not None
    torch.testing.assert_close(support.template_embeddings, bank.template_embeddings.cpu())
    assert not support.prepared
