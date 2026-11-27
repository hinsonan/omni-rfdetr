"""Synthetic text banks: support wrapping, provenance and strict round-trip."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F  # noqa: N812

from omni.prompts import SIGLIP_MODEL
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


class TextBankTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        embeddings = F.normalize(torch.randn(3, 768), dim=-1)
        self.bank = TextBank(
            names=("cat", "dog", "bird"),
            embeddings=embeddings,
            template="a photo of a {class}",
            model=SIGLIP_MODEL,
            sha256="a" * 64,
        )

    def test_support_exposes_labels_space_and_public_key(self) -> None:
        support = self.bank.support(_StubModel("seg-nano:312:deadbeef"))
        self.assertEqual(support.labels, ("cat", "dog", "bird"))
        self.assertEqual(support.space, "siglip2")
        self.assertEqual(support.feature_key, "seg-nano:312:deadbeef")
        self.assertEqual(support.source, SIGLIP_MODEL)
        self.assertEqual(support.embeddings.device.type, "cpu")
        torch.testing.assert_close(support.embeddings, self.bank.embeddings)

    def test_save_load_round_trips_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "text_bank.pt"
            save_text_bank(self.bank, path)
            loaded = load_text_bank(path)
        self.assertEqual(loaded.names, self.bank.names)
        self.assertEqual(loaded.template, self.bank.template)
        self.assertEqual(loaded.model, self.bank.model)
        self.assertEqual(loaded.sha256, self.bank.sha256)
        self.assertEqual(loaded.dim, self.bank.dim)
        torch.testing.assert_close(loaded.embeddings, self.bank.embeddings)

    def test_bank_rejects_wrong_shape(self) -> None:
        with self.assertRaises(ValueError):
            TextBank(
                names=("cat", "dog"),
                embeddings=torch.zeros(3, 768),
                template="a photo of a {class}",
                model=SIGLIP_MODEL,
                sha256="b" * 64,
            )

    def test_build_rejects_bad_recipe_before_encoding(self) -> None:
        with self.assertRaises(ValueError):
            build_text_bank(("cat",), "no placeholder")
        with self.assertRaises(ValueError):
            build_text_bank(("cat", "cat"))

    def test_digest_tracks_order_synonyms_and_embeddings(self) -> None:
        with patch("omni.zero_shot.core.text.encode_siglip_text", side_effect=_encode_prompts):
            original = build_text_bank(("cat", "dog"))
            repeated = build_text_bank(("cat", "dog"))
            reordered = build_text_bank(("dog", "cat"))
            synonym = build_text_bank(("cat", "dog"), synonyms={"kitten": "cat"})
        with patch(
            "omni.zero_shot.core.text.encode_siglip_text", side_effect=lambda prompts: -_encode_prompts(prompts)
        ):
            changed_vectors = build_text_bank(("cat", "dog"))
        self.assertEqual(original.sha256, repeated.sha256)
        self.assertEqual(len({original.sha256, reordered.sha256, synonym.sha256, changed_vectors.sha256}), 4)

    def test_build_lowercases_prompts_and_supports_multi_template_ensemble(self) -> None:
        captured: list[tuple[str, ...]] = []

        def record(prompts: tuple[str, ...]) -> torch.Tensor:
            captured.append(prompts)
            return _encode_prompts(prompts)

        with patch("omni.zero_shot.core.text.encode_siglip_text", side_effect=record):
            bank = build_text_bank(("Traffic Light",), templates=DEFAULT_TEMPLATES)
        self.assertEqual(len(captured), 1)
        self.assertEqual(len(captured[0]), len(DEFAULT_TEMPLATES))
        self.assertTrue(all(prompt == prompt.lower() for prompt in captured[0]))
        self.assertAlmostEqual(float(bank.embeddings[0].norm()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
