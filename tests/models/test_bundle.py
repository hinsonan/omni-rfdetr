"""Combined model and standalone adapter bundle build, verify and load tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from omni.models import loader
from omni.models.bundle import (
    ADAPTER_BUNDLE_KIND,
    MODEL_BUNDLE_KIND,
    build_adapter_bundle,
    build_model_bundle,
    load_model_bundle,
    read_bundle_manifest,
    verify_bundle_files,
)


class _FakeModel(nn.Module):
    """Minimal evaluable model surface consumed by bundle construction."""

    def __init__(self, *, depth: bool, prompt: bool, resolution: int = 504) -> None:
        super().__init__()
        self.base = nn.Linear(2, 2)
        self.variant = "seg-large"
        self.config = SimpleNamespace(resolution=resolution)
        self.depth_head = nn.Identity() if depth else None
        self.prompt_head = nn.Identity() if prompt else None
        self.prompt_logit_scale = 3.2 if prompt else None
        self.prompt_logit_bias = -4.5 if prompt else None
        self.means = [0.485, 0.456, 0.406]
        self.stds = [0.229, 0.224, 0.225]


def _depth_checkpoint(path: Path) -> Path:
    """Write a minimal depth-head schema checkpoint."""
    torch.save(
        {
            "schema": 1,
            "kind": "omni-depth-head",
            "variant": "seg-large",
            "training_status": "trained",
            "base_fingerprint": "base",
            "head_architecture": {"adapters": True},
            "depth_head_state_dict": {},
            "metadata": {"epoch": 10, "recipe": {"epochs": 20}, "provenance": {"images": {"counts": {"train": 5}}}},
        },
        path,
    )
    return path


def _prompt_checkpoint(path: Path) -> Path:
    """Write a minimal prompt-head schema checkpoint."""
    torch.save(
        {
            "schema": 2,
            "kind": "omni-zero-shot-head",
            "variant": "seg-large",
            "training_status": "trained",
            "base_fingerprint": "base",
            "resolution": 504,
            "logit_scale": 3.2,
            "logit_bias": -4.5,
            "text": {"model": "google/siglip2-base-patch16-224", "template": "a photo of a {class}", "dim": 768},
            "adapter_state_dict": {},
            "metadata": {"epoch": 15, "recipe": {"epochs": 20}},
        },
        path,
    )
    return path


def test_build_model_bundle_copies_files_renders_card_and_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    depth = _depth_checkpoint(tmp_path / "depth.pt")
    prompt = _prompt_checkpoint(tmp_path / "prompt.pt")
    calls: list[dict] = []

    def fake_loader(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        has_depth = kwargs.get("depth_checkpoint") is not None
        has_prompt = kwargs.get("prompt_checkpoint") is not None
        return SimpleNamespace(
            model=_FakeModel(depth=has_depth, prompt=has_prompt),
            depth={},
            prompt={"metadata": {"recipe": {"templates": ["a photo of a {class}"]}}},
        )

    monkeypatch.setattr(loader, "load_omni_model", fake_loader)
    out = tmp_path / "bundle"
    manifest = build_model_bundle(
        out,
        depth_checkpoint=depth,
        prompt_checkpoint=prompt,
        onnx=False,
        hf_repo="hinsonan/omni-seg-large-all",
        dataset_links={"depth": "https://huggingface.co/datasets/hinsonan/depth"},
    )
    assert manifest["kind"] == MODEL_BUNDLE_KIND
    assert manifest["model"]["modes"] == ["det", "seg", "depth", "prompt_det", "prompt_seg"]
    assert manifest["links"]["github"] == "https://github.com/hinsonan/omni-rfdetr"
    assert manifest["links"]["huggingface"] == "https://huggingface.co/hinsonan/omni-seg-large-all"
    assert (out / "checkpoints" / "depth_head.pt").is_file()
    assert (out / "checkpoints" / "prompt_head.pt").is_file()
    assert (out / "examples" / "python_inference.py").is_file()
    assert (out / "examples" / "onnx_inference.py").is_file()
    assert (out / "provenance" / "training" / "depth.json").is_file()
    assert (out / "provenance" / "datasets" / "depth" / "depth-training-images" / "summary.json").is_file()
    assert not (out / "onnx").exists()
    card = (out / "README.md").read_text()
    assert "Why this model is unique" in card
    assert "https://huggingface.co/hinsonan/omni-seg-large-all" in card
    assert "https://github.com/hinsonan/omni-rfdetr" in card
    assert "https://huggingface.co/datasets/hinsonan/depth" in card
    loaded = read_bundle_manifest(out)
    assert loaded == json.loads((out / "model.json").read_text())
    verify_bundle_files(out)
    # Loader passes the bundled checkpoints back through the shared merge path.
    calls.clear()
    loaded_model = load_model_bundle(out)
    assert loaded_model is not None
    kwargs = calls[0]["kwargs"]
    assert kwargs["depth_checkpoint"] == out / "checkpoints" / "depth_head.pt"
    assert kwargs["prompt_checkpoint"] == out / "checkpoints" / "prompt_head.pt"
    with pytest.raises(ValueError, match="not empty"):
        build_model_bundle(out, depth_checkpoint=depth, onnx=False)


def test_build_model_bundle_can_include_base_and_adapter_snippets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    depth = _depth_checkpoint(tmp_path / "depth.pt")
    prompt = _prompt_checkpoint(tmp_path / "prompt.pt")
    base = tmp_path / "base.pt"
    base.write_bytes(b"base-weights")
    calls: list[dict] = []

    def fake_loader(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        return SimpleNamespace(
            model=_FakeModel(
                depth=kwargs.get("depth_checkpoint") is not None,
                prompt=kwargs.get("prompt_checkpoint") is not None,
            ),
            depth={},
            prompt={"metadata": {"recipe": {"templates": ["a photo of a {class}"]}}},
        )

    monkeypatch.setattr(loader, "load_omni_model", fake_loader)
    out = tmp_path / "bundle"
    manifest = build_model_bundle(
        out,
        depth_checkpoint=depth,
        prompt_checkpoint=prompt,
        weights=base,
        include_base=True,
        onnx=False,
    )
    assert manifest["model"]["base_weights_included"] is True
    assert manifest["checkpoints"]["base"]["path"] == "checkpoints/base.pt"
    assert (out / "checkpoints" / "base.pt").read_bytes() == b"base-weights"
    card = (out / "README.md").read_text()
    assert "## Included adapter checkpoints" in card
    assert "checkpoints/base.pt" in card
    assert "prompt_checkpoint=BUNDLE / 'checkpoints' / 'prompt_head.pt'" in card
    calls.clear()
    load_model_bundle(out, verify=False)
    assert calls[0]["kwargs"]["weights"] == out / "checkpoints" / "base.pt"


def test_bundle_verification_detects_tampering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    depth = _depth_checkpoint(tmp_path / "depth.pt")
    monkeypatch.setattr(
        loader,
        "load_omni_model",
        lambda *args, **kwargs: SimpleNamespace(model=_FakeModel(depth=True, prompt=False)),
    )
    out = tmp_path / "bundle"
    build_model_bundle(out, depth_checkpoint=depth, onnx=False)
    target = out / "checkpoints" / "depth_head.pt"
    target.write_bytes(target.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum|size"):
        verify_bundle_files(out)


def test_build_adapter_bundle_layout_and_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompt = _prompt_checkpoint(tmp_path / "prompt.pt")
    monkeypatch.setattr(
        loader,
        "load_omni_model",
        lambda *args, **kwargs: SimpleNamespace(
            model=_FakeModel(depth=False, prompt=True, resolution=504),
            prompt={"metadata": {"recipe": {"templates": ["a photo of a {class}"]}}},
        ),
    )
    out = tmp_path / "prompt-adapter"
    manifest = build_adapter_bundle(
        out,
        checkpoint=prompt,
        dataset_links={"prompt": "https://huggingface.co/datasets/hinsonan/lvis"},
    )
    assert manifest["kind"] == ADAPTER_BUNDLE_KIND
    assert manifest["adapter"]["kind"] == "prompt"
    assert manifest["adapter"]["checkpoint"] == "prompt_head.pt"
    assert (out / "prompt_head.pt").is_file()
    assert (out / "adapter.json").is_file()
    assert (out / "examples" / "python_inference.py").is_file()
    assert (out / "examples" / "onnx_inference.py").is_file()
    card = (out / "README.md").read_text()
    assert "omni inference export" in card
    assert "--prompt-checkpoint prompt_head.pt" in card
    assert "prepare_text_support" in card
    assert "https://github.com/hinsonan/omni-rfdetr" in card
    verify_bundle_files(out)
    with pytest.raises(ValueError, match="combined model bundle"):
        load_model_bundle(out)


def test_build_model_bundle_rejects_bad_arguments(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        build_model_bundle(tmp_path / "x", onnx=False)
    with pytest.raises(FileNotFoundError, match="depth_checkpoint"):
        build_model_bundle(tmp_path / "x", depth_checkpoint=tmp_path / "missing.pt", onnx=False)
