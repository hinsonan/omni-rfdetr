"""Model bundle build, verify and load tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from omni.models import loader
from omni.models.bundle import (
    MODEL_BUNDLE_KIND,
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
        self.depth_resolution = resolution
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
            depth=(
                {
                    "checkpoint": str(tmp_path / "depth.pt"),
                    "sha256": "e" * 64,
                    "head_architecture": {"adapters": True},
                    "metadata": {"recipe": {"epochs": 20}},
                }
                if has_depth
                else None
            ),
            prompt=(
                {
                    "checkpoint": str(tmp_path / "prompt.pt"),
                    "sha256": "c" * 64,
                    "logit_scale": 3.2,
                    "logit_bias": -4.5,
                    "metadata": {"recipe": {"templates": ["a photo of a {class}"]}},
                }
                if has_prompt
                else None
            ),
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
    assert manifest["model"]["depth_resolution"] == 504
    assert manifest["model"]["parameters"] == {
        "base": 6,
        "depth_head": 0,
        "prompt_head": 0,
        "total": 6,
        "adapters": 0,
    }
    assert manifest["model"]["text_encoder"] == {
        "model": "google/siglip2-base-patch16-224",
        "dim": 768,
        "max_tokens": 64,
        "lowercase": True,
        "used_for": "text_prototypes_only",
    }
    assert manifest["model"]["preprocessing"]["resample"] == "bilinear"
    assert manifest["model"]["preprocessing"]["layout"] == "NCHW"
    assert manifest["model"]["banner"] == {
        "svg": "assets/omni-rfdetr-banner.svg",
        "png": "assets/omni-rfdetr-banner.png",
    }
    assert (out / "assets" / "omni-rfdetr-banner.png").is_file()
    assert any(record["path"] == "assets/omni-rfdetr-banner.svg" for record in manifest["files"])
    assert manifest["links"]["github"] == "https://github.com/hinsonan/omni-rfdetr"
    assert manifest["links"]["huggingface"] == "https://huggingface.co/hinsonan/omni-seg-large-all"
    assert (out / "pytorch_models" / "depth_head.pt").is_file()
    assert (out / "pytorch_models" / "prompt_head.pt").is_file()
    assert (out / "pytorch_models" / "omni_rfdetr.pt").is_file()
    assert manifest["checkpoints"]["combined"]["path"] == "pytorch_models/omni_rfdetr.pt"
    assert not (out / "checkpoints").exists()
    assert (out / "examples" / "python_inference.py").is_file()
    assert (out / "examples" / "onnx_inference.py").is_file()
    assert (out / "provenance" / "training" / "depth.json").is_file()
    assert (out / "provenance" / "datasets" / "depth" / "depth-training-images" / "summary.json").is_file()
    assert not (out / "onnx").exists()
    card = (out / "README.md").read_text()
    assert "Model tasks" in card
    assert "https://huggingface.co/hinsonan/omni-seg-large-all" in card
    assert "https://github.com/hinsonan/omni-rfdetr" in card
    assert "https://huggingface.co/datasets/hinsonan/depth" in card
    loaded = read_bundle_manifest(out)
    assert loaded == json.loads((out / "model.json").read_text())
    verify_bundle_files(out)
    # The bundle loader prefers the precombined checkpoint and passes no separate base file.
    combined_calls: list[dict] = []

    def fake_load_checkpoint(*args, **kwargs):
        combined_calls.append({"args": args, "kwargs": kwargs})
        return SimpleNamespace(model=_FakeModel(depth=True, prompt=True))

    monkeypatch.setattr(loader, "load_omni_checkpoint", fake_load_checkpoint)
    loaded_model = load_model_bundle(out)
    assert loaded_model is not None
    assert combined_calls[0]["args"][0] == out / "pytorch_models" / "omni_rfdetr.pt"
    assert combined_calls[0]["kwargs"]["base_weights"] is None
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
        has_depth = kwargs.get("depth_checkpoint") is not None
        has_prompt = kwargs.get("prompt_checkpoint") is not None
        return SimpleNamespace(
            model=_FakeModel(depth=has_depth, prompt=has_prompt),
            depth={"head_architecture": {"adapters": True}, "metadata": {}} if has_depth else None,
            prompt={
                "logit_scale": 3.2,
                "logit_bias": -4.5,
                "metadata": {"recipe": {"templates": ["a photo of a {class}"]}},
            }
            if has_prompt
            else None,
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
    assert manifest["checkpoints"]["base"]["path"] == "pytorch_models/base.pt"
    assert (out / "pytorch_models" / "base.pt").read_bytes() == b"base-weights"
    assert (out / "pytorch_models" / "omni_rfdetr.pt").is_file()
    card = (out / "README.md").read_text()
    assert "## Included adapter checkpoints" in card
    assert "pytorch_models/base.pt" in card
    assert "pytorch_models/omni_rfdetr.pt" in card
    assert "prompt_checkpoint=BUNDLE / 'pytorch_models' / 'prompt_head.pt'" in card
    combined_calls: list[dict] = []

    def fake_load_checkpoint(*args, **kwargs):
        combined_calls.append({"args": args, "kwargs": kwargs})
        return SimpleNamespace(model=_FakeModel(depth=True, prompt=True))

    monkeypatch.setattr(loader, "load_omni_checkpoint", fake_load_checkpoint)
    load_model_bundle(out, verify=False)
    assert combined_calls[0]["kwargs"]["base_weights"] == out / "pytorch_models" / "base.pt"


def test_bundle_verification_detects_tampering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    depth = _depth_checkpoint(tmp_path / "depth.pt")
    monkeypatch.setattr(
        loader,
        "load_omni_model",
        lambda *args, **kwargs: SimpleNamespace(
            model=_FakeModel(depth=True, prompt=False),
            depth={"head_architecture": {"adapters": True}},
            prompt=None,
        ),
    )
    out = tmp_path / "bundle"
    build_model_bundle(out, depth_checkpoint=depth, onnx=False)
    target = out / "pytorch_models" / "depth_head.pt"
    target.write_bytes(target.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="checksum|size"):
        verify_bundle_files(out)


def test_bundle_names_primary_onnx_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    from omni.inference import export as inference_export

    depth = _depth_checkpoint(tmp_path / "depth.pt")
    monkeypatch.setattr(
        loader,
        "load_omni_model",
        lambda *args, **kwargs: SimpleNamespace(
            model=_FakeModel(depth=True, prompt=False),
            depth={"head_architecture": {"adapters": True}},
            prompt=None,
        ),
    )

    def fake_export(model, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = b"fake-onnx"
        original = "depth_dynamic.onnx"
        path = out_dir / original
        path.write_bytes(payload)
        entry = {
            "paths": ["depth"],
            "format": "onnx",
            "dtype": "fp32",
            "batch_size": "dynamic",
            "file": original,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "output_names": ["depth"],
        }
        (out_dir / "export_manifest.json").write_text(
            json.dumps({"schema": 1, "kind": "omni-inference-manifest", "entries": [entry]})
        )
        return [entry]

    monkeypatch.setattr(inference_export, "export_paths", fake_export)
    out = tmp_path / "bundle"
    manifest = build_model_bundle(out, depth_checkpoint=depth, onnx=True, onnx_batch_sizes=(1,))
    renamed = out / "onnx" / "omni_rfdetr.onnx"
    assert renamed.is_file()
    assert renamed.read_bytes() == b"fake-onnx"
    assert not (out / "onnx" / "depth_dynamic.onnx").exists()
    assert manifest["onnx"]["entries"][0]["file"] == "omni_rfdetr.onnx"
    export_manifest = json.loads((out / "onnx" / "export_manifest.json").read_text())
    assert export_manifest["entries"][0]["file"] == "omni_rfdetr.onnx"
    assert export_manifest["entries"][0]["sha256"] == hashlib.sha256(b"fake-onnx").hexdigest()
    verify_bundle_files(out)


def test_build_model_bundle_rejects_bad_arguments(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        build_model_bundle(tmp_path / "x", onnx=False)
    with pytest.raises(FileNotFoundError, match="depth_checkpoint"):
        build_model_bundle(tmp_path / "x", depth_checkpoint=tmp_path / "missing.pt", onnx=False)


class _TinyPromptHead(nn.Module):
    """Minimal prompt head with the configuration flags used by combined loading."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.use_multi_level = True
        self.use_text_adapter = True
        self.use_template_weighting = True

    def configure(
        self,
        *,
        multi_level: bool = True,
        text_adapter: bool = True,
        template_weighting: bool = True,
    ) -> None:
        """Record optional prompt-head component flags."""
        self.use_multi_level = multi_level
        self.use_text_adapter = text_adapter
        self.use_template_weighting = template_weighting


class _TinyMergedModel(nn.Module):
    """Minimal model surface accepted by save/load combined checkpoints."""

    def __init__(
        self,
        variant: str,
        *,
        weights=None,
        device=None,
        resolution=None,
        depth: bool = False,
        prompts: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.config = SimpleNamespace(resolution=resolution or 504)
        self.base = nn.Linear(2, 2)
        self.depth_head = nn.Linear(1, 1) if depth else None
        self.prompt_head = _TinyPromptHead() if prompts else None
        self.prompt_logit_scale = None
        self.prompt_logit_bias = None
        self.init_weights = weights
        self.init_kwargs = kwargs

    def set_prompt_calibration(self, logit_scale: float, logit_bias: float = 0.0) -> None:
        """Store prompt calibration scalars."""
        self.prompt_logit_scale = float(logit_scale)
        self.prompt_logit_bias = float(logit_bias)


def test_save_and_load_combined_checkpoint_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omni.models.loader import load_omni_checkpoint, save_omni_checkpoint

    source = _TinyMergedModel("seg-large", resolution=504, depth=True, prompts=True)
    source.depth_resolution = 312
    source.depth_head.weight.data.fill_(2.0)
    source.prompt_head.weight.data.fill_(3.0)
    source.set_prompt_calibration(3.2, -4.5)
    path = tmp_path / "pytorch_models" / "omni_rfdetr.pt"
    save_omni_checkpoint(
        source,
        path,
        depth={
            "checkpoint": "/private/run/depth.pt",
            "sha256": "d" * 64,
            "head_architecture": {"adapters": True},
            "metadata": {"epoch": 10},
        },
        prompt={
            "checkpoint": "/private/run/prompt.pt",
            "sha256": "p" * 64,
            "logit_scale": 3.2,
            "logit_bias": -4.5,
            "metadata": {
                "epoch": 15,
                "recipe": {
                    "templates": ["a photo of a {class}"],
                    "multi_level": False,
                    "text_adapter": True,
                    "template_weighting": False,
                },
            },
        },
    )
    monkeypatch.setattr(loader, "OmniRFDETR", _TinyMergedModel)
    loaded = load_omni_checkpoint(path)
    model = loaded.model
    assert model.variant == "seg-large"
    assert model.config.resolution == 504
    assert model.depth_head is not None and model.prompt_head is not None
    assert torch.equal(model.depth_head.weight, source.depth_head.weight)
    assert torch.equal(model.prompt_head.weight, source.prompt_head.weight)
    assert model.prompt_head.use_multi_level is False
    assert model.prompt_head.use_template_weighting is False
    assert model.prompt_logit_scale == 3.2 and model.prompt_logit_bias == -4.5
    assert loaded.logit_scale == 3.2 and loaded.logit_bias == -4.5
    assert loaded.depth is not None and loaded.prompt is not None
    assert loaded.depth["checkpoint"] == str(path.resolve())
    assert loaded.depth["source_sha256"] == "d" * 64
    assert loaded.prompt["metadata"]["recipe"]["templates"] == ["a photo of a {class}"]
    assert model.init_weights is not None and model.init_weights.exists() is False
    assert model.init_kwargs["depth_adapters"] is True
    assert model.init_kwargs["depth_resolution"] == 312


def test_depth_resolution_defaults_to_variant_native_size() -> None:
    assert loader._resolve_depth_resolution({}, "seg-nano") == 312  # noqa: SLF001
    assert loader._resolve_depth_resolution({"resolution": 384}, "seg-nano") == 384  # noqa: SLF001
    assert loader._resolve_depth_resolution({}, "unknown") is None  # noqa: SLF001
