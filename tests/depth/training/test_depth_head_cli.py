"""CLI wiring for the depth-head RGB/scene architecture flags."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pytest

from omni.core import run_state
from omni.depth.training.cli import _depth_layout, _head_options, add_parser
from omni.models.depth_encoder import EncoderAdapters
from omni.models.depth_head import DepthHead


def _parse(*arguments: str) -> argparse.Namespace:
    """Parse ``omni train depth`` arguments through the real CLI parser."""
    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers(dest="command", required=True))
    return parser.parse_args(["train", "depth", *arguments])


def test_head_cli_flags_defaults_and_overrides() -> None:
    """New depth-head flags parse with plan defaults and explicit ablations."""
    defaults = _head_options(_parse())
    assert defaults == {
        "depth_adapters": False,
        "depth_attention": 0,
        "depth_rgb_refiner": True,
        "depth_rgb_pyramid": 4,
        "depth_attention_dim": None,
        "depth_attention_rope": True,
        "depth_cross_stage": True,
        "depth_film": True,
        "depth_encoder_adapters": False,
        "depth_encoder_lora_rank": 16,
        "depth_encoder_adapter_rank": 32,
        "depth_encoder_residual_adapters": True,
        "depth_encoder_layers": None,
        "depth_encoder_checkpointing": False,
    }
    custom = _head_options(
        _parse(
            "--depth-adapters",
            "--depth-attention",
            "2",
            "--no-depth-rgb-refiner",
            "--depth-rgb-pyramid",
            "2",
            "--depth-attention-dim",
            "256",
            "--no-depth-attention-rope",
            "--no-depth-cross-stage",
            "--no-depth-film",
            "--depth-encoder-adapters",
            "--depth-encoder-lora-rank",
            "8",
            "--depth-encoder-adapter-rank",
            "16",
            "--no-depth-encoder-residual-adapters",
            "--depth-encoder-layers",
            "0, 3,7",
            "--depth-encoder-checkpointing",
        )
    )
    assert custom == {
        "depth_adapters": True,
        "depth_attention": 2,
        "depth_rgb_refiner": False,
        "depth_rgb_pyramid": 2,
        "depth_attention_dim": 256,
        "depth_attention_rope": False,
        "depth_cross_stage": False,
        "depth_film": False,
        "depth_encoder_adapters": True,
        "depth_encoder_lora_rank": 8,
        "depth_encoder_adapter_rank": 16,
        "depth_encoder_residual_adapters": False,
        "depth_encoder_layers": [0, 3, 7],
        "depth_encoder_checkpointing": True,
    }


@pytest.mark.parametrize(
    "arguments",
    [
        ("--depth-rgb-pyramid", "5"),
        ("--depth-rgb-pyramid", "-1"),
        ("--depth-attention", "-1"),
        ("--depth-attention-dim", "0"),
        ("--depth-encoder-lora-rank", "0"),
        ("--depth-encoder-adapter-rank", "0"),
        ("--depth-encoder-layers", ""),
        ("--depth-encoder-layers", "0,,1"),
        ("--depth-encoder-layers", "a,b"),
        ("--depth-encoder-layers", "-1"),
        ("--depth-encoder-layers", "0,0"),
    ],
)
def test_head_cli_flags_reject_invalid_values(arguments: tuple[str, ...]) -> None:
    """Invalid head layout flags fail during option resolution."""
    with pytest.raises(ValueError):
        _head_options(_parse(*arguments))


def test_resume_layout_checks_new_head_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resume refuses a run whose saved depth head layout differs from the flags."""
    head = DepthHead(pretrained=False, attention_blocks=1)
    state_path = tmp_path / "training_state.pt"
    state_path.write_bytes(b"stub")

    def fake_load(_path: Path) -> dict[str, Any]:
        """Return a saved training-state document with the head tensors."""
        return {"head": head.state_dict()}

    monkeypatch.setattr(run_state, "load_training_state", fake_load)
    monkeypatch.setattr(run_state, "resume_state_path", lambda _path: state_path)
    matching = _parse(
        "--resume",
        str(tmp_path),
        "--depth-attention",
        "1",
        "--depth-rgb-refiner",
        "--depth-rgb-pyramid",
        "4",
    )
    assert _depth_layout(matching) == (False, 1)
    mismatched = _parse("--resume", str(tmp_path), "--depth-attention", "1", "--no-depth-rgb-refiner")
    with pytest.raises(ValueError, match="rgb_refiner"):
        _depth_layout(mismatched)
    wrong_dim = _parse("--resume", str(tmp_path), "--depth-attention", "1", "--depth-attention-dim", "256")
    with pytest.raises(ValueError, match="attention_dim"):
        _depth_layout(wrong_dim)


def test_resume_layout_checks_rope_and_default_encoder_layers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Saved architecture metadata validates zero-parameter RoPE and full layer lists."""
    head = DepthHead(
        pretrained=False,
        attention_blocks=1,
        encoder_adapters=EncoderAdapters(32, 128, 4, lora_rank=4, adapter_rank=4, layers=[0, 2]),
    )
    state_path = tmp_path / "training_state.pt"
    state_path.write_bytes(b"stub")
    monkeypatch.setattr(
        run_state,
        "load_training_state",
        lambda _path: {"head": head.state_dict(), "architecture": head.architecture},
    )
    monkeypatch.setattr(run_state, "resume_state_path", lambda _path: state_path)
    matching = _parse(
        "--resume",
        str(tmp_path),
        "--depth-attention",
        "1",
        "--depth-encoder-adapters",
        "--depth-encoder-lora-rank",
        "4",
        "--depth-encoder-adapter-rank",
        "4",
        "--depth-encoder-layers",
        "0,2",
    )
    assert _depth_layout(matching) == (False, 1)
    wrong_rope = _parse(
        "--resume",
        str(tmp_path),
        "--depth-attention",
        "1",
        "--no-depth-attention-rope",
        "--depth-encoder-adapters",
        "--depth-encoder-lora-rank",
        "4",
        "--depth-encoder-adapter-rank",
        "4",
        "--depth-encoder-layers",
        "0,2",
    )
    with pytest.raises(ValueError, match="attention_use_rope"):
        _depth_layout(wrong_rope)
    omitted_layers = _parse(
        "--resume",
        str(tmp_path),
        "--depth-attention",
        "1",
        "--depth-encoder-adapters",
        "--depth-encoder-lora-rank",
        "4",
        "--depth-encoder-adapter-rank",
        "4",
    )
    with pytest.raises(ValueError, match="encoder_adapters.layers"):
        _depth_layout(omitted_layers)


def test_resume_layout_checks_encoder_adapter_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resume rejects runs whose saved encoder adapter layout differs from the flags."""
    head = DepthHead(
        pretrained=False,
        encoder_adapters=EncoderAdapters(32, 128, 4, lora_rank=4, adapter_rank=4, layers=[0, 2]),
    )
    state_path = tmp_path / "training_state.pt"
    state_path.write_bytes(b"stub")

    def fake_load(_path: Path) -> dict[str, Any]:
        """Return a saved training-state document with the head tensors."""
        return {"head": head.state_dict()}

    monkeypatch.setattr(run_state, "load_training_state", fake_load)
    monkeypatch.setattr(run_state, "resume_state_path", lambda _path: state_path)
    matching = _parse(
        "--resume",
        str(tmp_path),
        "--depth-encoder-adapters",
        "--depth-encoder-lora-rank",
        "4",
        "--depth-encoder-adapter-rank",
        "4",
        "--depth-encoder-layers",
        "0,2",
    )
    assert _depth_layout(matching) == (False, 0)
    for arguments, pattern in [
        (("--depth-encoder-adapters", "--depth-encoder-lora-rank", "8", "--depth-encoder-layers", "0,2"),
         "encoder_adapters.lora_rank"),
        (("--depth-encoder-adapters", "--depth-encoder-lora-rank", "4", "--depth-encoder-layers", "0,1"),
         "encoder_adapters.layers"),
        (("--depth-encoder-adapters", "--depth-encoder-lora-rank", "4",
          "--no-depth-encoder-residual-adapters", "--depth-encoder-layers", "0,2"),
         "encoder_adapters.residual_adapters"),
        ((), "encoder_adapters"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            _depth_layout(_parse("--resume", str(tmp_path), *arguments))
