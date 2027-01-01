"""Inference path wrappers, export artifacts and benchmark reports on CPU fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn

from omni.inference.benchmark import benchmark_paths
from omni.inference.export import artifact_path, export_paths
from omni.inference.wrappers import make_inputs, normalize_groups, normalize_paths
from omni.models.prompts import PromptHead
from omni.models.rfdetr import tensor_path_names


class _FakeOmni(nn.Module):
    """Minimal tensor-path model with batch-generic outputs for export tests."""

    def __init__(self, resolution: int = 8) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(resolution=resolution)
        self.variant = "seg-nano"
        self.depth_head = nn.Identity()
        self.prompt_head = nn.Identity()
        self.prompt_logit_scale = None
        self.prompt_logit_bias = None

    def tensor_forward(
        self, images: Tensor, paths: tuple[str, ...], prototypes: Tensor | None = None
    ) -> tuple[Tensor, ...]:
        """Return deterministic batch-generic tensors for requested path outputs."""
        batch_scale = images.mean(dim=(1, 2, 3)).reshape(-1, 1, 1) * 0.0 + 1.0
        outputs: dict[str, Tensor] = {}
        for name in tensor_path_names(paths):
            if name in {"boxes", "logits", "prompt_boxes"}:
                outputs[name] = batch_scale.expand(-1, 2, 4).clone() * 0.5
            elif name in {"masks", "prompt_masks"}:
                outputs[name] = images.mean(dim=1, keepdim=True).expand(-1, 2, -1, -1)
            elif name == "depth":
                outputs[name] = images.mean(dim=1)
            elif name == "prompt_scores":
                assert prototypes is not None
                outputs[name] = (
                    prototypes.mean(dim=-1).reshape(1, 1, -1) * batch_scale
                ).expand(-1, 2, -1).clone()
        return tuple(outputs[name] for name in tensor_path_names(paths))


def test_normalize_paths_and_groups() -> None:
    assert normalize_paths("zsd") == ("prompt_det",)
    assert normalize_paths(("all",)) == ("det", "seg", "depth", "prompt_det", "prompt_seg")
    assert tensor_path_names(("prompt_seg",)) == ("masks", "prompt_boxes", "prompt_scores")
    assert tensor_path_names(("seg", "prompt_seg")) == (
        "boxes",
        "logits",
        "masks",
        "prompt_boxes",
        "prompt_scores",
        "prompt_masks",
    )
    assert normalize_paths("depth,zsd") == ("depth", "prompt_det")
    assert normalize_groups((("depth",), ("zsd",), ("prompt_det",))) == (("depth",), ("prompt_det",))
    with pytest.raises(ValueError, match="Unknown"):
        normalize_paths(("depth", "nope"))
    with pytest.raises(ValueError, match="At least one"):
        normalize_paths("")


def test_pool_regions_batched_matches_list_pooling() -> None:
    head = PromptHead(feature_dim=8, query_dim=4)
    maps = [torch.randn(2, 8, 6, 6) for _ in range(4)]
    boxes = torch.rand(2, 3, 4).sort(dim=-1).values
    expected = head.pool_regions(maps, [boxes[0], boxes[1]])
    actual = head.pool_regions_batched(maps, boxes)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)
    single = head.pool_regions(maps[-1], [boxes[0], boxes[1]])
    assert torch.allclose(head.pool_regions_batched(maps[-1], boxes), single, atol=1e-6, rtol=1e-6)


def test_export_paths_writes_static_and_dynamic_artifacts(tmp_path: Path) -> None:
    model = _FakeOmni()
    out = tmp_path / "exports"
    entries = export_paths(
        model,
        out,
        groups=(("depth",), ("depth", "zsd")),
        formats=("torchscript",),
        batch_sizes=(1, 2),
        dynamic_batch=True,
        num_classes=4,
    )
    names = {entry["file"] for entry in entries}
    assert {
        "depth_b1.pt",
        "depth_b2.pt",
        "depth_dynamic.pt",
        "depth_prompt_det_b1.pt",
        "depth_prompt_det_b2.pt",
        "depth_prompt_det_dynamic.pt",
    } == names
    manifest = json.loads((out / "export_manifest.json").read_text())
    assert manifest["schema"] == 1
    assert manifest["kind"] == "omni-inference-manifest"
    assert len(manifest["entries"]) == len(entries)
    assert {entry["batch_size"] for entry in entries} == {1, 2, "dynamic"}
    assert artifact_path(out, ("depth",), "torchscript", "dynamic").name == "depth_dynamic.pt"
    with pytest.raises(ValueError, match="batch size"):
        export_paths(model, out, groups=(("depth",),), formats=("torchscript",), batch_sizes=())


def test_benchmark_torchscript_and_raw_dynamic_batch(tmp_path: Path) -> None:
    model = _FakeOmni()
    report = benchmark_paths(
        model,
        groups=(("depth",), ("zsd",)),
        runtimes=("raw", "torchscript"),
        device="cpu",
        batch_sizes=(1, 2),
        dynamic_batch=True,
        num_classes=4,
        warmup=1,
        iterations=2,
        export_dir=tmp_path / "exports",
    )
    assert report["kind"] == "omni-inference-benchmark"
    assert len(report["results"]) == 8
    for row in report["results"]:
        assert row["status"] == "ok", row
        assert row["latency_ms"]["median"] > 0
        assert row["throughput_img_s"] > 0
        assert row["parity_mean_rel_error"] <= 0.02


def test_benchmark_onnx_matches_eager(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    model = _FakeOmni()
    report = benchmark_paths(
        model,
        groups=(("depth", "zsd"),),
        runtimes=("raw", "onnx"),
        device="cpu",
        batch_sizes=(1, 2),
        dynamic_batch=True,
        num_classes=4,
        warmup=1,
        iterations=2,
        export_dir=tmp_path / "exports",
    )
    rows = report["results"]
    assert len(rows) == 4
    assert all(row["status"] == "ok" for row in rows), rows
    assert all(row["provider"] == "CPUExecutionProvider" for row in rows if row["runtime"] == "onnx")


def test_benchmark_serialized_runtime_requires_export_dir() -> None:
    with pytest.raises(ValueError, match="export_dir"):
        benchmark_paths(_FakeOmni(), runtimes=("torchscript",), device="cpu")


def test_dtype_artifact_naming_and_bf16_benchmark(tmp_path: Path) -> None:
    assert artifact_path(tmp_path, ("depth",), "torchscript", "dynamic", dtype="fp32").name == "depth_dynamic.pt"
    assert artifact_path(tmp_path, ("depth",), "torchscript", "dynamic", dtype="fp16").name == "depth_fp16_dynamic.pt"
    assert artifact_path(tmp_path, ("depth",), "onnx", 4, dtype="bf16").name == "depth_bf16_b4.onnx"
    report = benchmark_paths(
        _FakeOmni(),
        groups=(("depth",),),
        runtimes=("raw", "torchscript"),
        device="cpu",
        batch_sizes=(1, 2),
        dynamic_batch=True,
        warmup=1,
        iterations=2,
        export_dir=tmp_path / "exports",
        dtype="bf16",
    )
    assert report["settings"]["dtype"] == "bf16"
    assert all(row["status"] == "ok" for row in report["results"])


def test_onnx_dynamic_prompt_class_count_matches_different_vocabularies(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    model = _FakeOmni()
    out = tmp_path / "exports"
    export_paths(
        model,
        out,
        groups=(("zsd",),),
        formats=("onnx",),
        batch_sizes=(),
        dynamic_batch=True,
        num_classes=4,
    )
    session = ort.InferenceSession(str(out / "prompt_det_dynamic.onnx"), providers=["CPUExecutionProvider"])
    for classes in (2, 5):
        inputs = make_inputs(("zsd",), batch_size=3, resolution=8, num_classes=classes)
        images = inputs[0].numpy()
        prototypes = inputs[1].numpy()
        boxes, scores = session.run(None, {"images": images, "prototypes": prototypes})
        assert boxes.shape == (3, 2, 4)
        assert scores.shape == (3, 2, classes)
