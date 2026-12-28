"""Model and adapter card rendering, links and generated example scripts."""

from __future__ import annotations

import ast

from omni.models.card import GITHUB_URL, example_script, render_adapter_card, render_model_card


def _model_manifest() -> dict:
    """Return a compact combined-model manifest for card tests."""
    return {
        "schema": 1,
        "kind": "omni-model-bundle",
        "name": "omni-seg-large-all",
        "created_utc": "2026-01-01T00:00:00Z",
        "links": {"github": GITHUB_URL, "huggingface": "https://huggingface.co/hinsonan/omni-seg-large-all"},
        "license": "apache-2.0",
        "tags": ["open-vocabulary"],
        "model": {
            "variant": "seg-large",
            "resolution": 504,
            "modes": ["det", "seg", "depth", "prompt_det", "prompt_seg"],
            "base_fingerprint": "abc123",
            "base_weights_included": True,
            "prompt_logit_scale": 3.2,
            "prompt_logit_bias": -4.5,
            "preprocessing": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        },
        "checkpoints": {
            "depth": {"path": "checkpoints/depth_head.pt", "bytes": 12, "sha256": "d" * 64},
            "prompt": {"path": "checkpoints/prompt_head.pt", "bytes": 8, "sha256": "c" * 64},
            "base": {"path": "checkpoints/base.pt", "bytes": 20, "sha256": "b" * 64},
        },
        "onnx": {
            "dir": "onnx",
            "dtype": "fp32",
            "dynamic_batch": True,
            "entries": [
                {
                    "file": "onnx/det_seg_depth_prompt_det_prompt_seg_dynamic.onnx",
                    "paths": ["det", "seg", "depth", "prompt_det", "prompt_seg"],
                    "batch_size": "dynamic",
                    "dtype": "fp32",
                    "input_names": ["images", "prototypes"],
                    "output_names": ["boxes", "logits", "masks", "depth", "prompt_boxes", "prompt_scores"],
                }
            ],
        },
        "provenance": {
            "training": {
                "depth": {
                    "checkpoint": "best_model.pt",
                    "sha256": "e" * 64,
                    "variant": "seg-large",
                    "training_status": "trained",
                    "base_fingerprint": "abc123",
                    "metadata": {"epoch": 10, "selection": "val_abs_rel_macro"},
                    "recipe": {"epochs": 20, "batch_size": 8},
                    "run": {"command": {"line": "omni train depth --images images"}},
                },
                "prompt": None,
            },
            "datasets": [
                {
                    "role": "prompt_training",
                    "name": "lvis-v1-ovd-benchmark",
                    "sha256": "f" * 64,
                    "summary": {
                        "protocol": "zsd",
                        "counts": {"train": 10, "valid": 2},
                        "classes": {"base": 866, "novel": 337},
                    },
                    "sources": [
                        {
                            "name": "lvis",
                            "version": "v1",
                            "terms": "https://www.lvisdataset.org/?p=dataset",
                            "license_note": "Annotations CC BY 4.0",
                        }
                    ],
                    "links": [
                        {"label": "prompt", "url": "https://huggingface.co/datasets/hinsonan/lvis", "kind": "dataset"}
                    ],
                    "snapshot_files": ["provenance/datasets/prompt/lvis-v1-ovd-benchmark/summary.json"],
                }
            ],
            "evaluations": [
                {
                    "task": "prompt",
                    "name": "lvis-zsd",
                    "snapshot_dir": "provenance/evaluations/prompt/lvis-zsd",
                    "summary": {
                        "benchmarks": {
                            "novel": {"mAP50": 0.25, "mAP50_95": 0.19, "num_images": 100, "num_gt": 1200},
                            "generalized": {"mAP50": 0.29, "mAP50_95": 0.20, "num_images": 100, "num_gt": 1500},
                        }
                    },
                }
            ],
        },
        "files": [
            {"path": "checkpoints/depth_head.pt", "bytes": 12, "sha256": "d" * 64},
            {"path": "examples/python_inference.py", "bytes": 100, "sha256": "a" * 64},
        ],
    }


def _adapter_manifest() -> dict:
    """Return a compact standalone adapter manifest for card tests."""
    return {
        "schema": 1,
        "kind": "omni-adapter-bundle",
        "name": "omni-depth-adapter-seg-large",
        "created_utc": "2026-01-01T00:00:00Z",
        "links": {"github": GITHUB_URL, "huggingface": None},
        "license": "apache-2.0",
        "tags": ["depth"],
        "adapter": {
            "kind": "depth",
            "checkpoint": "depth_head.pt",
            "sha256": "c" * 64,
            "bytes": 12,
            "variant": "seg-large",
            "resolution": 504,
            "base_fingerprint": "abc123",
        },
        "provenance": {"training": {"depth": None, "prompt": None}, "datasets": [], "evaluations": []},
        "files": [{"path": "depth_head.pt", "bytes": 12, "sha256": "c" * 64}],
    }


def test_model_card_has_links_metrics_datasets_and_usage() -> None:
    card = render_model_card(_model_manifest())
    assert "library_name: omni-rfdetr" in card
    assert GITHUB_URL in card
    assert "https://huggingface.co/hinsonan/omni-seg-large-all" in card
    assert "## Why this model is unique" in card
    assert "## What you can use it for" in card
    assert "lvis-v1-ovd-benchmark" in card
    assert "https://huggingface.co/datasets/hinsonan/lvis" in card
    assert "0.2500" in card and "0.2900" in card
    assert "omni train depth --images images" in card
    assert "load_model_bundle" in card
    assert "onnxruntime" in card
    assert "hf download hinsonan/omni-seg-large-all" in card
    assert str(GITHUB_URL) in card
    assert "## Included adapter checkpoints" in card
    assert "### Depth adapter" in card
    assert "### Prompt (open-vocabulary) adapter" in card
    assert "checkpoints/base.pt" in card
    assert "checkpoints/depth_head.pt" in card
    assert "checkpoints/prompt_head.pt" in card
    assert "--paths depth" in card and "--paths zsd" in card
    assert "prepare_text_support" in card


def test_adapter_card_has_attach_export_and_examples() -> None:
    card = render_adapter_card(_adapter_manifest())
    assert "load_omni_model" in card
    assert "omni inference export" in card
    assert "--depth-checkpoint depth_head.pt" in card
    assert "examples/python_inference.py" in card
    assert "examples/onnx_inference.py" in card
    assert GITHUB_URL in card
    assert "## Compatibility" in card


def test_generated_examples_are_valid_python() -> None:
    for manifest in (_model_manifest(), _adapter_manifest()):
        for filename in ("python_inference.py", "onnx_inference.py"):
            source = example_script(manifest, filename)
            ast.parse(source)
            assert "torch" not in source or "from omni" in source
    prompt_adapter = _adapter_manifest()
    prompt_adapter["adapter"]["kind"] = "prompt"
    prompt_adapter["adapter"]["checkpoint"] = "prompt_head.pt"
    ast.parse(example_script(prompt_adapter, "python_inference.py"))
    ast.parse(example_script(prompt_adapter, "onnx_inference.py"))
