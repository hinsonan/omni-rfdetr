"""Model card rendering, links and generated example scripts."""

from __future__ import annotations

import ast

from omni.models.card import GITHUB_URL, example_script, render_model_card


def _model_manifest() -> dict:
    """Return a compact combined-model manifest for card tests."""
    return {
        "schema": 1,
        "kind": "omni-model-bundle",
        "name": "omni-rf-detr-large",
        "created_utc": "2026-01-01T00:00:00Z",
        "links": {"github": GITHUB_URL, "huggingface": "https://huggingface.co/hinsonan/omni-rf-detr-large"},
        "license": "apache-2.0",
        "tags": ["open-vocabulary"],
        "model": {
            "variant": "seg-large",
            "resolution": 504,
            "prompt_resolution": 576,
            "depth_resolution": 504,
            "modes": ["det", "seg", "depth", "prompt_det", "prompt_seg"],
            "base_fingerprint": "abc123",
            "base_weights_included": True,
            "parameters": {
                "base": 33_000_000,
                "depth_head": 2_100_000,
                "prompt_head": 900_000,
                "total": 36_000_000,
                "adapters": 3_000_000,
            },
            "text_encoder": {
                "model": "google/siglip2-base-patch16-224",
                "dim": 768,
                "max_tokens": 64,
                "lowercase": True,
                "used_for": "text_prototypes_only",
            },
            "banner": {
                "svg": "assets/omni-rfdetr-banner.svg",
                "png": "assets/omni-rfdetr-banner.png",
            },
            "prompt_logit_scale": 3.2,
            "prompt_logit_bias": -4.5,
            "preprocessing": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "resize": "square",
            },
        },
        "checkpoints": {
            "depth": {"path": "pytorch_models/depth_head.pt", "bytes": 12, "sha256": "d" * 64},
            "prompt": {"path": "pytorch_models/prompt_head.pt", "bytes": 8, "sha256": "c" * 64},
            "base": {"path": "pytorch_models/base.pt", "bytes": 20, "sha256": "b" * 64},
            "combined": {"path": "pytorch_models/omni_rfdetr.pt", "bytes": 30, "sha256": "a" * 64},
        },
        "onnx": {
            "dir": "onnx",
            "dtype": "fp32",
            "dynamic_batch": True,
            "entries": [
                {
                    "file": "onnx/omni_rfdetr.onnx",
                    "paths": ["det", "seg", "depth", "prompt_det", "prompt_seg"],
                    "batch_size": "dynamic",
                    "dtype": "fp32",
                    "input_names": ["images", "prototypes"],
                    "output_names": [
                        "boxes",
                        "logits",
                        "masks",
                        "depth",
                        "prompt_boxes",
                        "prompt_scores",
                        "prompt_masks",
                    ],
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
            {"path": "pytorch_models/depth_head.pt", "bytes": 12, "sha256": "d" * 64},
            {"path": "examples/python_inference.py", "bytes": 100, "sha256": "a" * 64},
        ],
    }


def test_model_card_has_links_metrics_datasets_and_usage() -> None:
    card = render_model_card(_model_manifest())
    assert "library_name: omni-rfdetr" in card
    assert GITHUB_URL in card
    assert "https://huggingface.co/hinsonan/omni-rf-detr-large" in card
    assert "pipeline_tag: image-segmentation" in card
    assert "# Omni-RF-DETR large" in card
    assert "# omni-rfdetr-large" not in card
    assert "# omni-rf-detr-large" not in card
    assert '<img src="assets/omni-rfdetr-banner.png"' in card
    assert "One frozen RF-DETR base. Snap-on perception heads." in card
    assert card.index("assets/omni-rfdetr-banner.png") < card.index("# Omni-RF-DETR large")
    for tag in (
        "rf-detr-seg",
        "relative-depth",
        "zero-shot-object-detection",
        "open-vocabulary-detection",
        "siglip2",
        "onnxruntime",
        "pytorch",
        "open-vocabulary",
    ):
        assert f"  - {tag}\n" in card
    assert card.count("  - onnx\n") == 1
    assert 'datasets:\n  - "https://huggingface.co/datasets/hinsonan/lvis"' in card
    assert "## Table of contents" in card
    assert "- [Model parameters](#model-parameters)" in card
    assert "- [Quick start](#quick-start)" in card
    for anchor in (
        "#detection-mode-det",
        "#segmentation-mode-seg",
        "#depth-mode-depth",
        "#open-vocabulary-detection-mode-prompt_det",
        "#open-vocabulary-segmentation-mode-prompt_seg",
        "#all-modes",
    ):
        assert f"]({anchor})" in card
    assert "- [ONNX inference](#onnx-inference)" in card
    for anchor in (
        "#precompute-text-prototypes-once-per-class-list",
        "#onnx-detection-mode-det",
        "#onnx-segmentation-mode-seg",
        "#onnx-depth-mode-depth",
        "#onnx-open-vocabulary-detection-mode-prompt_det",
        "#onnx-open-vocabulary-segmentation-mode-prompt_seg",
        "#onnx-all-modes",
    ):
        assert f"]({anchor})" in card
    assert "- [Serving and optimization](#serving-and-optimization)" in card
    assert "- [Model tasks](#model-tasks)" in card
    assert "- [Included adapter checkpoints](#included-adapter-checkpoints)" in card
    assert "- [Provenance and limitations](#provenance-and-limitations)" in card
    assert "## Quick start" in card
    assert card.index("## Model parameters") < card.index("## Quick start")
    assert card.index("## Quick start") < card.index("## Model tasks")
    assert "| Prompt resolution | 576 × 576 (resized inside the graph when prompt paths are requested) |" in card
    assert "Prompt paths resize `images` internally to `576 × 576` inside the graph" in card
    assert "Base parameters | 33.00 M" in card
    assert "Depth-head parameters | 2.10 M" in card
    assert "Prompt-head parameters | 0.90 M" in card
    assert "Total parameters | 36.00 M" in card
    assert "Adapter parameters | 3,000,000" in card
    assert "google/siglip2-base-patch16-224" in card
    assert "text prototypes only; no image tower" in card
    assert "**Detect & segment · Relative depth · Open-vocabulary prompting**" in card
    assert "| `pytorch_models/omni_rfdetr.pt` | `onnx/omni_rfdetr.onnx` |" in card
    assert "## Model tasks" in card
    assert "## Why this model is unique" not in card
    assert "**`det` — Closed-set object detection.**" in card
    assert "**`seg` — Closed-set instance segmentation.**" in card
    assert "**`depth` — Relative inverse depth.**" in card
    assert "**`prompt_det` — Open-vocabulary detection.**" in card
    assert "**`prompt_seg` — Open-vocabulary segmentation.**" in card
    assert "## What you can use it for" in card
    assert "**Closed-set detection (`det`):**" in card
    assert "**Open-vocabulary segmentation (`prompt_seg`):**" in card
    assert "lvis-v1-ovd-benchmark" in card
    assert "https://huggingface.co/datasets/hinsonan/lvis" in card
    assert "0.2500" in card and "0.2900" in card
    assert "omni train depth --images images" in card
    assert "load_model_bundle" in card
    assert "onnxruntime" in card
    assert "hf download hinsonan/omni-rf-detr-large" in card
    assert str(GITHUB_URL) in card
    assert "## Included adapter checkpoints" in card
    assert "### Depth adapter" in card
    assert "### Prompt (open-vocabulary) adapter" in card
    assert "pytorch_models/base.pt" in card
    assert "pytorch_models/depth_head.pt" in card
    assert "pytorch_models/prompt_head.pt" in card
    assert "--paths depth" in card and "--paths zsd" in card
    assert "prepare_text_support" in card
    assert "encode_siglip_text" in card
    assert "`prototypes [C, 768]`" in card
    assert "not inside it" in card and "no SigLIP 2 image tower" in card
    assert "### Precompute text prototypes (once per class list)" in card
    for heading in (
        "### Detection mode det",
        "### Segmentation mode seg",
        "### Depth mode depth",
        "### Open-vocabulary detection mode prompt_det",
        "### Open-vocabulary segmentation mode prompt_seg",
        "### All modes",
        "### ONNX detection mode det",
        "### ONNX segmentation mode seg",
        "### ONNX depth mode depth",
        "### ONNX open-vocabulary detection mode prompt_det",
        "### ONNX open-vocabulary segmentation mode prompt_seg",
        "### ONNX all modes",
    ):
        assert heading in card
    assert "np.load" in card and "prototypes.npy" in card
    assert "omni inference benchmark" in card
    assert "--base-weights path/to/this/model-folder/pytorch_models/base.pt" in card
    assert "omni inference export --out-dir exports/bf16" in card
    assert "--dtype bf16" in card
    assert "No packaged INT8 quantization pipeline is shipped" in card
    assert "io_binding()" in card
    assert "normalized to `[0, 1]`" in card
    assert "post-processing or display normalization" in card
    assert "Per-image normalized relative inverse depth" in card


def test_model_card_handles_legacy_manifest_without_specs_or_banner() -> None:
    manifest = _model_manifest()
    del manifest["model"]["parameters"]
    del manifest["model"]["text_encoder"]
    del manifest["model"]["banner"]
    manifest["tags"] = []
    card = render_model_card(manifest)
    assert "assets/omni-rfdetr-banner" not in card
    assert "# Omni-RF-DETR large" in card
    assert "Base parameters | not recorded" in card
    assert "Total parameters | not recorded" in card
    assert "google/siglip2-base-patch16-224" in card


def test_model_card_python_snippets_parse() -> None:
    card = render_model_card(_model_manifest())
    blocks = [block.split("```", 1)[0] for block in card.split("```python\n")[1:]]
    assert len(blocks) >= 13
    for source in blocks:
        ast.parse(source)
    quick = card[card.index("## Quick start") : card.index("## ONNX inference")]
    onnx = card[card.index("## ONNX inference") : card.index("## Serving and optimization")]
    quick_blocks = [
        block.split("```", 1)[0]
        for block in quick.split("```python\n")[1:]
        if "snapshot_download" not in block
    ]
    assert len(quick_blocks) == 6
    for source in quick_blocks:
        assert "load_model_bundle" in source
        assert "model.predict" in source
    for source in (block.split("```", 1)[0] for block in onnx.split("```python\n")[1:]):
        assert "InferenceSession" in source or "build_text_bank" in source
        assert "session.run(OUTPUTS, feeds)" in source or "np.save" in source
        assert "..." not in source


def test_generated_examples_are_valid_python() -> None:
    manifest = _model_manifest()
    for filename in ("python_inference.py", "onnx_inference.py"):
        source = example_script(manifest, filename)
        ast.parse(source)
        assert "torch" not in source or "from omni" in source
    onnx_source = example_script(manifest, "onnx_inference.py")
    assert "--prototypes" in onnx_source
    assert "--save-prototypes" in onnx_source
    assert "prepare_text_support" in onnx_source
    assert "siglip2-base-patch16-224" in onnx_source
    assert "GraphOptimizationLevel.ORT_ENABLE_ALL" in onnx_source
