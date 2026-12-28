"""Render Hugging Face-style model cards for bundled models and adapters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from omni.models.examples import (
    render_adapter_python_example,
    render_onnx_example,
    render_python_example,
)

#: Canonical source repository shown on every generated card.
GITHUB_URL = "https://github.com/hinsonan/omni-rfdetr"

_MODE_DESCRIPTIONS = {
    "det": ("det", "Closed-set object boxes and class logits", "Frozen RF-DETR Seg base"),
    "seg": ("seg", "Closed-set boxes, logits and instance masks", "Frozen RF-DETR Seg base"),
    "depth": (
        "depth",
        "Relative inverse depth map [B, S, S], larger = nearer; not metres",
        "Attached depth head",
    ),
    "prompt_det": (
        "prompt_det",
        "Open-vocabulary boxes and calibrated scores from a class prototype bank",
        "Attached prompt head + prototypes",
    ),
    "prompt_seg": (
        "prompt_seg",
        "Open-vocabulary boxes, scores and masks",
        "Attached prompt head + prototypes",
    ),
}


def render_model_card(manifest: Mapping[str, Any]) -> str:
    """Render the combined model card from its bundle manifest.

    Args:
        manifest: Schema-1 combined bundle manifest.

    Returns:
        Complete Markdown document for ``README.md``.
    """
    model = manifest.get("model") or {}
    modes = list(model.get("modes") or [])
    lines: list[str] = [
        *_frontmatter(manifest, extra_tags=("object-detection", "instance-segmentation", "depth-estimation", "onnx")),
        f"# {manifest.get('name', model.get('variant', 'omni-model'))}",
        "",
        *_link_lines(manifest),
        "",
        "## Why this model is unique",
        "",
        _uniqueness_paragraph(model, modes),
        "",
        "## What you can use it for",
        "",
        *_use_case_lines(modes),
        "",
        "## Modes and outputs",
        "",
        "| Mode | Output | Enabled by |",
        "|---|---|---|",
        *_mode_rows(modes),
        "",
        "## Install and download",
        "",
        *_download_lines(manifest),
        "",
        "## Python inference",
        "",
        "```python",
        _python_snippet(manifest),
        "```",
        "",
        "The complete runnable script is in [`examples/python_inference.py`](examples/python_inference.py).",
        "",
        "## ONNX inference",
        "",
        *_onnx_usage_lines(manifest),
        "",
        "```python",
        _onnx_snippet(manifest),
        "```",
        "",
        "The complete runnable script is in [`examples/onnx_inference.py`](examples/onnx_inference.py).",
        "",
        "## Included adapter checkpoints",
        "",
        *_adapter_reference_section(manifest),
        "## Metrics",
        "",
        *_metrics_section(manifest),
        "",
        "## Datasets",
        "",
        *_dataset_section(manifest),
        "",
        "## Training details",
        "",
        *_training_section(manifest),
        "",
        "## Files",
        "",
        *_files_table(manifest),
        "",
        "## Provenance and limitations",
        "",
        *_limitation_lines(manifest),
        "",
        "## Links",
        "",
        f"- Source code and training/evaluation tooling: [{GITHUB_URL}]({GITHUB_URL})",
        f"- Depth and zero-shot docs: [{GITHUB_URL}/tree/main/src/omni]({GITHUB_URL}/tree/main/src/omni)",
        f"- Inference export docs: [{GITHUB_URL}/blob/main/src/omni/inference/README.md]"
        f"({GITHUB_URL}/blob/main/src/omni/inference/README.md)",
        "",
    ]
    return "\n".join(lines)


def render_adapter_card(manifest: Mapping[str, Any]) -> str:
    """Render a standalone depth or prompt adapter card from its manifest.

    Args:
        manifest: Schema-1 adapter bundle manifest.

    Returns:
        Complete Markdown document for ``README.md``.
    """
    adapter = manifest.get("adapter") or {}
    kind = str(adapter.get("kind", "adapter"))
    title = "Depth adapter" if kind == "depth" else "Prompt (open-vocabulary) adapter"
    lines: list[str] = [
        *_frontmatter(manifest, extra_tags=(kind, "adapter")),
        f"# {manifest.get('name', title)}",
        "",
        *_link_lines(manifest),
        "",
        "## What this adapter is",
        "",
        _adapter_summary(adapter, kind),
        "",
        "## Compatibility",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Variant | `{adapter.get('variant')}` |",
        f"| Input resolution | `{adapter.get('resolution')}` |",
        f"| Base fingerprint | `{adapter.get('base_fingerprint')}` |",
        f"| Checkpoint | `{adapter.get('checkpoint')}` |",
        f"| Checkpoint SHA-256 | `{adapter.get('sha256')}` |",
        "",
        "## Attach in Python",
        "",
        "```python",
        _attach_snippet(adapter),
        "```",
        "",
        "## Export to ONNX",
        "",
        "An adapter is a small sibling head: it is fully usable when attached to its",
        "matching frozen base. Export a complete self-contained ONNX graph with:",
        "",
        "```bash",
        _adapter_export_command(adapter),
        "```",
        "",
        "Add `--batch-sizes 1 8 16` for static-batch files or `--dynamic-batch` for one",
        "dynamic-batch graph. ONNX stays fp32; PyTorch supports bf16 on Ampere+ GPUs.",
        "",
        "## Python inference",
        "",
        "```python",
        _adapter_python_snippet(adapter),
        "```",
        "",
        "The complete runnable script is in [`examples/python_inference.py`](examples/python_inference.py).",
        "",
        "## ONNX inference",
        "",
        _adapter_onnx_notes(adapter),
        "",
        "```python",
        _adapter_onnx_snippet(adapter),
        "```",
        "",
        "The complete runnable script is in [`examples/onnx_inference.py`](examples/onnx_inference.py).",
        "",
        "## Metrics",
        "",
        *_metrics_section(manifest),
        "",
        "## Datasets",
        "",
        *_dataset_section(manifest),
        "",
        "## Training details",
        "",
        *_training_section(manifest),
        "",
        "## Files",
        "",
        *_files_table(manifest),
        "",
        "## Provenance and limitations",
        "",
        *_limitation_lines(manifest),
        "",
        "## Links",
        "",
        f"- Source code and training/evaluation tooling: [{GITHUB_URL}]({GITHUB_URL})",
        f"- Export and benchmark guide: [{GITHUB_URL}/blob/main/src/omni/inference/README.md]"
        f"({GITHUB_URL}/blob/main/src/omni/inference/README.md)",
        "",
    ]
    return "\n".join(lines)


def example_script(manifest: Mapping[str, Any], filename: str) -> str:
    """Return one generated example script's source for a bundle.

    Args:
        manifest: Combined or adapter bundle manifest.
        filename: Either ``python_inference.py`` or ``onnx_inference.py``.

    Returns:
        Python source text.

    Raises:
        ValueError: If the requested example filename is unknown.
    """
    if filename == "onnx_inference.py":
        return render_onnx_example(manifest)
    if filename == "python_inference.py":
        if manifest.get("kind") == "omni-adapter-bundle":
            return render_adapter_python_example(manifest)
        return render_python_example(manifest)
    raise ValueError(f"Unknown example script: {filename}")


def _frontmatter(manifest: Mapping[str, Any], *, extra_tags: tuple[str, ...]) -> list[str]:
    """Render Hugging Face YAML frontmatter for one card."""
    tags = list(dict.fromkeys(("omni-rfdetr", "rf-detr", *extra_tags, *(manifest.get("tags") or []))))
    lines = [
        "---",
        "library_name: omni-rfdetr",
        f"license: {manifest.get('license', 'apache-2.0')}",
        "tags:",
        *[f"  - {tag}" for tag in tags],
        "---",
        "",
    ]
    return lines


def _link_lines(manifest: Mapping[str, Any]) -> list[str]:
    """Render GitHub and optional Hugging Face links."""
    links = manifest.get("links") or {}
    github = str(links.get("github") or GITHUB_URL)
    lines = [f"- **GitHub repository:** [{github}]({github})"]
    huggingface = links.get("huggingface")
    if huggingface:
        lines.append(f"- **Hugging Face model:** [{huggingface}]({huggingface})")
    else:
        lines.append(
            "- **Hugging Face:** upload with `omni model upload . --repo-id <owner>/<name>` "
            "to publish this folder."
        )
    return lines


def _uniqueness_paragraph(model: Mapping[str, Any], modes: list[str]) -> str:
    """Explain what distinguishes this bundled model from separate task models."""
    variant = model.get("variant", "seg-large")
    prompt = any(name.startswith("prompt_") for name in modes)
    depth = "depth" in modes
    parts = [
        f"This bundle packages one frozen RF-DETR `{variant}` Seg backbone with task-specific sibling heads "
        "in a single model folder. The frozen backbone is shared; adapters modify only small attached heads "
        "and never rewrite the detector weights.",
        "It exposes closed-set object detection and instance segmentation directly from the RF-DETR base.",
    ]
    if depth:
        parts.append(
            "The depth head adds dense relative inverse depth from the same encoder, including mergeable "
            "depth-only encoder adapters that fold automatically for inference and export without changing "
            "the frozen detector path."
        )
    if prompt:
        parts.append(
            "The prompt head projects pooled regions and decoder query context into frozen SigLIP 2 text space, "
            "so the class vocabulary can be swapped at inference time (text prototypes) or supplied from visual "
            "support boxes, with checkpoint calibration restored for probabilities."
        )
    parts.append(
        "Both adapter checkpoints, runnable inference examples, adapter attach/export snippets, "
        "provenance snapshots and one combined ONNX graph live in this single folder."
    )
    return " ".join(parts)


def _use_case_lines(modes: list[str]) -> list[str]:
    """Render task-oriented use-case bullets for the enabled modes."""
    lines: list[str] = []
    if "det" in modes or "seg" in modes:
        lines.extend(
            [
                "- Standard object detection and instance segmentation on the frozen detector's known categories.",
                "- Batch or single-image inference where boxes and masks anchor downstream "
                "counting, tracking or masking.",
            ]
        )
    if "depth" in modes:
        lines.extend(
            [
                "- Relative scene depth ordering, occlusion cues, 3D layout or foreground/background analysis.",
                "- Augmenting detection/segmentation with dense relative depth in one forward pass.",
                "- Note: output is relative inverse depth, not calibrated metric distance.",
            ]
        )
    if any(name.startswith("prompt_") for name in modes):
        lines.extend(
            [
                "- Open-vocabulary detection and segmentation: change class names by supplying a new prototype bank.",
                "- Few-shot visual prompting: supply boxed example regions for new object names "
                "without retraining the base.",
                "- Rapid dataset annotation, retrieval and custom-vocabulary prototyping "
                "using the same frozen backbone.",
            ]
        )
    lines.extend(
        [
            "- Deployment via ONNX Runtime (fp32, dynamic batch) or PyTorch (including bf16 on supported GPUs).",
            "- Reproducible research: the folder embeds recipes, dataset snapshots and evaluation summaries.",
        ]
    )
    return lines


def _mode_rows(modes: list[str]) -> list[str]:
    """Return the markdown table rows for enabled modes."""
    rows = []
    for mode in modes:
        _name, output, requirement = _MODE_DESCRIPTIONS.get(mode, (mode, mode, "Attached head"))
        rows.append(f"| `{mode}` | {output} | {requirement} |")
    return rows or ["| `det`, `seg` | Closed-set boxes and masks | Frozen base |"]


def _download_lines(manifest: Mapping[str, Any]) -> list[str]:
    """Render install and Hugging Face download instructions."""
    huggingface = (manifest.get("links") or {}).get("huggingface")
    lines = [
        "```bash",
        f"git clone {GITHUB_URL}.git",
        f'python -m pip install -e "{GITHUB_URL.replace("https://", "git+https://")}"',
        "```",
        "",
        "Install the `export` extra from a source checkout for ONNX Runtime examples:",
        "`python -m pip install -e '.[export]'`.",
    ]
    if huggingface:
        lines.extend(
            [
                "",
                "Download this exact folder from Hugging Face:",
                "```bash",
                f"hf download {_huggingface_repo(manifest)} --local-dir omni-model",
                "```",
                "",
                "Or in Python:",
                "```python",
                "from huggingface_hub import snapshot_download",
                f'model_dir = snapshot_download("{_huggingface_repo(manifest)}")',
                "```",
            ]
        )
    base_included = (manifest.get("model") or {}).get("base_weights_included", False)
    if not base_included:
        lines.extend(
            [
                "",
                "The frozen base weights are not duplicated in this folder; loading downloads or reuses the "
                "official RF-DETR weights for the recorded variant. The ONNX graph already embeds the whole model.",
            ]
        )
    else:
        lines.append("")
        lines.append(
            "The frozen base checkpoint is included at `checkpoints/base.pt`, so Python "
            "loading is self-contained."
        )
    return lines


def _huggingface_repo(manifest: Mapping[str, Any]) -> str:
    """Extract ``owner/name`` from a stored Hugging Face URL."""
    url = str((manifest.get("links") or {}).get("huggingface") or "")
    parts = [part for part in url.rstrip("/").split("/") if part]
    return "/".join(parts[-2:]) if len(parts) >= 2 else "<owner>/<name>"


def _python_snippet(manifest: Mapping[str, Any]) -> str:
    """Render the short combined Python usage snippet shown in the card."""
    modes = (manifest.get("model") or {}).get("modes") or ["det", "seg"]
    tasks = ", ".join(repr(mode) for mode in modes)
    prompt = "prompt_det" in modes or "prompt_seg" in modes
    lines = [
        "from omni import load_model_bundle",
        "",
        'loaded = load_model_bundle("path/to/this/model-folder", device="cuda")',
        "model = loaded.model",
        "",
    ]
    if prompt:
        lines.extend(
            [
                "from omni.models.prompts import prepare_text_support",
                "from omni.zero_shot.core.text import build_text_bank",
                "",
                'labels = ["person", "bicycle", "car"]',
                "recipe = loaded.prompt['metadata']['recipe']",
                "templates = recipe.get('templates') or [recipe.get('template', 'a photo of a {class}')]",
                "bank = build_text_bank(labels, templates=templates)",
                "support = prepare_text_support(bank.support(model), model.prompt_head)",
                "",
            ]
        )
    lines.extend(
        [
            "prediction = model.predict(",
            '    "image.jpg",',
            f"    tasks={{{tasks}}},",
        ]
    )
    if prompt:
        lines.append("    support=support,")
    else:
        lines.append("    support=None,")
    lines.extend(
        [
            "    threshold=0.4,",
            "    prompt_threshold=0.35,",
            ")",
            "for key, value in prediction.items():",
            "    print(key, tuple(value.shape))",
        ]
    )
    return "\n".join(lines)


def _onnx_usage_lines(manifest: Mapping[str, Any]) -> list[str]:
    """Describe inputs and outputs of the bundled ONNX artifact(s)."""
    entries = (manifest.get("onnx") or {}).get("entries") or []
    if not entries:
        return ["No ONNX artifact was built into this folder; run `omni inference export` to add one."]
    lines = [
        "The folder ships a self-contained fp32 ONNX graph (batch axis dynamic; prompt class count dynamic).",
        "Inputs are `images` shaped `[B, 3, S, S]` (ImageNet-normalized) and, for prompt paths,",
        "`prototypes` shaped `[C, 768]` prepared text vectors (or `[C, 384]` raw visual prototypes).",
        "Prompt outputs are already calibration-applied when the checkpoint stored calibration.",
        "",
        "| Artifact | Paths | Batch | Inputs | Outputs |",
        "|---|---|---|---|---|",
    ]
    for entry in entries:
        lines.append(
            f"| `{entry.get('file')}` | {', '.join(entry.get('paths', []))} | {entry.get('batch_size')} | "
            f"{', '.join(entry.get('input_names', []))} | {', '.join(entry.get('output_names', []))} |"
        )
    return lines


def _onnx_snippet(manifest: Mapping[str, Any]) -> str:
    """Render the short ONNX Runtime usage snippet for the card."""
    entries = (manifest.get("onnx") or {}).get("entries") or []
    model = manifest.get("model") or {}
    resolution = model.get("resolution", 504)
    default_file = entries[0]["file"] if entries else "onnx/model.onnx"
    lines = [
        "import numpy as np",
        "import onnxruntime as ort",
        "from PIL import Image",
        "",
        f'file = "onnx/{_basename(default_file)}"',
        "session = ort.InferenceSession(file, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])",
        f"image = Image.open('image.jpg').convert('RGB').resize(({resolution}, {resolution}))",
        "x = np.asarray(image, dtype=np.float32) / 255.0",
        "mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)",
        "std = np.array([0.229, 0.224, 0.225], dtype=np.float32)",
        "x = (x - mean) / std",
        "images = x.transpose(2, 0, 1)[None].astype(np.float32)",
    ]
    if any("prototypes" in entry.get("input_names", []) for entry in entries):
        lines.extend(
            [
                "# prototypes = prepare_text_support(build_text_bank(labels).support(model),",
                "#                                     model.prompt_head).embeddings.numpy()",
                "outputs = session.run(None, {'images': images, 'prototypes': prototypes.astype(np.float32)})",
            ]
        )
    else:
        lines.append("outputs = session.run(None, {'images': images})")
    lines.extend(
        [
            "for meta, value in zip(session.get_outputs(), outputs):",
            "    print(meta.name, value.shape)",
        ]
    )
    return "\n".join(lines)


def _adapter_reference_section(manifest: Mapping[str, Any]) -> list[str]:
    """Render attach, export and note snippets for every included adapter head.

    Args:
        manifest: Combined bundle manifest.

    Returns:
        Markdown lines, including the blank line after the final adapter block.
    """
    checkpoints = manifest.get("checkpoints") or {}
    present = [
        (kind, record)
        for kind in ("depth", "prompt")
        if isinstance(record := checkpoints.get(kind), Mapping)
    ]
    if not present:
        return []
    lines = [
        "This is the only bundle you need: every trained sibling head is copied into the same folder with its",
        "hashes, provenance and attach/export instructions. The combined model and ONNX snippets above use all",
        "heads together; each adapter can also be loaded or re-exported on its own as shown below.",
        "",
    ]
    for kind, record in present:
        title = "Depth adapter" if kind == "depth" else "Prompt (open-vocabulary) adapter"
        lines.extend(
            [
                f"### {title}",
                "",
                f"- Checkpoint: `{record.get('path')}` (SHA-256 `{record.get('sha256')}`)",
                f"- Variant: `{(manifest.get('model') or {}).get('variant')}`; "
                f"resolution: `{(manifest.get('model') or {}).get('resolution')}`; "
                f"base fingerprint: `{(manifest.get('model') or {}).get('base_fingerprint')}`",
            ]
        )
        model = manifest.get("model") or {}
        if kind == "prompt" and model.get("prompt_logit_scale") is not None:
            lines.append(
                f"- Calibration restored by the loader: `logit_scale={model.get('prompt_logit_scale')}`, "
                f"`logit_bias={model.get('prompt_logit_bias')}`"
            )
        lines.extend(
            [
                "",
                "Attach and run only this adapter:",
                "",
                "```python",
                _bundle_adapter_attach_snippet(manifest, kind),
                "```",
                "",
                "Export only this adapter to ONNX:",
                "",
                "```bash",
                _bundle_adapter_export_command(manifest, kind),
                "```",
                "",
                _bundle_adapter_onnx_note(kind),
                "",
            ]
        )
    return lines


def _bundle_adapter_attach_snippet(manifest: Mapping[str, Any], kind: str) -> str:
    """Render a Python snippet loading only one adapter from the combined bundle.

    Args:
        manifest: Combined bundle manifest.
        kind: Either ``"depth"`` or ``"prompt"``.

    Returns:
        Python source text.
    """
    model = manifest.get("model") or {}
    variant = model.get("variant")
    filename = "depth_head.pt" if kind == "depth" else "prompt_head.pt"
    argument = "depth_checkpoint" if kind == "depth" else "prompt_checkpoint"
    lines = [
        "from pathlib import Path",
        "from omni import load_omni_model",
        "",
        'BUNDLE = Path("path/to/this/model-folder")',
        "loaded = load_omni_model(",
        f"    {variant!r},",
    ]
    if model.get("base_weights_included"):
        lines.append('    weights=BUNDLE / "checkpoints" / "base.pt",')
    lines.extend(
        [
            '    device="cuda",',
            f"    {argument}=BUNDLE / 'checkpoints' / {filename!r},",
            ")",
            "model = loaded.model",
        ]
    )
    if kind == "prompt":
        lines.extend(
            [
                "",
                "from omni.models.prompts import prepare_text_support",
                "from omni.zero_shot.core.text import build_text_bank",
                "",
                'labels = ["person", "bicycle", "car"]',
                "recipe = loaded.prompt['metadata']['recipe']",
                "templates = recipe.get('templates') or [recipe.get('template', 'a photo of a {class}')]",
                "bank = build_text_bank(labels, templates=templates)",
                "support = prepare_text_support(bank.support(model), model.prompt_head)",
                "prediction = model.predict(",
                '    "image.jpg",',
                '    tasks={"prompt_det", "prompt_seg"},',
                "    support=support,",
                "    prompt_threshold=0.35,",
                ")",
            ]
        )
    else:
        lines.extend(
            [
                "prediction = model.predict(",
                '    "image.jpg",',
                '    tasks={"depth"},',
                ")",
            ]
        )
    lines.extend(
        [
            "for key, value in prediction.items():",
            "    print(key, tuple(value.shape))",
        ]
    )
    return "\n".join(lines)


def _bundle_adapter_export_command(manifest: Mapping[str, Any], kind: str) -> str:
    """Render the adapter-only ONNX export command using bundled checkpoints.

    Args:
        manifest: Combined bundle manifest.
        kind: Either ``"depth"`` or ``"prompt"``.

    Returns:
        Shell command text.
    """
    model = manifest.get("model") or {}
    variant = model.get("variant")
    checkpoint = "depth_head.pt" if kind == "depth" else "prompt_head.pt"
    path_group = "depth" if kind == "depth" else "zsd"
    flag = "--depth-checkpoint" if kind == "depth" else "--prompt-checkpoint"
    command = (
        f"omni inference export --out-dir exports/{kind} --paths {path_group} --formats onnx --dynamic-batch \\\n"
        f"  --variant {variant}"
    )
    if model.get("base_weights_included"):
        command += " --base-weights path/to/this/model-folder/checkpoints/base.pt"
    command += f" \\\n  {flag} path/to/this/model-folder/checkpoints/{checkpoint}"
    return command


def _bundle_adapter_onnx_note(kind: str) -> str:
    """Describe adapter-specific ONNX inputs and outputs.

    Args:
        kind: Either ``"depth"`` or ``"prompt"``.

    Returns:
        One Markdown paragraph.
    """
    if kind == "prompt":
        return (
            "The exported prompt graph needs `images [B, 3, S, S]` and `prototypes [C, 768]` prepared text "
            "vectors (or `[C, 384]` raw visual prototypes); build them with `prepare_text_support`, or reuse "
            "the combined graph already in `onnx/`."
        )
    return (
        "The exported depth graph needs only `images [B, 3, S, S]` and returns relative inverse depth "
        "`[B, S, S]`; the combined graph in `onnx/` already contains this path too."
    )


def _metrics_section(manifest: Mapping[str, Any]) -> list[str]:
    """Render metric tables from supplied evaluation summaries."""
    evaluations = (manifest.get("provenance") or {}).get("evaluations") or []
    if not evaluations:
        return [
            "No evaluation summaries were supplied when this bundle was built.",
            "Add them later with `--prompt-eval <dir>` / `--depth-eval <dir>` on a new bundle build.",
        ]
    lines: list[str] = []
    prompt_rows: list[str] = []
    depth_rows: list[str] = []
    for evaluation in evaluations:
        task = evaluation.get("task")
        name = evaluation.get("name")
        summary = evaluation.get("summary") or {}
        if task == "prompt":
            benchmarks = summary.get("benchmarks")
            if isinstance(benchmarks, Mapping):
                for bench, metrics in benchmarks.items():
                    if not isinstance(metrics, Mapping):
                        continue
                    prompt_rows.append(
                        f"| `{name}` | `{bench}` | {_fmt(metrics.get('mAP50'))} | {_fmt(metrics.get('mAP50_95'))} | "
                        f"{_fmt(metrics.get('num_images'))} | {_fmt(metrics.get('num_gt'))} | "
                        f"[summary]({evaluation.get('snapshot_dir')}/summary.json) |"
                    )
            else:
                prompt_rows.append(
                    f"| `{name}` | — | — | — | — | — | "
                    f"[summary]({evaluation.get('snapshot_dir')}/summary.json) |"
                )
        elif task == "depth":
            datasets = summary.get("datasets")
            if isinstance(datasets, Mapping):
                for dataset_name, dataset in datasets.items():
                    if not isinstance(dataset, Mapping):
                        continue
                    metrics = dataset.get("metrics") or dataset.get("successful_only_metrics") or {}
                    status = "complete" if dataset.get("all_selected_succeeded") else "partial"
                    if dataset.get("full_benchmark"):
                        status += ", full"
                    else:
                        status += ", subset"
                    depth_rows.append(
                        f"| `{name}` | `{dataset_name}` | {_fmt(dataset.get('coverage'))} ({status}) | "
                        f"{_fmt(metrics.get('abs_rel'))} | {_fmt(metrics.get('rmse'))} | "
                        f"{_fmt(metrics.get('delta1'))} | {_fmt(metrics.get('pair_accuracy'))} | "
                        f"[summary]({evaluation.get('snapshot_dir')}/summary.json) |"
                    )
    if prompt_rows:
        lines.extend(
            [
                "### Prompt / zero-shot evaluation",
                "",
                "| Evaluation | Benchmark | mAP50 | mAP50-95 | Images | GT | Source |",
                "|---|---|---:|---:|---:|---:|---|",
                *prompt_rows,
                "",
            ]
        )
    if depth_rows:
        lines.extend(
            [
                "### Depth evaluation",
                "",
                "| Evaluation | Dataset | Coverage | abs_rel | rmse | delta1 | DA-2K pair acc | Source |",
                "|---|---|---|---:|---:|---:|---:|---|",
                *depth_rows,
                "",
                "Depth metrics are aligned relative-depth scores, not metric depth; subset or partial runs are",
                "diagnostic and are never full-benchmark claims. Checkpoint selection never used held-out benchmarks.",
                "",
            ]
        )
    if not prompt_rows and not depth_rows:
        lines.append("Evaluation artifacts were supplied but contain no recognized metric tables; see the snapshots.")
    return lines


def _fmt(value: Any) -> str:
    """Format a metric value compactly for a Markdown table."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}" if abs(value) < 10 else f"{value:.2f}"
    return str(value)


def _dataset_section(manifest: Mapping[str, Any]) -> list[str]:
    """Render the datasets table with links, counts and snapshots."""
    datasets = (manifest.get("provenance") or {}).get("datasets") or []
    if not datasets:
        return ["No dataset metadata was recorded for this bundle."]
    lines = [
        "| Role | Dataset | Links | Details | Snapshots |",
        "|---|---|---|---|---|",
    ]
    for dataset in datasets:
        links = dataset.get("links") or []
        link_text = ", ".join(f"[{item['label']}]({item['url']})" for item in links) or "—"
        summary = dataset.get("summary") or {}
        detail_parts = []
        if summary.get("protocol"):
            detail_parts.append(f"protocol `{summary['protocol']}`")
        if summary.get("counts"):
            detail_parts.append(f"counts `{_compact(summary['counts'])}`")
        if summary.get("classes"):
            classes = summary["classes"]
            detail_parts.append(f"classes {classes.get('base')} base / {classes.get('novel')} novel")
        if summary.get("teacher"):
            detail_parts.append(f"teacher `{_compact(summary['teacher'])}`")
        if dataset.get("sha256"):
            detail_parts.append(f"sha256 `{str(dataset['sha256'])[:16]}…`")
        snapshots = ", ".join(
            f"[{_basename(path)}]({path})" for path in dataset.get("snapshot_files", [])
        ) or "—"
        lines.append(
            f"| `{dataset.get('role')}` | `{dataset.get('name')}` | {link_text} | "
            f"{'; '.join(detail_parts) or '—'} | {snapshots} |"
        )
    sources: list[str] = []
    for dataset in datasets:
        for source in dataset.get("sources") or []:
            terms = source.get("terms")
            label = f"{source.get('name')} {source.get('version') or ''}".strip()
            text = f"- **{label}**: {source.get('license_note') or 'see source'}"
            if terms:
                text += f" ([terms/source]({terms}))"
            sources.append(text)
    if sources:
        lines.extend(["", "### Dataset sources and terms", "", *dict.fromkeys(sources)])
    return lines


def _compact(value: Any) -> str:
    """Render a mapping or list compactly inside a table cell."""
    if isinstance(value, Mapping):
        return ", ".join(f"{key}={_fmt(item)}" for key, item in value.items() if not isinstance(item, (Mapping, list)))
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def _training_section(manifest: Mapping[str, Any]) -> list[str]:
    """Render training parameters and provenance snapshots."""
    training = (manifest.get("provenance") or {}).get("training") or {}
    depth = training.get("depth")
    prompt = training.get("prompt")
    if not depth and not prompt:
        return ["No training metadata was recorded for this bundle."]
    lines: list[str] = []
    if depth:
        lines.extend(_training_block("Depth head", depth, "provenance/training/depth.json"))
    if prompt:
        lines.extend(_training_block("Prompt head", prompt, "provenance/training/prompt.json"))
    return lines


def _training_block(title: str, snapshot: Mapping[str, Any], link: str) -> list[str]:
    """Render one adapter's checkpoint, recipe and run summary."""
    metadata = snapshot.get("metadata") or {}
    recipe = snapshot.get("recipe") or metadata.get("recipe") or {}
    provenance = metadata.get("provenance") or {}
    lines = [
        f"### {title}",
        "",
        f"- Checkpoint: `{snapshot.get('checkpoint')}` (SHA-256 `{snapshot.get('sha256')}`)",
        f"- Variant: `{snapshot.get('variant')}`; status: `{snapshot.get('training_status')}`; "
        f"base fingerprint: `{snapshot.get('base_fingerprint')}`",
    ]
    if metadata.get("selection"):
        lines.append(f"- Selection rule: {metadata.get('selection')}")
    if metadata.get("epoch") is not None or metadata.get("best_val_loss") is not None:
        lines.append(
            f"- Best epoch / validation: `{metadata.get('epoch')}` / "
            f"`{metadata.get('best_val_loss', metadata.get('best_val_map50'))}`"
        )
    run = snapshot.get("run") or {}
    command = run.get("command") if isinstance(run, Mapping) else None
    if isinstance(command, Mapping) and command.get("line"):
        lines.extend(["", "```bash", str(command["line"]), "```"])
    if recipe:
        lines.extend(["", "| Recipe field | Value |", "|---|---|"])
        for key in sorted(recipe):
            value = recipe[key]
            if isinstance(value, list):
                rendered = ", ".join(str(item) for item in value)
            else:
                rendered = str(value)
            lines.append(f"| `{key}` | `{rendered}` |")
    if provenance:
        lines.extend(["", f"- Sanitized provenance snapshot: [{link}]({link})"])
        images = provenance.get("images") if isinstance(provenance, Mapping) else None
        if isinstance(images, Mapping):
            lines.append(
                f"- Depth training images: {_compact(images.get('counts') or {})}; teacher "
                f"`{_compact(images.get('teacher') or {})}`"
            )
    lines.append("")
    return lines


def _files_table(manifest: Mapping[str, Any]) -> list[str]:
    """Render the bundle file table with sizes and checksums."""
    lines = ["| File | Bytes | SHA-256 |", "|---|---:|---|"]
    for entry in manifest.get("files") or []:
        lines.append(f"| `{entry['path']}` | {entry.get('bytes', 0)} | `{entry.get('sha256', '')}` |")
    manifest_name = "adapter.json" if manifest.get("kind") == "omni-adapter-bundle" else "model.json"
    lines.extend([f"| `{manifest_name}` | — | manifest for every file, link and input/output shape |"])
    return lines


def _limitation_lines(manifest: Mapping[str, Any]) -> list[str]:
    """Render provenance references and safety/behavioral limitations."""
    model = manifest.get("model") or {}
    modes = model.get("modes") or []
    manifest_name = "adapter.json" if manifest.get("kind") == "omni-adapter-bundle" else "model.json"
    lines = [
        "- Training recipes, commands, split digests and evaluation protocols are snapshotted under "
        f"[`provenance/`](provenance/) and hashed in [`{manifest_name}`]({manifest_name}).",
        "- The frozen RF-DETR base is shared; depth and prompt adapters do not alter closed-set detector weights.",
        "- Pose estimation is not implemented. Prompt scores depend on the supplied class prototype bank and "
        "cannot recover objects the frozen detector never proposes.",
    ]
    if "depth" in modes:
        lines.append(
            "- Depth output is relative inverse depth with no per-image metric scale; do not read it as metres."
        )
    if any(mode.startswith("prompt_") for mode in modes):
        lines.append(
            "- ONNX prompt prototypes must be prepared by the prompt head (`prepare_text_support` for SigLIP2 "
            "text banks) or raw visual prototypes; text encoding and postprocessing are not part of the graph."
        )
    lines.append("- Dataset and upstream model licenses/terms remain those of their sources; review links above.")
    return lines


def _adapter_summary(adapter: Mapping[str, Any], kind: str) -> str:
    """Describe a standalone adapter and how it interacts with its base."""
    if kind == "prompt":
        return (
            "This is a checkpoint-only open-vocabulary prompt adapter trained on top of a frozen RF-DETR base. "
            "It projects pooled region features and decoder query context into frozen SigLIP 2 text space, enables "
            "query-to-text cross-attention, template weighting and calibration, and can be attached to any matching "
            "base without changing the base weights. Swapping the prototype bank changes the vocabulary; visual "
            "support boxes can provide few-shot prototypes."
        )
    return (
        "This is a checkpoint-only depth adapter for a frozen RF-DETR base. It adds a DPT-style relative inverse "
        "depth head (plus any optional RGB refiner, scene attention and mergeable depth-only encoder adapters) "
        "without modifying the frozen detector weights. During eval/export the encoder adapter deltas fold into "
        "depth-only linear weights automatically."
    )


def _attach_snippet(adapter: Mapping[str, Any]) -> str:
    """Render Python code that attaches this adapter to its base."""
    kind = adapter.get("kind")
    variant = adapter.get("variant")
    if kind == "prompt":
        return "\n".join(
            [
                "from omni import load_omni_model",
                "",
                f"loaded = load_omni_model({variant!r}, device='cuda', prompt_checkpoint='prompt_head.pt')",
                "model = loaded.model  # eval mode; calibration restored",
            ]
        )
    return "\n".join(
        [
            "from omni import load_omni_model",
            "",
            f"loaded = load_omni_model({variant!r}, device='cuda', depth_checkpoint='depth_head.pt')",
            "model = loaded.model",
        ]
    )


def _adapter_export_command(adapter: Mapping[str, Any]) -> str:
    """Render the shell command exporting this adapter to ONNX."""
    kind = adapter.get("kind")
    variant = adapter.get("variant")
    if kind == "prompt":
        return (
            "omni inference export --out-dir exports/ --paths zsd --formats onnx --dynamic-batch \\\n"
            f"  --variant {variant} --prompt-checkpoint prompt_head.pt"
        )
    return (
        "omni inference export --out-dir exports/ --paths depth --formats onnx --dynamic-batch \\\n"
        f"  --variant {variant} --depth-checkpoint depth_head.pt"
    )


def _adapter_python_snippet(adapter: Mapping[str, Any]) -> str:
    """Render the adapter card's Python inference snippet."""
    if adapter.get("kind") == "prompt":
        return "\n".join(
            [
                "from omni import load_omni_model",
                "from omni.models.prompts import prepare_text_support",
                "from omni.zero_shot.core.text import build_text_bank",
                "",
                f"loaded = load_omni_model({adapter.get('variant')!r}, device='cuda',",
                "                          prompt_checkpoint='prompt_head.pt')",
                "model = loaded.model",
                "recipe = loaded.prompt['metadata']['recipe']",
                "bank = build_text_bank(['person', 'bicycle'], templates=recipe.get('templates'))",
                "support = prepare_text_support(bank.support(model), model.prompt_head)",
                "prediction = model.predict('image.jpg', tasks={'prompt_det', 'prompt_seg'}, support=support)",
                "print({k: tuple(v.shape) for k, v in prediction.items()})",
            ]
        )
    return "\n".join(
        [
            "from omni import load_omni_model",
            "",
            f"loaded = load_omni_model({adapter.get('variant')!r}, device='cuda', depth_checkpoint='depth_head.pt')",
            "prediction = loaded.model.predict('image.jpg', tasks={'depth'})",
            "print(prediction['depth'].shape, prediction['depth'].min(), prediction['depth'].max())",
        ]
    )


def _adapter_onnx_notes(adapter: Mapping[str, Any]) -> str:
    """Return ONNX usage notes tailored to the adapter kind."""
    if adapter.get("kind") == "prompt":
        return (
            "After exporting, prompt graphs require `prototypes` as a `[C, 768]` prepared text bank or "
            "`[C, 384]` raw visual bank. Build prototypes with "
            "`prepare_text_support(build_text_bank(labels).support(model), model.prompt_head)` "
            "and save them once, or let `examples/onnx_inference.py --labels ...` do it."
        )
    return (
        "After exporting, depth graphs take only `images` shaped `[B, 3, S, S]` and return a `[B, S, S]` "
        "relative inverse depth tensor. Preprocessing and output resizing are outside the graph."
    )


def _adapter_onnx_snippet(adapter: Mapping[str, Any]) -> str:
    """Render the adapter card's ONNX Runtime snippet."""
    resolution = int(adapter.get("resolution") or 504)
    if adapter.get("kind") == "prompt":
        return "\n".join(
            [
                "import numpy as np, onnxruntime as ort",
                "session = ort.InferenceSession('exports/prompt_det_dynamic.onnx',",
                "                           providers=['CUDAExecutionProvider'])",
                f"images = np.zeros((1, 3, {resolution}, {resolution}), dtype=np.float32)",
                "prototypes = np.load('prototypes.npy').astype(np.float32)  # prepared [C, 768]",
                "prompt_boxes, prompt_scores = session.run(None, {'images': images, 'prototypes': prototypes})",
                "print(prompt_boxes.shape, prompt_scores.shape)",
            ]
        )
    return "\n".join(
        [
            "import numpy as np, onnxruntime as ort",
            "session = ort.InferenceSession('exports/depth_dynamic.onnx', providers=['CUDAExecutionProvider'])",
            f"images = np.zeros((1, 3, {resolution}, {resolution}), dtype=np.float32)",
            "(depth,) = session.run(None, {'images': images})",
            "print(depth.shape)  # [B, S, S] relative inverse depth",
        ]
    )


def _basename(path: str) -> str:
    """Return the final component of a POSIX-style relative path.

    Args:
        path: Relative bundle artifact path such as ``onnx/depth_dynamic.onnx``.

    Returns:
        The file name portion.
    """
    return str(path).rsplit("/", 1)[-1]
