"""Render Hugging Face-style model cards for bundled models."""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
from typing import Any

from omni.models.examples import render_onnx_example, render_python_example

#: Canonical source repository shown on every generated card.
GITHUB_URL = "https://github.com/hinsonan/omni-rfdetr"

_BANNER_ALT = (
    "Omni-RF-DETR: a pixel-art icy robot with twin crystal horns, a raised open hand on an icicle-covered arm, "
    "glowing depth, zero-shot and few-shot task plaques on its chest, and a heavy gauntlet"
)

_DEFAULT_TAGS = (
    "omni-rfdetr",
    "rf-detr",
    "rf-detr-seg",
    "object-detection",
    "instance-segmentation",
    "depth-estimation",
    "relative-depth",
    "zero-shot-object-detection",
    "open-vocabulary-detection",
    "siglip2",
    "onnx",
    "onnxruntime",
    "pytorch",
)

_TOC_HEADINGS = (
    "Model parameters",
    "Quick start",
    "ONNX inference",
    "Serving and optimization",
    "Model tasks",
    "What you can use it for",
    "Modes and outputs",
    "Included adapter checkpoints",
    "Metrics",
    "Datasets",
    "Training details",
    "Files",
    "Provenance and limitations",
    "Links",
)

_TASK_DESCRIPTIONS = {
    "det": (
        "Closed-set object detection",
        "Finds boxes, class labels, and scores for the frozen detector's known categories.",
    ),
    "seg": (
        "Closed-set instance segmentation",
        "Adds a per-instance mask to each closed-set detection.",
    ),
    "depth": (
        "Relative inverse depth",
        "Predicts a dense depth-order map from the same encoder, normalized per image to "
        "[0, 1]; larger values are nearer, and units are relative rather than metres. Apply "
        "your own post-processing or display normalization (percentile, quantile, log, colormap) as needed.",
    ),
    "prompt_det": (
        "Open-vocabulary detection",
        "Finds arbitrary classes described by supplied text prototypes or boxed visual examples, without retraining.",
    ),
    "prompt_seg": (
        "Open-vocabulary segmentation",
        "Adds a query-linked mask to each open-vocabulary detection.",
    ),
}

_MODE_DESCRIPTIONS = {
    "det": ("det", "Closed-set object boxes and class logits", "Frozen RF-DETR Seg base"),
    "seg": ("seg", "Closed-set boxes, logits and instance masks", "Frozen RF-DETR Seg base"),
    "depth": (
        "depth",
        "Per-image normalized relative inverse depth map [B, S, S] in [0, 1], larger = nearer; not metres",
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

_MODE_HEADINGS = {
    "det": "Detection mode det",
    "seg": "Segmentation mode seg",
    "depth": "Depth mode depth",
    "prompt_det": "Open-vocabulary detection mode prompt_det",
    "prompt_seg": "Open-vocabulary segmentation mode prompt_seg",
}

_ONNX_MODE_OUTPUTS = {
    "det": ("boxes", "logits"),
    "seg": ("boxes", "logits", "masks"),
    "depth": ("depth",),
    "prompt_det": ("prompt_boxes", "prompt_scores"),
    "prompt_seg": ("prompt_boxes", "prompt_scores", "prompt_masks"),
}


def render_model_card(manifest: Mapping[str, Any]) -> str:
    """Render the combined model card from its bundle manifest.

    Args:
        manifest: Schema-1 combined bundle manifest.

    Returns:
        Complete Markdown document for ``README.md``.
    """
    model = manifest.get("model") or {}
    modes = _manifest_modes(manifest)
    onnx_entries = (manifest.get("onnx") or {}).get("entries") or []
    onnx_modes = [mode for mode in modes if _onnx_entry_for_mode(manifest, mode) is not None]
    lines: list[str] = [
        *_frontmatter(manifest),
        *_banner_lines(model),
        f"# {_bundle_title(model)}",
        "",
        *_tagline(model, modes),
        "",
        *_badge_row(manifest),
        "",
        *_at_a_glance(manifest),
        "",
        *_table_of_contents(modes, onnx_modes, bool(onnx_entries), _onnx_has_prototypes(onnx_entries)),
        "",
        "## Model parameters",
        "",
        *_model_parameters_section(manifest),
        "",
        "## Quick start",
        "",
        *_download_lines(manifest),
        "",
        *_python_quickstart_sections(manifest),
        "The complete all-mode runnable script is in "
        "[`examples/python_inference.py`](examples/python_inference.py).",
        "",
        "## ONNX inference",
        "",
        *_onnx_usage_lines(manifest),
        "",
        *_onnx_offline_block(manifest),
        *_onnx_mode_blocks(manifest),
        "The complete all-output runnable script is in "
        "[`examples/onnx_inference.py`](examples/onnx_inference.py); "
        "pass `--prototypes PATH` to load cached prototypes or `--save-prototypes PATH` to write them once.",
        "",
        "## Serving and optimization",
        "",
        *_serving_section(manifest),
        "",
        "## Model tasks",
        "",
        *_model_task_lines(modes),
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
        *_link_lines(manifest),
        f"- Depth and zero-shot docs: [{GITHUB_URL}/tree/main/src/omni]({GITHUB_URL}/tree/main/src/omni)",
        f"- Inference export docs: [{GITHUB_URL}/blob/main/src/omni/inference/README.md]"
        f"({GITHUB_URL}/blob/main/src/omni/inference/README.md)",
        "---",
        "",
    ]
    return "\n".join(lines)


def example_script(manifest: Mapping[str, Any], filename: str) -> str:
    """Return one generated example script's source for a model bundle.

    Args:
        manifest: Model bundle manifest.
        filename: Either ``python_inference.py`` or ``onnx_inference.py``.

    Returns:
        Python source text.

    Raises:
        ValueError: If the requested example filename is unknown.
    """
    if filename == "onnx_inference.py":
        return render_onnx_example(manifest)
    if filename == "python_inference.py":
        return render_python_example(manifest)
    raise ValueError(f"Unknown example script: {filename}")


def _manifest_modes(manifest: Mapping[str, Any]) -> list[str]:
    """Return the enabled inference modes recorded in the manifest."""
    raw = (manifest.get("model") or {}).get("modes")
    if isinstance(raw, (list, tuple)):
        modes = [str(mode) for mode in raw if str(mode) in _TASK_DESCRIPTIONS]
        if modes:
            return modes
    return ["det", "seg"]


def _mode_heading(mode: str) -> str:
    """Return the plain Markdown heading for one Quick start mode section."""
    return _MODE_HEADINGS.get(mode, f"Mode {mode}")


def _onnx_mode_heading(mode: str) -> str:
    """Return the unique heading for one ONNX mode subsection."""
    heading = _mode_heading(mode)
    return f"ONNX {heading[0].lower()}{heading[1:]}"


def _github_anchor(heading: str) -> str:
    """Convert a heading to the slug used by GitHub Markdown anchors."""
    slug = "".join(char for char in heading.lower() if char.isalnum() or char in " -_")
    return slug.replace(" ", "-")


def _table_of_contents(
    modes: list[str], onnx_modes: list[str], has_onnx: bool, has_prototypes: bool
) -> list[str]:
    """Render the linked section list with mode subsections."""
    lines = ["## Table of contents", ""]
    for heading in _TOC_HEADINGS:
        lines.append(f"- [{heading}](#{_github_anchor(heading)})")
        if heading == "Quick start":
            for mode in modes:
                title = _mode_heading(mode)
                lines.append(f"  - [{title}](#{_github_anchor(title)})")
            lines.append("  - [All modes](#all-modes)")
        if heading == "ONNX inference" and has_onnx:
            if has_prototypes:
                title = "Precompute text prototypes (once per class list)"
                lines.append(f"  - [{title}](#{_github_anchor(title)})")
            for mode in onnx_modes:
                title = _onnx_mode_heading(mode)
                lines.append(f"  - [{title}](#{_github_anchor(title)})")
            title = "ONNX all modes"
            lines.append(f"  - [{title}](#{_github_anchor(title)})")
    return lines


def _bundle_title(model: Mapping[str, Any]) -> str:
    """Return the display heading ``Omni-RF-DETR <size>`` from the variant."""
    variant = str(model.get("variant") or "seg-nano")
    size = variant.removeprefix("seg-")
    return f"Omni-RF-DETR {size}"


def _banner_lines(model: Mapping[str, Any]) -> list[str]:
    """Render the centered banner image when the manifest records one."""
    banner = model.get("banner")
    if not isinstance(banner, Mapping):
        return []
    source = banner.get("png") or banner.get("svg")
    if not source:
        return []
    return [
        '<p align="center">',
        f'  <img src="{escape(str(source), quote=True)}" alt="{escape(_BANNER_ALT, quote=True)}" width="100%">',
        "</p>",
        "",
    ]


def _tagline(model: Mapping[str, Any], modes: list[str]) -> list[str]:
    """Render a short capability hook under the title."""
    capabilities: list[str] = []
    if {"det", "seg"} <= set(modes):
        capabilities.append("Detect & segment")
    elif "det" in modes:
        capabilities.append("Detect objects")
    elif "seg" in modes:
        capabilities.append("Segment objects")
    if "depth" in modes:
        capabilities.append("Relative depth")
    if any(name.startswith("prompt_") for name in modes):
        capabilities.append("Open-vocabulary prompting")
    hook = " · ".join(capabilities) or "Object detection & segmentation"
    variant = model.get("variant", "seg-large")
    title = _bundle_title(model)
    return [
        '<p align="center"><strong>One frozen RF-DETR base. Snap-on perception heads.</strong></p>',
        "",
        f"**{hook}**",
        "",
        f"{title} wraps one frozen RF-DETR `{variant}` backbone and packages the base plus "
        "attached heads as one portable model folder.",
    ]


def _badge_row(manifest: Mapping[str, Any]) -> list[str]:
    """Render the compact centered badge and link row."""
    links = manifest.get("links") or {}
    github = str(links.get("github") or GITHUB_URL)
    license_name = str(manifest.get("license") or "apache-2.0")
    badges = [
        f'<a href="{escape(github, quote=True)}"><img alt="GitHub" '
        'src="https://img.shields.io/badge/GitHub-omni--rfdetr-181717?logo=github&logoColor=white"></a>',
    ]
    huggingface = links.get("huggingface")
    if huggingface:
        badges.append(
            f'<a href="{escape(str(huggingface), quote=True)}"><img alt="Hugging Face model" '
            'src="https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?logo=huggingface'
            '&logoColor=FFD21E&labelColor=0B1220"></a>'
        )
    badges.extend(
        [
            '<a href="https://onnxruntime.ai/"><img alt="ONNX Runtime" '
            'src="https://img.shields.io/badge/ONNX%20Runtime-005CED?logo=onnx&logoColor=white"></a>',
            '<a href="https://pytorch.org/"><img alt="PyTorch" '
            'src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white"></a>',
            f'<img alt="License: {escape(license_name, quote=True)}" '
            f'src="https://img.shields.io/badge/License-{_badge_token(license_name)}-blue">',
        ]
    )
    for label, url in _dataset_link_items(manifest):
        badges.append(
            f'<a href="{escape(url, quote=True)}"><img alt="Dataset: {escape(label, quote=True)}" '
            f'src="https://img.shields.io/badge/Dataset-{_badge_token(label)}-1C3957?logo=huggingface'
            '&logoColor=FFD21E&labelColor=0B1220"></a>'
        )
    return ['<p align="center">', *[f"  {badge}" for badge in badges], "</p>"]


def _badge_token(value: str) -> str:
    """Escape one text token for a shields.io static badge path."""
    return str(value).replace("-", "--").replace("_", "__").replace(" ", "%20")


def _dataset_link_items(manifest: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Return unique real dataset URLs recorded in dataset provenance links."""
    datasets = (manifest.get("provenance") or {}).get("datasets") or []
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for dataset in datasets:
        if not isinstance(dataset, Mapping):
            continue
        for link in dataset.get("links") or []:
            if not isinstance(link, Mapping):
                continue
            url = link.get("url")
            kind = link.get("kind")
            if not isinstance(url, str) or not url.startswith(("http://", "https://")):
                continue
            if kind not in (None, "", "dataset"):
                continue
            if url in seen:
                continue
            seen.add(url)
            items.append((str(link.get("label") or "dataset"), url))
    return items


def _at_a_glance(manifest: Mapping[str, Any]) -> list[str]:
    """Render the compact model/artifact summary table shown at the top."""
    model = manifest.get("model") or {}
    checkpoints = manifest.get("checkpoints") or {}
    combined = (checkpoints.get("combined") or {}).get("path") or "pytorch_models/omni_rfdetr.pt"
    entries = (manifest.get("onnx") or {}).get("entries") or []
    onnx_file = entries[0].get("file") if entries else None
    onnx_path = f"onnx/{onnx_file}" if onnx_file and not str(onnx_file).startswith("onnx/") else onnx_file
    onnx_cell = f"`{onnx_path}`" if onnx_path else "not included"
    resolution = model.get("resolution", 504)
    depth_resolution = model.get("depth_resolution")
    prompt_resolution = model.get("prompt_resolution")
    input_label = f"{resolution} × {resolution} RGB"
    if isinstance(prompt_resolution, int) and prompt_resolution != resolution:
        input_label += f" (prompt resized in-graph to {prompt_resolution} × {prompt_resolution})"
    if isinstance(depth_resolution, int) and depth_resolution != resolution:
        input_label += f" (depth: {depth_resolution} × {depth_resolution})"
    return [
        "| Full PyTorch model | Combined ONNX | RF-DETR base | Input |",
        "|---|---|---|---|",
        f"| `{combined}` | {onnx_cell} | `{model.get('variant', 'seg-large')}` | "
        f"{input_label} |",
    ]


def _model_parameters_section(manifest: Mapping[str, Any]) -> list[str]:
    """Render the parameter, input and text-encoder specification table."""
    model = manifest.get("model") or {}
    parameters = model.get("parameters")
    if not isinstance(parameters, Mapping):
        parameters = {}
    preprocessing = model.get("preprocessing")
    if not isinstance(preprocessing, Mapping):
        preprocessing = {}
    resolution = model.get("resolution")
    if not isinstance(resolution, int) or isinstance(resolution, bool):
        resolution = 504
    prompt_resolution = model.get("prompt_resolution")
    if not isinstance(prompt_resolution, int) or isinstance(prompt_resolution, bool):
        prompt_resolution = resolution
    depth_resolution = model.get("depth_resolution")
    if not isinstance(depth_resolution, int) or isinstance(depth_resolution, bool):
        depth_resolution = resolution
    mean = preprocessing.get("mean") or [0.485, 0.456, 0.406]
    std = preprocessing.get("std") or [0.229, 0.224, 0.225]
    resize = preprocessing.get("resize") or "square"
    encoder = model.get("text_encoder")
    if not isinstance(encoder, Mapping):
        encoder = {}
    text_model = encoder.get("model") or "google/siglip2-base-patch16-224"
    dim = encoder.get("dim", 768)
    max_tokens = encoder.get("max_tokens", 64)
    lowercase = _fmt_bool(encoder.get("lowercase", True))
    used_for = encoder.get("used_for") or "text_prototypes_only"
    variant = model.get("variant") or "seg-large"
    lines = [
        "| Property | Value |",
        "|---|---|",
        f"| RF-DETR base variant | `{variant}` |",
        f"| Input resolution | {resolution} × {resolution} RGB |",
        f"| Prompt resolution | {prompt_resolution} × {prompt_resolution} "
        f"(resized inside the graph when prompt paths are requested) |",
        f"| Depth resolution | {depth_resolution} × {depth_resolution} |",
        f"| Base parameters | {_param_millions(parameters, 'base')} |",
        f"| Depth-head parameters | {_param_millions(parameters, 'depth_head')} |",
        f"| Prompt-head parameters | {_param_millions(parameters, 'prompt_head')} |",
        f"| Total parameters | {_param_millions(parameters, 'total')} |",
        f"| Adapter parameters | {_adapter_count(parameters)} |",
        f"| Preprocessing | mean `{_fmt_numbers(mean)}`, std `{_fmt_numbers(std)}`, "
        f"`{resize}` resize to {resolution} × {resolution} |",
        f"| SigLIP 2 text encoder | `{text_model}`, dim `{dim}`, max tokens `{max_tokens}`, "
        f"lowercase `{lowercase}`, usage `{used_for}` (text prototypes only; no image tower) |",
    ]
    scale = model.get("prompt_logit_scale")
    bias = model.get("prompt_logit_bias")
    if scale is not None or bias is not None:
        lines.append(
            f"| Prompt calibration | `logit_scale={_fmt_optional(scale)}`, "
            f"`logit_bias={_fmt_optional(bias)}` |"
        )
    return lines


def _param_millions(parameters: Mapping[str, Any], key: str) -> str:
    """Format one recorded parameter count in millions or mark it unavailable."""
    value = parameters.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "not recorded"
    return f"{float(value) / 1_000_000:.2f} M"


def _adapter_count(parameters: Mapping[str, Any]) -> str:
    """Format the recorded adapter parameter count or mark it unavailable."""
    value = parameters.get("adapters")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "not recorded"
    return f"{int(value):,}"


def _fmt_numbers(value: Any) -> str:
    """Render a short list of numbers inside a Markdown table cell."""
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(str(item) for item in value) + "]"
    return str(value)


def _fmt_bool(value: Any) -> str:
    """Render a boolean flag as lowercase JSON-style text."""
    if isinstance(value, str):
        return value.lower()
    return "true" if value else "false"


def _fmt_optional(value: Any) -> str:
    """Render an optional scalar calibration value or ``not set``."""
    return "not set" if value is None else str(value)


def _frontmatter(manifest: Mapping[str, Any]) -> list[str]:
    """Render Hugging Face YAML frontmatter for one card."""
    raw_tags = manifest.get("tags")
    extra_tags = [str(tag) for tag in raw_tags] if isinstance(raw_tags, (list, tuple)) else []
    tags = list(dict.fromkeys((*_DEFAULT_TAGS, *extra_tags)))
    lines = [
        "---",
        "library_name: omni-rfdetr",
        f"license: {manifest.get('license', 'apache-2.0')}",
        "pipeline_tag: image-segmentation",
        "tags:",
        *[f"  - {tag}" for tag in tags],
    ]
    dataset_ids = []
    marker = "huggingface.co/datasets/"
    for _label, url in _dataset_link_items(manifest):
        if marker not in url:
            continue
        path = url.split(marker, 1)[1].strip("/")
        parts = path.split("/")
        if len(parts) >= 2:
            dataset_ids.append("/".join(parts[:2]))
    if dataset_ids:
        lines.append("datasets:")
        lines.extend(f'  - "{dataset_id}"' for dataset_id in dataset_ids)
    lines.extend(["---", ""])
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


def _model_task_lines(modes: list[str]) -> list[str]:
    """List the enabled task modes with a short explanation of each."""
    lines = [
        "Task names below match the `tasks={...}` argument to `model.predict(...)` and the ONNX path groups.",
        "",
    ]
    for mode in modes or ["det", "seg"]:
        title, description = _TASK_DESCRIPTIONS.get(mode, (mode, f"Runs the `{mode}` task path."))
        lines.append(f"- **`{mode}` — {title}.** {description}")
    return lines


def _use_case_lines(modes: list[str]) -> list[str]:
    """Render task-oriented use cases for the enabled modes."""
    lines: list[str] = []
    if "det" in modes:
        lines.append(
            "- **Closed-set detection (`det`):** count, track, crop, or index objects from the "
            "detector's known categories."
        )
    if "seg" in modes:
        lines.append(
            "- **Closed-set segmentation (`seg`):** produce per-object masks for masking, region analysis, "
            "or annotation."
        )
    if "depth" in modes:
        lines.append(
            "- **Relative depth (`depth`):** rank near versus far, reason about occlusion and layout, or add "
            "depth cues to detections. Output is per-image relative inverse depth normalized to [0, 1], not "
            "metric distance; add your own post-processing or display normalization (for example percentile, "
            "quantile or log scaling) when visualizing."
        )
    if "prompt_det" in modes:
        lines.append(
            "- **Open-vocabulary detection (`prompt_det`):** search images for custom class lists supplied "
            "as text prototypes or boxed visual examples, with no retraining."
        )
    if "prompt_seg" in modes:
        lines.append(
            "- **Open-vocabulary segmentation (`prompt_seg`):** produce text- or example-prompted masks for "
            "custom classes, useful for labeling and custom segmentation."
        )
    if len(modes) > 1:
        lines.append(
            "- **Combined runs:** execute any enabled subset together in one forward pass for scene "
            "understanding or multi-task annotation."
        )
    if not lines:
        lines.append("- Run the enabled task paths for detection, segmentation, or prompt inference.")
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
        "Install from a source checkout (see the repository README for CUDA/driver requirements):",
        "```bash",
        f"git clone {GITHUB_URL}.git",
        "cd omni-rfdetr",
        "conda env create -f environment.yml       # GPU: CUDA 13.2 PyTorch wheels",
        "conda activate omni-rfdetr",
        "# CPU-only alternative: conda env create -f environment-cpu.yml && conda activate omni-rfdetr-cpu",
        "```",
        "",
        "For ONNX Runtime examples, `environment.yml` and `environment-cpu.yml` already include `[export]`.",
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
    checkpoints = manifest.get("checkpoints") or {}
    combined_path = (checkpoints.get("combined") or {}).get("path") or "pytorch_models/omni_rfdetr.pt"
    entries = (manifest.get("onnx") or {}).get("entries") or []
    onnx_file = entries[0].get("file") if entries else None
    onnx_path = f"onnx/{onnx_file}" if onnx_file and not str(onnx_file).startswith("onnx/") else onnx_file
    artifacts = f"`{combined_path}` is the precombined PyTorch model"
    if onnx_path:
        artifacts += f" and `{onnx_path}` is the combined ONNX graph"
    lines.extend(["", f"Everything needed is in this folder: {artifacts}."])
    base_included = (manifest.get("model") or {}).get("base_weights_included", False)
    if base_included:
        base_path = (checkpoints.get("base") or {}).get("path") or "pytorch_models/base.pt"
        lines.append(
            f"The separate frozen base is at `{base_path}` for attach-only snippets; "
            "`load_model_bundle` verifies and loads the folder, while "
            f"`load_omni_checkpoint(\"{combined_path}\")` loads just the full model file."
        )
    else:
        lines.append(
            "The precombined model already contains the frozen base; no separate base file or download is needed. "
            "`load_model_bundle` verifies and loads the folder, while "
            f"`load_omni_checkpoint(\"{combined_path}\")` loads just the full model file."
        )
    return lines


def _huggingface_repo(manifest: Mapping[str, Any]) -> str:
    """Extract ``owner/name`` from a stored Hugging Face URL."""
    url = str((manifest.get("links") or {}).get("huggingface") or "")
    parts = [part for part in url.rstrip("/").split("/") if part]
    return "/".join(parts[-2:]) if len(parts) >= 2 else "<owner>/<name>"


def _python_quickstart_sections(manifest: Mapping[str, Any]) -> list[str]:
    """Render one complete Python quickstart example per mode and all modes."""
    modes = _manifest_modes(manifest)
    lines: list[str] = []
    for mode in modes:
        title = _mode_heading(mode)
        description = _TASK_DESCRIPTIONS.get(mode, ("", f"Mode {mode}.", ""))[1]
        lines.extend(
            [
                f"### {title}",
                "",
                description,
                "",
                "```python",
                _python_mode_snippet(manifest, mode),
                "```",
                "",
            ]
        )
    lines.extend(
        [
            "### All modes",
            "",
            "Runs every enabled mode in one `predict` call with one loaded model.",
            "",
            "```python",
            _python_mode_snippet(manifest, "all"),
            "```",
            "",
        ]
    )
    return lines


def _python_mode_snippet(manifest: Mapping[str, Any], mode: str) -> str:
    """Render a complete standalone Python inference example for one mode or all."""
    modes = _manifest_modes(manifest)
    selected = modes if mode == "all" else [mode]
    tasks = "{" + ", ".join(repr(item) for item in selected) + "}"
    prompt = any(item.startswith("prompt_") for item in selected)
    lines = ["import torch", "", "from omni import load_model_bundle"]
    if prompt:
        lines.extend(
            [
                "from omni import build_text_bank, prepare_text_support",
            ]
        )
    lines.extend(
        [
            "",
            'BUNDLE = "path/to/this/model-folder"',
            'IMAGE = "image.jpg"',
            'DEVICE = "cuda" if torch.cuda.is_available() else "cpu"',
            "",
            "loaded = load_model_bundle(BUNDLE, device=DEVICE)",
            "model = loaded.model",
        ]
    )
    if prompt:
        lines.extend(
            [
                "",
                'LABELS = ["person", "bicycle", "car"]',
                'recipe = (loaded.prompt or {}).get("metadata", {}).get("recipe", {})',
                'templates = recipe.get("templates") or [recipe.get("template", "a photo of a {class}")]',
                "bank = build_text_bank(LABELS, templates=templates)",
                "support = prepare_text_support(bank.support(model), model.prompt_head)",
            ]
        )
    lines.extend(
        [
            "",
            "prediction = model.predict(",
            "    IMAGE,",
            f"    tasks={tasks},",
        ]
    )
    if prompt:
        lines.append("    support=support,")
    lines.append("    threshold=0.4,")
    if prompt or mode == "all":
        lines.append("    prompt_threshold=0.35,")
    lines.append(")")
    if mode == "all":
        lines.extend(
            [
                "# depth is per-image relative inverse depth in [0, 1], larger = nearer;",
                "# add your own post-processing or display normalization (percentile, quantile, log, colormap).",
                "for key, value in prediction.items():",
                "    print(key, tuple(value.shape))",
            ]
        )
    elif mode == "depth":
        lines.extend(
            [
                'depth = prediction["depth"]',
                "# Per-image relative inverse depth in [0, 1], larger = nearer; not metres.",
                "# Add your own post-processing or display normalization (percentile, quantile, log, colormap).",
                'print("depth", tuple(depth.shape), round(float(depth.min()), 3), '
                "round(float(depth.max()), 3))",
            ]
        )
    elif mode in {"det", "seg"}:
        lines.extend(
            [
                "for label, score, box in zip(",
                '    prediction["labels"], prediction["scores"], prediction["boxes"]',
                "):",
                "    print(int(label), round(float(score), 3), [round(float(value), 1) for value in box])",
            ]
        )
        if mode == "seg":
            lines.append('print("masks", tuple(prediction["masks"].shape))')
    else:
        lines.extend(
            [
                "for label, score, box in zip(",
                '    prediction["prompt_labels"], prediction["prompt_scores"], prediction["prompt_boxes"]',
                "):",
                "    print(LABELS[int(label)], round(float(score), 3), "
                "[round(float(value), 1) for value in box])",
            ]
        )
        if mode == "prompt_seg":
            lines.append('print("prompt_masks", tuple(prediction["prompt_masks"].shape))')
    return "\n".join(lines)


def _onnx_has_prototypes(entries: list[Any]) -> bool:
    """Return whether any ONNX artifact accepts a prototypes input."""
    return any(
        isinstance(entry, Mapping) and "prototypes" in (entry.get("input_names") or [])
        for entry in entries
    )


def _onnx_entry_path(entry: Mapping[str, Any], default: str = "onnx/model.onnx") -> str:
    """Return one bundle-relative ONNX path with its ``onnx/`` prefix."""
    value = str(entry.get("file") or default)
    return value if value.startswith("onnx/") else f"onnx/{value}"


def _onnx_usage_lines(manifest: Mapping[str, Any]) -> list[str]:
    """Describe the ONNX text-prototype flow, inputs and artifact table."""
    entries = (manifest.get("onnx") or {}).get("entries") or []
    if not entries:
        return ["No ONNX artifact was built into this folder; run `omni inference export` to add one."]
    model = manifest.get("model") or {}
    resolution = model.get("resolution", 504)
    prompt_resolution = model.get("prompt_resolution", resolution)
    depth_resolution = model.get("depth_resolution")
    lines = [
        "The ONNX graph is runtime-only: the frozen SigLIP 2 text tower is not inside it, and no SigLIP 2 "
        "image tower runs anywhere in this bundle.",
    ]
    if _onnx_has_prototypes(entries):
        lines.extend(
            [
                "",
                "Prompt classes are converted offline through the frozen text tower: labels -> "
                "`build_text_bank` -> `encode_siglip_text` (768-d) -> `bank.support(model)` -> "
                "`prepare_text_support(..., model.prompt_head)` -> adapted `[C, 768]` prototypes. Only those "
                "prototypes enter the graph.",
            ]
        )
    lines.extend(
        [
            "",
            f"Combined and prompt graphs take `images [B, 3, {resolution}, {resolution}]` "
            "(ImageNet-normalized) and `prototypes [C, 768]` prepared text vectors (or `[C, 384]` raw "
            "visual prototypes). Prompt paths resize `images` internally to "
            f"`{prompt_resolution} × {prompt_resolution}` inside the graph; detection, segmentation and "
            "depth run at the primary input resolution. Non-prompt graphs take `images` only.",
            "Dynamic exports keep the batch axis dynamic, and dynamic prompt exports keep the prototype "
            "class dimension `C` dynamic so one graph supports any vocabulary size. Prompt scores already "
            "include calibration when the checkpoint stored `logit_scale`/`logit_bias`.",
            "The `depth` output is per-image relative inverse depth normalized to `[0, 1]` (larger = nearer, "
            "not metres); apply your own post-processing or display normalization (percentile, quantile, log, "
            "colormap) as needed.",
            "",
            "| Artifact | Paths | Batch | Inputs | Outputs |",
            "|---|---|---|---|---|",
        ]
    )
    for entry in entries:
        lines.append(
            f"| `{entry.get('file')}` | {', '.join(entry.get('paths', []))} | {entry.get('batch_size')} | "
            f"{', '.join(entry.get('input_names', []))} | {', '.join(entry.get('output_names', []))} |"
        )
    if isinstance(depth_resolution, int) and depth_resolution != resolution:
        lines.extend(
            [
                "",
                f"Depth runs internally at {depth_resolution} × {depth_resolution} inside the "
                f"{resolution} × {resolution} graph, matching its training resolution.",
            ]
        )
    return lines


def _onnx_entry_for_mode(manifest: Mapping[str, Any], mode: str) -> Mapping[str, Any] | None:
    """Return the first ONNX artifact that produces the requested mode outputs."""
    entries = (manifest.get("onnx") or {}).get("entries") or []
    if not isinstance(entries, list) or not entries:
        return None
    mappings = [entry for entry in entries if isinstance(entry, Mapping)]
    if not mappings:
        return None
    if mode == "all":
        required = set(_manifest_modes(manifest))
        for entry in mappings:
            paths = set(entry.get("paths") or [])
            if "all" in paths or required <= paths:
                return entry
        return mappings[0]
    for entry in mappings:
        paths = set(entry.get("paths") or [])
        if "all" in paths or mode in paths:
            return entry
    return None


def _onnx_mode_output_names(manifest: Mapping[str, Any], mode: str, entry: Mapping[str, Any]) -> list[str]:
    """Return the ONNX output names to request for one inference mode."""
    available = [str(name) for name in entry.get("output_names") or []]
    if mode == "all":
        return available
    desired = list(_ONNX_MODE_OUTPUTS.get(mode, ()))
    if mode == "prompt_seg" and "prompt_masks" not in available and "masks" in available:
        desired = ["prompt_boxes", "prompt_scores", "masks"]
    if not available:
        return desired
    return [name for name in desired if name in available]


def _onnx_mode_blocks(manifest: Mapping[str, Any]) -> list[str]:
    """Render one complete ONNX Runtime example per mode and for all modes."""
    entries = (manifest.get("onnx") or {}).get("entries") or []
    if not entries:
        return []
    lines: list[str] = []
    for mode in _manifest_modes(manifest):
        entry = _onnx_entry_for_mode(manifest, mode)
        if entry is None:
            continue
        title = _onnx_mode_heading(mode)
        path = _onnx_entry_path(entry)
        intro = f"Complete runnable ONNX Runtime example for mode `{mode}` using `{path}`."
        if mode == "depth":
            intro += (
                " The depth output is per-image relative inverse depth normalized to `[0, 1]` "
                "(larger = nearer); add your own post-processing or display normalization "
                "(percentile, quantile, log, colormap) as needed."
            )
        if "prototypes" in (entry.get("input_names") or []):
            intro += (
                " This graph also requires a `prototypes` input, so run the precompute step above once "
                "to create `prototypes.npy` before this script."
            )
        lines.extend(
            [
                f"### {title}",
                "",
                intro,
                "",
                "```python",
                _onnx_mode_snippet(manifest, mode),
                "```",
                "",
            ]
        )
    if _onnx_entry_for_mode(manifest, "all") is not None:
        lines.extend(
            [
                "### ONNX all modes",
                "",
                "Complete runnable ONNX Runtime example that requests every output of the combined graph. "
                "The `depth` output is per-image relative inverse depth normalized to `[0, 1]`; add your own "
                "post-processing or display normalization as needed.",
                "",
                "```python",
                _onnx_mode_snippet(manifest, "all"),
                "```",
                "",
            ]
        )
    return lines


def _onnx_mode_snippet(manifest: Mapping[str, Any], mode: str) -> str:
    """Render a complete standalone ONNX Runtime script for one mode or all."""
    entry = _onnx_entry_for_mode(manifest, mode)
    if entry is None:
        return "# No ONNX artifact provides this mode."
    model = manifest.get("model") or {}
    resolution = int(model.get("resolution") or 504)
    preprocessing = model.get("preprocessing") or {}
    mean = [float(value) for value in (preprocessing.get("mean") or [0.485, 0.456, 0.406])]
    std = [float(value) for value in (preprocessing.get("std") or [0.229, 0.224, 0.225])]
    path = _onnx_entry_path(entry)
    outputs = _onnx_mode_output_names(manifest, mode, entry)
    needs_prototypes = "prototypes" in (entry.get("input_names") or [])
    lines = [
        "import numpy as np",
        "import onnxruntime as ort",
        "from PIL import Image",
        "",
        'BUNDLE = "path/to/this/model-folder"',
        f'ONNX_PATH = f"{{BUNDLE}}/{path}"',
        'IMAGE = "image.jpg"',
        f"RESOLUTION = {resolution}",
        f"MEAN = np.asarray({mean!r}, dtype=np.float32)",
        f"STD = np.asarray({std!r}, dtype=np.float32)",
        f"OUTPUTS = {outputs!r}",
    ]
    if mode in {"depth", "all"}:
        lines.extend(
            [
                "# depth is per-image relative inverse depth in [0, 1], larger = nearer;",
                "# add your own post-processing or display normalization (percentile, quantile, log, colormap).",
            ]
        )
    if needs_prototypes:
        lines.append('PROTOTYPES = "prototypes.npy"')
    lines.extend(
        [
            "",
            "options = ort.SessionOptions()",
            "options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL",
            "session = ort.InferenceSession(",
            "    ONNX_PATH,",
            "    sess_options=options,",
            '    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],',
            ")",
            "",
            'image = Image.open(IMAGE).convert("RGB").resize((RESOLUTION, RESOLUTION), Image.BILINEAR)',
            "x = np.asarray(image, dtype=np.float32) / 255.0",
            'feeds = {"images": np.transpose((x - MEAN) / STD, (2, 0, 1))[None].astype(np.float32)}',
        ]
    )
    if needs_prototypes:
        lines.extend(
            [
                'if any(item.name == "prototypes" for item in session.get_inputs()):',
                '    feeds["prototypes"] = np.load(PROTOTYPES).astype(np.float32)',
            ]
        )
    lines.extend(
        [
            "outputs = session.run(OUTPUTS, feeds)",
            "for name, value in zip(OUTPUTS, outputs):",
            '    summary = f"{name}: shape={value.shape} dtype={value.dtype}"',
            "    if np.issubdtype(value.dtype, np.floating):",
            '        summary += f" min={float(value.min()):.4f} max={float(value.max()):.4f}"',
            "    print(summary)",
        ]
    )
    return "\n".join(lines)


def _onnx_offline_block(manifest: Mapping[str, Any]) -> list[str]:
    """Render the optional offline prototype-build heading and code block."""
    entries = (manifest.get("onnx") or {}).get("entries") or []
    if not _onnx_has_prototypes(entries):
        return []
    return [
        "### Precompute text prototypes (once per class list)",
        "",
        "The ONNX prompt graph does not include the SigLIP 2 text encoder. Before prompt inference, turn "
        "your class names into an `[C, 768]` prototype array with the PyTorch bundle and the frozen SigLIP 2 "
        "text tower. Do this once for each class list, save the array, and reuse it for every request; it "
        "requires the `omni` package and `transformers`.",
        "",
        "```python",
        _onnx_prototype_snippet(),
        "```",
        "",
    ]


def _onnx_prototype_snippet() -> str:
    """Render the offline SigLIP 2 text-bank to prototype-cache snippet."""
    lines = [
        "# Run once for each class list: requires `omni` and the SigLIP 2 text tower (`transformers`).",
        "from pathlib import Path",
        "",
        "import numpy as np",
        "",
        "from omni import load_model_bundle",
        "from omni import build_text_bank, prepare_text_support",
        "",
        'BUNDLE = Path("path/to/this/model-folder")',
        'loaded = load_model_bundle(BUNDLE, device="cpu")',
        "model = loaded.model",
        "",
        'labels = ["person", "bicycle", "car"]',
        'recipe = (loaded.prompt or {}).get("metadata", {}).get("recipe", {})',
        "templates = recipe.get('templates') or [recipe.get('template', 'a photo of a {class}')]",
        "# build_text_bank -> encode_siglip_text (frozen SigLIP 2 text tower, 768-d); no image tower",
        "bank = build_text_bank(labels, templates=templates)",
        "support = prepare_text_support(bank.support(model), model.prompt_head)",
        "prototypes = support.embeddings.numpy().astype(np.float32)  # [C, 768] adapted text vectors",
        'np.save(BUNDLE / "prototypes.npy", prototypes)',
    ]
    return "\n".join(lines)


def _adapter_presence(manifest: Mapping[str, Any]) -> tuple[bool, bool]:
    """Return whether the bundle enables depth and prompt adapters."""
    model = manifest.get("model") or {}
    modes = {str(mode) for mode in (model.get("modes") or [])}
    checkpoints = manifest.get("checkpoints") or {}
    has_depth = "depth" in modes or isinstance(checkpoints.get("depth"), Mapping)
    has_prompt = bool(modes & {"prompt_det", "prompt_seg"}) or isinstance(checkpoints.get("prompt"), Mapping)
    return has_depth, has_prompt


def _checkpoint_placeholder(manifest: Mapping[str, Any], kind: str, filename: str) -> str:
    """Return a card placeholder path for one bundled adapter checkpoint."""
    record = (manifest.get("checkpoints") or {}).get(kind)
    relative = record.get("path") if isinstance(record, Mapping) else None
    path = relative or f"pytorch_models/{filename}"
    return f"path/to/this/model-folder/{path}"


def _path_groups(manifest: Mapping[str, Any]) -> str:
    """Return the benchmark path selection for the bundle's adapters."""
    has_depth, has_prompt = _adapter_presence(manifest)
    if has_depth and has_prompt:
        return "--paths depth --paths zsd"
    if has_depth:
        return "--paths depth"
    if has_prompt:
        return "--paths zsd"
    return "--paths all"


def _precision_paths(manifest: Mapping[str, Any]) -> str:
    """Return the export path groups for the bundle's adapters."""
    has_depth, has_prompt = _adapter_presence(manifest)
    if has_depth and has_prompt:
        return "depth,zsd"
    if has_depth:
        return "depth"
    if has_prompt:
        return "zsd"
    return "all"


def _benchmark_command(manifest: Mapping[str, Any]) -> str:
    """Render the documented inference benchmark CLI for this bundle."""
    variant = (manifest.get("model") or {}).get("variant") or "seg-large"
    has_depth, has_prompt = _adapter_presence(manifest)
    lines = ["omni inference benchmark \\", f"  --variant {variant} \\"]
    if (manifest.get("model") or {}).get("base_weights_included"):
        base_path = ((manifest.get("checkpoints") or {}).get("base") or {}).get("path") or "pytorch_models/base.pt"
        lines.append(f"  --base-weights path/to/this/model-folder/{base_path} \\")
    if has_depth:
        path = _checkpoint_placeholder(manifest, "depth", "depth_head.pt")
        lines.append(f"  --depth-checkpoint {path} \\")
    if has_prompt:
        path = _checkpoint_placeholder(manifest, "prompt", "prompt_head.pt")
        lines.append(f"  --prompt-checkpoint {path} \\")
    lines.extend(
        [
            f"  {_path_groups(manifest)} \\",
            "  --runtimes raw compile torchscript onnx \\",
            "  --batch-sizes 1 8 16 --dynamic-batch \\",
            "  --num-classes 1203 --warmup 10 --iterations 50 \\",
            "  --export-dir exports/ --out runs/inference/benchmark.json",
        ]
    )
    return "\n".join(lines)


def _precision_export_command(manifest: Mapping[str, Any]) -> str:
    """Render the reduced-precision ONNX re-export CLI for this bundle."""
    variant = (manifest.get("model") or {}).get("variant") or "seg-large"
    has_depth, has_prompt = _adapter_presence(manifest)
    parts = [
        "omni inference export --out-dir exports/bf16",
        f"--paths {_precision_paths(manifest)}",
        "--formats onnx",
        "--dynamic-batch",
        "--dtype bf16",
        f"--variant {variant}",
    ]
    if (manifest.get("model") or {}).get("base_weights_included"):
        base_path = ((manifest.get("checkpoints") or {}).get("base") or {}).get("path") or "pytorch_models/base.pt"
        parts.append(f"--base-weights path/to/this/model-folder/{base_path}")
    if has_depth:
        parts.append(f"--depth-checkpoint {_checkpoint_placeholder(manifest, 'depth', 'depth_head.pt')}")
    if has_prompt:
        parts.append(f"--prompt-checkpoint {_checkpoint_placeholder(manifest, 'prompt', 'prompt_head.pt')}")
    return " \\\n  ".join(parts)


def _serving_section(manifest: Mapping[str, Any]) -> list[str]:
    """Render serving configuration, benchmark and precision guidance."""
    return [
        "- **ONNX Runtime session setup:** create the session once with providers in order "
        "`CUDAExecutionProvider`, then `CPUExecutionProvider` for fallback; set "
        "`GraphOptimizationLevel.ORT_ENABLE_ALL` and choose `intra_op_num_threads` for the CPU threads "
        "available to the process, then reuse the session across requests.",
        "- **Cache prompt prototypes:** compute the `[C, 768]` prototypes offline and cache them as a "
        "`.npy` or tensor; do not run the SigLIP 2 text tower or `prepare_text_support` in the serving loop.",
        "- **Dynamic batching:** the bundled graph batches dynamically. Batch requests client-side, or "
        "export a fixed-batch graph with `omni inference export --batch-sizes ...` when static latency "
        "matters.",
        "- **GPU I/O binding:** with `CUDAExecutionProvider`, use `session.io_binding()` to keep tensors on "
        "the GPU and avoid host/device copies between calls; the repository's ONNX benchmark runtime does "
        "this.",
        "- **Benchmark and parity:** `omni inference benchmark` measures latency/throughput and checks "
        "numeric parity across raw, compiled, TorchScript and ONNX runtimes. Using this bundle's "
        "checkpoints (placeholder paths):",
        "",
        "```bash",
        _benchmark_command(manifest),
        "```",
        "",
        "The bundled ONNX graph is fp32. Re-export in reduced precision with `--dtype bf16` or "
        "`--dtype fp16`, then validate parity with `omni inference benchmark --dtype ...`; prefer `bf16` "
        "on Ampere+ GPUs because `fp16` can overflow in some depth layers:",
        "",
        "```bash",
        _precision_export_command(manifest),
        "```",
        "",
        "TorchScript and `torch.compile` are supported alternatives through the same benchmark runtimes "
        "(`--runtimes compile torchscript onnx`). No packaged INT8 quantization pipeline is shipped; "
        "external quantization must be re-validated against the eager model before use.",
    ]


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
        "This is the only bundle you need: all packaged PyTorch weights live under `pytorch_models/`, including",
        "the precombined `omni_rfdetr.pt` model and each trained sibling head with its hashes, provenance and",
        "attach/export instructions. The combined model and ONNX snippets above use all heads together; each",
        "adapter can also be loaded or re-exported on its own as shown below.",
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
        lines.append('    weights=BUNDLE / "pytorch_models" / "base.pt",')
    lines.extend(
        [
            '    device="cuda",',
            f"    {argument}=BUNDLE / 'pytorch_models' / {filename!r},",
            ")",
            "model = loaded.model",
        ]
    )
    if kind == "prompt":
        lines.extend(
            [
                "",
                "from omni import build_text_bank, prepare_text_support",
                "",
                'labels = ["person", "bicycle", "car"]',
                "recipe = (loaded.prompt or {}).get('metadata', {}).get('recipe', {})",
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
        command += " --base-weights path/to/this/model-folder/pytorch_models/base.pt"
    command += f" \\\n  {flag} path/to/this/model-folder/pytorch_models/{checkpoint}"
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
        "The exported depth graph needs only `images [B, 3, S, S]` and returns per-image relative inverse "
        "depth `[B, S, S]` normalized to `[0, 1]`; the combined graph in `onnx/` already contains this path too. "
        "Apply your own post-processing or display normalization as needed."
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
    lines.extend(["| `model.json` | — | manifest for every file, link and input/output shape |"])
    return lines


def _limitation_lines(manifest: Mapping[str, Any]) -> list[str]:
    """Render provenance references and safety/behavioral limitations."""
    model = manifest.get("model") or {}
    modes = model.get("modes") or []
    lines = [
        "- Training recipes, commands, split digests and evaluation protocols are snapshotted under "
        "[`provenance/`](provenance/) and hashed in [`model.json`](model.json).",
        "- The frozen RF-DETR base is shared; Omni-RF-DETR's depth and prompt adapters do not alter "
        "closed-set detector weights.",
        "- Pose estimation is not implemented. Prompt scores depend on the supplied class prototype bank and "
        "cannot recover objects the frozen detector never proposes.",
    ]
    if "depth" in modes:
        lines.append(
            "- Depth output is per-image relative inverse depth normalized to `[0, 1]` (larger = nearer), "
            "not metric distance; apply your own post-processing or display normalization (percentile, "
            "quantile, log, colormap) as needed."
        )
    if any(mode.startswith("prompt_") for mode in modes):
        lines.append(
            "- ONNX prompt prototypes must be prepared by the prompt head (`prepare_text_support` for SigLIP2 "
            "text banks) or raw visual prototypes; text encoding and postprocessing are not part of the graph."
        )
    lines.append("- Dataset and upstream model licenses/terms remain those of their sources; review links above.")
    return lines


def _basename(path: str) -> str:
    """Return the final component of a POSIX-style relative path.

    Args:
        path: Relative bundle artifact path such as ``onnx/depth_dynamic.onnx``.

    Returns:
        The file name portion.
    """
    return str(path).rsplit("/", 1)[-1]
