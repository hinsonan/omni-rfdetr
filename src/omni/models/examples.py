"""Generate runnable inference examples embedded in model and adapter bundles."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

PYTHON_DATA_HEADER = '''"""Run this bundle's Python inference path on a local image."""

from __future__ import annotations

import argparse
from pathlib import Path

from omni import load_model_bundle
from omni.models.prompts import prepare_text_support
from omni.zero_shot.core.text import build_text_bank
'''


def render_python_example(manifest: Mapping[str, Any]) -> str:
    """Render the runnable Python example for a combined model bundle.

    Args:
        manifest: Combined bundle manifest.

    Returns:
        Python source text for ``examples/python_inference.py``.
    """
    modes = list(manifest.get("model", {}).get("modes", []))
    tasks = "{" + ", ".join(repr(name) for name in modes) + "}"
    prompt = "prompt_det" in modes or "prompt_seg" in modes
    lines = [
        PYTHON_DATA_HEADER.rstrip(),
        "",
        'BUNDLE_DIR = Path(__file__).resolve().parents[1]',
        "",
        "",
        "def main() -> None:",
        '    parser = argparse.ArgumentParser(description=__doc__)',
        '    parser.add_argument("--image", default="image.jpg", help="Input image path")',
        '    parser.add_argument("--device", default="cpu", help="cpu or cuda")',
        '    parser.add_argument("--threshold", type=float, default=0.4)',
        '    parser.add_argument("--prompt-threshold", type=float, default=0.35)',
        '    parser.add_argument("--labels", nargs="+", default=["person", "bicycle", "car"])',
        "    args = parser.parse_args()",
        "    loaded = load_model_bundle(BUNDLE_DIR, device=args.device)",
        "    model = loaded.model",
        f"    tasks = {tasks}",
    ]
    if prompt:
        lines.extend(
            [
                "    support = None",
                "    if any(task.startswith('prompt_') for task in tasks):",
                "        recipe = (loaded.prompt or {}).get('metadata', {}).get('recipe', {})",
                "        templates = recipe.get('templates') or [recipe.get('template', 'a photo of a {class}')]",
                "        bank = build_text_bank(args.labels, templates=templates)",
                "        support = prepare_text_support(bank.support(model), model.prompt_head)",
            ]
        )
    else:
        lines.append("    support = None")
    lines.extend(
        [
            "    prediction = model.predict(",
            "        args.image,",
            "        tasks=tasks,",
            "        threshold=args.threshold,",
            "        support=support,",
            "        prompt_threshold=args.prompt_threshold,",
            "    )",
            "    for key, value in prediction.items():",
            "        print(f'{key:16s} shape={tuple(value.shape)} dtype={value.dtype}')",
            "",
            "",
            "if __name__ == '__main__':",
            "    main()",
            "",
        ]
    )
    return "\n".join(lines)


def render_adapter_python_example(manifest: Mapping[str, Any]) -> str:
    """Render the runnable Python example for a standalone adapter bundle.

    Args:
        manifest: Adapter bundle manifest.

    Returns:
        Python source text for ``examples/python_inference.py``.
    """
    adapter = manifest["adapter"]
    kind = adapter["kind"]
    variant = adapter["variant"]
    lines = [
        PYTHON_DATA_HEADER.replace("from omni import load_model_bundle", "from omni import load_omni_model").rstrip(),
        "",
        'BUNDLE_DIR = Path(__file__).resolve().parents[1]',
        "",
        "",
        "def main() -> None:",
        '    parser = argparse.ArgumentParser(description=__doc__)',
        '    parser.add_argument("--image", default="image.jpg", help="Input image path")',
        '    parser.add_argument("--device", default="cpu", help="cpu or cuda")',
    ]
    if kind == "prompt":
        lines.extend(
            [
                '    parser.add_argument("--labels", nargs="+", default=["person", "bicycle", "car"])',
                '    parser.add_argument("--prompt-threshold", type=float, default=0.35)',
                "    args = parser.parse_args()",
                "    loaded = load_omni_model(",
                f"        {variant!r},",
                "        device=args.device,",
                "        prompt_checkpoint=BUNDLE_DIR / 'prompt_head.pt',",
                "    )",
                "    recipe = (loaded.prompt or {}).get('metadata', {}).get('recipe', {})",
                "    templates = recipe.get('templates') or [recipe.get('template', 'a photo of a {class}')]",
                "    bank = build_text_bank(args.labels, templates=templates)",
                "    support = prepare_text_support(bank.support(loaded.model), loaded.model.prompt_head)",
                "    prediction = loaded.model.predict(",
                "        args.image,",
                "        tasks={'prompt_det', 'prompt_seg'},",
                "        support=support,",
                "        prompt_threshold=args.prompt_threshold,",
                "    )",
            ]
        )
    else:
        lines.extend(
            [
                "    args = parser.parse_args()",
                "    loaded = load_omni_model(",
                f"        {variant!r},",
                "        device=args.device,",
                "        depth_checkpoint=BUNDLE_DIR / 'depth_head.pt',",
                "    )",
                "    prediction = loaded.model.predict(args.image, tasks={'depth'})",
            ]
        )
    lines.extend(
        [
            "    for key, value in prediction.items():",
            "        print(f'{key:16s} shape={tuple(value.shape)} dtype={value.dtype}')",
            "",
            "",
            "if __name__ == '__main__':",
            "    main()",
            "",
        ]
    )
    return "\n".join(lines)


def render_onnx_example(manifest: Mapping[str, Any]) -> str:
    """Render the runnable ONNX Runtime example shared by bundle kinds.

    Args:
        manifest: Combined model or adapter bundle manifest.

    Returns:
        Python source text for ``examples/onnx_inference.py``.
    """
    model_info = manifest.get("model") or {}
    resolution = model_info.get("resolution") or manifest.get("adapter", {}).get("resolution") or 504
    preprocessing = model_info.get("preprocessing") or {}
    mean = preprocessing.get("mean") or [0.485, 0.456, 0.406]
    std = preprocessing.get("std") or [0.229, 0.224, 0.225]
    onnx_entries = (manifest.get("onnx") or {}).get("entries") or []
    default_onnx = onnx_entries[0]["file"] if onnx_entries else ""
    is_adapter = manifest.get("kind") == "omni-adapter-bundle"
    lines = [
        '"""Run an exported ONNX graph with ONNX Runtime and print tensor outputs.',
        "",
        "Prompt graphs take a [classes, 768] prepared text bank or [classes, 384] raw",
        "visual prototypes. Pass --prototypes PATH to precompute and reuse them, or",
        "--labels to build them with this bundle's Python path (requires omni + weights).",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import argparse",
        "from pathlib import Path",
        "",
        "import numpy as np",
        "from PIL import Image",
        "",
        "BUNDLE_DIR = Path(__file__).resolve().parents[1]",
        f"RESOLUTION = {resolution}",
        f"MEAN = np.asarray({mean!r}, dtype=np.float32)",
        f"STD = np.asarray({std!r}, dtype=np.float32)",
        "",
        "",
        "def load_image(path: str | Path) -> np.ndarray:",
        '    """Load one RGB image, square-resize it and normalize to NCHW float32."""',
        '    image = Image.open(path).convert("RGB").resize((RESOLUTION, RESOLUTION), Image.BILINEAR)',
        "    array = np.asarray(image, dtype=np.float32) / 255.0",
        "    array = (array - MEAN) / STD",
        '    return np.transpose(array, (2, 0, 1))[None].astype(np.float32)',
        "",
        "",
        "def prepare_prototypes(bundle: Path, labels: list[str]) -> np.ndarray:",
        '    """Build prepared prompt prototypes with the Python bundle path."""',
    ]
    if is_adapter:
        lines.extend(
            [
                "    from omni import load_omni_model",
                "    from omni.models.prompts import prepare_text_support",
                "    from omni.zero_shot.core.text import build_text_bank",
                "",
                f"    loaded = load_omni_model({manifest.get('adapter', {}).get('variant', 'seg-nano')!r}, "
                "device='cpu', prompt_checkpoint=bundle / 'prompt_head.pt')",
            ]
        )
    else:
        lines.extend(
            [
                "    from omni import load_model_bundle",
                "    from omni.models.prompts import prepare_text_support",
                "    from omni.zero_shot.core.text import build_text_bank",
                "",
                "    loaded = load_model_bundle(bundle, device='cpu')",
            ]
        )
    lines.extend(
        [
            "    recipe = (loaded.prompt or {}).get('metadata', {}).get('recipe', {})",
            "    templates = recipe.get('templates') or [recipe.get('template', 'a photo of a {class}')]",
            "    bank = build_text_bank(labels, templates=templates)",
            "    support = prepare_text_support(bank.support(loaded.model), loaded.model.prompt_head)",
            "    return support.embeddings.numpy().astype(np.float32)",
            "",
            "",
            "def main() -> None:",
            '    parser = argparse.ArgumentParser(description=__doc__)',
            "    parser.add_argument(\'--onnx\', default="
            + ("str(BUNDLE_DIR / 'onnx' / " + repr(default_onnx) + ")" if default_onnx else "None")
            + ")",
            '    parser.add_argument("--image", default="image.jpg")',
            '    parser.add_argument("--prototypes", default=None, help=".npy prepared [C,768] or raw [C,384]")',
            '    parser.add_argument("--labels", nargs="+", default=["person", "bicycle", "car"])',
            "    args = parser.parse_args()",
            '    if args.onnx is None:',
            '        raise SystemExit("Pass --onnx PATH (for adapter bundles, export first).")',
            "    import onnxruntime as ort",
            "",
            "    preload = getattr(ort, 'preload_dlls', None)",
            "    if callable(preload):",
            "        preload()",
            "    session = ort.InferenceSession(",
            "        str(args.onnx), providers=['CUDAExecutionProvider', 'CPUExecutionProvider']",
            "    )",
            "    inputs = {item.name: item for item in session.get_inputs()}",
            "    feeds = {'images': load_image(args.image)}",
            "    if 'prototypes' in inputs:",
            "        if args.prototypes:",
            "            prototypes = np.load(args.prototypes).astype(np.float32)",
            "        else:",
            "            prototypes = prepare_prototypes(BUNDLE_DIR, args.labels)",
            "        feeds['prototypes'] = prototypes",
            "    outputs = session.run(None, feeds)",
            "    for item, value in zip(session.get_outputs(), outputs, strict=True):",
            "        print(f'{item.name:16s} shape={tuple(value.shape)} min={value.min():.4f} max={value.max():.4f}')",
            "",
            "",
            "if __name__ == '__main__':",
            "    main()",
            "",
        ]
    )
    return "\n".join(lines)
