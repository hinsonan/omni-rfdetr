"""Generate runnable inference examples embedded in model bundles."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

PYTHON_DATA_HEADER = '''"""Run this bundle's Python inference path on a local image.

Depth output is per-image relative inverse depth normalized to [0, 1]
(larger = nearer, not metres). Apply your own post-processing or display
normalization (percentile, quantile, log, colormap) as needed.
"""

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


def render_onnx_example(manifest: Mapping[str, Any]) -> str:
    """Render the runnable ONNX Runtime example for a model bundle.

    Args:
        manifest: Model bundle manifest.

    Returns:
        Python source text for ``examples/onnx_inference.py``.
    """
    model_info = manifest.get("model") or {}
    resolution = int(model_info.get("resolution") or 504)
    preprocessing = model_info.get("preprocessing") or {}
    mean = [float(value) for value in (preprocessing.get("mean") or [0.485, 0.456, 0.406])]
    std = [float(value) for value in (preprocessing.get("std") or [0.229, 0.224, 0.225])]
    onnx_entries = (manifest.get("onnx") or {}).get("entries") or []
    default_onnx = str(onnx_entries[0].get("file") or "") if onnx_entries else ""
    if default_onnx.startswith("onnx/"):
        default_onnx_relative = default_onnx[len("onnx/") :]
    else:
        default_onnx_relative = default_onnx
    default_onnx_expr = (
        f"BUNDLE_DIR / 'onnx' / {default_onnx_relative!r}" if default_onnx_relative else "None"
    )
    template = '''"""Run this bundle's exported ONNX graph with ONNX Runtime.

Preprocessing matches the bundle exactly: RGB, PIL bilinear square resize to
@RESOLUTION@x@RESOLUTION@, ImageNet mean/std normalization, and NCHW float32.

One-time setup (not part of serving):
  A prompt graph takes prepared text prototypes shaped [C, 768]. They come from
  the frozen SigLIP 2 text tower (google/siglip2-base-patch16-224, text-side
  only; no SigLIP 2 image tower runs), with lowercased labels, max_length 64,
  and dim 768, then adaptation by the bundle prompt head:

      bank = build_text_bank(labels, templates=templates)
      support = prepare_text_support(bank.support(model), model.prompt_head)
      prototypes = support.embeddings.numpy().astype(np.float32)

  This needs the omni package and the bundle's PyTorch weights. Run it once
  for each class list, save the result with --save-prototypes, and reuse the
  saved .npy file for every serving request.

Runtime/serving work:
  The ONNX graph contains the detector/base and attached heads, not the SigLIP 2
  text tower. The graph input is `images [B, 3, S, S]` at the bundle resolution
  (@RESOLUTION@x@RESOLUTION@). Closed-set det/seg/depth run at that resolution;
  when prompt paths are requested the image is resized to the prompt resolution
  inside the graph. Prompt graphs also take `prototypes`; det/seg/depth-only
  graphs take `images` only. `prototypes` may be [C, 768] prepared text
  prototypes (as above) or [C, 384] raw visual prototypes. Prompt score
  calibration, when stored in the checkpoint, is already inside the graph.

Depth output:
  The `depth` output is per-image relative inverse depth normalized to [0, 1]
  (larger = nearer, not metres). Add your own post-processing or display
  normalization (percentile, quantile, log scaling, colormap) as needed.

Usage:
  # Precompute and save prototypes for this class list (run once per class list).
  python onnx_inference.py --image image.jpg --labels person car --save-prototypes prototypes.npy
  # Serve with cached prototypes (no omni import, no SigLIP 2 text tower).
  python onnx_inference.py --onnx onnx/omni_rfdetr.onnx --image image.jpg --prototypes prototypes.npy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

BUNDLE_DIR = Path(__file__).resolve().parents[1]
RESOLUTION = @RESOLUTION@
MEAN = np.asarray(@MEAN@, dtype=np.float32)
STD = np.asarray(@STD@, dtype=np.float32)
DEFAULT_ONNX = @DEFAULT_ONNX@


def load_image(path: str | Path) -> np.ndarray:
    """Load one RGB image, square-resize it and normalize to NCHW float32."""
    image = Image.open(path).convert("RGB").resize((RESOLUTION, RESOLUTION), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return np.transpose(array, (2, 0, 1))[None].astype(np.float32)


def prepare_prototypes(bundle: Path, labels: list[str]) -> np.ndarray:
    """Build prepared [C, 768] prototypes offline with SigLIP 2 and the prompt head.

    This loads the frozen SigLIP 2 text tower (google/siglip2-base-patch16-224),
    lowercases and tokenizes labels with max_length 64, encodes 768-d text vectors
    via `bank.support(model)`, then adapts them with `prepare_text_support` and
    `model.prompt_head` into the [C, 768] prepared prototypes the ONNX graph takes.
    """
    from omni import load_model_bundle
    from omni.models.prompts import prepare_text_support
    from omni.zero_shot.core.text import build_text_bank

    loaded = load_model_bundle(bundle, device="cpu")
    recipe = (loaded.prompt or {}).get("metadata", {}).get("recipe", {})
    templates = recipe.get("templates") or [recipe.get("template", "a photo of a {class}")]
    bank = build_text_bank(labels, templates=templates)
    support = prepare_text_support(bank.support(loaded.model), loaded.model.prompt_head)
    return support.embeddings.numpy().astype(np.float32)


def create_session(path: str | Path) -> ort.InferenceSession:
    """Create an optimized ONNX Runtime session preferring CUDA, then CPU."""
    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        preload()
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--onnx", default=DEFAULT_ONNX, help="ONNX graph path (default: bundle graph)")
    parser.add_argument("--image", default="image.jpg", help="Input image path")
    parser.add_argument(
        "--prototypes",
        default=None,
        help="Cached .npy prototypes: [C, 768] prepared or [C, 384] raw",
    )
    parser.add_argument(
        "--save-prototypes",
        default=None,
        help="Write built/in-memory prototypes to this .npy file",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["person", "bicycle", "car"],
        help="Class labels used to build prototypes offline",
    )
    args = parser.parse_args()

    if args.onnx is None:
        raise SystemExit("Pass --onnx PATH or build the bundle with ONNX entries.")
    session = create_session(args.onnx)
    inputs = {item.name: item for item in session.get_inputs()}
    print("inputs: " + ", ".join(f"{item.name}{list(item.shape)}" for item in session.get_inputs()))
    feeds = {"images": load_image(args.image)}
    if "prototypes" in inputs:
        if args.prototypes:
            prototypes = np.load(args.prototypes).astype(np.float32)
        else:
            prototypes = prepare_prototypes(BUNDLE_DIR, args.labels)
            print(f"built prototypes: shape={tuple(prototypes.shape)} dtype={prototypes.dtype}")
        if args.save_prototypes:
            np.save(args.save_prototypes, prototypes)
            print(f"saved prototypes to {args.save_prototypes}")
        feeds["prototypes"] = prototypes
    elif args.save_prototypes:
        print("graph has no prototypes input; --save-prototypes ignored")
    outputs = session.run(None, feeds)
    for item, value in zip(session.get_outputs(), outputs, strict=True):
        summary = f"{item.name}: shape={tuple(value.shape)} dtype={value.dtype}"
        if np.issubdtype(value.dtype, np.floating):
            summary += f" min={float(value.min()):.4f} max={float(value.max()):.4f}"
        print(summary)


if __name__ == "__main__":
    main()
'''
    return (
        template.replace("@RESOLUTION@", str(resolution))
        .replace("@MEAN@", repr(mean))
        .replace("@STD@", repr(std))
        .replace("@DEFAULT_ONNX@", default_onnx_expr)
    )
