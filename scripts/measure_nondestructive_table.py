#!/usr/bin/env python
"""Measure the non-destructive verification rows for Table 9.

Loads the released Omni-RF-DETR nano and Omni-RF-DETR large bundles together with each
bundle's frozen ``base.pt``, then reports on deterministic fp32 inputs:

* Frozen-base ``det``/``seg`` outputs from the combined bundle versus the
  unmodified base model (expected to be exactly ``0.0``).
* Combined depth outputs with folded encoder-adapter weights (eval + inference
  mode) versus the unfolded adapter path (adapters in training mode, no weight
  folding), reported as max abs and max relative differences under strict fp32
  matmul precision.

Examples:
    python scripts/measure_nondestructive_table.py
    python scripts/measure_nondestructive_table.py --device cuda --json-out runs/table9.json
    python scripts/measure_nondestructive_table.py --device cpu --batch-size 1 --num-batches 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

DEFAULT_NANO_BUNDLE = ROOT / "runs/model-bundles/omni-rf-detr-nano"
DEFAULT_LARGE_BUNDLE = ROOT / "runs/model-bundles/omni-rf-detr-large"
DET_SEG_KEYS = ("pred_boxes", "pred_logits", "pred_masks", "queries")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nano-bundle", type=Path, default=DEFAULT_NANO_BUNDLE)
    parser.add_argument("--large-bundle", type=Path, default=DEFAULT_LARGE_BUNDLE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-batches", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verify-bundles", action="store_true", help="Re-hash every bundle file before loading")
    parser.add_argument("--json-out", type=Path, help="Optional path to write the raw measurements as JSON")
    return parser.parse_args()


def _make_images(
    count: int,
    resolution: int,
    device: torch.device,
    seed: int,
) -> list[torch.Tensor]:
    """Return deterministic normalized ``[B,3,S,S]`` fp32 batches for one bundle."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    images = []
    for _ in range(count):
        tensor = torch.randn(1, 3, resolution, resolution, generator=generator, dtype=torch.float32)
        images.append(tensor.to(device))
    return images


def _load_pair(bundle: Path, device: torch.device, verify: bool) -> tuple[Any, Any, dict[str, Any]]:
    """Load the combined bundle and its unmodified base-only model."""
    from omni.models.bundle import load_model_bundle, read_bundle_manifest
    from omni.models.loader import load_omni_model

    manifest = read_bundle_manifest(bundle)
    loaded = load_model_bundle(bundle, device=device, verify=verify)
    combined = loaded.model
    combined.eval()
    base_path = Path(bundle) / manifest["checkpoints"]["base"]["path"]
    model_info = manifest["model"]
    base_loaded = load_omni_model(
        model_info["variant"],
        weights=base_path,
        device=device,
        resolution=model_info["resolution"],
    )
    base = base_loaded.model
    base.eval()
    return combined, base, manifest


def _det_seg_diff(combined: Any, base: Any, device: torch.device, images: list[torch.Tensor]) -> dict[str, float]:
    """Return per-output and overall max abs diffs for frozen det/seg outputs."""
    per_key = {key: 0.0 for key in DET_SEG_KEYS}
    with torch.inference_mode():
        for image in images:
            combined_out = combined(image, tasks=("det", "seg"))
            base_out = base(image, tasks=("det", "seg"))
            for key in DET_SEG_KEYS:
                if key not in combined_out or key not in base_out:
                    continue
                diff = (combined_out[key].float() - base_out[key].float()).abs().max().item()
                per_key[key] = max(per_key[key], float(diff))
    return {"max_abs_diff": max(per_key.values()), "per_key": per_key}


def _unfolded_adapter_output(model: Any, image: torch.Tensor) -> torch.Tensor:
    """Run one depth forward with encoder-adapter weight folding disabled."""
    adapters = model.depth_head.encoder_adapters
    if adapters is None:
        raise ValueError("Bundle depth head has no encoder adapters to unfold.")
    adapters.train()
    try:
        with torch.inference_mode():
            return model(image, tasks=("depth",))["pred_depth"].detach().clone()
    finally:
        adapters.eval()


def _folded_adapter_output(model: Any, image: torch.Tensor) -> torch.Tensor:
    """Run one depth forward with encoder-adapter weight folding enabled."""
    with torch.inference_mode():
        return model(image, tasks=("depth",))["pred_depth"].detach().clone()


def _folding_diff(combined: Any, device: torch.device, images: list[torch.Tensor]) -> dict[str, float]:
    """Return the max abs diff between folded and unfolded depth outputs."""
    max_abs = 0.0
    max_rel = 0.0
    for image in images:
        folded = _folded_adapter_output(combined, image)
        unfolded = _unfolded_adapter_output(combined, image)
        diff = (folded.float() - unfolded.float()).abs()
        max_abs = max(max_abs, float(diff.max().item()))
        denom = unfolded.float().abs().clamp_min(1e-6)
        max_rel = max(max_rel, float((diff / denom).max().item()))
    return {"max_abs_diff": max_abs, "max_rel_diff": max_rel}


def _measure_bundle(
    name: str,
    bundle: Path,
    device: torch.device,
    seed: int,
    *,
    batch_size: int,
    num_batches: int,
    verify: bool,
) -> dict[str, Any]:
    """Measure both verification rows for one released bundle."""
    combined, base, manifest = _load_pair(bundle, device, verify)
    # RF-DETR enables TF32/high matmul precision on import; use strict fp32 so
    # both checks measure exactness rather than reduced-precision matmul noise.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    resolution = int(manifest["model"]["resolution"])
    depth_resolution = int(manifest["model"].get("depth_resolution", resolution))
    count = batch_size * num_batches
    det_images = _make_images(count, resolution, device, seed)
    depth_images = _make_images(count, depth_resolution, device, seed + 1)
    det_seg = _det_seg_diff(combined, base, device, det_images)
    folding = _folding_diff(combined, device, depth_images)
    record = {
        "model": name,
        "bundle": str(bundle),
        "resolution": resolution,
        "depth_resolution": depth_resolution,
        "samples": count,
        "base_det_seg": det_seg,
        "folded_adapter": folding,
    }
    del combined, base
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def _fmt_scientific(value: float) -> str:
    """Format a tiny max-abs-diff value for display and LaTeX."""
    if value == 0.0:
        return "0"
    if value < 1e-3:
        return f"{value:.2e}"
    return f"{value:.6f}"


def _print_report(records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    """Print a readable summary and paste-ready Table 9 rows."""
    device = torch.device(args.device)
    print(f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}")
    print(f"Torch: {torch.__version__}")
    print(f"Samples per bundle: {args.batch_size} x {args.num_batches}")
    print()
    print("| Model | Base det/seg max abs diff | Folded vs unfolded max abs diff | Folded vs unfolded max rel diff |")
    print("|---|---:|---:|---:|")
    for record in records:
        print(
            f"| {record['model']} | {_fmt_scientific(record['base_det_seg']['max_abs_diff'])} "
            f"| {_fmt_scientific(record['folded_adapter']['max_abs_diff'])} "
            f"| {_fmt_scientific(record['folded_adapter']['max_rel_diff'])} |"
        )
    print()
    print("Per-key base det/seg max abs diffs:")
    for record in records:
        details = ", ".join(
            f"{key}={_fmt_scientific(value)}" for key, value in record["base_det_seg"]["per_key"].items()
        )
        print(f"  {record['model']}: {details}")
    print()
    print("% Paste-ready LaTeX rows for Table 9:")
    for record in records:
        label = f"Omni-RF-DETR \\texttt{{{record['model']}}}"
        base_diff = _fmt_scientific(record["base_det_seg"]["max_abs_diff"])
        fold_abs = _fmt_scientific(record["folded_adapter"]["max_abs_diff"])
        fold_rel = _fmt_scientific(record["folded_adapter"]["max_rel_diff"])
        print(
            f"Base \\texttt{{det}}/\\texttt{{seg}} max abs diff ({label}): {base_diff}; "
            f"folded vs. unfolded adapter max abs diff: {fold_abs}; "
            f"max rel diff: {fold_rel}"
        )


def main() -> int:
    """Measure both released bundles and optionally write JSON results."""
    args = parse_args()
    if args.batch_size < 1 or args.num_batches < 1:
        raise SystemExit("--batch-size and --num-batches must be positive.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False.")

    records = []
    for name, bundle in (("nano", args.nano_bundle), ("large", args.large_bundle)):
        records.append(
            _measure_bundle(
                name,
                bundle,
                device,
                args.seed,
                batch_size=args.batch_size,
                num_batches=args.num_batches,
                verify=args.verify_bundles,
            )
        )

    _print_report(records, args)
    if args.json_out is not None:
        payload = {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "precision": "fp32",
            "batch_size": args.batch_size,
            "num_batches": args.num_batches,
            "seed": args.seed,
            "records": records,
        }
        output = args.json_out.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nWrote: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
