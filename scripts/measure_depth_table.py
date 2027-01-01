#!/usr/bin/env python
"""Measure the depth-path rows for Table 3 (parameters, FP32 weights, peak VRAM).

Loads the released Omni-RF-DETR nano and Omni-RF-DETR large bundles, strips the prompt head so
the measurement is depth-path only, counts base + depth adapter parameters and
FP32 weight bytes, and measures peak CUDA memory for one B=1 depth forward.
When available, it also loads the pinned `DA3MONO-LARGE` teacher and measures
the two-model `RF-DETR seg-large + DA3MONO-LARGE` baseline.

Examples:
    python scripts/measure_depth_table.py --skip-teacher
    python scripts/measure_depth_table.py --device cuda --json-out runs/table3.json
    python scripts/measure_depth_table.py --skip-teacher --skip-vram  # CPU counts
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


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nano-bundle", type=Path, default=DEFAULT_NANO_BUNDLE)
    parser.add_argument("--large-bundle", type=Path, default=DEFAULT_LARGE_BUNDLE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--vram-metric", choices=("reserved", "allocated"), default="reserved")
    parser.add_argument("--skip-teacher", action="store_true", help="Skip DA3MONO-LARGE and two-model rows")
    parser.add_argument("--skip-vram", action="store_true", help="Count parameters/weights without forward passes")
    parser.add_argument("--verify-bundles", action="store_true", help="Re-hash every bundle file before loading")
    parser.add_argument("--json-out", type=Path, help="Optional path to write the raw measurements as JSON")
    return parser.parse_args()


def _params(module: torch.nn.Module) -> int:
    """Return the number of scalar parameters in one module."""
    return sum(parameter.numel() for parameter in module.parameters())


def _weights_mb(num_params: int) -> float:
    """Return decimal MB needed for FP32 weights."""
    return num_params * 4 / 1e6


def _peak_vram_mb(device: torch.device, run: Any) -> tuple[float | None, float | None]:
    """Measure peak allocated/reserved CUDA memory around a warm-up and one run.

    Args:
        device: Torch device; returns ``(None, None)`` when it is not CUDA.
        run: Zero-argument callable that executes the measured forward pass.

    Returns:
        A ``(allocated_mb, reserved_mb)`` tuple, or ``(None, None)`` on CPU.
    """
    if device.type != "cuda":
        return None, None
    run()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    run()
    torch.cuda.synchronize(device)
    allocated = torch.cuda.max_memory_allocated(device) / 2**20
    reserved = torch.cuda.max_memory_reserved(device) / 2**20
    return allocated, reserved


def _prepare_bundle(path: Path, device: torch.device, verify: bool) -> torch.nn.Module:
    """Load one Omni bundle and remove its prompt head for a depth-only measurement."""
    from omni.models.bundle import load_model_bundle

    loaded = load_model_bundle(path, device=device, verify=verify)
    model: torch.nn.Module = loaded.model
    if getattr(model, "depth_head", None) is None:
        raise ValueError(f"Bundle has no depth head: {path}")
    if getattr(model, "prompt_head", None) is not None:
        model.prompt_head = None  # type: ignore[attr-defined]
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model


def _make_forward(
    model: torch.nn.Module,
    device: torch.device,
    resolution: int,
    precision: str,
    tasks: tuple[str, ...],
) -> Any:
    """Build a B=1 forward callable at ``resolution`` for the configured precision."""
    image = torch.randn(1, 3, resolution, resolution, device=device, dtype=torch.float32)

    def run() -> None:
        with torch.inference_mode():
            if precision == "bf16":
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    model(image, tasks=tasks)
            else:
                model(image, tasks=tasks)

    return run


def _omni_row(
    name: str,
    bundle: Path,
    device: torch.device,
    precision: str,
    metric: str,
    *,
    skip_vram: bool,
    verify: bool,
) -> tuple[dict[str, Any], torch.nn.Module]:
    """Measure one Omni depth-path row and return its record plus loaded model."""
    model = _prepare_bundle(bundle, device, verify)
    base_params = _params(model.base)  # type: ignore[attr-defined]
    adapter_params = _params(model.depth_head)  # type: ignore[attr-defined]
    total_params = base_params + adapter_params
    resolution = int(model.depth_resolution or model.config.resolution)  # type: ignore[attr-defined]
    allocated = reserved = None
    if not skip_vram:
        run = _make_forward(model, device, resolution, precision, ("depth",))
        allocated, reserved = _peak_vram_mb(device, run)
    record = {
        "row": name,
        "input": resolution,
        "total_params": total_params,
        "base_params": base_params,
        "adapter_params": adapter_params,
        "weights_fp32_mb": _weights_mb(total_params),
        "peak_allocated_mb": allocated,
        "peak_reserved_mb": reserved,
    }
    return record, model


def _teacher_model(device: torch.device, precision: str) -> Any:
    """Load the pinned teacher via Omni's teacher wrapper."""
    from omni.data.depth.teacher import Teacher

    return Teacher(device, precision)


def _teacher_row(
    teacher: Any,
    device: torch.device,
    precision: str,
    metric: str,
    *,
    skip_vram: bool,
) -> tuple[dict[str, Any], Any]:
    """Measure the standalone teacher row."""
    from omni.data.depth.teacher import PreparedImage

    teacher_params = _params(teacher.model)
    resolution = 504
    allocated = reserved = None
    if not skip_vram:
        tensor = torch.randn(3, resolution, resolution, dtype=torch.float32)
        prepared = [PreparedImage({}, tensor, (resolution, resolution))]

        def run() -> None:
            teacher.predict(prepared, label_size=resolution, sky_threshold=0.3)

        allocated, reserved = _peak_vram_mb(device, run)
    record = {
        "row": "DA3MONO-LARGE teacher",
        "input": resolution,
        "total_params": teacher_params,
        "base_params": None,
        "adapter_params": None,
        "weights_fp32_mb": _weights_mb(teacher_params),
        "peak_allocated_mb": allocated,
        "peak_reserved_mb": reserved,
    }
    return record, teacher


def _baseline_row(
    large_model: torch.nn.Module,
    teacher: Any,
    device: torch.device,
    precision: str,
    metric: str,
    *,
    skip_vram: bool,
) -> dict[str, Any]:
    """Measure RF-DETR seg-large + DA3MONO-LARGE as a two-model baseline."""
    from omni.data.depth.teacher import PreparedImage

    resolution = int(large_model.config.resolution)  # type: ignore[attr-defined]
    base_params = _params(large_model.base)  # type: ignore[attr-defined]
    teacher_params = _params(teacher.model)
    total_params = base_params + teacher_params
    allocated = reserved = None
    if not skip_vram:
        image = torch.randn(1, 3, resolution, resolution, device=device, dtype=torch.float32)
        tensor = torch.randn(3, resolution, resolution, dtype=torch.float32)
        prepared = [PreparedImage({}, tensor, (resolution, resolution))]

        def run() -> None:
            with torch.inference_mode():
                if precision == "bf16":
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        large_model(image, tasks=("det", "seg"))
                else:
                    large_model(image, tasks=("det", "seg"))
            teacher.predict(prepared, label_size=resolution, sky_threshold=0.3)

        allocated, reserved = _peak_vram_mb(device, run)
    return {
        "row": "RF-DETR seg-large + DA3MONO-LARGE",
        "input": resolution,
        "total_params": total_params,
        "base_params": base_params,
        "adapter_params": None,
        "teacher_params": teacher_params,
        "weights_fp32_mb": _weights_mb(total_params),
        "peak_allocated_mb": allocated,
        "peak_reserved_mb": reserved,
    }


def _fmt_params(num: int | None) -> str:
    """Format a parameter count for the table."""
    return "n/a" if num is None else f"{num / 1e6:.2f}M"


def _fmt_mb(value: float | None) -> str:
    """Format a decimal-MB value for the table."""
    return "n/a" if value is None else f"{value:.1f} MB"


def _fmt_vram(record: dict[str, Any], metric: str) -> str:
    """Format the chosen peak-VRAM column."""
    value = record.get("peak_reserved_mb" if metric == "reserved" else "peak_allocated_mb")
    return "n/a" if value is None else f"{value:.0f} MB"


def _print_report(records: list[dict[str, Any]], args: argparse.Namespace, device: torch.device) -> None:
    """Print a Markdown table and paste-ready LaTeX rows."""
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Device: {device_name} | precision: {args.precision} | B=1 | VRAM metric: {args.vram_metric}")
    print()
    print("| Model | Input | Total params | Adapter params | Weights (FP32) | Peak VRAM |")
    print("|---|---:|---:|---:|---:|---:|")
    for record in records:
        adapter = record["adapter_params"]
        if record["row"] == "DA3MONO-LARGE teacher":
            adapter_text = "standalone"
        elif record["row"].startswith("RF-DETR"):
            adapter_text = "n/a"
        else:
            adapter_text = _fmt_params(adapter)
        print(
            f"| {record['row']} | {record['input']} | {_fmt_params(record['total_params'])} "
            f"| {adapter_text} | {_fmt_mb(record['weights_fp32_mb'])} | {_fmt_vram(record, args.vram_metric)} |"
        )
    print()
    print("% Paste-ready LaTeX rows for Table 3:")
    for record in records:
        label = record["row"]
        if label == "RF-DETR seg-large + DA3MONO-LARGE":
            latex_label = r"RF-DETR \texttt{seg-large} + \texttt{DA3MONO-LARGE}"
            adapter = r"n/a"
        elif label == "DA3MONO-LARGE teacher":
            latex_label = r"\texttt{DA3MONO-LARGE} teacher"
            adapter = r"standalone"
        else:
            # e.g. "Omni-RF-DETR nano + depth adapter"
            name = label.split(" + ")[0]
            latex_label = r"Omni-RF-DETR \texttt{" + name.removeprefix("Omni-RF-DETR ") + r"} + depth adapter"
            adapter = _fmt_params(record["adapter_params"])
        print(
            f"{latex_label} & {record['input']} & {_fmt_params(record['total_params'])} & {adapter} "
            f"& {record['weights_fp32_mb']:.1f} MB & {_fmt_vram(record, args.vram_metric)} \\\\"
        )


def main() -> int:
    """Run measurements for all requested Table 3 rows."""
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False.")
    if device.type != "cuda" and not args.skip_vram:
        print("CUDA unavailable; VRAM columns will be n/a. Use --skip-vram to suppress warm-up runs.", file=sys.stderr)

    records: list[dict[str, Any]] = []
    nano_record, _ = _omni_row(
        "Omni-RF-DETR nano + depth adapter",
        args.nano_bundle,
        device,
        args.precision,
        args.vram_metric,
        skip_vram=args.skip_vram or device.type != "cuda",
        verify=args.verify_bundles,
    )
    records.append(nano_record)

    large_record, large_model = _omni_row(
        "Omni-RF-DETR large + depth adapter",
        args.large_bundle,
        device,
        args.precision,
        args.vram_metric,
        skip_vram=args.skip_vram or device.type != "cuda",
        verify=args.verify_bundles,
    )
    records.append(large_record)

    teacher = None
    if not args.skip_teacher:
        try:
            teacher = _teacher_model(device, args.precision)
        except Exception as error:  # noqa: BLE001 - keep bundle rows usable without optional teacher deps
            print(f"Teacher unavailable: {error}", file=sys.stderr)
    if teacher is not None:
        teacher_rec, teacher = _teacher_row(
            teacher,
            device,
            args.precision,
            args.vram_metric,
            skip_vram=args.skip_vram or device.type != "cuda",
        )
        records.append(teacher_rec)
        records.append(
            _baseline_row(
                large_model,
                teacher,
                device,
                args.precision,
                args.vram_metric,
                skip_vram=args.skip_vram or device.type != "cuda",
            )
        )
    elif args.skip_teacher:
        print("Skipping teacher and two-model rows (--skip-teacher).", file=sys.stderr)

    _print_report(records, args, device)

    if args.json_out is not None:
        payload = {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "precision": args.precision,
            "batch": 1,
            "vram_metric": args.vram_metric,
            "vram_units": "MiB (reported as MB in the table)",
            "weights_units": "decimal MB (4 bytes per parameter)",
            "rows": records,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nWrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
