"""``omni inference`` CLI: export and benchmark tensor inference paths."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from omni.core.runtime import NATIVE_RESOLUTION

FORMATS = ("torchscript", "onnx")
RUNTIMES = ("raw", "compile", "torchscript", "onnx", "tensorrt")
DEFAULT_RUNTIMES = ("raw", "compile", "torchscript", "onnx")
DTYPES = ("fp32", "fp16", "bf16")
DEFAULT_GROUPS = (("depth",), ("zsd",))


def add_parser(subparsers: Any) -> None:
    """Register ``omni inference export`` and ``omni inference benchmark``."""
    parser = subparsers.add_parser("inference", help="Export and benchmark inference paths")
    commands = parser.add_subparsers(dest="inference_command", required=True)
    _add_export_parser(commands)
    _add_benchmark_parser(commands)


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Add shared model-loading and path-selection flags.

    Args:
        parser: ``inference export`` or ``inference benchmark`` subparser.
    """
    parser.add_argument("--variant", choices=tuple(NATIVE_RESOLUTION), default="seg-nano")
    parser.add_argument("--base-weights", type=Path, help="Local official RF-DETR Seg weights")
    parser.add_argument("--resolution", type=int, help="Optional square input resolution override")
    parser.add_argument("--depth-checkpoint", type=Path, help="Trained depth-head checkpoint")
    parser.add_argument("--prompt-checkpoint", type=Path, help="Trained zero-shot prompt-head checkpoint")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or a torch device string")
    parser.add_argument(
        "--paths",
        action="append",
        help="Path group; repeat for multiple graphs, comma-separate for one combined graph "
        "(e.g. --paths depth --paths zsd --paths depth,zsd --paths all)",
    )


def _add_export_parser(commands: Any) -> None:
    """Register export subcommand arguments."""
    parser = commands.add_parser("export", help="Export path groups to TorchScript and/or ONNX")
    _add_model_arguments(parser)
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for artifacts and manifest")
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    parser.add_argument("--batch-sizes", nargs="+", type=int, help="Static batch sizes to export")
    parser.add_argument("--dynamic-batch", action="store_true", help="Also export a dynamic-batch artifact")
    parser.add_argument("--num-classes", type=int, default=1203, help="Placeholder prompt vocabulary size")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--dtype", choices=DTYPES, default="fp32", help="Export tensor precision")


def _add_benchmark_parser(commands: Any) -> None:
    """Register benchmark subcommand arguments."""
    parser = commands.add_parser("benchmark", help="Measure latency and throughput across runtimes")
    _add_model_arguments(parser)
    parser.add_argument("--runtimes", nargs="+", choices=RUNTIMES, default=list(DEFAULT_RUNTIMES))
    parser.add_argument("--batch-sizes", nargs="+", type=int, help="Batch sizes to benchmark")
    parser.add_argument("--dynamic-batch", action="store_true", help="Benchmark dynamic-batch artifacts")
    parser.add_argument("--num-classes", type=int, default=1203, help="Placeholder prompt vocabulary size")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--export-dir", type=Path, default=Path("exports"), help="Artifact directory")
    parser.add_argument("--compile-mode", default="default", help="torch.compile mode")
    parser.add_argument("--opset", type=int, default=17, help="ONNX export opset")
    parser.add_argument("--dtype", choices=DTYPES, default="fp32", help="Inference tensor precision")
    parser.add_argument("--out", type=Path, help="Optional JSON report path")


def _parse_groups(values: list[str] | None) -> tuple[tuple[str, ...], ...]:
    """Parse repeatable comma-separated ``--paths`` flags into path groups."""
    if not values:
        return DEFAULT_GROUPS
    groups: list[tuple[str, ...]] = []
    for value in values:
        parts = tuple(part.strip() for part in value.replace(",", " ").split() if part.strip())
        if not parts:
            raise ValueError("Empty --paths group.")
        groups.append(parts)
    return tuple(groups)


def _load_model(args: argparse.Namespace, groups: tuple[tuple[str, ...], ...]) -> tuple[Any, Any]:
    """Load the combined model needed by the requested path groups."""
    import torch

    from omni.inference.wrappers import normalize_paths
    from omni.models.loader import load_omni_model

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available; use --device cpu.")
    normalized = [normalize_paths(group) for group in groups]
    needed = set().union(*map(set, normalized))
    if "depth" in needed and args.depth_checkpoint is None:
        raise ValueError("--depth-checkpoint is required for the depth path.")
    if needed & {"prompt_det", "prompt_seg"} and args.prompt_checkpoint is None:
        raise ValueError("--prompt-checkpoint is required for prompt/zsd paths.")
    loaded = load_omni_model(
        args.variant,
        weights=args.base_weights,
        device=device,
        resolution=args.resolution,
        depth_checkpoint=args.depth_checkpoint,
        prompt_checkpoint=args.prompt_checkpoint,
    )
    return loaded.model, device


def _batch_sizes(args: argparse.Namespace, *, require_one: bool) -> tuple[int, ...]:
    """Resolve static batch sizes from CLI flags."""
    sizes = tuple(args.batch_sizes) if args.batch_sizes else ()
    if not sizes and (require_one or not args.dynamic_batch):
        return (1,)
    return sizes


def run(args: argparse.Namespace) -> int:
    """Dispatch ``omni inference export`` or ``benchmark``."""
    try:
        groups = _parse_groups(args.paths)
        if args.inference_command == "export":
            return _run_export(args, groups)
        if args.inference_command == "benchmark":
            return _run_benchmark(args, groups)
        raise ValueError(f"Unknown inference command: {args.inference_command!r}")
    except (ValueError, OSError, RuntimeError, ImportError, FileNotFoundError) as error:
        print(f"Inference error: {error}", file=sys.stderr)
        return 1


def _run_export(args: argparse.Namespace, groups: tuple[tuple[str, ...], ...]) -> int:
    """Export requested path groups and print written artifacts."""
    from omni.inference.export import export_paths

    model, _ = _load_model(args, groups)
    batch_sizes = _batch_sizes(args, require_one=False)
    entries = export_paths(
        model,
        args.out_dir,
        groups=groups,
        formats=tuple(args.formats),
        batch_sizes=batch_sizes,
        dynamic_batch=args.dynamic_batch,
        num_classes=args.num_classes,
        opset=args.opset,
        dtype=args.dtype,
    )
    for entry in entries:
        print(f"{entry['file']}  paths={','.join(entry['paths'])}  batch={entry['batch_size']}  {entry['format']}")
    print(f"Wrote {len(entries)} artifacts to {Path(args.out_dir).expanduser().resolve()}")
    return 0


def _run_benchmark(args: argparse.Namespace, groups: tuple[tuple[str, ...], ...]) -> int:
    """Benchmark requested groups and optionally write the JSON report."""
    from omni.core.storage import atomic_json
    from omni.inference.benchmark import benchmark_paths

    model, device = _load_model(args, groups)
    batch_sizes = _batch_sizes(args, require_one=True)
    report = benchmark_paths(
        model,
        groups=groups,
        runtimes=tuple(args.runtimes),
        device=device,
        batch_sizes=batch_sizes,
        dynamic_batch=args.dynamic_batch,
        num_classes=args.num_classes,
        warmup=args.warmup,
        iterations=args.iterations,
        export_dir=args.export_dir,
        compile_mode=args.compile_mode,
        opset=args.opset,
        dtype=args.dtype,
    )
    for row in report["results"]:
        label = "+".join(row["paths"])
        if row["status"] == "ok":
            timing = row["latency_ms"]
            print(
                f"{label:16s} {row['runtime']:10s} b={row['batch_size']:<3d} "
                f"median={timing['median']:8.2f} ms  p90={timing['p90']:8.2f} ms  "
                f"throughput={row['throughput_img_s']:8.2f} img/s"
            )
        else:
            print(f"{label:16s} {row['runtime']:10s} b={row['batch_size']:<3d} FAILED: {row['error']}")
    if args.out is not None:
        output = Path(args.out).expanduser().resolve()
        atomic_json(output, report, sort_keys=True, allow_nan=False)
        print(f"Wrote {output}")
    return 0 if all(row["status"] == "ok" for row in report["results"]) else 1
