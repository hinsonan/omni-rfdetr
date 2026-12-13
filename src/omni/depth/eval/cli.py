"""``omni eval`` CLI: held-out depth evaluation and teacher-gap comparison.

Importing this module does not import torch; model code is loaded only by the
evaluator after its input preflight. The zero-shot detection command lives in
:mod:`omni.zero_shot.cli`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from omni.core.runtime import NATIVE_RESOLUTION
from omni.depth.eval.config import MIN_PAIRED_COVERAGE, CompareConfig, EvalConfig
from omni.depth.eval.preflight import BENCHMARKS

#: Same variants the trainer accepts, so the two commands cannot drift.
VARIANTS = tuple(NATIVE_RESOLUTION)


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("eval", help="Evaluate held-out benchmarks without training")
    commands = parser.add_subparsers(dest="eval_command", required=True)
    _add_depth_parser(commands)
    _add_compare_parser(commands)
    from omni.zero_shot.cli import add_eval_parser

    add_eval_parser(commands)


def _add_depth_parser(commands: Any) -> None:
    """Register ``omni eval depth`` and its flags.

    Args:
        commands: Subparser group that owns the ``eval`` commands.
    """
    depth = commands.add_parser("depth", help="Affine-aligned relative-depth and DA-2K ordering metrics")
    depth.add_argument("--root", type=Path, default=Path(os.environ.get("OMNI_DATA_HOME", "~/.cache/omni-rfdetr/data")))
    depth.add_argument("--benchmarks", nargs="+", choices=sorted(BENCHMARKS), default=list(BENCHMARKS))
    depth.add_argument(
        "--manifest", type=Path, nargs="+", help="Explicit manifests when a benchmark has multiple selections"
    )
    depth.add_argument(
        "--collection", type=Path, help="Use the pinned held-out evaluation bundle from an Omni collection"
    )
    depth.add_argument("--output", type=Path, required=True, help="New output directory; never overwrite existing runs")
    depth.add_argument("--model", choices=("omni", "da3"), default="omni")
    depth.add_argument("--checkpoint", type=Path, help="Schema-1 Omni depth-head checkpoint")
    depth.add_argument("--variant", choices=VARIANTS, default="seg-nano")
    depth.add_argument(
        "--base-weights", type=Path, help="Local official RF-DETR Seg weights (otherwise upstream default)"
    )
    depth.add_argument("--allow-untrained", action="store_true", help="Explicitly evaluate an unadapted Omni head")
    depth.add_argument(
        "--random-head", action="store_true", help="Random instead of transferred decoder; no checkpoint"
    )
    depth.add_argument(
        "--depth-adapters",
        action="store_true",
        help="Build the depth-only per-stage adapters (identity until trained; inferred from a checkpoint)",
    )
    depth.add_argument(
        "--depth-attention",
        type=int,
        default=0,
        help="Depth-only scene-attention blocks over the deepest stage (identity until trained)",
    )
    depth.add_argument("--device", default="auto")
    depth.add_argument("--precision", choices=("fp32", "auto", "fp16", "bf16"), default="fp32")
    depth.add_argument("--process-res", type=int, default=504, help="DA3 longest side, multiple of 14")
    depth.add_argument("--kitti-crop", choices=("garg", "eigen", "none"), help="Default: none for Eigen-652 GT")
    depth.add_argument("--nyuv2-crop", choices=("standard", "none"), default="standard")
    depth.add_argument(
        "--max-images", type=int, help="Deterministic per-benchmark smoke limit, explicitly marked partial"
    )
    depth.add_argument("--previews", type=int, default=3, help="RGB/prediction/GT panels per benchmark; zero disables")
    depth.add_argument(
        "--save-predictions", action="store_true", help="Save native float32 inverse depth; may use many GB"
    )
    depth.add_argument("--seed", type=int, default=42)
    depth.add_argument("--cpu-threads", type=int, default=1)
    depth.add_argument(
        "--fail-fast", action="store_true", help="Stop after first sample failure, still writing reports"
    )
    depth.add_argument(
        "--dry-run", action="store_true", help="Validate selected inputs/checksums; no model or output writes"
    )
    depth.add_argument(
        "--min-coverage",
        type=float,
        default=1.0,
        help="Minimum fraction of each selected benchmark that must succeed for exit 0 (metrics stay strict)",
    )


def _add_compare_parser(commands: Any) -> None:
    """Register ``omni eval compare`` and its flags.

    Args:
        commands: Subparser group that owns the ``eval`` commands.
    """
    parser = commands.add_parser(
        "compare",
        help="Score a student depth run against a same-protocol teacher run",
    )
    parser.add_argument("--student", type=Path, required=True, help="Eval output directory or summary.json")
    parser.add_argument("--teacher", type=Path, required=True, help="Eval output directory or summary.json")
    parser.add_argument("--output", type=Path, help="New JSON report path; omitted prints only")
    parser.add_argument("--bootstrap", type=int, default=2000, help="Paired bootstrap resamples (0 disables)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=MIN_PAIRED_COVERAGE,
        help="Minimum paired coverage per benchmark for a passing comparison",
    )


def _eval_config(args: argparse.Namespace) -> EvalConfig:
    """Freeze the parsed ``omni eval depth`` flags into an ``EvalConfig``.

    Args:
        args: Namespace produced by ``_add_depth_parser``.

    Returns:
        The config handed to ``eval.run.evaluate``; no path is resolved here.
    """
    return EvalConfig(
        root=args.root,
        output=args.output,
        benchmarks=tuple(args.benchmarks),
        manifest=tuple(args.manifest) if args.manifest else None,
        collection=args.collection,
        model=args.model,
        checkpoint=args.checkpoint,
        variant=args.variant,
        base_weights=args.base_weights,
        allow_untrained=args.allow_untrained,
        random_head=args.random_head,
        depth_adapters=args.depth_adapters,
        depth_attention=args.depth_attention,
        device=args.device,
        precision=args.precision,
        process_res=args.process_res,
        kitti_crop=args.kitti_crop,
        nyuv2_crop=args.nyuv2_crop,
        max_images=args.max_images,
        previews=args.previews,
        save_predictions=args.save_predictions,
        seed=args.seed,
        cpu_threads=args.cpu_threads,
        fail_fast=args.fail_fast,
        dry_run=args.dry_run,
        min_coverage=args.min_coverage,
    )


def _compare_config(args: argparse.Namespace) -> CompareConfig:
    """Freeze the parsed ``omni eval compare`` flags into a ``CompareConfig``.

    Args:
        args: Namespace produced by ``_add_compare_parser``.

    Returns:
        The config handed to ``_run_compare``.
    """
    return CompareConfig(
        student=args.student,
        teacher=args.teacher,
        output=args.output,
        bootstrap=args.bootstrap,
        seed=args.seed,
        min_coverage=args.min_coverage,
    )


def run(args: argparse.Namespace) -> int:
    if args.eval_command == "compare":
        return _run_compare(_compare_config(args))
    if args.eval_command == "detect":
        from omni.zero_shot.cli import run_eval

        return run_eval(args)
    if args.eval_command != "depth":
        raise ValueError(f"Unknown eval command: {args.eval_command!r}")
    from omni.depth.eval.run import evaluate

    return evaluate(_eval_config(args))


def _run_compare(config: CompareConfig) -> int:
    """Print the teacher-gap report, optionally write it, and report the outcome.

    Failures are turned into a non-zero exit code instead of propagating, so the
    command stays scriptable.

    Args:
        config: Student and teacher runs plus the bootstrap settings.

    Returns:
        ``0`` when every gate passed, otherwise ``1``.
    """
    from omni.core.storage import atomic_json
    from omni.depth.eval.compare import compare_runs, load_run
    from omni.depth.eval.report import format_report

    try:
        if config.bootstrap < 0:
            raise ValueError("--bootstrap must be nonnegative.")
        student = load_run(config.student)
        teacher = load_run(config.teacher)
        report = compare_runs(
            student,
            teacher,
            bootstrap=config.bootstrap,
            seed=config.seed,
            min_coverage=config.min_coverage,
        )
        print(format_report(report))
        if config.output is not None:
            output = config.output.expanduser().resolve()
            if output.exists():
                raise ValueError(f"Refusing to overwrite {output}.")
            atomic_json(output, report, sort_keys=True, allow_nan=False)
            print(f"Wrote {output}")
        return 0 if report["passed"] else 1
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
        print(f"Compare error: {error}", file=sys.stderr)
        return 1
