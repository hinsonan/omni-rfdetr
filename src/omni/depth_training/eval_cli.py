"""``omni eval`` CLI: held-out depth evaluation, teacher-gap comparison and
open-vocabulary detection evaluation.

Importing this module does not import torch; model code is loaded only by the
evaluator after its input preflight.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from omni.depth_training.eval.config import CompareConfig, EvalConfig
from omni.depth_training.eval.preflight import BENCHMARKS
from omni.depth_training.eval.zero_shot_config import ZeroShotEvalConfig
from omni.depth_training.training.common.resolution import NATIVE_RESOLUTION

#: Same variants the trainer accepts, so the two commands cannot drift.
VARIANTS = tuple(NATIVE_RESOLUTION)


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("eval", help="Evaluate held-out benchmarks without training")
    commands = parser.add_subparsers(dest="eval_command", required=True)
    _add_depth_parser(commands)
    _add_compare_parser(commands)
    _add_detect_parser(commands)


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
    depth.add_argument("--device", default="auto")
    depth.add_argument("--precision", choices=("fp32", "auto", "fp16", "bf16"), default="fp32")
    depth.add_argument("--process-res", type=int, default=504, help="DA3 longest side, multiple of 14")
    depth.add_argument(
        "--kitti-split",
        choices=("eigen_benchmark", "eigen"),
        default="eigen_benchmark",
        help="Default: improved Eigen-652; eigen selects legacy raw Eigen-697",
    )
    depth.add_argument(
        "--kitti-crop", choices=("garg", "eigen", "none"), help="Default: none for improved GT; garg for legacy raw GT"
    )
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


def _add_detect_parser(commands: Any) -> None:
    """Register ``omni eval detect`` and its flags.

    Args:
        commands: Subparser group that owns the ``eval`` commands.
    """
    detect = commands.add_parser(
        "detect", help="Zero-shot, few-shot or standard open-vocabulary detection"
    )
    detect.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("OMNI_DATA_HOME", "~/.cache/omni-rfdetr/data")),
        help="Data root used to resolve a bare --dataset name",
    )
    detect.add_argument("--dataset", type=Path, required=True, help="Dataset name, directory or dataset.json")
    detect.add_argument(
        "--checkpoint", type=Path, required=True, help="Schema-1 zero-shot detection-head checkpoint"
    )
    detect.add_argument(
        "--output", type=Path, required=True, help="New output directory; never overwrite existing runs"
    )
    detect.add_argument("--mode", choices=("zsd", "fsod", "standard"), default="zsd")
    detect.add_argument("--variant", choices=VARIANTS, default="seg-nano")
    detect.add_argument(
        "--base-weights", type=Path, help="Local official RF-DETR Seg weights (otherwise upstream default)"
    )
    detect.add_argument("--device", default="auto")
    detect.add_argument("--precision", choices=("fp32", "auto", "fp16", "bf16"), default="auto")
    detect.add_argument("--template", default="a photo of a {class}", help="Text template containing {class}")
    detect.add_argument("--generalized", action="store_true", help="Add the base plus novel bank for --mode zsd")
    detect.add_argument("--alpha", type=float, default=0.5, help="Text weight when blending text and visual scores")
    detect.add_argument("--shots", nargs="+", type=int, help="Few-shot counts to report as one curve")
    detect.add_argument("--support-aggregate", choices=("per_image", "per_box"), default="per_image")
    detect.add_argument("--threshold", type=float, default=0.0, help="Minimum cosine score; not a probability")
    detect.add_argument("--nms-iou", type=float, default=0.5)
    detect.add_argument("--top-k", type=int, default=100)
    detect.add_argument("--previews", type=int, default=24, help="Detection preview panels; zero disables")
    detect.add_argument("--limit-samples", type=int)
    detect.add_argument("--dry-run", action="store_true", help="Validate dataset paths; no model or output writes")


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
        device=args.device,
        precision=args.precision,
        process_res=args.process_res,
        kitti_split=args.kitti_split,
        kitti_crop=args.kitti_crop,
        nyuv2_crop=args.nyuv2_crop,
        max_images=args.max_images,
        previews=args.previews,
        save_predictions=args.save_predictions,
        seed=args.seed,
        cpu_threads=args.cpu_threads,
        fail_fast=args.fail_fast,
        dry_run=args.dry_run,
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
    )


def _detect_config(args: argparse.Namespace) -> ZeroShotEvalConfig:
    """Freeze the parsed ``omni eval detect`` flags into a config.

    Args:
        args: Namespace produced by ``_add_detect_parser``.

    Returns:
        The config handed to ``eval.zero_shot.evaluate_detection``; no path is
        resolved here.
    """
    return ZeroShotEvalConfig(
        root=args.root,
        dataset=args.dataset,
        checkpoint=args.checkpoint,
        output=args.output,
        mode=args.mode,
        variant=args.variant,
        base_weights=args.base_weights,
        device=args.device,
        precision=args.precision,
        template=args.template,
        generalized=args.generalized,
        alpha=args.alpha,
        shots=tuple(args.shots) if args.shots is not None else None,
        support_aggregate=args.support_aggregate,
        threshold=args.threshold,
        nms_iou=args.nms_iou,
        top_k=args.top_k,
        previews=args.previews,
        limit_samples=args.limit_samples,
        dry_run=args.dry_run,
    )


def run(args: argparse.Namespace) -> int:
    if args.eval_command == "compare":
        return _run_compare(_compare_config(args))
    if args.eval_command == "detect":
        return _run_detect(_detect_config(args))
    if args.eval_command != "depth":
        raise ValueError(f"Unknown eval command: {args.eval_command!r}")
    from omni.depth_training.eval.run import evaluate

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
    from omni.depth_training.core.storage import atomic_json
    from omni.depth_training.eval.compare import compare_runs, load_run
    from omni.depth_training.eval.compare_report import format_report

    try:
        if config.bootstrap < 0:
            raise ValueError("--bootstrap must be nonnegative.")
        student = load_run(config.student)
        teacher = load_run(config.teacher)
        report = compare_runs(student, teacher, bootstrap=config.bootstrap, seed=config.seed)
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


def _run_detect(config: ZeroShotEvalConfig) -> int:
    """Dispatch ``omni eval detect`` to the zero-shot evaluator.

    Args:
        config: Frozen ``omni eval detect`` flags.

    Returns:
        ``0`` when every requested benchmark completed, otherwise ``1``.
    """
    from omni.depth_training.eval.zero_shot import evaluate_detection

    return evaluate_detection(config)

