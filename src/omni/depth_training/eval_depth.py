"""Held-out relative-depth evaluation: fixed protocols, coverage and auditable failures.

Models/torch are imported only after input preflight (never for --help/--dry-run).
One native-image prediction at a time; no training, TTA or benchmark tuning.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from omni.depth_training.depth_metrics import (
    RANGES,
    EvaluationError,
    aligned_metrics,
    native_mask,
    pairwise_metrics,
    protocol,
)
from omni.depth_training.generate_data import download
from omni.depth_training.generate_data.collection import _file_record, _verified

BENCHMARKS = {"da2k": "test", "diode": "val", "nyuv2": "test", "kitti": "eigen"}
VARIANTS = ("seg-nano", "seg-small", "seg-medium", "seg-large", "seg-xlarge", "seg-2xlarge")
Predictor = Callable[[Path, dict[str, Any]], Any]


def add_parser(subparsers: Any) -> None:
    parser = subparsers.add_parser("eval", help="Evaluate held-out benchmarks without training")
    commands = parser.add_subparsers(dest="eval_command", required=True)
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
    from omni.depth_training.eval.cli import add_compare_parser

    add_compare_parser(commands)


def _asset(row: dict[str, Any], role: str) -> dict[str, Any]:
    matches = [a for a in row["assets"] if a.get("role", "rgb") == role]
    if len(matches) != 1:
        raise ValueError(f"Expected one {role} asset for {row['image_key']}.")
    result: dict[str, Any] = matches[0]
    return result


def _array(path: Path) -> Any:
    array = np.load(path, allow_pickle=False)
    if not isinstance(array, np.ndarray):
        raise ValueError(f"Expected NPY, not an array archive: {path}")
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2 or array.dtype.kind not in "bfiu":
        raise ValueError(f"Expected numeric native 2D array: {path}")
    return array


def _ground_truth(root: Path, row: dict[str, Any]) -> tuple[Any, Any]:
    return (
        _array(download._path(root, _asset(row, "depth")["path"])),
        _array(download._path(root, _asset(row, "valid_mask")["path"])),
    )


def _preflight(args: argparse.Namespace, root: Path) -> list[dict[str, Any]]:
    paths = args.manifest or sorted((root / "manifests").glob("*/manifest.json"))
    candidates: dict[str, list[Any]] = {name: [] for name in args.benchmarks}
    for path in paths:
        path = path.expanduser().resolve()
        if not path.is_relative_to(root):
            raise ValueError("Benchmark manifests must be inside --root.")
        manifest = json.loads(path.read_text())
        name = manifest.get("dataset")
        if name in candidates:
            if name == "kitti" and manifest.get("split") != args.kitti_split:
                if args.manifest:
                    raise ValueError(f"KITTI manifest does not match --kitti-split {args.kitti_split}: {path}")
                continue
            candidates[name].append((path, manifest))
        elif args.manifest:
            raise ValueError(f"Explicit manifest is not a requested held-out benchmark: {path}")
    checked: dict[str, str] = {}
    selections = []
    seen: set[str] = set()
    for name in args.benchmarks:
        matches = candidates[name]
        expected_full = {
            "da2k": 1033,
            "diode": 771,
            "nyuv2": 654,
            "kitti": 652 if args.kitti_split == "eigen_benchmark" else 697,
        }[name]
        if len(matches) > 1 and not args.manifest:
            full = [
                (p, m)
                for p, m in matches
                if m.get("status") == "complete"
                and m.get("requested_images") is None
                and len(m.get("samples", [])) == expected_full
            ]
            if len(full) == 1:
                matches = full
                print(f"Using complete full {name} manifest: {matches[0][0].parent.name}")
        if len(matches) != 1:
            raise ValueError(
                f"Expected one {name} manifest, found {len(matches)}; use --manifest to select explicitly."
            )
        path, manifest = matches[0]
        expected_split = args.kitti_split if name == "kitti" else BENCHMARKS[name]
        if (
            manifest.get("schema") != 1
            or manifest.get("status") != "complete"
            or manifest.get("role") != "eval"
            or manifest.get("split") != expected_split
            or not manifest.get("samples")
            or any(s.get("status") != "complete" for s in manifest["samples"])
        ):
            raise ValueError(f"Expected complete held-out {name}/{expected_split} eval-role manifest: {path}")
        if name == "kitti":
            prefix = "eigen-benchmark-652-improved" if args.kitti_split == "eigen_benchmark" else "eigen-697-raw"
            if not manifest.get("version", "").startswith(prefix):
                raise ValueError(
                    f"This KITTI protocol requires prepared {prefix} targets; no raw/improved substitution."
                )
        rows = sorted(manifest["samples"], key=lambda s: s["image_key"])
        if len({s["image_key"] for s in rows}) != len(rows):
            raise ValueError(f"Duplicate image keys in {path}.")
        if args.max_images is not None:
            rows = rows[: args.max_images]
        annotation_records = []
        pairs = {}
        if name == "da2k":
            records = [a for a in manifest["annotations"] if Path(a["path"]).name == "annotations.json"]
            if len(records) != 1:
                raise ValueError("DA-2K needs one native annotations.json asset.")
            pairs = json.loads(_verified(root, records[0], checked).read_text())
            if set(pairs) != {s["id"] for s in manifest["samples"]}:
                raise ValueError("DA-2K annotation/image selections disagree.")
            annotation_records = records
        full_count = expected_full
        index_count = None
        if name == "diode":
            indexes = [a for a in manifest.get("sources", []) if Path(a["path"]).name == "diode_meta.json"]
            if len(indexes) == 1:
                metadata = json.loads(_verified(root, indexes[0], checked).read_text())
                index_count = sum(
                    len(ids)
                    for scenes in metadata["val"].values()
                    for scans in scenes.values()
                    for ids in scans.values()
                )
                annotation_records.extend(indexes)
        for row in rows:
            if row["image_key"] in seen:
                raise ValueError("Duplicate image keys across benchmark inputs.")
            seen.add(row["image_key"])
            image_path = _verified(root, _asset(row, "rgb"), checked)
            with Image.open(image_path) as image:
                shape = (image.height, image.width)
            if name == "da2k":
                # The metric routine validates native coordinates and closer-point labels.
                # A broadcast constant avoids allocating a full native validation image.
                pairwise_metrics(np.broadcast_to(np.float64(1), shape), pairs[row["id"]], shape)
            else:
                for role in ("depth", "valid_mask"):
                    _verified(root, _asset(row, role), checked)
                gt, source_mask = _ground_truth(root, row)
                if gt.shape != shape:
                    raise ValueError(f"Native RGB and ground-truth dimensions disagree: {row['image_key']}")
                native_mask(name, gt, source_mask, kitti_crop=args.kitti_crop, nyuv2_crop=args.nyuv2_crop)
        selections.append(
            {
                "name": name,
                "manifest": _file_record(root, path),
                "rows": rows,
                "pairs": pairs,
                "annotation_records": annotation_records,
                "manifest_images": len(manifest["samples"]),
                "benchmark_full_count": full_count,
                "source_index_count": index_count,
                "benchmark_metadata": manifest.get("benchmark"),
                "selection_sha256": hashlib.sha256(
                    json.dumps([s["image_key"] for s in rows], separators=(",", ":")).encode()
                ).hexdigest(),
            }
        )
        print(f"Validated {name}: {len(rows)}/{len(manifest['samples'])} manifest images; full benchmark={full_count}.")
    return selections


def depth_checkpoint(model: Any, *, trained: bool, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Construct the compact format accepted by evaluation (no optimizer/base copy).

    Future training may add optimizer/scheduler/RNG fields to the same dictionary.
    `metadata` must be JSON-safe; additional training fields may contain tensors.
    """
    from omni.prompts import fingerprint

    if model.depth_head is None:
        raise ValueError("Model has no depth head.")
    json.dumps(metadata or {}, allow_nan=False)
    return {
        "schema": 1,
        "kind": "omni-depth-head",
        "variant": model.variant,
        "target": "relative_inverse_depth",
        "base_fingerprint": fingerprint(model.base),
        "training_status": "trained" if trained else "untrained",
        "depth_head_state_dict": {k: v.detach().cpu().clone() for k, v in model.depth_head.state_dict().items()},
        "metadata": metadata or {},
    }


def load_depth_checkpoint(model: Any, path: Path, *, allow_untrained: bool = False) -> dict[str, Any]:
    """Strictly load head-only tensors; never deserialize arbitrary Python objects."""
    import torch

    from omni.prompts import fingerprint

    # Older training checkpoints may preserve torch.__version__ as a TorchVersion
    # subclass in JSON-safe provenance. Allow that metadata type while retaining
    # weights-only loading for all other checkpoint contents.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema") != 1
        or checkpoint.get("kind") != "omni-depth-head"
        or checkpoint.get("target") != "relative_inverse_depth"
        or checkpoint.get("variant") != model.variant
        or model.depth_head is None
    ):
        raise ValueError("Incompatible depth checkpoint schema/target/variant/head.")
    if checkpoint.get("base_fingerprint") != fingerprint(model.base):
        raise ValueError("Depth checkpoint belongs to different RF-DETR base parameters/buffers.")
    status = checkpoint.get("training_status")
    if status not in {"trained", "untrained"} or (status == "untrained" and not allow_untrained):
        raise ValueError("Checkpoint is untrained/unspecified; use --allow-untrained only for an explicit baseline.")
    json.dumps(checkpoint.get("metadata", {}), allow_nan=False)
    model.depth_head.load_state_dict(checkpoint["depth_head_state_dict"], strict=True)
    return {
        "checkpoint": str(path.resolve()),
        "sha256": download._hash(path),
        "training_status": status,
        "base_fingerprint": checkpoint["base_fingerprint"],
        "metadata": checkpoint.get("metadata", {}),
    }


def _load_predictor(args: argparse.Namespace) -> tuple[Predictor, dict[str, Any]]:
    import torch
    from torch.nn import functional as functional

    from omni.depth_training.generate_data.labels import _device_precision, _library_versions

    device, precision = _device_precision(args)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    runtime = {
        "device": str(device),
        "precision": precision,
        "seed": args.seed,
        "cpu_threads": args.cpu_threads,
        "libraries": _library_versions(),
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "matmul_tf32": False,
    }
    runtime["libraries"].update(
        {name: importlib.metadata.version(name) for name in ("rfdetr", "transformers", "torchvision")}
    )
    if args.model == "omni":
        from omni.model import OmniRFDETR
        from omni.prompts import fingerprint

        model = OmniRFDETR(
            args.variant,
            weights=args.base_weights,
            device=device,
            depth=True,
            depth_pretrained=not (args.random_head or args.checkpoint),
        )
        metadata: dict[str, Any] = (
            load_depth_checkpoint(model, args.checkpoint, allow_untrained=args.allow_untrained)
            if args.checkpoint
            else {
                "training_status": "untrained",
                "initialization": "random" if args.random_head else "transferred DA-V2 Small",
                "base_fingerprint": fingerprint(model.base),
            }
        )
        model.eval().requires_grad_(False)
        assert model.depth_head is not None
        metadata.update(
            {
                "model": "omni",
                "variant": model.variant,
                "runtime": runtime,
                "depth_head_fingerprint": fingerprint(model.depth_head),
                "model_source_sha256": download._hash(Path(__file__).parent.parent / "model.py"),
                "input_resolution": model.config.resolution,
                "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                "preprocessing": "RF-DETR native square tensor resize antialias=False, checkpoint normalization",
            }
        )

        def predict(image_path: Path, row: dict[str, Any]) -> Any:
            with torch.inference_mode(), torch.autocast(device.type, dtype=dtype, enabled=precision != "fp32"):
                return model.predict(image_path, tasks=("depth",))["depth"].float().numpy()

        return predict, metadata
    from omni.depth_training.generate_data.labels import _prepare, _Teacher

    teacher = _Teacher(device, precision)
    # Evaluation FP32 really disables TF32; mixed precision records the teacher's choice.
    metadata = {
        "model": "da3",
        "teacher": teacher.provenance,
        "runtime": runtime,
        "process_res": args.process_res,
        "preprocessing": "pinned DA3 full-FoV upper-bound resize, no crop",
        "prediction": "raw monocular depth reciprocal; NO sky masking/filling; resize inverse to native",
    }

    def teacher_predict(image_path: Path, row: dict[str, Any]) -> Any:
        prepared = _prepare({"image": _asset(row, "rgb")}, args.root.expanduser().resolve(), args.process_res)
        images = prepared.tensor[None].to(device)
        with torch.inference_mode():
            with torch.autocast(device.type, dtype=dtype, enabled=precision != "fp32"):
                features, _ = teacher.model.backbone(images[:, None], export_feat_layers=[], ref_view_strategy="first")
            raw = teacher.model.head(
                [(feature[0].float(),) for feature in features], images.shape[-2], images.shape[-1], patch_start_idx=0
            )["depth"][0, 0].float()
            if not bool(torch.isfinite(raw).all()) or bool((raw <= 0).any()):
                raise EvaluationError(
                    "invalid_teacher_prediction", "DA3 raw depth must be finite and positive everywhere."
                )
            return (
                functional.interpolate(
                    raw.reciprocal()[None, None],
                    size=(prepared.original_wh[1], prepared.original_wh[0]),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                .cpu()
                .numpy()
            )

    return teacher_predict, metadata


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def _aggregate(records: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    successful = [r for r in records if r["status"] == "ok"]
    if not successful:
        return None
    if name == "da2k":
        pairs = sum(r["result"]["pairs"] for r in successful)
        correct = sum(r["result"]["correct_pairs"] for r in successful)
        return {
            "pair_accuracy": correct / pairs,
            "pairs": pairs,
            "correct_pairs": correct,
            "ties": sum(r["result"]["ties"] for r in successful),
        }
    return {key: float(np.mean([r["result"][key] for r in successful])) for key in successful[0]["result"]}


def _summary(selections: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    datasets = {}
    for selection in selections:
        name = selection["name"]
        rows = [r for r in records if r["dataset"] == name]
        successes = sum(r["status"] == "ok" for r in rows)
        selected = len(selection["rows"])
        complete = successes == selected
        aggregate = _aggregate(rows, name)
        datasets[name] = {
            "selected_images": selected,
            "manifest_images": selection["manifest_images"],
            "benchmark_full_count": selection["benchmark_full_count"],
            "successful_images": successes,
            "failed_images": len(rows) - successes,
            "not_attempted_images": selected - len(rows),
            "coverage": successes / selected,
            "all_selected_succeeded": complete,
            "full_benchmark": selected == selection["benchmark_full_count"],
            "metrics": aggregate if complete else None,
            "successful_only_metrics": aggregate,
            "failure_counts": dict(Counter(r["error_code"] for r in rows if r["status"] != "ok")),
            "domains": {},
        }
        for domain in sorted({r["domain"] for r in rows}):
            domain_rows = [r for r in rows if r["domain"] == domain]
            datasets[name]["domains"][domain] = {
                "attempted_images": len(domain_rows),
                "successful_images": sum(r["status"] == "ok" for r in domain_rows),
                "successful_only_metrics": _aggregate(domain_rows, name),
            }
        if name == "da2k":
            datasets[name]["expected_pairs"] = sum(len(selection["pairs"][r["id"]]) for r in selection["rows"])
    return {
        "datasets": datasets,
        "all_selected_succeeded": all(d["all_selected_succeeded"] for d in datasets.values()),
        "warning": "Aligned relative-depth scores use GT-assisted alignment, not metric depth. "
        "Subset results are not full-benchmark results. Do not select checkpoints on held-out scores.",
    }


def _preview(path: Path, image_path: Path, inverse: Any, gt: Any, support: Any) -> None:
    """Visualization scaling only; never used by metrics or saved prediction arrays."""

    def color(array: Any, valid: Any) -> Image.Image:
        array = np.asarray(array, dtype=np.float64)
        mask = np.asarray(valid, dtype=bool) & np.isfinite(array)
        rgb = np.zeros((*array.shape, 3), dtype=np.uint8)
        if mask.any():
            low, high = np.percentile(array[mask], [2, 98])
            normalized = np.clip((array - low) / max(float(high - low), 1e-12), 0, 1)
            normalized[~mask] = 0
            colors = np.stack((normalized, np.sqrt(normalized), 1 - normalized), axis=-1)
            rgb[mask] = (colors[mask] * 255).astype(np.uint8)
        return Image.fromarray(rgb)

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    prediction = color(inverse, np.ones(np.shape(inverse), dtype=bool))
    panels = [image, prediction]
    labels = ["RGB", "Prediction inverse (display scaled)"]
    if gt is not None:
        target_inverse = np.divide(1.0, gt, out=np.zeros_like(gt, dtype=np.float64), where=np.asarray(gt) > 0)
        panels.append(color(target_inverse, support))
        labels.append("Ground truth inverse (display scaled)")
    width = 320
    height = max(1, round(width * image.height / image.width))
    canvas = Image.new("RGB", (width * len(panels), height + 24), "white")
    draw = ImageDraw.Draw(canvas)
    for i, panel in enumerate(panels):
        canvas.paste(panel.resize((width, height)), (i * width, 24))
        draw.text((i * width + 2, 4), labels[i], fill="black")
    canvas.save(path)


def run_evaluation(args: argparse.Namespace) -> int:
    """CLI boundary; source data is read-only and existing outputs are never overwritten."""
    if getattr(args, "eval_command", None) == "compare":
        from omni.depth_training.eval.cli import run_compare

        return run_compare(args)
    try:
        if len(set(args.benchmarks)) != len(args.benchmarks):
            raise ValueError("Duplicate --benchmarks entries.")
        if args.max_images is not None and args.max_images <= 0:
            raise ValueError("--max-images must be positive.")
        if args.previews < 0 or args.cpu_threads <= 0:
            raise ValueError("--previews must be nonnegative and --cpu-threads positive.")
        if args.model == "da3" and (args.checkpoint or args.base_weights or args.random_head or args.allow_untrained):
            raise ValueError("DA3 does not use Omni checkpoint/base/head flags.")
        if args.model == "omni":
            if args.checkpoint and args.random_head:
                raise ValueError("--random-head cannot be combined with --checkpoint.")
            if not args.checkpoint and not args.allow_untrained:
                raise ValueError("Provide --checkpoint, or explicitly --allow-untrained for an unadapted baseline.")
        if args.process_res < 28 or args.process_res % 14:
            raise ValueError("--process-res must be a multiple of 14, at least 28.")
        root = args.root.expanduser().resolve()
        output = args.output.expanduser().resolve()
        if output.exists():
            raise ValueError(f"Output already exists; choose a fresh --output directory: {output}")
        # An output may live in a new runs folder under root, never inside source asset stores.
        if output.is_relative_to(root) and output.relative_to(root).parts[0] in {
            "images",
            "datasets",
            "manifests",
            "derived",
            "downloads",
            "collections",
        }:
            raise ValueError("Evaluation outputs must not be written into source/derived/collection asset directories.")
        for field in ("checkpoint", "base_weights"):
            input_path = getattr(args, field)
            if input_path is not None:
                input_path = input_path.expanduser().resolve()
                if not input_path.is_file():
                    raise ValueError(f"Missing model checkpoint: {input_path}")
                setattr(args, field, input_path)
        if args.kitti_crop is None:
            args.kitti_crop = "none" if args.kitti_split == "eigen_benchmark" else "garg"
        if args.collection:
            if args.manifest:
                raise ValueError("Choose --collection or --manifest, not both.")
            collection_path = args.collection.expanduser().resolve()
            if collection_path.is_dir():
                collection_path /= "collection.json"
            if collection_path.parent.parent.parent != root:
                raise ValueError("The collection must be under the selected --root/collections/<name>.")
            collection = json.loads(collection_path.read_text())
            if collection.get("kind") != "omni-training-collection" or collection.get("schema") != 1:
                raise ValueError("Expected an Omni collection with a pinned evaluation.json bundle.")
            bundle_path = _verified(root, collection["files"]["evaluation"], {})
            bundle = json.loads(bundle_path.read_text())
            if bundle.get("schema") != 1 or bundle.get("kind") != "omni-held-out-depth" or bundle.get("role") != "eval":
                raise ValueError("Invalid held-out evaluation bundle.")
            args.manifest = [_verified(root, bundle["benchmarks"][name]["manifest"], {}) for name in args.benchmarks]
        settings = protocol(args.kitti_crop, args.nyuv2_crop, args.kitti_split)
        selections = _preflight(args, root)
        if args.dry_run:
            print("Dry run complete: inputs verified; no torch/model import, download or output writes.")
            return 0
        predictor, model_metadata = _load_predictor(args)
        return _evaluate(args, root, output, settings, selections, predictor, model_metadata)
    except (ValueError, OSError, KeyError, RuntimeError, TypeError, pickle.UnpicklingError, EOFError) as error:
        print(f"Depth evaluation error: {error}", file=sys.stderr)
        return 1


def _evaluate(
    args: argparse.Namespace,
    root: Path,
    output: Path,
    settings: dict[str, Any],
    selections: list[dict[str, Any]],
    predictor: Predictor,
    model_metadata: dict[str, Any],
) -> int:
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "protocol.json", settings)
    metadata = {
        "model": model_metadata,
        "protocol_sha256": download._hash(output / "protocol.json"),
        "evaluator_sha256": download._hash(Path(__file__)),
        "metrics_sha256": download._hash(Path(__file__).with_name("depth_metrics.py")),
        "selections": [{k: v for k, v in s.items() if k not in {"rows", "pairs"}} for s in selections],
        "configuration": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in {"manifest"}
        },
        "status": "running",
    }
    if args.collection:
        collection_path = args.collection.expanduser().resolve()
        if collection_path.is_dir():
            collection_path /= "collection.json"
        collection = json.loads(collection_path.read_text())
        metadata["collection"] = _file_record(root, collection_path)
        metadata["evaluation_bundle"] = collection["files"]["evaluation"]
    _write_json(output / "run.json", metadata)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    aborted = False
    start = time.perf_counter()
    try:
        with (output / "per_image.jsonl").open("x") as stream:
            for selection in selections:
                name = selection["name"]
                preview_count = 0
                for row in selection["rows"]:
                    domain = row.get("domain", Path(str(row["id"])).parts[1] if name == "da2k" else "all")
                    record: dict[str, Any] = {
                        "dataset": name,
                        "sample_id": row["image_key"],
                        "domain": domain,
                        "benchmark_index": row.get("benchmark_index"),
                        "assets": [
                            _asset(row, role)
                            for role in (("rgb",) if name == "da2k" else ("rgb", "depth", "valid_mask"))
                        ],
                    }
                    try:
                        image_path = download._path(root, _asset(row, "rgb")["path"])
                        with Image.open(image_path) as image:
                            shape = (image.height, image.width)
                        inverse = predictor(image_path, row)
                        gt, support = None, None
                        if name == "da2k":
                            record["result"] = pairwise_metrics(inverse, selection["pairs"][row["id"]], shape)
                        else:
                            gt, source_mask = _ground_truth(root, row)
                            support = native_mask(
                                name, gt, source_mask, kitti_crop=args.kitti_crop, nyuv2_crop=args.nyuv2_crop
                            )
                            metrics, diagnostics, _ = aligned_metrics(inverse, gt, support, RANGES[name])
                            record.update(result=metrics, alignment=diagnostics)
                        record["status"] = "ok"
                        uid = hashlib.sha256(row["image_key"].encode()).hexdigest()[:20]
                        if args.save_predictions:
                            (output / "predictions").mkdir(exist_ok=True)
                            target = output / "predictions" / f"{name}-{uid}.npz"
                            with target.open("xb") as payload:
                                np.savez(payload, inverse_depth=np.asarray(inverse, dtype=np.float32))
                            record["prediction"] = {**_file_record(output, target), "kind": "relative_inverse_depth"}
                        if preview_count < args.previews:
                            (output / "previews").mkdir(exist_ok=True)
                            _preview(output / "previews" / f"{name}-{uid}.jpg", image_path, inverse, gt, support)
                            preview_count += 1
                    except (ValueError, OSError, RuntimeError, KeyError, IndexError) as error:
                        record.update(
                            status="failed", error_code=getattr(error, "code", type(error).__name__), error=str(error)
                        )
                        record.pop("result", None)
                        failures.append(record)
                        print(f"FAILED {name} {row['image_key']}: {error}", file=sys.stderr, flush=True)
                    records.append(record)
                    stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                    stream.flush()
                    if record["status"] != "ok" and args.fail_fast:
                        aborted = True
                        break
                print(
                    f"{name}: {sum(r['status'] == 'ok' for r in records if r['dataset'] == name)}/"
                    f"{len(selection['rows'])} successful.",
                    flush=True,
                )
                if aborted:
                    break
    except BaseException as error:
        aborted = True
        metadata["abort_reason"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        summary = _summary(selections, records)
        status = (
            "aborted" if aborted else ("complete" if summary["all_selected_succeeded"] else "completed_with_failures")
        )
        summary.update(status=status, elapsed_seconds=time.perf_counter() - start)
        metadata["status"] = status
        _write_json(output / "summary.json", summary)
        _write_json(output / "failures.json", failures)
        _write_json(output / "run.json", metadata)
    print(f"{status}: {output / 'summary.json'}")
    return int(not summary["all_selected_succeeded"] or aborted)
