"""Held-out depth evaluation run."""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from omni.depth_training.core.metrics import DEPTH_RANGES_M, aligned_metrics, native_mask, pairwise_metrics, protocol
from omni.depth_training.core.provenance import code_fingerprint
from omni.depth_training.core.storage import file_record, safe_path, sha256, verify_record
from omni.depth_training.eval import predictors
from omni.depth_training.eval.assets import asset_for_role, load_ground_truth
from omni.depth_training.eval.config import EvalConfig
from omni.depth_training.eval.predictors import Predictor
from omni.depth_training.eval.preflight import preflight
from omni.depth_training.eval.preview import write_preview
from omni.depth_training.eval.report import summarize_run, write_json
from omni.depth_training.eval.types import Selection

#: Data-root subdirectories that hold source or derived assets; never write reports there.
RESERVED_ASSET_DIRS = frozenset({"images", "datasets", "manifests", "derived", "downloads", "collections"})
#: A collection lives at ``<root>/collections/<name>/collection.json``.
COLLECTIONS_DIR = "collections"


def evaluate(config: EvalConfig) -> int:
    """CLI boundary; source data is read-only and existing outputs are never overwritten."""
    try:
        config = _validated_config(config)
        root = config.root
        output = config.output
        settings = protocol(config.kitti_crop or "none", config.nyuv2_crop, config.kitti_split)
        selections = preflight(config, root)
        if config.dry_run:
            print("Dry run complete: inputs verified; no torch/model import, download or output writes.")
            return 0
        predictor, model_metadata = predictors.load_predictor(config)
        return _evaluate(config, root, output, settings, selections, predictor, model_metadata)
    except (ValueError, OSError, KeyError, RuntimeError, TypeError, pickle.UnpicklingError, EOFError) as error:
        print(f"Depth evaluation error: {error}", file=sys.stderr)
        return 1


def _validated_config(config: EvalConfig) -> EvalConfig:
    _validate_flags(config)
    root = config.root.expanduser().resolve()
    output, checkpoint, base_weights = _resolve_paths(config, root)
    kitti_crop = config.kitti_crop or ("none" if config.kitti_split == "eigen_benchmark" else "garg")
    manifest = _resolve_collection(config, root)
    return replace(
        config,
        root=root,
        output=output,
        checkpoint=checkpoint,
        base_weights=base_weights,
        kitti_crop=kitti_crop,
        manifest=manifest,
    )


def _validate_flags(config: EvalConfig) -> None:
    if len(set(config.benchmarks)) != len(config.benchmarks):
        raise ValueError("Duplicate --benchmarks entries.")
    if config.max_images is not None and config.max_images <= 0:
        raise ValueError("--max-images must be positive.")
    if config.previews < 0 or config.cpu_threads <= 0:
        raise ValueError("--previews must be nonnegative and --cpu-threads positive.")
    if config.model == "da3" and (
        config.checkpoint or config.base_weights or config.random_head or config.allow_untrained
    ):
        raise ValueError("DA3 does not use Omni checkpoint/base/head flags.")
    if config.model == "omni":
        if config.checkpoint and config.random_head:
            raise ValueError("--random-head cannot be combined with --checkpoint.")
        if not config.checkpoint and not config.allow_untrained:
            raise ValueError("Provide --checkpoint, or explicitly --allow-untrained for an unadapted baseline.")
    if config.process_res < 28 or config.process_res % 14:
        raise ValueError("--process-res must be a multiple of 14, at least 28.")


def _resolve_paths(config: EvalConfig, root: Path) -> tuple[Path, Path | None, Path | None]:
    output = config.output.expanduser().resolve()
    if output.exists():
        raise ValueError(f"Output already exists; choose a fresh --output directory: {output}")
    if output.is_relative_to(root) and output.relative_to(root).parts[0] in RESERVED_ASSET_DIRS:
        raise ValueError("Evaluation outputs must not be written into source/derived/collection asset directories.")
    checkpoint = _resolved_input(config.checkpoint, "model checkpoint")
    base_weights = _resolved_input(config.base_weights, "base weights")
    return output, checkpoint, base_weights


def _resolve_collection(config: EvalConfig, root: Path) -> tuple[Path, ...] | None:
    if not config.collection:
        return config.manifest
    if config.manifest:
        raise ValueError("Choose --collection or --manifest, not both.")
    collection_path = config.collection.expanduser().resolve()
    if collection_path.is_dir():
        collection_path /= "collection.json"
    if collection_path.parent.parent != root / COLLECTIONS_DIR:
        raise ValueError(f"The collection must be under {root / COLLECTIONS_DIR}/<name>.")
    collection = json.loads(collection_path.read_text())
    if collection.get("kind") != "omni-training-collection" or collection.get("schema") != 1:
        raise ValueError("Expected an Omni collection with a pinned evaluation.json bundle.")
    bundle_path = verify_record(root, collection["files"]["evaluation"], {})
    bundle = json.loads(bundle_path.read_text())
    if bundle.get("schema") != 1 or bundle.get("kind") != "omni-held-out-depth" or bundle.get("role") != "eval":
        raise ValueError("Invalid held-out evaluation bundle.")
    return tuple(verify_record(root, bundle["benchmarks"][name]["manifest"], {}) for name in config.benchmarks)


def _resolved_input(path: Path | None, label: str) -> Path | None:
    if path is None:
        return None
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Missing {label}: {resolved}")
    return resolved


def _evaluate(
    config: EvalConfig,
    root: Path,
    output: Path,
    settings: dict[str, Any],
    selections: list[Selection],
    predictor: Predictor,
    model_metadata: dict[str, Any],
) -> int:
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", settings)
    metadata = _run_metadata(config, root, output, selections, model_metadata)
    write_json(output / "run.json", metadata)
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    aborted = False
    start = time.perf_counter()
    try:
        with (output / "per_image.jsonl").open("x") as stream:
            for selection in selections:
                if _evaluate_selection(config, root, output, selection, predictor, records, failures, stream):
                    aborted = True
                    break
    except BaseException as error:
        aborted = True
        metadata["abort_reason"] = f"{type(error).__name__}: {error}"
        _finalize(output, selections, records, failures, metadata, aborted, start)
        raise
    return _finalize(output, selections, records, failures, metadata, aborted, start)


def _run_metadata(
    config: EvalConfig,
    root: Path,
    output: Path,
    selections: list[Selection],
    model_metadata: dict[str, Any],
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "model": model_metadata,
        "protocol_sha256": sha256(output / "protocol.json"),
        "evaluator_sha256": code_fingerprint(
            [
                Path(__file__),
                Path(__file__).with_name("preflight.py"),
                Path(__file__).with_name("predictors.py"),
                Path(__file__).with_name("report.py"),
                Path(__file__).with_name("preview.py"),
                Path(__file__).with_name("assets.py"),
            ]
        ),
        "metrics_sha256": code_fingerprint(
            [
                Path(__file__).parent.parent / "core" / "metrics.py",
                Path(__file__).parent.parent / "core" / "diagnostics.py",
            ]
        ),
        "selections": [
            {k: v for k, v in asdict(selection).items() if k not in {"rows", "pairs"}} for selection in selections
        ],
        "configuration": {
            k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items() if k != "manifest"
        },
        "status": "running",
    }
    if config.collection:
        collection_path = config.collection.expanduser().resolve()
        if collection_path.is_dir():
            collection_path /= "collection.json"
        collection = json.loads(collection_path.read_text())
        metadata["collection"] = file_record(root, collection_path)
        metadata["evaluation_bundle"] = collection["files"]["evaluation"]
    return metadata


def _evaluate_selection(
    config: EvalConfig,
    root: Path,
    output: Path,
    selection: Selection,
    predictor: Predictor,
    records: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    stream: Any,
) -> bool:
    name = selection.name
    preview_count = 0
    for row in selection.rows:
        record = _sample_record(name, row)
        try:
            wrote_preview = _evaluate_sample(
                config, root, output, name, row, selection, predictor, record, preview_count < config.previews
            )
            if wrote_preview:
                preview_count += 1
        except (ValueError, OSError, RuntimeError, KeyError, IndexError) as error:
            _mark_failed(record, failures, error, name, row)
        records.append(record)
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        if record["status"] != "ok" and config.fail_fast:
            return True
    print(
        f"{name}: {sum(r['status'] == 'ok' for r in records if r['dataset'] == name)}/"
        f"{len(selection.rows)} successful.",
        flush=True,
    )
    return False


def _sample_record(name: str, row: dict[str, Any]) -> dict[str, Any]:
    domain = row.get("domain", Path(str(row["id"])).parts[1] if name == "da2k" else "all")
    return {
        "dataset": name,
        "sample_id": row["image_key"],
        "domain": domain,
        "benchmark_index": row.get("benchmark_index"),
        "assets": [
            asset_for_role(row, role)
            for role in (("rgb",) if name == "da2k" else ("rgb", "depth", "valid_mask"))
        ],
    }


def _evaluate_sample(
    config: EvalConfig,
    root: Path,
    output: Path,
    name: str,
    row: dict[str, Any],
    selection: Selection,
    predictor: Predictor,
    record: dict[str, Any],
    save_preview: bool,
) -> bool:
    image_path = safe_path(root, asset_for_role(row, "rgb")["path"])
    with Image.open(image_path) as image:
        shape = (image.height, image.width)
    inverse = predictor(image_path, row)
    gt, support = None, None
    if name == "da2k":
        record["result"] = pairwise_metrics(inverse, selection.pairs[row["id"]], shape)
    else:
        gt, source_mask = load_ground_truth(root, row)
        support = native_mask(
            name,
            gt,
            source_mask,
            kitti_crop=config.kitti_crop or "none",
            nyuv2_crop=config.nyuv2_crop,
        )
        metrics, diagnostics, _ = aligned_metrics(inverse, gt, support, DEPTH_RANGES_M[name])
        record.update(result=metrics, alignment=diagnostics)
    record["status"] = "ok"
    uid = hashlib.sha256(row["image_key"].encode()).hexdigest()[:20]
    if config.save_predictions:
        (output / "predictions").mkdir(exist_ok=True)
        target = output / "predictions" / f"{name}-{uid}.npz"
        with target.open("xb") as payload:
            np.savez(payload, inverse_depth=np.asarray(inverse, dtype=np.float32))
        record["prediction"] = {**file_record(output, target), "kind": "relative_inverse_depth"}
    if not save_preview:
        return False
    (output / "previews").mkdir(exist_ok=True)
    write_preview(output / "previews" / f"{name}-{uid}.jpg", image_path, inverse, gt, support)
    return True


def _mark_failed(
    record: dict[str, Any],
    failures: list[dict[str, Any]],
    error: BaseException,
    name: str,
    row: dict[str, Any],
) -> None:
    record.update(status="failed", error_code=getattr(error, "code", type(error).__name__), error=str(error))
    record.pop("result", None)
    record.pop("alignment", None)
    failures.append(record)
    print(f"FAILED {name} {row['image_key']}: {error}", file=sys.stderr, flush=True)


def _finalize(
    output: Path,
    selections: list[Selection],
    records: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    metadata: dict[str, Any],
    aborted: bool,
    start: float,
) -> int:
    summary = summarize_run(selections, records)
    if aborted:
        status = "aborted"
    elif summary["all_selected_succeeded"]:
        status = "complete"
    else:
        status = "completed_with_failures"
    summary.update(status=status, elapsed_seconds=time.perf_counter() - start)
    metadata["status"] = status
    write_json(output / "summary.json", summary)
    write_json(output / "failures.json", failures)
    write_json(output / "run.json", metadata)
    print(f"{status}: {output / 'summary.json'}")
    succeeded = bool(summary["all_selected_succeeded"])
    exit_code = 0 if succeeded and not aborted else 1
    return exit_code
