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
from omni.depth_training.core.paths import resolve_dataset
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
#: Legacy collections live at ``<root>/collections/<name>/collection.json``.
COLLECTIONS_DIR = "collections"
#: Layered collections live at ``<root>/datasets/depth/<name>/collection.json``.
DEPTH_DATASETS_DIR = "depth"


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
    """Validate flags and return a copy with every path resolved.

    Args:
        config: Raw ``omni eval depth`` flags from the CLI.

    Returns:
        A new frozen config with absolute paths, the KITTI crop default applied
        and the ``--collection`` bundle resolved to per-benchmark manifests.

    Raises:
        ValueError: If flags conflict, an input is missing, or the collection is unusable.
    """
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
    """Reject conflicting or out-of-range flags before any I/O.

    Args:
        config: Raw flags to check.

    Raises:
        ValueError: If a flag is duplicated, out of range, or inconsistent with ``--model``.
    """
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
    """Resolve the output directory and the optional model inputs.

    Refusing an existing output and any reserved asset directory keeps source
    data read-only and stops a run from overwriting an earlier report.

    Args:
        config: Raw flags supplying the unresolved paths.
        root: Resolved data root whose reserved subdirectories are off limits.

    Returns:
        The absolute output directory.
        The absolute checkpoint path, or ``None`` when not supplied.
        The absolute base-weights path, or ``None`` when not supplied.

    Raises:
        ValueError: If the output exists, sits in a reserved asset directory, or an input is missing.
    """
    output = config.output.expanduser().resolve()
    if output.exists():
        raise ValueError(f"Output already exists; choose a fresh --output directory: {output}")
    if output.is_relative_to(root) and output.relative_to(root).parts[0] in RESERVED_ASSET_DIRS:
        raise ValueError("Evaluation outputs must not be written into source/derived/collection asset directories.")
    checkpoint = _resolved_input(config.checkpoint, "model checkpoint")
    base_weights = _resolved_input(config.base_weights, "base weights")
    return output, checkpoint, base_weights


def _resolve_collection(config: EvalConfig, root: Path) -> tuple[Path, ...] | None:
    """Resolve the held-out manifests pinned by ``--collection``.

    Args:
        config: Flags supplying the collection name or path and requested benchmarks.
        root: Resolved data root that owns ``datasets/depth/`` and ``collections/``.

    Returns:
        Verified manifest paths in ``config.benchmarks`` order; the explicit
        ``--manifest`` tuple when no collection is given; ``None`` for neither.

    Raises:
        ValueError: If both inputs are set, the collection is misplaced, or its bundle is invalid.
    """
    if not config.collection:
        return config.manifest
    if config.manifest:
        raise ValueError("Choose --collection or --manifest, not both.")
    collection_path = _collection_document(config.collection, root)
    if collection_path.parent.parent not in (
        root / "datasets" / DEPTH_DATASETS_DIR,
        root / COLLECTIONS_DIR,
    ):
        raise ValueError(
            f"The collection must be under {root / 'datasets' / DEPTH_DATASETS_DIR}/<name> "
            f"or {root / COLLECTIONS_DIR}/<name>."
        )
    collection = json.loads(collection_path.read_text())
    if collection.get("schema") != 1 or collection.get("kind") not in {
        "omni-training-collection", "omni-depth-dataset"
    }:
        raise ValueError("Expected an Omni depth dataset with a pinned evaluation bundle.")
    if "evaluation" not in collection.get("files", {}):
        raise ValueError("No pinned benchmark bundle; provide --manifest or prepare with --eval-selection.")
    bundle_root = collection_path.parent if collection["kind"] == "omni-depth-dataset" else root
    bundle_path = verify_record(bundle_root, collection["files"]["evaluation"], {})
    bundle = json.loads(bundle_path.read_text())
    if bundle.get("schema") != 1 or bundle.get("kind") != "omni-held-out-depth" or bundle.get("role") != "eval":
        raise ValueError("Invalid held-out evaluation bundle.")
    return tuple(verify_record(root, bundle["benchmarks"][name]["manifest"], {}) for name in config.benchmarks)


def _collection_document(value: Path, root: Path) -> Path:
    """Resolve a collection name or path to its ``collection.json``.

    Args:
        value: Existing collection directory or document, or a bare name.
        root: Data root used only for bare names.

    Returns:
        The absolute path to ``collection.json``.
    """
    path = value.expanduser()
    if not path.exists():
        return resolve_dataset(root, value)
    path = path.resolve()
    if path.is_dir():
        return path / ("dataset.json" if (path / "dataset.json").is_file() else "collection.json")
    return path


def _resolved_input(path: Path | None, label: str) -> Path | None:
    """Resolve an optional user-supplied file, rejecting a missing path.

    Args:
        path: Input file as given on the command line, or ``None``.
        label: Human-readable role of the file, used in the error message.

    Returns:
        The absolute path, or ``None`` when ``path`` is ``None``.

    Raises:
        ValueError: If the resolved path is not an existing file.
    """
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
    """Run every selection, streaming one JSON record per image.

    The output directory is created fresh and never reused; on any exception
    the partial run is still finalized so its artifacts stay self-describing.

    Args:
        config: Resolved evaluation config.
        root: Resolved data root that every input is read from.
        output: Fresh directory that receives all artifacts.
        settings: Frozen protocol document written to ``protocol.json``.
        selections: Validated held-out selections, evaluated in order.
        predictor: Loaded model callable returning inverse depth.
        model_metadata: Provenance fields recorded in ``run.json``.

    Returns:
        ``0`` only when every selected image succeeded and the run was not aborted.

    Raises:
        BaseException: Any evaluation failure, re-raised after finalizing the run.
    """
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
    """Build the provenance document written to ``run.json``.

    Source fingerprints let a later comparison prove the protocol did not
    change; ``status`` starts as ``running`` and is rewritten as the run ends.

    Args:
        config: Resolved evaluation config; ``manifest`` is left out of the record.
        root: Resolved data root used to record the collection asset.
        output: Run directory already holding ``protocol.json``.
        selections: Validated selections, recorded without their rows and pairs.
        model_metadata: Predictor provenance stored under ``model``.

    Returns:
        The metadata mapping, later mutated in place as the run progresses.
    """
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
        collection_path = _collection_document(config.collection, root)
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
    """Evaluate one selection, writing and flushing a record per image.

    A failing image is recorded rather than raised, so one bad sample cannot
    hide the rest; ``fail_fast`` turns the first failure into an abort request.

    Args:
        config: Resolved evaluation config.
        root: Resolved data root.
        output: Run directory for predictions and previews.
        selection: Validated benchmark selection to evaluate.
        predictor: Loaded model callable returning inverse depth.
        records: Per-image records, appended in place.
        failures: Failed records, appended in place.
        stream: Open ``per_image.jsonl`` handle, written and flushed in place.

    Returns:
        ``True`` when ``fail_fast`` is set and an image failed, else ``False``.
    """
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
    """Build the pre-evaluation record for one manifest row.

    Args:
        name: Benchmark name; ``da2k`` keeps only the RGB asset and takes its
            domain from the image key.
        row: Validated manifest sample.

    Returns:
        A record holding dataset, sample id, domain, index and asset records.
    """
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
    """Predict one image, score it, and optionally save its artifacts.

    ``da2k`` is scored pairwise on native coordinates; every other benchmark is
    scored after GT-assisted alignment under the frozen crop protocol.

    Args:
        config: Resolved evaluation config.
        root: Resolved data root.
        output: Run directory for predictions and previews.
        name: Benchmark name; selects the scoring path.
        row: Validated manifest sample.
        selection: Owning selection, supplying the DA-2K pairs.
        predictor: Loaded model callable returning inverse depth.
        record: Record filled in place with result, alignment and artifacts.
        save_preview: Whether to write a preview JPEG for this image.

    Returns:
        ``True`` when a preview was written, else ``False``.

    Raises:
        ValueError: If an asset is missing or the prediction is invalid.
    """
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
    """Record a per-image failure and report it on stderr.

    The record is mutated in place: results are dropped and the error code and
    message are stored, keeping ``failures.json`` machine-readable.

    Args:
        record: Record being finalized, mutated in place.
        failures: Failure list the same record is appended to.
        error: Exception raised while evaluating the image.
        name: Benchmark name used in the message.
        row: Manifest sample that failed.
    """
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
    """Write the closing artifacts and return the process exit code.

    Args:
        output: Run directory receiving ``summary.json``, ``failures.json`` and ``run.json``.
        selections: Validated selections used to aggregate per-dataset results.
        records: Per-image records written so far.
        failures: Failed records collected during the run.
        metadata: ``run.json`` document whose ``status`` is updated in place.
        aborted: Whether the run stopped early, including after an exception.
        start: ``perf_counter`` reading taken before the first image.

    Returns:
        ``0`` only when every selected image succeeded and the run was not aborted.
    """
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
