"""Few-shot detection evaluation from one trained zero-shot checkpoint.

Text and visual prototypes share one frozen forward and one label order, so the
two cosine matrices can be blended before thresholding. Support images are
selected by a stable hash, which makes the 1/2/5/10-shot curves nested subsets
of the same dataset build. Importing this module does not import torch; scoring
imports it lazily through ``omni.zero_shot.eval.eval``.

The run artifacts mirror ``omni.zero_shot.eval.eval``: ``summary.json``, ``protocol.json``,
``run.json``, ``per_image.jsonl``, ``failures.json`` and previews. The helper
copies below stay local because ``omni.zero_shot.eval.eval`` keeps them private and this
module must not import private names across modules.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omni.core.paths import resolve_dataset
from omni.core.storage import sha256
from omni.depth.eval.report import write_json
from omni.zero_shot.core.index import read_published_classes, read_published_partition, validate_published_splits
from omni.zero_shot.eval.common import benchmark_block, classes_path, dataset_name, sample_id, write_preview
from omni.zero_shot.eval.eval import (
    decode_query_scores,
    encode_image_queries,
    resolve_eval_templates,
    score_banks,
    summarize,
)
from omni.zero_shot.eval.eval_config import ZeroShotEvalConfig

if TYPE_CHECKING:
    from omni.prompts import PromptSupport


def evaluate_fsod(config: ZeroShotEvalConfig, model: Any | None = None) -> int:
    """Run the nested few-shot shots curve for one dataset and checkpoint.

    Every requested shot count scores ``query.jsonl`` with a text bank and that
    count's visual prototypes blended by ``config.alpha``. The same model
    instance serves text wrapping, prototype encoding and query scoring.

    Args:
        config: ``omni eval detect`` flags with absolute, validated paths.
        model: Optional pre-loaded prompt model; built from the checkpoint when
            omitted.

    Returns:
        ``0`` when every requested shot count completed, otherwise ``1``.
    """
    try:
        dataset = _dataset_path(config)
        config = replace(config, dataset=dataset)
        document = _load_json(dataset)
        validate_published_splits(dataset, document)
        classes_document = read_published_classes(dataset, document)
        classes = tuple(str(name) for name in classes_document["novel"])
        support_rows = read_published_partition(dataset, document, "support")
        query_rows = read_published_partition(dataset, document, "query")
        _check_disjoint(support_rows, query_rows)
        declared = _declared_shots(document)
        shot_counts = _shot_counts(config.shots, declared)
        seed = int(document.get("seed", 0))
        device, precision = _device_precision(config)
        checkpoint: dict[str, Any]
        if model is None:
            model, checkpoint = _load_model(config, device)
        else:
            checkpoint = _caller_checkpoint(config, model)
        query_rows = _limited_rows(query_rows, config.limit_samples)
        text = _text_bank(model, classes, config, checkpoint, device)
        absolute_support = _absolute_rows(support_rows, dataset.parent)
        visual = {
            shots: support_prototypes(
                model,
                absolute_support,
                classes,
                shots,
                seed,
                aggregate=config.support_aggregate,
                space=config.visual_space,
            )
            for shots in shot_counts
        }
        protocol = _protocol(config, checkpoint, shot_counts, declared, seed)
        output = config.output
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "protocol.json", protocol)
        write_json(output / "run.json", _run_document(config, dataset, document, checkpoint, device, precision, seed))
        benchmarks, failures = _score_shots(
            config, model, query_rows, classes, text, visual, support_rows, seed, checkpoint, output
        )
        status = "complete" if not failures else ("failed" if not benchmarks else "completed_with_failures")
        summary = {
            "schema": 1,
            "kind": "omni-fsod-eval",
            "dataset": dataset_name(dataset, document),
            "mode": "fsod",
            "status": status,
            "benchmarks": benchmarks,
            "checkpoint": checkpoint,
            "protocol": protocol,
        }
        write_json(output / "summary.json", summary)
        write_json(output / "failures.json", failures)
        for shots in shot_counts:
            name = f"fsod-{shots}shot"
            block = benchmarks.get(name)
            print(f"{name}: {block['mAP50']:.4f}" if block is not None else f"{name}: failed")
        print(f"Summary: {output / 'summary.json'}")
        return 0 if not failures else 1
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
        print(f"Few-shot evaluation error: {error}", file=sys.stderr)
        return 1


def support_prototypes(
    model: Any,
    rows: Sequence[dict[str, Any]],
    classes: Sequence[str],
    shots: int,
    seed: int,
    *,
    aggregate: str = "per_image",
    space: str = "siglip2",
) -> PromptSupport:
    """Build one visual prototype per class from nested support rows.

    Each selected row contributes one ``encode_support`` image per class it is
    designated for, holding only that class's non-crowd boxes. ``encode_support``
    returns first-appearance order, so the prototypes are reordered to ``classes``.

    Args:
        model: Prompt-enabled detector exposing ``encode_support`` and
            ``feature_key``; each row's image path must be resolvable by it.
        rows: Support partition rows carrying ``support_classes`` and targets.
        classes: Class names in the exact order the returned prototypes use.
        shots: Support images per class.
        seed: Seed passed to ``nested_support_rows``.
        aggregate: ``per_image`` or ``per_box`` passed to ``encode_support``.
        space: ``siglip2`` for adapted prototypes or ``raw`` for backbone pooling.

    Returns:
        Visual support whose labels are ``classes`` in the requested order.

    Raises:
        ValueError: If ``space`` is invalid, a class has too few rows, a
            selected row lacks a non-crowd box of its designated class, or
            ``encode_support`` omits a class.
    """
    from omni.prompts import PromptSupport

    if space not in {"siglip2", "raw"}:
        raise ValueError("Support space must be 'siglip2' or 'raw'.")
    selection = nested_support_rows(rows, classes, shots, seed)
    images: list[str] = []
    boxes: list[list[list[float]]] = []
    labels: list[list[str]] = []
    for name in classes:
        for row in selection[str(name)]:
            regions = [
                _pixel_box(target["bbox"])
                for target in row["targets"]["detection"]["boxes"]
                if str(target["class"]) == name and not target.get("iscrowd")
            ]
            if not regions:
                raise ValueError(f"Support row {row['sample_id']!r} has no {name!r} box.")
            images.append(str(row["image"]["path"]))
            boxes.append(regions)
            labels.append([str(name)] * len(regions))
    encoded = model.encode_support(images, boxes, labels, space=space, aggregate=aggregate)
    index = {str(label): position for position, label in enumerate(encoded.labels)}
    missing = [name for name in classes if str(name) not in index]
    if missing:
        raise ValueError(f"encode_support omitted classes: {missing}")
    order = [index[str(name)] for name in classes]
    return PromptSupport(
        labels=tuple(str(name) for name in classes),
        embeddings=encoded.embeddings[order].detach().cpu(),
        space=space,
        feature_key=model.feature_key,
        adapter_key=encoded.adapter_key if space == "siglip2" else None,
        source="visual",
    )


def nested_support_rows(
    rows: Sequence[dict[str, Any]],
    classes: Sequence[str],
    shots: int,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Select a nested per-class support subset ordered by a stable hash.

    Candidates are sorted over the whole class pool before slicing, so the first
    ``k`` rows of an ``n``-shot selection are exactly the ``k``-shot selection.

    Args:
        rows: Support partition rows carrying ``sample_id`` and
            ``support_classes``.
        classes: Class names to select support for.
        shots: Number of support images to keep per class.
        seed: Seed mixed into each sample's hash.

    Returns:
        One ordered row list per class.

    Raises:
        ValueError: If ``shots`` is not positive or a class has too few rows.
    """
    if shots <= 0:
        raise ValueError("shots must be positive.")
    selected: dict[str, list[dict[str, Any]]] = {}
    for name in classes:
        candidates = [row for row in rows if name in row.get("support_classes", ())]
        candidates.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['sample_id']}".encode()).hexdigest())
        if len(candidates) < shots:
            raise ValueError(f"Not enough support images for {name!r}: {len(candidates)} < {shots}")
        selected[str(name)] = candidates[:shots]
    return selected


def _pixel_box(bbox: Sequence[float]) -> list[float]:
    """Convert one native ``xywh`` box to pixel ``xyxy``.

    Args:
        bbox: ``[x, y, width, height]`` in original-image pixels.

    Returns:
        ``[x1, y1, x2, y2]`` in original-image pixels.
    """
    x, y, width, height = (float(value) for value in bbox)
    return [x, y, x + width, y + height]


def _dataset_path(config: ZeroShotEvalConfig) -> Path:
    """Resolve the dataset's ``dataset.json`` from a name, directory or path.

    Args:
        config: Evaluation config with a data root and dataset reference.

    Returns:
        Absolute path to the dataset document.

    Raises:
        ValueError: If the reference is unsafe or no dataset matches.
    """
    return resolve_dataset(config.root, config.dataset, task="detection")


def _load_json(path: Path) -> dict[str, Any]:
    """Read one JSON document and require an object at the top level.

    Args:
        path: JSON file to read.

    Returns:
        The parsed object.

    Raises:
        ValueError: If the document is not a JSON object.
    """
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _check_disjoint(support_rows: Sequence[dict[str, Any]], query_rows: Sequence[dict[str, Any]]) -> None:
    """Reject support and query partitions that share a sample id.

    Args:
        support_rows: Support partition rows.
        query_rows: Query partition rows.

    Raises:
        ValueError: If any ``sample_id`` appears in both partitions.
    """
    support_ids = {sample_id(row) for row in support_rows}
    query_ids = {sample_id(row) for row in query_rows}
    shared = sorted(support_ids & query_ids)
    if shared:
        raise ValueError(f"Support and query partitions share {len(shared)} sample_id(s); first: {shared[0]}")
    support_hashes = {row["image"]["sha256"] for row in support_rows}
    query_hashes = {row["image"]["sha256"] for row in query_rows}
    if support_hashes & query_hashes:
        raise ValueError("Support and query partitions share image bytes.")


def _declared_shots(document: dict[str, Any]) -> int:
    """Return the positive per-class shot count declared by the dataset.

    Args:
        document: Parsed ``dataset.json``.

    Returns:
        The declared ``shots`` value.

    Raises:
        ValueError: If the document does not declare a positive integer.
    """
    value = document.get("shots")
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("dataset.json must declare a positive integer 'shots' for fsod evaluation.")
    return value


def _shot_counts(requested: tuple[int, ...] | None, declared: int) -> tuple[int, ...]:
    """Return the requested shot counts, deduplicated and bounded by the dataset.

    Args:
        requested: ``config.shots``, or ``None`` to use the dataset's count.
        declared: Support images per class available in the dataset.

    Returns:
        Shot counts in request order.

    Raises:
        ValueError: If a count is not positive or exceeds the dataset's count.
    """
    values = tuple(int(value) for value in requested) if requested is not None else (declared,)
    if not values or any(value < 1 or value > declared for value in values):
        raise ValueError(f"Requested shots must be positive and at most {declared}.")
    return tuple(dict.fromkeys(values))


def _device_precision(config: ZeroShotEvalConfig) -> tuple[Any, str]:
    """Resolve the evaluation device and precision.

    Args:
        config: Evaluation config carrying the raw device and precision flags.

    Returns:
        The resolved device and precision name.

    Raises:
        ValueError: If the device or precision combination is unsupported.
    """
    from omni.core.runtime import resolve_device_precision

    return resolve_device_precision(config.device, config.precision, purpose="few-shot detection evaluation")


def _load_model(config: ZeroShotEvalConfig, device: Any) -> tuple[Any, dict[str, Any]]:
    """Build the prompt model and load its trained adapter.

    Args:
        config: Evaluation config with resolved checkpoint and base weights.
        device: Resolved evaluation device.

    Returns:
        The loaded model and checkpoint metadata.
    """
    from omni.model import OmniRFDETR
    from omni.zero_shot.core.checkpoint import load_zero_shot_head

    model = OmniRFDETR(config.variant, weights=config.base_weights, device=device, prompts=True)
    return model, load_zero_shot_head(model, config.checkpoint)


def _caller_checkpoint(config: ZeroShotEvalConfig, model: Any) -> dict[str, Any]:
    """Describe a checkpoint when the caller supplied the model directly.

    Args:
        config: Evaluation config naming the checkpoint file.
        model: Caller-supplied prompt model.

    Returns:
        A JSON-safe record holding the path, digest and model feature key.
    """
    path = config.checkpoint
    return {
        "checkpoint": str(path),
        "sha256": sha256(path) if path.is_file() else "",
        "training_status": "caller-provided",
        "base_fingerprint": str(getattr(model, "feature_key", "")),
        "logit_scale": None,
        "text": None,
        "metadata": {},
    }


def _text_bank(
    model: Any,
    classes: Sequence[str],
    config: ZeroShotEvalConfig,
    checkpoint: dict[str, Any],
    device: Any,
) -> PromptSupport:
    """Build and wrap the novel text bank used beside the visual prototypes.

    Args:
        model: Prompt model receiving the wrapped bank.
        classes: Novel class names in report order.
        config: Evaluation config with optional template override.
        checkpoint: Checkpoint metadata supplying the trained template(s).
        device: Device the frozen text tower encodes on.

    Returns:
        A ``siglip2`` text support bank.
    """
    from omni.zero_shot.core.text import build_text_bank

    template, templates = resolve_eval_templates(config.template, checkpoint)
    return build_text_bank(classes, template, templates=templates, device=device).support(model)


def _absolute_rows(rows: Sequence[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    """Return copies whose image paths are absolute under the data root.

    Args:
        rows: Partition rows with root-relative image paths.
        root: Data root owning each image.

    Returns:
        Copies of the rows with absolute image paths.
    """
    absolute: list[dict[str, Any]] = []
    for row in rows:
        image = dict(row["image"])
        path = Path(str(image["path"]))
        image["path"] = str(path if path.is_absolute() else root / path)
        absolute.append({**row, "image": image})
    return absolute


def _limited_rows(rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """Apply the optional deterministic query cap.

    Args:
        rows: Query partition rows.
        limit: Maximum rows to keep, or ``None`` for every row.

    Returns:
        The first ``limit`` rows, or every row when no cap is set.
    """
    return rows[:limit] if limit is not None else rows


def _protocol(
    config: ZeroShotEvalConfig,
    checkpoint: dict[str, Any],
    shot_counts: Sequence[int],
    declared: int,
    seed: int,
) -> dict[str, Any]:
    """Build the protocol document shared by ``protocol.json`` and the summary.

    Args:
        config: Validated evaluation config.
        checkpoint: Checkpoint metadata.
        shot_counts: Shot counts scored in this run.
        declared: Support images per class available in the dataset.
        seed: Seed used for nested support selection.

    Returns:
        Template, blending, threshold, NMS, shot, seed and digest fields.
    """
    from omni.zero_shot.core.metrics import DEFAULT_IOU_THRESHOLDS

    template, templates = resolve_eval_templates(config.template, checkpoint)
    return {
        "schema": 1,
        "mode": "fsod",
        "template": template,
        "templates": list(templates),
        "alpha": config.alpha,
        "threshold": config.threshold,
        "nms_iou": config.nms_iou,
        "top_k": config.top_k,
        "iou_thresholds": list(DEFAULT_IOU_THRESHOLDS),
        "shots": list(shot_counts),
        "dataset_shots": declared,
        "seed": seed,
        "support_aggregate": config.support_aggregate,
        "visual_space": config.visual_space,
        "calibrate_blend": True,
        "checkpoint_sha256": str(checkpoint.get("sha256", "")),
    }


def _run_document(
    config: ZeroShotEvalConfig,
    dataset: Path,
    document: dict[str, Any],
    checkpoint: dict[str, Any],
    device: Any,
    precision: str,
    seed: int,
) -> dict[str, Any]:
    """Build the provenance document written to ``run.json``.

    Args:
        config: Validated evaluation config.
        dataset: Path to ``dataset.json``.
        document: Parsed ``dataset.json``.
        checkpoint: Checkpoint metadata.
        device: Resolved evaluation device.
        precision: Resolved precision name.
        seed: Seed used for nested support selection.

    Returns:
        Dataset, partition and class digests plus runtime metadata.
    """
    from omni.core.runtime import runtime_metadata

    classes_file = classes_path(dataset, document)
    support_path = dataset.parent / "support.jsonl"
    query_path = dataset.parent / "query.jsonl"
    return {
        "schema": 1,
        "kind": "omni-fsod-eval-run",
        "dataset": dataset_name(dataset, document),
        "mode": "fsod",
        "dataset_path": str(dataset),
        "dataset_sha256": sha256(dataset),
        "classes_path": str(classes_file),
        "classes_sha256": sha256(classes_file),
        "support_path": str(support_path),
        "support_sha256": sha256(support_path),
        "query_path": str(query_path),
        "query_sha256": sha256(query_path),
        "checkpoint": checkpoint,
        "configuration": _configuration(config),
        "annotation_coverage": document.get("annotation_coverage"),
        "runtime": runtime_metadata(device, precision, seed=seed, cpu_threads=1),
        "base_fingerprint": str(checkpoint.get("base_fingerprint", "")),
    }


def _configuration(config: ZeroShotEvalConfig) -> dict[str, Any]:
    """Return a JSON-safe copy of every config field.

    Args:
        config: Validated evaluation config.

    Returns:
        Field values with ``Path`` objects converted to strings.
    """
    return {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()}


def _score_shots(
    config: ZeroShotEvalConfig,
    model: Any,
    rows: Sequence[dict[str, Any]],
    classes: Sequence[str],
    text: PromptSupport,
    visual: dict[int, PromptSupport],
    support_rows: Sequence[dict[str, Any]],
    seed: int,
    checkpoint: dict[str, Any],
    output: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Score every shot count from once-cached query features, streaming records.

    Query boxes and embeddings are extracted once per query image and reused
    across every shot count so RF-DETR never re-runs on the same image. Visual
    and text score distributions are aligned before blending with ``alpha``.

    Args:
        config: Validated evaluation config.
        model: Prompt-enabled detector accepted by ``encode_image_queries``.
        rows: Query partition rows.
        classes: Novel class names in report order.
        text: Novel text bank.
        visual: Visual prototype bank per shot count.
        support_rows: Support rows used to count support images per shot count.
        seed: Seed used for nested support selection.
        checkpoint: Loaded checkpoint metadata supplying calibration scalars.
        output: Fresh run directory receiving ``per_image.jsonl`` and previews.

    Returns:
        Per-benchmark metric blocks keyed ``fsod-<k>shot``, and failure records.
    """
    cached = _cache_query_features(model, rows, config.dataset.parent, classes)
    raw_scale = checkpoint.get("logit_scale")
    raw_bias = checkpoint.get("logit_bias")
    logit_scale = float(raw_scale) if raw_scale is not None else None
    logit_bias = float(raw_bias) if raw_bias is not None else None
    benchmarks: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    previews = config.previews
    with (output / "per_image.jsonl").open("x") as stream:
        for shots, prototypes in visual.items():
            name = f"fsod-{shots}shot"
            banks = {"text": text, "visual": prototypes}
            detections: list[dict[str, Any]] = []
            ground_truth: list[dict[str, Any]] = []
            for index, entry in enumerate(cached):
                row = entry["row"]
                if entry["error"] is not None:
                    failures.append({"benchmark": name, "sample_id": sample_id(row), "error": entry["error"]})
                    continue
                try:
                    scores, labels = score_banks(
                        entry["adapted"],
                        entry["raw"],
                        banks,
                        alpha=config.alpha,
                        calibrate_blend=True,
                    )
                    result = decode_query_scores(
                        entry["boxes"],
                        entry["image_size"],
                        scores,
                        labels,
                        threshold=config.threshold,
                        nms_iou=config.nms_iou,
                        top_k=config.top_k,
                        logit_scale=logit_scale,
                        logit_bias=logit_bias,
                    )
                except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
                    failures.append({"benchmark": name, "sample_id": sample_id(row), "error": str(error)})
                    continue
                det = {"boxes": result["boxes"], "scores": result["scores"], "labels": result["label_names"]}
                truth = entry["truth"]
                detections.append(det)
                ground_truth.append(truth)
                record = _image_record(row, result)
                stream.write(json.dumps({"benchmark": name, **record}, sort_keys=True, allow_nan=False) + "\n")
                if previews > 0:
                    image_path = config.dataset.parent / str(row["image"]["path"])
                    write_preview(output / "previews" / f"{name}-{index:04d}.jpg", image_path, truth, det)
                    previews -= 1
            stream.flush()
            if rows and not detections:
                continue
            block = benchmark_block(summarize(detections, ground_truth, classes))
            block["shots"] = shots
            block["support_images"] = _support_image_count(support_rows, classes, shots, seed)
            benchmarks[name] = block
    return benchmarks, failures


def _cache_query_features(
    model: Any,
    rows: Sequence[dict[str, Any]],
    root: Path,
    classes: Sequence[str],
) -> list[dict[str, Any]]:
    """Run the frozen detector once per query image and cache boxes and embeddings.

    Args:
        model: Prompt-enabled detector accepted by ``encode_image_queries``.
        rows: Query partition rows.
        root: Data root owning each row's relative image path.
        classes: Novel class bank; ground truth outside it is ignored.

    Returns:
        Per-row cached features (or captured error string) in row order.
    """
    import torch

    cached: list[dict[str, Any]] = []
    for row in rows:
        image_path = Path(root) / str(row["image"]["path"])
        try:
            image_size, boxes, adapted, raw = encode_image_queries(model, image_path)
            truth = _ground_truth(row, torch, keep=classes)
            cached.append(
                {
                    "row": row,
                    "image_size": image_size,
                    # Keep the per-image cache on CPU: a full query split at
                    # [Q,768]+[Q,384] per image would exhaust GPU memory.
                    "boxes": boxes.detach().cpu(),
                    "adapted": adapted.detach().cpu(),
                    "raw": raw.detach().cpu(),
                    "truth": truth,
                    "error": None,
                }
            )
        except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
            cached.append({"row": row, "error": str(error)})
    return cached


def _ground_truth(
    row: dict[str, Any],
    torch_module: Any,
    *,
    keep: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert one row's native xywh boxes to absolute xyxy ground truth.

    Crowd regions and annotations outside ``keep`` are omitted so FSOD AP is
    computed over the novel bank the prototypes actually target.

    Args:
        row: Detection partition row.
        torch_module: Imported torch module used to build the box tensor.
        keep: Optional class bank; annotations outside it are omitted.

    Returns:
        Mapping with ``[M,4]`` absolute xyxy ``boxes`` and string ``labels``.
    """
    allowed = set(keep) if keep is not None else None
    boxes: list[list[float]] = []
    labels: list[str] = []
    for target in row["targets"]["detection"]["boxes"]:
        name = str(target["class"])
        if target.get("iscrowd") or (allowed is not None and name not in allowed):
            continue
        x, y, width, height = (float(value) for value in target["bbox"])
        boxes.append([x, y, x + width, y + height])
        labels.append(name)
    tensor = torch_module.tensor(boxes, dtype=torch_module.float32).reshape(-1, 4)
    return {"boxes": tensor, "labels": labels}


def _image_record(row: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Build the compact per-image record streamed to ``per_image.jsonl``.

    Args:
        row: Detection partition row.
        result: Output of ``decode_query_scores``.

    Returns:
        Sample id, detection count and score-ordered detections.
    """
    detections = [
        {"class": str(name), "score": float(score), "box": [float(value) for value in box]}
        for name, score, box in zip(
            result["label_names"], result["scores"].tolist(), result["boxes"].tolist(), strict=True
        )
    ]
    return {"sample_id": sample_id(row), "num_detections": len(detections), "detections": detections}


def _support_image_count(
    rows: Sequence[dict[str, Any]],
    classes: Sequence[str],
    shots: int,
    seed: int,
) -> int:
    """Count the distinct support images a nested selection uses.

    Args:
        rows: Support partition rows.
        classes: Novel class names.
        shots: Support images per class.
        seed: Seed used for nested support selection.

    Returns:
        The number of distinct ``sample_id`` values across all classes.
    """
    selection = nested_support_rows(rows, classes, shots, seed)
    return len({str(row["sample_id"]) for chosen in selection.values() for row in chosen})


