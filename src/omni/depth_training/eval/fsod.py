"""Few-shot detection evaluation from one trained zero-shot checkpoint.

Text and visual prototypes share one frozen forward and one label order, so the
two cosine matrices can be blended before thresholding. Support images are
selected by a stable hash, which makes the 1/2/5/10-shot curves nested subsets
of the same dataset build. Importing this module does not import torch; scoring
imports it lazily through ``eval.zero_shot``.

The run artifacts mirror ``eval.zero_shot``: ``summary.json``, ``protocol.json``,
``run.json``, ``per_image.jsonl``, ``failures.json`` and previews. The helper
copies below stay local because ``eval.zero_shot`` keeps them private and this
module must not import private names across modules.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from omni.depth_training.core.paths import resolve_dataset
from omni.depth_training.core.storage import sha256
from omni.depth_training.eval.report import write_json
from omni.depth_training.eval.zero_shot import score_rows, summarize
from omni.depth_training.eval.zero_shot_config import ZeroShotEvalConfig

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
        document = _load_json(dataset)
        classes_document = _load_json(_classes_path(dataset, document))
        classes = tuple(str(name) for name in classes_document["novel"])
        support_rows = _read_rows(dataset.parent / "support.jsonl")
        query_rows = _read_rows(dataset.parent / "query.jsonl")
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
        absolute_support = _absolute_rows(support_rows, config.root)
        visual = {
            shots: support_prototypes(
                model,
                absolute_support,
                classes,
                shots,
                seed,
                aggregate=config.support_aggregate,
            )
            for shots in shot_counts
        }
        protocol = _protocol(config, checkpoint, shot_counts, declared, seed)
        output = config.output
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "protocol.json", protocol)
        write_json(output / "run.json", _run_document(config, dataset, document, checkpoint, device, precision, seed))
        benchmarks, failures = _score_shots(
            config, model, query_rows, classes, text, visual, support_rows, seed, output
        )
        status = "complete" if not failures else ("failed" if not benchmarks else "completed_with_failures")
        summary = {
            "schema": 1,
            "kind": "omni-fsod-eval",
            "dataset": _dataset_name(dataset, document),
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
) -> PromptSupport:
    """Build one adapted visual prototype per class from nested support rows.

    Each selected row contributes one ``encode_support`` image per class it is
    designated for, holding only that class's boxes. ``encode_support`` returns
    first-appearance order, so the prototypes are reordered to ``classes``.

    Args:
        model: Prompt-enabled detector exposing ``encode_support`` and
            ``feature_key``; each row's image path must be resolvable by it.
        rows: Support partition rows carrying ``support_classes`` and targets.
        classes: Class names in the exact order the returned prototypes use.
        shots: Support images per class.
        seed: Seed passed to ``nested_support_rows``.
        aggregate: ``per_image`` or ``per_box`` passed to ``encode_support``.

    Returns:
        ``siglip2`` support whose labels are ``classes`` in the requested order.

    Raises:
        ValueError: If a class has too few rows, a selected row lacks a box of
            its designated class, or ``encode_support`` omits a class.
    """
    from omni.prompts import PromptSupport

    selection = nested_support_rows(rows, classes, shots, seed)
    images: list[str] = []
    boxes: list[list[list[float]]] = []
    labels: list[list[str]] = []
    for name in classes:
        for row in selection[str(name)]:
            regions = [
                _pixel_box(target["bbox"])
                for target in row["targets"]["detection"]["boxes"]
                if str(target["class"]) == name
            ]
            if not regions:
                raise ValueError(f"Support row {row['sample_id']!r} has no {name!r} box.")
            images.append(str(row["image"]["path"]))
            boxes.append(regions)
            labels.append([str(name)] * len(regions))
    encoded = model.encode_support(images, boxes, labels, space="siglip2", aggregate=aggregate)
    index = {str(label): position for position, label in enumerate(encoded.labels)}
    missing = [name for name in classes if str(name) not in index]
    if missing:
        raise ValueError(f"encode_support omitted classes: {missing}")
    order = [index[str(name)] for name in classes]
    return PromptSupport(
        labels=tuple(str(name) for name in classes),
        embeddings=encoded.embeddings[order].detach().cpu(),
        space="siglip2",
        feature_key=model.feature_key,
        adapter_key=encoded.adapter_key,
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


def _classes_path(dataset: Path, document: dict[str, Any]) -> Path:
    """Return the class-split document referenced by ``dataset.json``.

    Args:
        dataset: Path to ``dataset.json``.
        document: Parsed ``dataset.json``.

    Returns:
        Absolute path to ``classes.json``.
    """
    return dataset.parent / str(document.get("class_split", "classes.json"))


def _dataset_name(dataset: Path, document: dict[str, Any]) -> str:
    """Return the dataset name, falling back to the directory name.

    Args:
        dataset: Path to ``dataset.json``.
        document: Parsed ``dataset.json``.

    Returns:
        The recorded name, or the containing directory name.
    """
    name = document.get("name")
    return str(name) if name else dataset.parent.name


def _read_rows(path: Path) -> list[dict[str, Any]]:
    """Read one JSONL partition without importing torch.

    Args:
        path: Partition file to read.

    Returns:
        Parsed object rows in file order.

    Raises:
        ValueError: If a line is not a JSON object.
    """
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Partition row is not an object: {path}")
                rows.append(value)
    return rows


def _sample_id(row: dict[str, Any]) -> str:
    """Return the stable sample identity recorded for one partition row.

    Args:
        row: Detection partition row.

    Returns:
        The ``sample_id`` when present, otherwise the relative image path.
    """
    sample_id = row.get("sample_id")
    return str(sample_id) if sample_id else str(row["image"]["path"])


def _check_disjoint(support_rows: Sequence[dict[str, Any]], query_rows: Sequence[dict[str, Any]]) -> None:
    """Reject support and query partitions that share a sample id.

    Args:
        support_rows: Support partition rows.
        query_rows: Query partition rows.

    Raises:
        ValueError: If any ``sample_id`` appears in both partitions.
    """
    support_ids = {_sample_id(row) for row in support_rows}
    query_ids = {_sample_id(row) for row in query_rows}
    shared = sorted(support_ids & query_ids)
    if shared:
        raise ValueError(f"Support and query partitions share {len(shared)} sample_id(s); first: {shared[0]}")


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
    from omni.depth_training.core.runtime import resolve_device_precision

    return resolve_device_precision(config.device, config.precision, purpose="few-shot detection evaluation")


def _load_model(config: ZeroShotEvalConfig, device: Any) -> tuple[Any, dict[str, Any]]:
    """Build the prompt model and load its trained adapter.

    Args:
        config: Evaluation config with resolved checkpoint and base weights.
        device: Resolved evaluation device.

    Returns:
        The loaded model and checkpoint metadata.
    """
    from omni.depth_training.core.zero_shot_checkpoint import load_zero_shot_head
    from omni.model import OmniRFDETR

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


def _template(config: ZeroShotEvalConfig, checkpoint: dict[str, Any]) -> str:
    """Return the checkpoint's text template, falling back to the CLI flag.

    Args:
        config: Evaluation config carrying the fallback template.
        checkpoint: Checkpoint metadata.

    Returns:
        A template containing the ``{class}`` placeholder.
    """
    text = checkpoint.get("text")
    if isinstance(text, dict):
        template = text.get("template")
        if isinstance(template, str) and "{class}" in template:
            return template
    return config.template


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
        config: Evaluation config with the fallback template.
        checkpoint: Checkpoint metadata supplying the trained template.
        device: Device the frozen text tower encodes on.

    Returns:
        A ``siglip2`` text support bank.
    """
    from omni.depth_training.training.zero_shot.text import build_text_bank

    return build_text_bank(classes, _template(config, checkpoint), device=device).support(model)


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
    from omni.depth_training.core.detection_metrics import DEFAULT_IOU_THRESHOLDS

    return {
        "schema": 1,
        "mode": "fsod",
        "template": _template(config, checkpoint),
        "alpha": config.alpha,
        "threshold": config.threshold,
        "nms_iou": config.nms_iou,
        "top_k": config.top_k,
        "iou_thresholds": list(DEFAULT_IOU_THRESHOLDS),
        "shots": list(shot_counts),
        "dataset_shots": declared,
        "seed": seed,
        "support_aggregate": config.support_aggregate,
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
    from omni.depth_training.core.runtime import runtime_metadata

    classes_path = _classes_path(dataset, document)
    support_path = dataset.parent / "support.jsonl"
    query_path = dataset.parent / "query.jsonl"
    return {
        "schema": 1,
        "kind": "omni-fsod-eval-run",
        "dataset": _dataset_name(dataset, document),
        "mode": "fsod",
        "dataset_path": str(dataset),
        "dataset_sha256": sha256(dataset),
        "classes_path": str(classes_path),
        "classes_sha256": sha256(classes_path),
        "support_path": str(support_path),
        "support_sha256": sha256(support_path),
        "query_path": str(query_path),
        "query_sha256": sha256(query_path),
        "checkpoint": checkpoint,
        "configuration": _configuration(config),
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
    output: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Score every shot count, streaming per-image records and previews.

    Each row is scored through the public ``score_rows`` helper, which calls
    ``detect_open_vocab`` once per image with both banks. A failing image is
    recorded in ``failures`` rather than aborting the remaining benchmarks.

    Args:
        config: Validated evaluation config.
        model: Prompt-enabled detector accepted by ``score_rows``.
        rows: Query partition rows.
        classes: Novel class names in report order.
        text: Novel text bank.
        visual: Visual prototype bank per shot count.
        support_rows: Support rows used to count support images per shot count.
        seed: Seed used for nested support selection.
        output: Fresh run directory receiving ``per_image.jsonl`` and previews.

    Returns:
        Per-benchmark metric blocks keyed ``fsod-<k>shot``, and failure records.
    """
    benchmarks: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    previews = config.previews
    with (output / "per_image.jsonl").open("x") as stream:
        for shots, prototypes in visual.items():
            name = f"fsod-{shots}shot"
            banks = {"text": text, "visual": prototypes}
            detections: list[dict[str, Any]] = []
            ground_truth: list[dict[str, Any]] = []
            for index, row in enumerate(rows):
                try:
                    row_detections, row_truth, records = score_rows(
                        model,
                        [row],
                        banks,
                        alpha=config.alpha,
                        threshold=config.threshold,
                        nms_iou=config.nms_iou,
                        top_k=config.top_k,
                        root=config.root,
                    )
                except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
                    failures.append({"benchmark": name, "sample_id": _sample_id(row), "error": str(error)})
                    continue
                detections.extend(row_detections)
                ground_truth.extend(row_truth)
                for record in records:
                    stream.write(json.dumps({"benchmark": name, **record}, sort_keys=True, allow_nan=False) + "\n")
                if previews > 0:
                    image_path = config.root / str(row["image"]["path"])
                    _write_preview(
                        output / "previews" / f"{name}-{index:04d}.jpg",
                        image_path,
                        row_truth[0],
                        row_detections[0],
                    )
                    previews -= 1
            stream.flush()
            if rows and not detections:
                continue
            block = _benchmark_block(summarize(detections, ground_truth, classes))
            block["shots"] = shots
            block["support_images"] = _support_image_count(support_rows, classes, shots, seed)
            benchmarks[name] = block
    return benchmarks, failures


def _benchmark_block(metrics: dict[str, Any]) -> dict[str, Any]:
    """Select the documented metric keys for one summary benchmark block.

    Args:
        metrics: Raw output of ``detection_metrics``.

    Returns:
        The schema-1 benchmark block.
    """
    return {
        "mAP50": float(metrics["mAP50"]),
        "mAP50_95": float(metrics["mAP50_95"]),
        "per_class_ap50": metrics["per_class_ap50"],
        "num_images": int(metrics["num_images"]),
        "num_gt": int(metrics["num_gt"]),
        "num_detections": int(metrics["num_detections"]),
    }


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


def _write_preview(
    path: Path,
    image_path: Path,
    ground_truth: dict[str, Any],
    detection: dict[str, Any],
) -> None:
    """Draw ground truth in green and detections in red, then save a JPEG.

    Args:
        path: Destination JPEG path; parent directories are created.
        image_path: Source RGB image.
        ground_truth: Mapping with absolute xyxy ``boxes`` and ``labels``.
        detection: Mapping with absolute xyxy ``boxes``, ``scores`` and
            class-name ``labels``.
    """
    from PIL import ImageDraw

    with Image.open(image_path) as source:
        canvas = source.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for box, label in zip(ground_truth["boxes"].tolist(), ground_truth["labels"], strict=True):
        draw.rectangle(box, outline=(0, 200, 0), width=2)
        draw.text((box[0] + 2, box[1] + 2), str(label), fill=(0, 200, 0))
    for box, score, label in zip(
        detection["boxes"].tolist(),
        detection["scores"].tolist(),
        detection["labels"],
        strict=True,
    ):
        draw.rectangle(box, outline=(220, 0, 0), width=2)
        draw.text((box[0] + 2, box[1] + 2), f"{label} {score:.2f}", fill=(220, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="JPEG")
