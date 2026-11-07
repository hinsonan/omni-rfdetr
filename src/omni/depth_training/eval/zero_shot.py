"""Open-vocabulary detection evaluation through the frozen prompt adapter.

Scoring is shared by the CLI and notebooks: one frozen forward, one cosine
matrix per class bank, optional text/visual blending, then thresholding and
class-aware NMS. Importing this module does not import torch; the dry-run path
reads dataset JSON only, while model code is imported when scoring starts.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from omni.depth_training.core.paths import resolve_dataset
from omni.depth_training.core.storage import sha256
from omni.depth_training.core.zero_shot_checkpoint import load_zero_shot_head
from omni.depth_training.eval.report import write_json
from omni.depth_training.eval.zero_shot_config import ZeroShotEvalConfig

if TYPE_CHECKING:
    from omni.prompts import PromptSupport

#: A text bank and a visual prototype bank must share this label order to blend.
BLEND_BANKS = frozenset({"text", "visual"})


def detect_open_vocab(
    model: Any,
    image: Image.Image | str | Path,
    banks: dict[str, PromptSupport],
    *,
    alpha: float,
    threshold: float,
    nms_iou: float,
    top_k: int,
) -> dict[str, Any]:
    """Score one image against one bank or a blended text/visual pair.

    A single bank ignores ``alpha``. When both ``"text"`` and ``"visual"`` are
    supplied, their cosine matrices are combined as ``alpha * text +
    (1 - alpha) * visual`` before the per-query maximum, threshold and NMS.

    Args:
        model: Prompt-enabled detector exposing ``prepare_image``,
            ``encode_queries`` and ``prompt_head``.
        image: PIL image or local path accepted by ``model.prepare_image``.
        banks: ``{"text": bank}``, ``{"visual": bank}`` or both.
        alpha: Text weight in ``[0, 1]``; ignored for a single bank.
        threshold: Minimum cosine score to keep; scores are not probabilities.
        nms_iou: IoU threshold for class-aware non-maximum suppression.
        top_k: Maximum number of detections returned.

    Returns:
        ``boxes`` ``[N,4]`` in original-image xyxy pixels, ``scores`` ``[N]``,
        integer ``labels`` ``[N]`` indexing the bank, and ``label_names``
        ``[N]`` as class-name strings.

    Raises:
        ValueError: If ``banks`` is empty or malformed, or the blend is invalid.
    """
    import torch
    from torch.nn import functional as F  # noqa: N812
    from torchvision.ops import batched_nms  # type: ignore[import-untyped]

    if not banks:
        raise ValueError("Provide at least one prompt bank.")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1].")
    pil_image, tensor = model.prepare_image(image)
    boxes, pooled = model.encode_queries(tensor.unsqueeze(0))
    if boxes.shape[0] != 1:
        raise ValueError("detect_open_vocab scores exactly one image per call.")
    boxes = boxes[0].float()
    embeddings = F.normalize(model.prompt_head(pooled), dim=-1)
    scores, labels = _blend_scores(embeddings, banks, alpha)
    score, index = scores.max(dim=-1)
    width, height = pil_image.size
    scale = boxes.new_tensor([width, height, width, height])
    absolute = boxes * scale
    finite = torch.isfinite(absolute).all(dim=-1)
    positive = (absolute[:, 2:] > absolute[:, :2]).all(dim=-1)
    keep = (score > threshold) & torch.isfinite(score) & finite & positive
    absolute, score, index = absolute[keep], score[keep], index[keep]
    if len(score):
        selected = batched_nms(absolute, score, index, nms_iou)[:top_k]
    else:
        selected = torch.zeros(0, dtype=torch.int64, device=score.device)
    names = [labels[int(value)] for value in index[selected]]
    return {
        "boxes": absolute[selected].cpu(),
        "scores": score[selected].cpu(),
        "labels": index[selected].cpu().to(torch.int64),
        "label_names": names,
    }


def score_rows(
    model: Any,
    rows: Sequence[dict[str, Any]],
    banks: dict[str, PromptSupport],
    *,
    alpha: float,
    threshold: float,
    nms_iou: float,
    top_k: int,
    root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Score a partition and return aligned detections, ground truth and records.

    Args:
        model: Prompt-enabled detector accepted by ``detect_open_vocab``.
        rows: Detection partition rows carrying ``image`` and ``targets``.
        banks: Prompt banks passed through to ``detect_open_vocab``.
        alpha: Text weight in ``[0, 1]``; ignored for a single bank.
        threshold: Minimum cosine score to keep.
        nms_iou: IoU threshold for class-aware NMS.
        top_k: Maximum detections per image.
        root: Data root that owns each row's relative image path.

    Returns:
        A tuple of per-image detection mappings with class-name ``labels``,
        per-image ground-truth mappings with absolute xyxy ``boxes``, and
        compact per-image records holding the sample id and top detections.
    """
    import torch

    detections: list[dict[str, Any]] = []
    ground_truth: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for row in rows:
        image_path = Path(root) / str(row["image"]["path"])
        result = detect_open_vocab(
            model,
            image_path,
            banks,
            alpha=alpha,
            threshold=threshold,
            nms_iou=nms_iou,
            top_k=top_k,
        )
        detections.append(
            {
                "boxes": result["boxes"],
                "scores": result["scores"],
                "labels": result["label_names"],
            }
        )
        ground_truth.append(_ground_truth(row, torch))
        records.append(_image_record(row, result))
    return detections, ground_truth, records


def summarize(
    detections: Sequence[dict[str, Any]],
    ground_truth: Sequence[dict[str, Any]],
    classes: Sequence[str],
) -> dict[str, Any]:
    """Return COCO-style detection metrics for aligned per-image mappings.

    Args:
        detections: Per-image mappings with ``boxes``, ``scores`` and
            class-name string ``labels``.
        ground_truth: Per-image mappings with absolute xyxy ``boxes`` and
            class-name string ``labels``.
        classes: Class names to report; classes without ground truth stay null.

    Returns:
        ``mAP50``, ``mAP50_95``, ``per_class_ap50``, ``num_images``,
        ``num_gt`` and ``num_detections``.
    """
    from omni.depth_training.core.detection_metrics import detection_metrics

    return detection_metrics(detections, ground_truth, classes)


def evaluate_detection(config: ZeroShotEvalConfig) -> int:
    """Run one zero-shot, generalized or standard detection evaluation.

    The output directory is fresh. A dry run reads dataset metadata only and
    writes nothing. Few-shot mode delegates lazily to ``eval.fsod`` because that
    evaluator arrives in a later phase.

    Args:
        config: ``omni eval detect`` flags, possibly with unresolved paths.

    Returns:
        ``0`` when every requested benchmark completed, otherwise ``1``.
    """
    try:
        config = _validated_config(config)
        if config.dry_run:
            return _dry_run(config)
        if config.mode == "fsod":
            from omni.depth_training.eval.fsod import evaluate_fsod

            return int(evaluate_fsod(config))
        return _evaluate(config)
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
        print(f"Zero-shot evaluation error: {error}", file=sys.stderr)
        return 1


def _validated_config(config: ZeroShotEvalConfig) -> ZeroShotEvalConfig:
    """Validate flags and return a copy with absolute, existing input paths.

    Args:
        config: Raw ``omni eval detect`` flags.

    Returns:
        A new frozen config whose root, dataset, checkpoint, base weights and
        output are absolute; the output directory must not exist yet.

    Raises:
        ValueError: If a flag is invalid, an input is missing, or the output
            already exists.
    """
    _validate_flags(config)
    root = config.root.expanduser().resolve()
    dataset = resolve_dataset(root, config.dataset, task="detection")
    output = config.output.expanduser().resolve()
    if output.exists():
        raise ValueError(f"Output already exists; choose a fresh --output directory: {output}")
    checkpoint = _existing_file(config.checkpoint, "zero-shot checkpoint")
    base_weights = _existing_file(config.base_weights, "base weights") if config.base_weights else None
    return replace(
        config,
        root=root,
        dataset=dataset,
        output=output,
        checkpoint=checkpoint,
        base_weights=base_weights,
    )


def _validate_flags(config: ZeroShotEvalConfig) -> None:
    """Reject out-of-range or inconsistent flags before any I/O.

    Args:
        config: Raw flags to check.

    Raises:
        ValueError: If a mode, range or flag combination is invalid.
    """
    if config.mode not in {"zsd", "fsod", "standard"}:
        raise ValueError("mode must be 'zsd', 'fsod' or 'standard'.")
    if not 0 <= config.alpha <= 1:
        raise ValueError("alpha must lie in [0, 1].")
    if not -1 <= config.threshold <= 1:
        raise ValueError("threshold must lie in [-1, 1] because prompt scores are cosine values.")
    if not 0 <= config.nms_iou <= 1:
        raise ValueError("nms_iou must lie in [0, 1].")
    if config.top_k < 0:
        raise ValueError("top_k must be nonnegative.")
    if config.previews < 0:
        raise ValueError("previews must be nonnegative.")
    if config.limit_samples is not None and config.limit_samples < 1:
        raise ValueError("limit_samples must be positive or omitted.")
    if config.shots is not None and (not config.shots or any(value < 1 for value in config.shots)):
        raise ValueError("shots must be a nonempty sequence of positive counts.")
    if config.support_aggregate not in {"per_image", "per_box"}:
        raise ValueError("support_aggregate must be 'per_image' or 'per_box'.")
    if "{class}" not in config.template:
        raise ValueError("template must contain a {class} placeholder.")
    if config.generalized and config.mode != "zsd":
        raise ValueError("generalized reporting is available only with --mode zsd.")


def _existing_file(path: Path, label: str) -> Path:
    """Resolve a required input file, rejecting a missing path.

    Args:
        path: Input file as given on the command line.
        label: Human-readable role used in the error message.

    Returns:
        The absolute path.

    Raises:
        ValueError: If the resolved path is not an existing file.
    """
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"Missing {label}: {resolved}")
    return resolved


def _dry_run(config: ZeroShotEvalConfig) -> int:
    """Verify dataset metadata and image paths without importing torch.

    Args:
        config: Validated config whose dataset and output are absolute.

    Returns:
        ``0`` once every requested partition and image path is verified.

    Raises:
        ValueError: If a required partition, class list, count or image is
            missing.
    """
    document = json.loads(config.dataset.read_text())
    classes = json.loads(_classes_path(config, document).read_text())
    partitions = _partition_names(document)
    required = _required_partitions(config.mode)
    missing = [name for name in required if name not in partitions]
    if missing:
        raise ValueError(f"Dataset has no {', '.join(missing)} partition for --mode {config.mode}.")
    class_names = _required_classes(config, classes)
    counts = document.get("counts") if isinstance(document.get("counts"), dict) else {}
    print(f"dataset={_dataset_name(config, document)} mode={config.mode} protocol={document.get('protocol')}")
    print("partitions: " + ", ".join(f"{name}={counts.get(name, '?')}" for name in partitions))
    print("classes: " + ", ".join(f"{name}={len(classes[name])}" for name in class_names))
    for name in partitions:
        rows = _read_rows(config.dataset.parent / f"{name}.jsonl")
        expected = counts.get(name)
        if expected is not None and int(expected) != len(rows):
            raise ValueError(f"{name}.jsonl has {len(rows)} rows; dataset.json declares {expected}.")
        image_rows = [row for row in rows if isinstance(row.get("image"), dict) and "path" in row["image"]]
        missing_images = [
            str(row["image"]["path"])
            for row in image_rows
            if not (config.root / str(row["image"]["path"])).is_file()
        ]
        if missing_images:
            raise ValueError(f"{len(missing_images)} image(s) missing from {name}; first: {missing_images[0]}")
        print(f"{name}: {len(rows)} rows, {len(image_rows)} image paths verified")
    print("Dry run complete: dataset paths verified; no model import and no output writes.")
    return 0


def _partition_names(document: dict[str, Any]) -> list[str]:
    """Return the JSONL partitions declared by a dataset document.

    Args:
        document: Parsed ``dataset.json``.

    Returns:
        Sorted partition names, preferring the ``files`` receipts and falling
        back to the ``counts`` keys.
    """
    files = document.get("files")
    if isinstance(files, dict) and files:
        return sorted(str(name).removesuffix(".jsonl") for name in files if str(name).endswith(".jsonl"))
    counts = document.get("counts")
    return sorted(str(name) for name in counts) if isinstance(counts, dict) else []


def _required_partitions(mode: str) -> tuple[str, ...]:
    """Return the partitions one evaluation mode cannot run without.

    Args:
        mode: ``zsd``, ``fsod`` or ``standard``.

    Returns:
        Partition names required by that protocol.
    """
    return {"zsd": ("novel",), "fsod": ("support", "query"), "standard": ("base",)}.get(mode, ())


def _required_classes(config: ZeroShotEvalConfig, classes: dict[str, Any]) -> list[str]:
    """Validate and return the class lists the requested mode scores.

    Args:
        config: Validated evaluation config.
        classes: Parsed ``classes.json``.

    Returns:
        Class-list keys used by the mode, in report order.

    Raises:
        ValueError: If a required class list is missing or empty.
    """
    required = ["novel"] if config.mode in {"zsd", "fsod"} else ["base"]
    if config.mode == "zsd" and config.generalized:
        required.append("base")
    for name in required:
        values = classes.get(name)
        if not isinstance(values, list) or not values:
            raise ValueError(f"classes.json has no nonempty {name!r} list.")
    return required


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


def _evaluate(config: ZeroShotEvalConfig) -> int:
    """Load the adapter, score every requested job and write run artifacts.

    Args:
        config: Validated config with a fresh output directory.

    Returns:
        ``0`` when every benchmark completed, otherwise ``1``.
    """
    from omni.depth_training.core.runtime import resolve_device_precision
    from omni.model import OmniRFDETR

    device, precision = resolve_device_precision(config.device, config.precision, purpose="detection evaluation")
    model = OmniRFDETR(config.variant, weights=config.base_weights, device=device, prompts=True)
    checkpoint = load_zero_shot_head(model, config.checkpoint)
    document = json.loads(config.dataset.read_text())
    classes = json.loads(_classes_path(config, document).read_text())
    jobs = _jobs(config, model, classes, device)
    protocol = _protocol(config, checkpoint)
    output = config.output
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", protocol)
    write_json(output / "run.json", _run_document(config, document, checkpoint, device, precision))
    benchmarks, failures = _score_jobs(config, model, jobs, output)
    status = "complete" if not failures else ("failed" if not benchmarks else "completed_with_failures")
    summary = {
        "schema": 1,
        "kind": "omni-zero-shot-eval",
        "dataset": _dataset_name(config, document),
        "mode": config.mode,
        "status": status,
        "benchmarks": benchmarks,
        "checkpoint": checkpoint,
        "protocol": protocol,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "failures.json", failures)
    primary = next(iter(benchmarks), None)
    if primary is not None:
        print(f"{config.mode}: {benchmarks[primary]['mAP50']:.4f}")
        for name, block in benchmarks.items():
            if name != primary:
                print(f"{config.mode} {name}: {block['mAP50']:.4f}")
    print(f"Summary: {output / 'summary.json'}")
    return 0 if not failures else 1


@dataclass(frozen=True)
class _BenchmarkJob:
    """One scored partition, its prompt banks and the class names it reports."""

    name: str
    rows: list[dict[str, Any]]
    banks: dict[str, Any]
    classes: tuple[str, ...]


def _jobs(
    config: ZeroShotEvalConfig,
    model: Any,
    classes: dict[str, Any],
    device: Any,
) -> list[_BenchmarkJob]:
    """Build the text banks and row lists one evaluation mode scores.

    Args:
        config: Validated evaluation config.
        model: Prompt-enabled detector used to wrap each bank as support.
        classes: Parsed ``classes.json``.
        device: Device the frozen SigLIP text tower should encode on.

    Returns:
        Jobs in report order: novel, then the generalized block when requested.
    """
    from omni.depth_training.training.zero_shot.text import build_text_bank

    if config.mode == "zsd":
        novel = tuple(str(name) for name in classes["novel"])
        rows = _limited_rows(config, "novel")
        novel_bank = build_text_bank(novel, config.template, device=device)
        jobs = [_BenchmarkJob("novel", rows, {"text": novel_bank.support(model)}, novel)]
        if config.generalized:
            combined = tuple(dict.fromkeys((*classes["base"], *classes["novel"])))
            combined_bank = build_text_bank(combined, config.template, device=device)
            jobs.append(_BenchmarkJob("generalized", rows, {"text": combined_bank.support(model)}, combined))
        return jobs
    base = tuple(str(name) for name in classes["base"])
    rows = _limited_rows(config, "base")
    base_bank = build_text_bank(base, config.template, device=device)
    return [_BenchmarkJob("base", rows, {"text": base_bank.support(model)}, base)]


def _limited_rows(config: ZeroShotEvalConfig, partition: str) -> list[dict[str, Any]]:
    """Read one partition and apply the optional deterministic row cap.

    Args:
        config: Validated evaluation config.
        partition: Partition name without the ``.jsonl`` suffix.

    Returns:
        The first ``limit_samples`` rows, or every row when no cap is set.
    """
    rows = _read_rows(config.dataset.parent / f"{partition}.jsonl")
    return rows[: config.limit_samples] if config.limit_samples is not None else rows


def _score_jobs(
    config: ZeroShotEvalConfig,
    model: Any,
    jobs: Sequence[_BenchmarkJob],
    output: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Score every job, streaming per-image records and previews.

    A failing image is recorded in ``failures`` rather than aborting the rest
    of the benchmark, so one unreadable image cannot hide other results. A
    benchmark with no successful image is omitted from the summary.

    Args:
        config: Validated evaluation config.
        model: Prompt-enabled detector accepted by ``score_rows``.
        jobs: Benchmarks to score, in report order.
        output: Fresh run directory receiving ``per_image.jsonl`` and previews.

    Returns:
        Per-benchmark metric blocks keyed by benchmark name, and failure records.
    """
    benchmarks: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    previews = config.previews
    with (output / "per_image.jsonl").open("x") as stream:
        for job in jobs:
            detections: list[dict[str, Any]] = []
            ground_truth: list[dict[str, Any]] = []
            for index, row in enumerate(job.rows):
                try:
                    row_detections, row_truth, row_records = score_rows(
                        model,
                        [row],
                        job.banks,
                        alpha=config.alpha,
                        threshold=config.threshold,
                        nms_iou=config.nms_iou,
                        top_k=config.top_k,
                        root=config.root,
                    )
                except (ValueError, OSError, KeyError, RuntimeError, TypeError) as error:
                    failures.append(
                        {
                            "benchmark": job.name,
                            "sample_id": _sample_id(row),
                            "error": str(error),
                        }
                    )
                    continue
                detections.extend(row_detections)
                ground_truth.extend(row_truth)
                for record in row_records:
                    stream.write(json.dumps({"benchmark": job.name, **record}, sort_keys=True, allow_nan=False) + "\n")
                if previews > 0:
                    image_path = config.root / str(row["image"]["path"])
                    _write_preview(
                        output / "previews" / f"{job.name}-{index:04d}.jpg",
                        image_path,
                        row_truth[0],
                        row_detections[0],
                    )
                    previews -= 1
            stream.flush()
            if job.rows and not detections:
                continue
            benchmarks[job.name] = _benchmark_block(summarize(detections, ground_truth, job.classes))
    return benchmarks, failures


def _sample_id(row: dict[str, Any]) -> str:
    """Return the stable sample identity recorded for one partition row.

    Args:
        row: Detection partition row.

    Returns:
        The ``sample_id`` when present, otherwise the relative image path.
    """
    sample_id = row.get("sample_id")
    return str(sample_id) if sample_id else str(row["image"]["path"])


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


def _protocol(config: ZeroShotEvalConfig, checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Build the protocol document shared by ``protocol.json`` and the summary.

    Args:
        config: Validated evaluation config.
        checkpoint: Metadata returned by ``load_zero_shot_head``.

    Returns:
        Template, blending, threshold, NMS, IoU, shot, mode and digest fields.
    """
    from omni.depth_training.core.detection_metrics import DEFAULT_IOU_THRESHOLDS

    return {
        "schema": 1,
        "template": config.template,
        "alpha": config.alpha,
        "threshold": config.threshold,
        "nms_iou": config.nms_iou,
        "top_k": config.top_k,
        "iou_thresholds": list(DEFAULT_IOU_THRESHOLDS),
        "shots": list(config.shots) if config.shots is not None else None,
        "mode": config.mode,
        "generalized": config.generalized,
        "support_aggregate": config.support_aggregate,
        "checkpoint_sha256": checkpoint["sha256"],
    }


def _run_document(
    config: ZeroShotEvalConfig,
    document: dict[str, Any],
    checkpoint: dict[str, Any],
    device: Any,
    precision: str,
) -> dict[str, Any]:
    """Build the provenance document written to ``run.json``.

    Args:
        config: Validated evaluation config.
        document: Parsed ``dataset.json``.
        checkpoint: Metadata returned by ``load_zero_shot_head``.
        device: Resolved evaluation device.
        precision: Resolved precision name.

    Returns:
        Dataset and class digests, the checkpoint record, configuration and
        runtime metadata.
    """
    from omni.depth_training.core.runtime import runtime_metadata

    classes_path = _classes_path(config, document)
    return {
        "schema": 1,
        "kind": "omni-zero-shot-eval-run",
        "dataset": _dataset_name(config, document),
        "mode": config.mode,
        "dataset_path": str(config.dataset),
        "dataset_sha256": sha256(config.dataset),
        "classes_path": str(classes_path),
        "classes_sha256": sha256(classes_path),
        "checkpoint": checkpoint,
        "configuration": _configuration(config),
        "runtime": runtime_metadata(device, precision, seed=0, cpu_threads=1),
        "base_fingerprint": checkpoint["base_fingerprint"],
    }


def _configuration(config: ZeroShotEvalConfig) -> dict[str, Any]:
    """Return a JSON-safe copy of every config field.

    Args:
        config: Validated evaluation config.

    Returns:
        Field values with ``Path`` objects converted to strings.
    """
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(config).items()
    }


def _dataset_name(config: ZeroShotEvalConfig, document: dict[str, Any]) -> str:
    """Return the dataset name, falling back to the dataset directory name.

    Args:
        config: Validated evaluation config.
        document: Parsed ``dataset.json``.

    Returns:
        The recorded name, or the containing directory name.
    """
    name = document.get("name")
    return str(name) if name else config.dataset.parent.name


def _classes_path(config: ZeroShotEvalConfig, document: dict[str, Any]) -> Path:
    """Return the class-split document referenced by ``dataset.json``.

    Args:
        config: Validated evaluation config.
        document: Parsed ``dataset.json``.

    Returns:
        Absolute path to ``classes.json``.
    """
    return config.dataset.parent / str(document.get("class_split", "classes.json"))


def _blend_scores(
    embeddings: Any,
    banks: dict[str, Any],
    alpha: float,
) -> tuple[Any, tuple[str, ...]]:
    """Return the score matrix and label order for one bank or a text/visual blend.

    Args:
        embeddings: Normalized query embeddings ``[Q,768]``.
        banks: One bank, or exactly ``text`` and ``visual`` banks.
        alpha: Text weight in ``[0, 1]``; ignored for a single bank.

    Returns:
        A ``[Q,C]`` cosine matrix and the class names that index its columns.

    Raises:
        ValueError: If the banks are not one bank or a valid text/visual pair.
    """
    if set(banks) == BLEND_BANKS:
        text, visual = banks["text"], banks["visual"]
        if tuple(text.labels) != tuple(visual.labels):
            raise ValueError("Text and visual banks must share the same label order to blend.")
        text_scores = _bank_scores(embeddings, text)
        visual_scores = _bank_scores(embeddings, visual)
        return alpha * text_scores + (1 - alpha) * visual_scores, tuple(text.labels)
    if len(banks) != 1:
        raise ValueError("Provide one prompt bank, or both 'text' and 'visual' banks to blend.")
    bank = next(iter(banks.values()))
    return _bank_scores(embeddings, bank), tuple(bank.labels)


def _bank_scores(embeddings: Any, bank: Any) -> Any:
    """Return the cosine score matrix between queries and one bank.

    Args:
        embeddings: Normalized query embeddings ``[Q,768]``.
        bank: Prompt support whose embeddings are ``[C,768]``.

    Returns:
        The ``[Q,C]`` matrix ``embeddings @ bank.embeddings.T``.

    Raises:
        ValueError: If the bank width differs from the query embedding width.
    """
    vectors = bank.embeddings.to(device=embeddings.device, dtype=embeddings.dtype)
    if vectors.ndim != 2 or vectors.shape[1] != embeddings.shape[-1]:
        raise ValueError("Prompt bank embeddings must match the query embedding width.")
    return embeddings @ vectors.T


def _ground_truth(row: dict[str, Any], torch_module: Any) -> dict[str, Any]:
    """Convert one row's native xywh boxes to absolute xyxy ground truth.

    Args:
        row: Detection partition row.
        torch_module: Imported torch module used to build the box tensor.

    Returns:
        A mapping with ``[M,4]`` absolute xyxy ``boxes`` and class-name
        ``labels`` in annotation order.
    """
    boxes: list[list[float]] = []
    labels: list[str] = []
    for target in row["targets"]["detection"]["boxes"]:
        x, y, width, height = (float(value) for value in target["bbox"])
        boxes.append([x, y, x + width, y + height])
        labels.append(str(target["class"]))
    tensor = torch_module.tensor(boxes, dtype=torch_module.float32).reshape(-1, 4)
    return {"boxes": tensor, "labels": labels}


def _image_record(row: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Build the compact per-image record streamed to ``per_image.jsonl``.

    Args:
        row: Detection partition row.
        result: Output of ``detect_open_vocab``.

    Returns:
        The sample id, detection count and score-ordered top detections.
    """
    boxes = result["boxes"].tolist()
    scores = result["scores"].tolist()
    detections = [
        {"class": str(name), "score": float(score), "box": [float(value) for value in box]}
        for name, score, box in zip(result["label_names"], scores, boxes, strict=True)
    ]
    return {
        "sample_id": _sample_id(row),
        "num_detections": len(detections),
        "detections": detections,
    }
